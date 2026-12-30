"""Train a zero-label self-distilled PhaseLoRA-E8 (1.00 bpe, 12x KV compression) PEFT adapter.

Mirrors real PhaseAttnCache two-chunk inference 1:1:
  1. Prefill `ctx_len` tokens in BF16 (preserving 4 BOS sinks + 16 recent tokens exact).
  2. Apply differentiable Straight-Through Estimator (STE) Pre-RoPE Gauge + RH + E8-256 to interior KV.
  3. Minimize KL divergence on `cont_len` continuation tokens against the frozen BF16 base teacher
     + E8 lattice alignment loss (zero labeled datasets required!).

Example:
    python benchmarks/train_phaselora_e8.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --out phaselora_e8_adapter \
        --steps 260 --rank 16
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from phase_attn import (
    PHASE_LORA_TARGET_MODULES,
    extract_wo_column_norms,
    get_codebook,
    make_randomized_hadamard,
    rope_rewind,
    rope_unwind,
    ste_lattice_quantize,
    unwrap_backbone,
)


def _get_kv_lists(pkv):
    if hasattr(pkv, "layers"):
        return [layer.keys for layer in pkv.layers], [layer.values for layer in pkv.layers]
    return list(pkv.key_cache), list(pkv.value_cache)


def ste_compress_kv(Ks, Vs, inv_freq, wo_norms, spec, sink_tokens: int = 4, recent_window: int = 16):
    pkv_out = DynamicCache()
    align_terms = []
    dev = Ks[0].device
    hd = Ks[0].shape[-1]
    rh = make_randomized_hadamard(hd).to(device=dev, dtype=torch.float32)

    for li, (k, v) in enumerate(zip(Ks, Vs)):
        t = k.shape[2]
        if t <= sink_tokens + recent_window:
            pkv_out.update(k, v, li)
            continue
        orig_dtype = k.dtype
        k_sink, k_body, k_rec = k[:, :, :sink_tokens, :], k[:, :, sink_tokens:-recent_window, :], k[:, :, -recent_window:, :]
        v_sink, v_body, v_rec = v[:, :, :sink_tokens, :], v[:, :, sink_tokens:-recent_window, :], v[:, :, -recent_window:, :]

        pos = torch.arange(sink_tokens, t - recent_window, device=dev)
        k_pre = rope_unwind(k_body.float(), inv_freq, pos, style="split_half")
        mu_k = k_pre.mean(dim=2, keepdim=True)
        dk = k_pre - mu_k
        w_k = dk.detach().pow(2).mean(dim=2, keepdim=True).sqrt().clamp(min=1e-4).pow(-0.25)
        uk = (dk * w_k) @ rh
        uk_ste, lk = ste_lattice_quantize(uk, spec)
        k_body_q = rope_rewind(mu_k + (uk_ste @ rh.T) / w_k.clamp(min=1e-4), inv_freq, pos, style="split_half").to(orig_dtype)

        mu_v = v_body.float().mean(dim=2, keepdim=True)
        wo = wo_norms[li].to(device=dev, dtype=torch.float32).view(1, 1, 1, -1).clamp(min=1e-4)
        uv = ((v_body.float() - mu_v) * wo) @ rh
        uv_ste, lv = ste_lattice_quantize(uv, spec)
        v_body_q = (mu_v + (uv_ste @ rh.T) / wo).to(orig_dtype)

        align_terms.append(0.5 * (lk + lv))
        pkv_out.update(torch.cat([k_sink, k_body_q, k_rec], dim=2), torch.cat([v_sink, v_body_q, v_rec], dim=2), li)

    return pkv_out, (torch.stack(align_terms).mean() if align_terms else torch.tensor(0.0, device=dev))


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a self-distilled PhaseLoRA-E8 PEFT adapter.")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    ap.add_argument("--out", default="phaselora_e8_adapter", help="Output PEFT adapter directory")
    ap.add_argument("--codebook", default="e8_256", choices=["e8_256", "vq4d_64", "vq4d_256"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--ctx-len", type=int, default=384)
    ap.add_argument("--cont-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--seed", type=int, default=20260415)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
    seq_len = args.ctx_len + args.cont_len
    ids_all = tok(text, add_special_tokens=False).input_ids
    n_chunks = min(1200, len(ids_all) // seq_len)
    chunks = torch.tensor(ids_all[: n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        target_modules=list(PHASE_LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    model.train()

    inv_freq = unwrap_backbone(model).rotary_emb.inv_freq.detach().float().to(device)
    wo_norms = [w.to(device) for w in extract_wo_column_norms(model)]
    spec = get_codebook(args.codebook)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    g = torch.Generator().manual_seed(args.seed)
    pos_cont = torch.arange(args.ctx_len, seq_len, device=device).unsqueeze(0)
    temp = 1.5
    t0 = time.time()

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_chunks, (args.batch_size,), generator=g)
        ids = chunks[idx].to(device)
        c_ids, q_ids = ids[:, : args.ctx_len], ids[:, args.ctx_len :]

        with torch.no_grad():
            with model.disable_adapter():
                t_logits = model(input_ids=ids, use_cache=False).logits[:, args.ctx_len : -1, :].float()
            t_probs = F.softmax(t_logits / temp, dim=-1)

        out_ctx = model(input_ids=c_ids, use_cache=True)
        Ks, Vs = _get_kv_lists(out_ctx.past_key_values)
        ste_pkv, align = ste_compress_kv(Ks, Vs, inv_freq, wo_norms, spec)
        s_logits = model(input_ids=q_ids, past_key_values=ste_pkv, position_ids=pos_cont, use_cache=False).logits[:, :-1, :].float()
        kl = F.kl_div(F.log_softmax(s_logits / temp, dim=-1), t_probs, reduction="batchmean") * (temp * temp) / (args.cont_len - 1)
        loss = kl + 0.15 * align

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"step {step:3d}/{args.steps} [{time.time()-t0:5.1f}s] loss={loss.item():.4f} kl={kl.item():.4f} align={align.item():.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    print(f"Saved PhaseLoRA adapter to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
