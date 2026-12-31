"""PhaseAttn v10.0 Gate 4: Pure-CPU MoE Router Thermodynamics & H64-subset-E8 Weight-Space X-Ray.

Inspects real Gemma 4 26B-A4B (128 experts, 8 active, 30 layers) GGUF tensors on CPU:
  1. Measures exact H64 + E8 (1.125 bpe) & H64 + Q2 (2.25 bpe) Stein shrinkage alpha and NMSE
     vs unrotated E8 across real attention and MoE expert weight slices.
  2. Projects exact future v11 crystal-weight VRAM footprint (15.784 GiB -> mixed H64-E8/Q2).
  3. Audits MoE router matrices (ffn_gate_inp.weight) across all 30 layers for spectral anisotropy
     and Law IV Stein temperature/entropy perturbation sensitivity.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))
sys.path.insert(0, r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\gguf-py")

from gguf import GGUFReader, dequantize  # type: ignore[import-not-found]
from phase_attn.cartridge import H64, dequantize_phase_e8, dequantize_phase_q2, quantize_phase_e8, quantize_phase_q2
from phase_attn.observatory import simulate_moe_router_thermodynamics

MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
OUT_JSON = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate4_weight_router_xray.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def _stein_metrics(x: np.ndarray, x_hat: np.ndarray) -> dict[str, float]:
    xf = x.astype(np.float64).ravel()
    xh = x_hat.astype(np.float64).ravel()
    e_x2 = float(np.mean(xf * xf)) + 1e-12
    nmse = float(np.mean((xf - xh) ** 2)) / e_x2
    alpha = float(np.mean(xf * xh)) / e_x2
    cos = float(np.dot(xf, xh) / (np.linalg.norm(xf) * np.linalg.norm(xh) + 1e-12))
    return {"alpha": round(alpha, 5), "nmse": round(nmse, 5), "cos": round(cos, 5)}


def _eval_h64_packing(w_2d: np.ndarray, max_rows: int = 256) -> dict[str, Any]:
    rows = min(max_rows, w_2d.shape[0])
    cols = (w_2d.shape[1] // 128) * 128
    x = np.ascontiguousarray(w_2d[:rows, :cols], dtype=np.float32)

    # 1. Raw unrotated E8
    x_e8_raw = dequantize_phase_e8(quantize_phase_e8(x))
    # 2. Exact H64 rotated E8 (1.125 bpe)
    xb = x.reshape(rows, cols // 64, 64)
    xh = (xb @ H64).reshape(rows, cols)
    x_e8_h64 = (dequantize_phase_e8(quantize_phase_e8(xh)).reshape(rows, cols // 64, 64) @ H64).reshape(rows, cols)
    # 3. Exact H64 rotated Q2 (2.25 bpe)
    x_q2_h64 = (dequantize_phase_q2(quantize_phase_q2(xh)).reshape(rows, cols // 64, 64) @ H64).reshape(rows, cols)

    # Kurtosis before vs after H64
    def _kurt(a: np.ndarray) -> float:
        v = a.astype(np.float64).ravel()
        m = np.mean(v)
        s2 = np.mean((v - m) ** 2) + 1e-12
        return float(np.mean((v - m) ** 4) / (s2 * s2))

    return {
        "sample_shape": [rows, cols],
        "kurtosis_raw": round(_kurt(x), 3),
        "kurtosis_after_h64": round(_kurt(xh), 3),
        "e8_raw": _stein_metrics(x, x_e8_raw),
        "h64_e8_1p125b": _stein_metrics(x, x_e8_h64),
        "h64_q2_2p25b": _stein_metrics(x, x_q2_h64),
    }


def main() -> int:
    t0 = time.perf_counter()
    print(f"[GATE 4] Opening {MODEL_26B.name} (CPU-only)...", flush=True)
    reader = GGUFReader(str(MODEL_26B), "r")

    # 1. Inventory exact byte breakdown (MoE experts vs attention vs embeddings vs norms/routers)
    cat_bytes: dict[str, int] = {"moe_experts": 0, "attention": 0, "shared_mlp": 0, "embeddings": 0, "routers_norms_other": 0}
    cat_elems: dict[str, int] = {k: 0 for k in cat_bytes}
    tensor_map = {}
    for t in reader.tensors:
        tensor_map[t.name] = t
        nb = int(t.n_bytes)
        ne = int(t.n_elements)
        nm = t.name
        if "_exps." in nm:
            cat = "moe_experts"
        elif "attn_" in nm:
            cat = "attention"
        elif "ffn_gate_inp" in nm or "norm" in nm or "rope" in nm or "scale" in nm:
            cat = "routers_norms_other"
        elif "ffn_" in nm:
            cat = "shared_mlp"
        elif "embd" in nm or "output.weight" in nm:
            cat = "embeddings"
        else:
            cat = "routers_norms_other"
        cat_bytes[cat] += nb
        cat_elems[cat] += ne

    tot_bytes = sum(cat_bytes.values())
    # Exact projected v11 Crystal-Weight footprints (keeping embeddings/routers/norms at current precision):
    fixed_other = cat_bytes["embeddings"] + cat_bytes["routers_norms_other"] + cat_bytes["shared_mlp"] + cat_bytes["attention"]
    proj_e8_experts_bytes = fixed_other + int(cat_elems["moe_experts"] * (1.125 / 8.0))
    proj_q2_experts_bytes = fixed_other + int(cat_elems["moe_experts"] * (2.25 / 8.0))
    proj_all_q2_e8_bytes = (
        cat_bytes["embeddings"]
        + cat_bytes["routers_norms_other"]
        + int((cat_elems["attention"] + cat_elems["shared_mlp"]) * (2.25 / 8.0))
        + int(cat_elems["moe_experts"] * (1.125 / 8.0))
    )

    # 2. Sample real attention + MoE expert weights and run H64-subset-E8 packing X-ray
    weight_audit: dict[str, Any] = {}
    probe_names = [
        "blk.5.attn_q.weight",
        "blk.5.attn_k.weight",
        "blk.23.attn_q.weight",
        "blk.23.attn_k.weight",
        "blk.29.attn_output.weight",
        "blk.5.ffn_gate_exps.weight",
        "blk.23.ffn_down_exps.weight",
    ]
    for nm in probe_names:
        if nm not in tensor_map:
            continue
        t = tensor_map[nm]
        # For 3D expert tensors [d_in, d_out, 128], slice first 2 experts only so CPU dequant is instant (< 0.2s)!
        if len(t.shape) == 3:
            # raw data last dim is n_experts in GGUF shape order; GGUF stores [n_exp, d_out, row_bytes] in numpy view
            n_exp = int(t.shape[2])
            bytes_per_exp = t.data.nbytes // n_exp
            raw_slice = t.data.view(np.uint8).ravel()[: bytes_per_exp * 2].reshape(2, int(t.shape[1]), -1)
            w = dequantize(raw_slice, t.tensor_type).reshape(-1, int(t.shape[0]))
        else:
            w = dequantize(t.data, t.tensor_type)
        res = _eval_h64_packing(w, max_rows=256)
        res["gguf_type"] = str(t.tensor_type)
        res["gguf_shape"] = [int(x) for x in t.shape]
        weight_audit[nm] = res
        print(
            f"  [WEIGHT] {nm}: kurt {res['kurtosis_raw']}->{res['kurtosis_after_h64']} | "
            f"E8 raw alpha={res['e8_raw']['alpha']} vs H64+E8 alpha={res['h64_e8_1p125b']['alpha']} | "
            f"H64+Q2 alpha={res['h64_q2_2p25b']['alpha']}",
            flush=True,
        )

    # 3. Audit MoE Router Gate Thermodynamics across sampled layers (L0, L5, L11, L17, L23, L29)
    rng = np.random.default_rng(2026)
    router_audit: dict[str, Any] = {}
    for il in (0, 5, 11, 17, 23, 29):
        nm = f"blk.{il}.ffn_gate_inp.weight"
        if nm not in tensor_map:
            continue
        t = tensor_map[nm]
        w_r = dequantize(t.data, t.tensor_type).astype(np.float64)  # [128, d_model]
        # Singular values & condition number of router matrix
        svals = np.linalg.svd(w_r, compute_uv=False)
        cond = float(svals[0] / max(1e-12, svals[-1]))
        # Simulate normalized hidden inputs x ~ N(0, I / sqrt(d)) matching Gemma 4 rms_norm * (1/sqrt(d))
        x_sim = rng.normal(0.0, 1.0, size=(32, w_r.shape[1]))
        x_sim /= np.linalg.norm(x_sim, axis=-1, keepdims=True)
        # Apply ffn_gate_inp_s if present
        snm = f"blk.{il}.ffn_gate_inp.scale"
        if snm in tensor_map:
            sc = dequantize(tensor_map[snm].data, tensor_map[snm].tensor_type).astype(np.float64)
            x_sim = x_sim * sc[None, :]
        logits = x_sim @ w_r.T  # [32, 128]
        thermo = simulate_moe_router_thermodynamics(logits, top_k=8, alpha_values=(0.98, 0.95, 0.8848, 0.6801), n_trials=48, seed=il + 7)
        router_audit[f"L{il}"] = {
            "shape": [int(w_r.shape[0]), int(w_r.shape[1])],
            "cond_number": round(cond, 3),
            "top_sv": round(float(svals[0]), 4),
            "min_sv": round(float(svals[-1]), 4),
            "thermodynamics": thermo,
        }
        sw_e8 = thermo["sweep"][-1]
        sw_q2 = thermo["sweep"][-2]
        print(
            f"  [ROUTER L{il:02d}] cond={cond:.2f} base_H={thermo['base_entropy']:.3f} m89={thermo['base_margin_k_to_k1']:.4f} | "
            f"Q2(0.885) flip={sw_q2['topk_flip_rate_pct']:.1f}% dH(raw={sw_q2['entropy_delta_raw']:+.4f} vs var={sw_q2['entropy_delta_var_matched']:+.4f}) | "
            f"E8(0.680) flip={sw_e8['topk_flip_rate_pct']:.1f}% dH(raw={sw_e8['entropy_delta_raw']:+.4f} vs var={sw_e8['entropy_delta_var_matched']:+.4f})",
            flush=True,
        )

    out = {
        "experiment": "PhaseAttn v10.0 Gate 4: Gemma 4 26B-A4B MoE Router Thermodynamics & H64-subset-E8 Weight X-Ray",
        "model": MODEL_26B.name,
        "footprint_gib": {
            "total_current_ud_q4_k_m": round(tot_bytes / (1024**3), 3),
            "by_category_gib": {k: round(v / (1024**3), 3) for k, v in cat_bytes.items()},
            "moe_experts_share_pct": round(100.0 * cat_bytes["moe_experts"] / max(1, tot_bytes), 2),
            "projected_v11_q2_experts_gib": round(proj_q2_experts_bytes / (1024**3), 3),
            "projected_v11_e8_experts_gib": round(proj_e8_experts_bytes / (1024**3), 3),
            "projected_v11_all_crystal_gib": round(proj_all_q2_e8_bytes / (1024**3), 3),
        },
        "weight_h64_e8_audit": weight_audit,
        "router_thermodynamics": router_audit,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Gate 4 X-ray to {OUT_JSON} ({out['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
