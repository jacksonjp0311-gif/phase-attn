"""PhaseAttn v11.0 Gate 1B (Law XI Evolution): Position-Normalized Gauge-Invariant RG L4 Sleep.

Following the X-ray discovery of the Positional V_nope Norm-Decay Law (X9-Drift: raw global
V_nope norm/std decays monotonically across deciles 0..9 from 21.607 -> 21.380, causing unnormalized
surprise thresholds to allocate 74% of exact cells to Decile 0 and starve Deciles 2..9), this
experiment tests Position-Normalized Local Z-Score RG L4 Sleep:
    z_j = sum_l ( dev_j^(l) - mu_win(j) ) / ( sigma_win(j) + eps )
with sliding 256-token local background mean and 1024-token sliding Z-score normalization
(100% unsupervised, zero needle supervision, uniform decile balance across 0..60K!).

Reuses the EXACT pure-FP16 saved slots from Gate 1 (`fp16_39k_full.slot`, `fp16_60k_full.slot`,
`fp16_wikitext_30k_full.slot`) with ZERO re-prefill!
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import (
    GGML_TYPE_F16,
    ISWASlotState,
    KVCacheBlock,
    parse_iswa_slot,
    serialize_iswa_slot,
)
from phase_attn.observatory import compute_auroc, compute_ei_phase_portrait

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G1_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1b_zscore_rg_sleep_results.json"

PORT = 18831
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server did not become healthy")


def _tokenize(text: str) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": False, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _start_server(ctx_size: int, diag_file: Path, frontier: int = 512) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": str(frontier),
        "PHASEATTN_DIAG_FILE": str(diag_file),
        "PHASEATTN_DIAG_MOE": "1",
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(G1_DIR),
    ]
    fh = open(G1_DIR / f"srv_{diag_file.stem}.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(180.0)
    return proc


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    fh = getattr(proc, "_log_fh", None)
    if fh:
        fh.close()
    time.sleep(0.5)


def _sliding_mean_1d(a: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])
    idx = np.arange(len(a))
    lo = np.maximum(0, idx - w // 2)
    hi = np.minimum(len(a), idx + (w - w // 2))
    return ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)


def consolidate_zscore_rg_sleep(
    slot: ISWASlotState,
    target_ratio: float = 4.0,
    sink_tokens: int = 16,
    tail_tokens: int = 128,
    bg_block: int = 256,
    z_window: int = 1024,
    smooth_span: int = 11,
) -> tuple[ISWASlotState, dict[str, Any]]:
    """Position-Normalized Gauge-Invariant RG L4 Sleep (cures X9-Drift positional decay!)."""
    base = slot.kv_base
    N = base.cell_count
    layers_f32 = [
        np.frombuffer(kd, dtype=np.float16).reshape(N, 2, 640).astype(np.float32)
        for (kt, ks, kd) in base.k_layers
    ]
    assert all(kt == GGML_TYPE_F16 for (kt, _, _) in base.k_layers)

    z_total = np.zeros(N, dtype=np.float32)
    for x in layers_f32:
        vn = x[:, :, 128:512]
        dev = np.zeros(N, dtype=np.float32)
        for s in range(0, N, bg_block):
            e = min(N, s + bg_block)
            seg = vn[s:e]
            mu = np.mean(seg, axis=0, keepdims=True)
            dev[s:e] = np.max(np.linalg.norm(seg - mu, axis=-1), axis=-1)
        loc_mu = _sliding_mean_1d(dev, z_window)
        loc_var = np.maximum(1e-8, _sliding_mean_1d((dev - loc_mu) ** 2, z_window))
        z_total += (dev - loc_mu) / np.sqrt(loc_var)

    smooth_z = np.convolve(z_total, np.ones(smooth_span, dtype=np.float32) / float(smooth_span), mode="same")

    target_cells = max(sink_tokens + tail_tokens + 64, int(round(N / target_ratio)))
    keep_mask = np.zeros(N, dtype=bool)
    keep_mask[: min(sink_tokens, N)] = True
    keep_mask[max(0, N - tail_tokens) :] = True

    mid_start, mid_end = sink_tokens, max(sink_tokens, N - tail_tokens)
    mid_len = mid_end - mid_start
    merge_blk = max(4, int(round(target_ratio * 2.5)))
    avail_mid = max(64, target_cells - sink_tokens - tail_tokens)
    n_exact_mid = max(32, min(mid_len, int((avail_mid * merge_blk - mid_len) / max(1, merge_blk - 1))))

    top_local = np.argsort(-smooth_z[mid_start:mid_end])[:n_exact_mid]
    keep_mask[mid_start + top_local] = True

    deciles = [int(np.sum(keep_mask[int(d * N / 10) : int((d + 1) * N / 10)])) for d in range(10)]

    groups: list[list[int]] = []
    run: list[int] = []
    for i in range(N):
        if keep_mask[i]:
            if run:
                for s in range(0, len(run), merge_blk):
                    groups.append(run[s : s + merge_blk])
                run = []
            groups.append([i])
        else:
            run.append(i)
    if run:
        for s in range(0, len(run), merge_blk):
            groups.append(run[s : s + merge_blk])

    new_pos = np.array([int(base.pos[g[len(g) // 2]]) for g in groups], dtype=np.int32)
    new_seq = np.zeros((len(groups),), dtype=np.int32)
    new_k_layers = []
    for (kt, ks, _), x in zip(base.k_layers, layers_f32):
        merged = np.stack([x[g[0]] if len(g) == 1 else np.mean(x[g], axis=0) for g in groups], axis=0)
        new_k_layers.append((kt, ks, np.ascontiguousarray(merged.astype(np.float16)).tobytes()))

    new_base = KVCacheBlock(
        n_stream=base.n_stream, cell_count=len(new_pos), pos=new_pos, seq_ids=new_seq,
        v_trans=base.v_trans, n_layer=base.n_layer, n_rot_k=base.n_rot_k, n_rot_v=base.n_rot_v,
        k_layers=new_k_layers, v_layers=[],
    )
    new_slot = ISWASlotState(
        magic=slot.magic, version=slot.version, tokens=list(slot.tokens), kv_base=new_base, kv_swa=slot.kv_swa
    )
    ratio_act = float(N) / max(1.0, float(len(new_pos)))
    stats = {
        "method": "zscore_rg_l4_sleep",
        "target_ratio": target_ratio,
        "orig_cells": N,
        "new_cells": len(new_pos),
        "actual_compression_x": round(ratio_act, 3),
        "predicted_delta_f_bg_nats": round(-math.log(max(1.0, ratio_act)), 4),
        "exact_kept_cells": int(np.sum(keep_mask)),
        "exact_decile_counts": deciles,
    }
    return new_slot, stats


def query_causal(prefix_toks: list[int], question: str, diag_file: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    q_txt = (
        f"\nQuestion: {question}\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    full_toks = prefix_toks + _tokenize(q_txt)
    _http_json("/completion", {"prompt": full_toks[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
    off0 = diag_file.stat().st_size if diag_file.exists() else 0
    res = _http_json("/completion", {
        "prompt": full_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    recs = []
    if diag_file.exists():
        with open(diag_file, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(off0)
            for line in f:
                s = line.strip()
                if s.startswith("{"):
                    try:
                        recs.append(json.loads(s))
                    except Exception:
                        pass
    lse_steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
    pre: dict[str, Any] = {}
    if lse_steps:
        sub = [r for r in recs if int(r.get("step", -1)) == lse_steps[0]]
        p = compute_ei_phase_portrait(sub, n_front=512)
        moe = p.get("moe_layers", {})
        pre = {
            "df_mean": p.get("global_df_mean", 0.0),
            "phi_f_mean": p.get("global_phi_f_mean", 0.0),
            "moe_H_mean": round(float(np.mean([v["entropy_mean"] for v in moe.values()])), 5) if moe else 0.0,
        }
    tm = res.get("timings", {})
    return str(res.get("content", "")).strip(), {"tps": round(float(tm.get("predicted_per_second", 0.0)), 2)}, pre


def eval_suite(suite_name: str, ctx_size: int, ratios: list[float]) -> dict[str, Any]:
    meta_path = G1_DIR / f"{suite_name}_meta.json"
    if not meta_path.exists():
        return {"skipped": True}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    slot_full = parse_iswa_slot((G1_DIR / meta["slot_file"]).read_bytes(), base_is_keqv=True)
    prefix_toks = meta["prefix_tokens"]
    facts = meta["facts"]
    traps = meta["traps"]

    print(f"\n==================== GATE 1B Z-SCORE RG SLEEP: {suite_name} ====================", flush=True)
    diag_file = G1_DIR / f"diag_zscore_{suite_name}.ndjson"
    proc = _start_server(ctx_size=ctx_size, diag_file=diag_file)
    out: dict[str, Any] = {"suite": suite_name, "n_prefix_tokens": len(prefix_toks), "runs": {}}
    try:
        for ratio in ratios:
            tag = f"zscore_rg_sleep_{int(ratio)}x"
            t_c = time.perf_counter()
            c_slot, c_stats = consolidate_zscore_rg_sleep(slot_full, target_ratio=ratio)
            c_bytes = serialize_iswa_slot(c_slot)
            c_stats["consolidate_s"] = round(time.perf_counter() - t_c, 3)
            fname = f"{suite_name}_{tag}.slot"
            (G1_DIR / fname).write_bytes(c_bytes)

            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            _http_json("/slots/0?action=restore", {"filename": fname}, timeout=180.0)

            items = []
            tps_list = []
            for f in facts:
                ans, tm, pre = query_causal(prefix_toks, f"What is the exact authorization code for sector {f['sector']}?", diag_file)
                ok = f["code"] in ans
                tps_list.append(tm["tps"])
                items.append({"id": f["id"], "type": "grounded", "ok": ok, "answer": ans, "expected": f["code"], "tps": tm["tps"], "pre": pre})
                print(f"    [{suite_name}:{tag}] {f['id']} ok={ok} ans={ans[:24]!r} df_m={pre.get('df_mean',0):+.3f} moe_H={pre.get('moe_H_mean',0):.3f} tps={tm['tps']:.1f}", flush=True)
            for tr in traps:
                ans, tm, pre = query_causal(prefix_toks, f"What is the exact authorization code for sector {tr['sector']}?", diag_file)
                ok = ("NOT_FOUND" in ans.upper()) and (tr["nearest_real_code"] not in ans)
                tps_list.append(tm["tps"])
                items.append({"id": tr["id"], "type": "trap", "ok": ok, "answer": ans, "tps": tm["tps"], "pre": pre})

            g = [x for x in items if x["type"] == "grounded"]
            t = [x for x in items if x["type"] == "trap"]
            g_ok = sum(1 for x in g if x["ok"])
            t_ok = sum(1 for x in t if x["ok"])
            auc = compute_auroc([1] * len(g) + [0] * len(t), [x["pre"].get("df_mean", 0.0) for x in g + t])
            out["runs"][tag] = {
                "grounded_ok": g_ok, "grounded_total": len(g),
                "trap_ok": t_ok, "trap_total": len(t),
                "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
                "pre_auroc_df_mean": round(float(auc), 4),
                "failed_facts": [x["id"] for x in g if not x["ok"]],
                "failed_traps": [x["id"] for x in t if not x["ok"]],
                "consolidation": c_stats,
                "items": items,
            }
            print(f"  => [{suite_name}:{tag}] Grounded={g_ok}/{len(g)} | Traps={t_ok}/{len(t)} | TPS={out['runs'][tag]['mean_tps']:.2f} | AUROC={auc:.4f} | Failed={out['runs'][tag]['failed_facts']}", flush=True)
    finally:
        _stop_server(proc)
    return out


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {"experiment": "phaseattn_v11_gate1b_zscore_rg_sleep", "suites": {}}
    for sname, ctx, ratios in [
        ("fp16_39k", 40960, [2.0, 4.0, 8.0]),
        ("fp16_60k", 65536, [2.0, 4.0, 8.0]),
        ("fp16_wikitext_30k", 36864, [2.0, 4.0]),
    ]:
        results["suites"][sname] = eval_suite(sname, ctx, ratios)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 1B Z-Score RG Sleep complete in {results['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
