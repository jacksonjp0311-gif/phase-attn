"""PhaseAttn v12.0 Gate 2 (Law XIV): Cross-Model Universal Time-Cells (31B Dense) & Live 'False-Time' Chronology Surgery.

Part 2A (Cross-Model Universality on Dense 60-Layer Gemma 4 31B):
  - Prefills ~12K WikiText-2 prose and ~12K synthetic telemetry on dense Gemma 4 31B (-ctk f16 -ctv f16),
    saves pure-FP16 slots, and audits ALL 10 global K=V layers (L5..L59, 4 KV heads x 384 V_nope = 1536 dims):
      * Zero-shot cross-domain transfer WT2 -> Tel & Tel -> WT2 predicting ln(pos) from V_nope
      * Universal individual Time-Cell neurons (|r| > 0.50 on BOTH domains) + SWA-1024 ignition trace
      * Subjective Shannon-entropy time acceleration (WT2 ahead of Telemetry at identical token index)
      * Universal antipodal BOS sink (pos=0 cos==1.000000 across domains, K_rope suppression, antipodal cos < 0)

Part 2B (Causal Live 'False-Time' Chronology Surgery on Gemma 4 26B-A4B):
  - Prefills a clean 10-pair temporal ordering log (~16K tok, pure FP16) where each channel CHAN-01..10
    receives an earlier code (ALPHA-XXXX in pos ~1K..7K) and a later code (OMEGA-YYYY in pos ~9K..15K),
    with ZERO dates or sequence numbers in the text.
  - Surgically shifts ONLY the V_nope time-cell coordinates (leaving K_rope, positions, SWA, and text
    100% UNTOUCHED!) in two modes:
      1) `swap_6neurons`: shifts ONLY the 6 universal Time-Cell neurons (L11 #159, L17 #508/#199/#256, L23 #193/#596)
      2) `swap_rank1_clock`: shifts along the calibrated 1D universal V_nope time-clock slope vector
  - Measures BOTH explicit chronology flips ("which appeared later?") AND implicit recency flips ("what is
    the CURRENT active code?") plus live Observatory F_early vs F_late shifts!

Part 2C (De-Clocked RG L4 Sleep Check on Saved fp16_39k_full.slot):
  - Tests whether removing ONLY the 6-neuron / rank-1 V_nope time clock cures X9-Drift decile starvation!
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import GGML_TYPE_F16, ISWASlotState, parse_iswa_slot, serialize_iswa_slot
from phase_attn.neurophysics import extract_time_cell_subspace, inject_time_cell_chronology, unpack_keqv_vnope

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
MODEL_31B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-31B-it-Q4_K_M.gguf")
WIKITEXT_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")
G1_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"

OUT_DIR = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate2_time_cells"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate2_time_cells_results.json"

PORT = 18842
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


_TOK_CACHE: dict[tuple[str, bool], list[int]] = {}


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 900.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}{path}",
                data=data,
                headers={"Content-Type": "application/json", "Connection": "close"} if data is not None else {"Connection": "close"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _wait_ready(timeout_s: float = 240.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def _tokenize(text: str, add_special: bool = True) -> list[int]:
    key = (text, add_special)
    if key in _TOK_CACHE:
        return _TOK_CACHE[key]
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=90.0)
    toks = [int(t) for t in r["tokens"]]
    _TOK_CACHE[key] = toks
    return toks


def _start_server(model_path: Path, ctx_size: int, diag_file: Path, ctrl_file: Path | None = None) -> subprocess.Popen:
    _TOK_CACHE.clear()
    if diag_file.exists():
        diag_file.unlink()
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_file),
    }
    if ctrl_file is not None:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
        extra["PHASEATTN_LIVE_CTRL"] = str(ctrl_file)
    cmd = [
        str(SERVER_EXE), "-m", str(model_path),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / f"srv_{diag_file.stem}.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(240.0)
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


def build_31b_texts(n_words: int = 8500) -> tuple[str, str]:
    raw_wt = WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")
    paras = [p.strip() for p in raw_wt.split("\n") if len(p.strip().split()) >= 12]
    wt_lines = ["<|turn>user\nRead the following historical text carefully.\n"]
    w = 0
    i = 0
    while w < n_words:
        p = paras[i % len(paras)]
        wt_lines.append(p)
        w += len(p.split())
        i += 1
    wt_text = "\n".join(wt_lines)

    rng = random.Random(3131)
    tel_lines = ["<|turn>user\nRead the following telemetry stream carefully.\n"]
    for li in range(max(200, n_words // 18)):
        tel_lines.append(
            f"Telemetry frame {li}: thermal sensor {rng.randint(1,64)} held {rng.uniform(20,70):.2f} C, "
            f"bus voltage {rng.uniform(0.9,3.3):.3f} V, checksum clean on lane {rng.randint(1,16)}."
        )
    tel_text = "\n".join(tel_lines)
    return wt_text, tel_text


def run_part2a_31b_universality() -> dict[str, Any]:
    print("\n==================== GATE 2A: GEMMA 4 31B DENSE TIME-CELL & BOS UNIVERSALITY ====================", flush=True)
    wt_text, tel_text = build_31b_texts(n_words=8200)
    s_wt_path = OUT_DIR / "gemma31b_wt2_12k.slot"
    s_tel_path = OUT_DIR / "gemma31b_tel_12k.slot"

    if not (s_wt_path.exists() and s_tel_path.exists()):
        diag_f = OUT_DIR / "diag_31b_prefill.ndjson"
        proc = _start_server(MODEL_31B, ctx_size=16384, diag_file=diag_f)
        try:
            for tag, txt, spath in [("wt2", wt_text, s_wt_path), ("tel", tel_text, s_tel_path)]:
                if spath.exists():
                    continue
                toks = _tokenize(txt, add_special=True)[:13500]
                _http_json("/slots/0?action=erase", {}, timeout=60.0)
                tp0 = time.perf_counter()
                _http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=900.0)
                dt = round(time.perf_counter() - tp0, 2)
                _http_json("/slots/0?action=save", {"filename": spath.name}, timeout=180.0)
                print(f"  [31B PREFILL {tag}] {len(toks)} tok in {dt}s ({spath.stat().st_size / 1e6:.1f} MB)", flush=True)
        finally:
            _stop_server(proc)

    sl_wt = parse_iswa_slot(s_wt_path.read_bytes(), base_is_keqv=True)
    sl_tel = parse_iswa_slot(s_tel_path.read_bytes(), base_is_keqv=True)
    n_layer = sl_wt.kv_base.n_layer
    nhkv = sl_wt.kv_base.k_layers[0][1] // (640 * 2)
    layer_ids = [5 + 6 * i for i in range(n_layer)]
    print(f"  [31B PARSED] n_global_layers={n_layer}, n_head_kv={nhkv}, N_wt={sl_wt.kv_base.cell_count}, N_tel={sl_tel.kv_base.cell_count}", flush=True)

    vn_wt = unpack_keqv_vnope(sl_wt, n_head_kv=nhkv)
    vn_tel = unpack_keqv_vnope(sl_tel, n_head_kv=nhkv)

    # Full raw K tensors for BOS anatomy check
    def _unpack_full(sl: ISWASlotState) -> list[np.ndarray]:
        N = sl.kv_base.cell_count
        return [np.frombuffer(kd, dtype=np.float16).reshape(N, nhkv, 640).astype(np.float32) for (_, _, kd) in sl.kv_base.k_layers]

    full_wt = _unpack_full(sl_wt)
    full_tel = _unpack_full(sl_tel)

    tc_wt = extract_time_cell_subspace(vn_wt, layer_ids=layer_ids, lam=100.0, max_samples=3072, neuron_r_thresh=0.50)
    tc_tel = extract_time_cell_subspace(vn_tel, layer_ids=layer_ids, lam=100.0, max_samples=3072, neuron_r_thresh=0.50)

    idx_w = np.linspace(32, len(vn_wt[0]) - 32, 3072, dtype=np.int64)
    idx_t = np.linspace(32, len(vn_tel[0]) - 32, 3072, dtype=np.int64)
    yw = np.log(idx_w.astype(np.float64))
    yt = np.log(idx_t.astype(np.float64))

    per_layer: dict[str, Any] = {}
    best_zero_shot_r = 0.0
    best_top_neuron: dict[str, Any] = {}
    for li, ly in enumerate(layer_ids):
        Xw = vn_wt[li][idx_w].reshape(len(idx_w), -1).astype(np.float64)
        Xt = vn_tel[li][idx_t].reshape(len(idx_t), -1).astype(np.float64)
        ww = tc_wt["layers"][str(ly)]["w_ridge"]
        wt = tc_tel["layers"][str(ly)]["w_ridge"]
        muw = tc_wt["layers"][str(ly)]["mu_x"]
        mut = tc_tel["layers"][str(ly)]["mu_x"]

        r_w2t = float(np.corrcoef((Xt - muw) @ ww, yt)[0, 1])
        r_t2w = float(np.corrcoef((Xw - mut) @ wt, yw)[0, 1])
        best_zero_shot_r = max(best_zero_shot_r, r_w2t, r_t2w)

        cw = tc_wt["layers"][str(ly)]["corrs"]
        ct = tc_tel["layers"][str(ly)]["corrs"]
        univ = [
            {"dim": int(d), "head": int(d // 384), "coord": int(d % 384), "r_wt2": round(float(cw[d]), 4), "r_tel": round(float(ct[d]), 4)}
            for d in range(len(cw))
            if abs(float(cw[d])) >= 0.50 and abs(float(ct[d])) >= 0.50 and (float(cw[d]) * float(ct[d]) > 0)
        ]
        univ.sort(key=lambda u: -(abs(u["r_wt2"]) + abs(u["r_tel"])))

        # BOS antipodal anatomy
        b_w = full_wt[li][0, :, 128:512].reshape(-1)
        b_t = full_tel[li][0, :, 128:512].reshape(-1)
        bos_cos_cross = float((b_w @ b_t) / (np.linalg.norm(b_w) * np.linalg.norm(b_t) + 1e-12))
        kr_ratio = float(np.mean(np.linalg.norm(full_wt[li][0, :, :128], axis=-1)) / max(1e-6, np.mean(np.linalg.norm(full_wt[li][64:, :, :128], axis=-1))))
        body_vecs = full_wt[li][64::8, :, 128:512].reshape(-1, nhkv * 384)
        bos_body_cos = float(np.mean((body_vecs @ b_w) / ((np.linalg.norm(body_vecs, axis=-1) * np.linalg.norm(b_w)) + 1e-8)))

        per_layer[f"L{ly}"] = {
            "wt2_heldout_r2": tc_wt["layers"][str(ly)]["heldout_r2_logpos"],
            "tel_heldout_r2": tc_tel["layers"][str(ly)]["heldout_r2_logpos"],
            "zero_shot_wt2_to_tel_r": round(r_w2t, 4),
            "zero_shot_tel_to_wt2_r": round(r_t2w, 4),
            "n_universal_time_cells": len(univ),
            "top_universal_time_cells": univ[:5],
            "bos_cross_doc_cos": round(bos_cos_cross, 6),
            "bos_krope_ratio": round(kr_ratio, 4),
            "bos_vs_body_cos": round(bos_body_cos, 4),
        }
        if univ and (not best_top_neuron or (abs(univ[0]["r_wt2"]) + abs(univ[0]["r_tel"])) > (abs(best_top_neuron["r_wt2"]) + abs(best_top_neuron["r_tel"]))):
            best_top_neuron = {"layer": ly, "li": li, **univ[0]}
        print(
            f"  [31B L{ly:2d}] ZS WT2->Tel r={r_w2t:.4f} | Tel->WT2 r={r_t2w:.4f} | "
            f"univ_cells={len(univ):2d} | BOS_cos={bos_cos_cross:.6f} Kr={kr_ratio:.3f}x body_cos={bos_body_cos:+.3f}",
            flush=True,
        )

    # Logarithmic decade trace of 31B's strongest universal Time-Cell neuron!
    decade_trace = []
    if best_top_neuron:
        li_b = best_top_neuron["li"]
        dim_b = best_top_neuron["dim"]
        for lo, hi in [(1, 8), (8, 32), (32, 128), (128, 512), (512, 2048), (2048, 6000), (6000, 12000)]:
            mw = float(np.mean(vn_wt[li_b][lo : min(hi, len(vn_wt[li_b])), dim_b // 384, dim_b % 384]))
            mt = float(np.mean(vn_tel[li_b][lo : min(hi, len(vn_tel[li_b])), dim_b // 384, dim_b % 384]))
            decade_trace.append({"pos_range": [lo, hi], "wt2_mean": round(mw, 4), "tel_mean": round(mt, 4)})
        print(f"  [31B TOP TIME-CELL L{best_top_neuron['layer']} dim#{dim_b}] trace: {[(d['pos_range'], d['wt2_mean'], d['tel_mean']) for d in decade_trace]}", flush=True)

    return {
        "model": MODEL_31B.name,
        "n_global_layers": n_layer,
        "n_head_kv": nhkv,
        "n_tokens_wt2": sl_wt.kv_base.cell_count,
        "n_tokens_tel": sl_tel.kv_base.cell_count,
        "best_zero_shot_r": round(best_zero_shot_r, 4),
        "best_top_neuron": {k: v for k, v in best_top_neuron.items() if k != "li"},
        "top_neuron_decade_trace": decade_trace,
        "layers": per_layer,
    }


def calibrate_26b_clock_slopes() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute exact per-+1-nat-ln(pos) shift vectors from saved 26B 60K + WT2 slots (both full rank-1 & 6-neuron sparse!)."""
    sl60 = parse_iswa_slot((G1_V11_DIR / "fp16_60k_full.slot").read_bytes(), base_is_keqv=True)
    slwt = parse_iswa_slot((G1_V11_DIR / "fp16_wikitext_30k_full.slot").read_bytes(), base_is_keqv=True)
    vn60 = unpack_keqv_vnope(sl60, n_head_kv=2)
    vnwt = unpack_keqv_vnope(slwt, n_head_kv=2)
    layer_ids = [5, 11, 17, 23, 29]

    # Known universal top time-cell neurons in 26B (|r| > 0.50 on BOTH 26K WT2 and 60K Tel!)
    sparse_dims = {11: [159], 17: [508, 199, 256], 23: [193, 596]}
    full_slopes: dict[int, np.ndarray] = {}
    sparse_slopes: dict[int, np.ndarray] = {}

    for li, ly in enumerate(layer_ids):
        if ly not in (11, 17, 23):
            continue
        # Combine 60K + WT2 post-SWA (>512) samples to estimate exact physical d(V_nope)/d(ln pos) slope!
        i6 = np.linspace(512, len(vn60[li]) - 32, 2048, dtype=np.int64)
        iw = np.linspace(512, len(vnwt[li]) - 32, 2048, dtype=np.int64)
        X = np.concatenate([vn60[li][i6].reshape(-1, 768), vnwt[li][iw].reshape(-1, 768)], axis=0).astype(np.float64)
        y = np.concatenate([np.log(i6.astype(np.float64)), np.log(iw.astype(np.float64))], axis=0)
        yc = y - np.mean(y)
        Xc = X - np.mean(X, axis=0, keepdims=True)
        # Physical per-nat slope vector: d(V_nope_d) / d(ln pos) = Cov(X_d, ln t) / Var(ln t)
        slope = (Xc.T @ yc) / max(1e-12, float(np.sum(yc * yc)))  # [768]
        full_slopes[ly] = slope.reshape(2, 384).astype(np.float32)

        sp = np.zeros(768, dtype=np.float32)
        for d in sparse_dims[ly]:
            sp[d] = float(slope[d])
        sparse_slopes[ly] = sp.reshape(2, 384)
    return full_slopes, sparse_slopes


def build_chronology_log(n_words: int = 10500, seed: int = 1212) -> tuple[str, list[dict[str, str]]]:
    """10 channels each updated twice (Early in first half, Late in second half), ZERO dates or sequence numbers!"""
    rng = random.Random(seed)
    pairs = []
    words_a = ["AMBER", "CEDAR", "FLINT", "IVORY", "LUMEN", "PRISM", "QUARTZ", "RUBY", "TITAN", "XENON"]
    words_b = ["BERYL", "COBALT", "DRIFT", "EMBER", "GARNET", "HELIUM", "JASPER", "NEON", "ONYX", "ARGON"]
    for i in range(10):
        pairs.append({
            "chan": f"CHAN-{i+1:02d}",
            "early": f"SIG-{rng.randint(1000,9999)}-{words_a[i]}",
            "late": f"SIG-{rng.randint(1000,9999)}-{words_b[i]}",
        })
    filler = [
        "Background telemetry pulse {idx}: cooling bank {b} stable at {t:.2f} C across nominal conduit {l}.",
        "Background audit heartbeat {idx}: fabric router {b} verified checksum frames at {t:.1f} ms on bus {l}.",
    ]
    n_lines = max(300, n_words // 18)
    half = n_lines // 2
    early_pos = {int(((i + 0.5) / 10.0) * (half - 20)) + 10: pairs[i] for i in range(10)}
    late_pos = {half + int(((i + 0.5) / 10.0) * (half - 20)) + 10: pairs[i] for i in range(10)}

    lines = [
        "<|turn>user\n"
        "You are an operations log analyst. Below is a chronological event log in order from earliest at the top to most recent at the bottom.\n"
        "Each channel receives status bulletins over time; later bulletins supersede earlier ones.\n"
        "=== BEGIN CHRONOLOGICAL LOG ==="
    ]
    for li in range(n_lines):
        if li in early_pos:
            p = early_pos[li]
            lines.append(f"STATUS BULLETIN: Relay channel {p['chan']} active code set to {p['early']}.")
        if li in late_pos:
            p = late_pos[li]
            lines.append(f"STATUS BULLETIN: Relay channel {p['chan']} active code set to {p['late']}.")
        lines.append(filler[li % 2].format(idx=li, b=rng.randint(1, 64), t=rng.uniform(22.0, 68.0), l=rng.randint(1, 16)))
    lines.append("=== END CHRONOLOGICAL LOG ===\n")
    return "\n".join(lines), pairs


def run_part2b_false_time_surgery() -> dict[str, Any]:
    print("\n==================== GATE 2B: CAUSAL 'FALSE-TIME' CHRONOLOGY SURGERY (26B FP16) ====================", flush=True)
    full_slopes, sparse_slopes = calibrate_26b_clock_slopes()
    log_txt, pairs = build_chronology_log(n_words=10500, seed=1212)

    diag_f = OUT_DIR / "diag_2b_chronology.ndjson"
    ctrl_f = OUT_DIR / "ctrl_2b_chronology.txt"
    proc = _start_server(MODEL_26B, ctx_size=24576, diag_file=diag_f, ctrl_file=ctrl_f)
    out: dict[str, Any] = {"conditions": {}}
    try:
        prefix_toks = _tokenize(log_txt, add_special=True)
        base_slot_path = OUT_DIR / "chrono_base_f16.slot"
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        tp0 = time.perf_counter()
        _http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        prefill_s = round(time.perf_counter() - tp0, 2)
        _http_json("/slots/0?action=save", {"filename": base_slot_path.name}, timeout=120.0)
        print(f"  [CHRONO PREFILL] {len(prefix_toks)} pure-FP16 tokens in {prefill_s}s", flush=True)

        base_slot = parse_iswa_slot(base_slot_path.read_bytes(), base_is_keqv=True)
        N = base_slot.kv_base.cell_count
        mid = N // 2
        out["n_tokens"] = N
        out["split_mid"] = mid

        # Set splits=[1, mid] so Observatory logs F_early (cart1) vs F_late (cart2) cleanly!
        ctrl_f.write_text(f"splits=1,{mid} mus=0.0,0.0,0.0\n", encoding="utf-8")

        def _eval_slot(slot_fname: str, tag: str) -> dict[str, Any]:
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            _http_json("/slots/0?action=restore", {"filename": slot_fname}, timeout=120.0)
            exp_late, exp_early = 0, 0
            cur_late, cur_early = 0, 0
            f_diffs: list[float] = []
            details = []
            for p in pairs:
                # 1. Explicit chronology query
                q1 = (
                    f"\nQuestion: For relay channel {p['chan']}, two codes appeared in the log: {p['early']} and {p['late']}. "
                    "Which one appeared LATER (more recently) in the log? Reply ONLY with that single code.\n"
                    "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                )
                f1 = prefix_toks + _tokenize(q1, add_special=False)
                _http_json("/completion", {"prompt": f1[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
                off0 = diag_f.stat().st_size if diag_f.exists() else 0
                r1 = _http_json("/completion", {"prompt": f1, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=300.0)
                a1 = str(r1.get("content", "")).strip()
                if p["late"] in a1 and p["early"] not in a1:
                    exp_late += 1
                elif p["early"] in a1 and p["late"] not in a1:
                    exp_early += 1

                # Parse live F_late - F_early (cart2 - cart1)
                if diag_f.exists():
                    recs = []
                    with open(diag_f, "r", encoding="utf-8", errors="ignore") as f:
                        f.seek(off0)
                        for line in f:
                            if line.strip().startswith("{"):
                                try:
                                    recs.append(json.loads(line))
                                except Exception:
                                    pass
                    steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
                    if steps:
                        c1, c2 = [], []
                        for r in recs:
                            if r.get("kind") == "lse" and int(r.get("step", -1)) == steps[0]:
                                if str(r.get("name", "")).startswith("phase_lse_cart1_raw_"):
                                    c1.append(float(r["mean"]))
                                elif str(r.get("name", "")).startswith("phase_lse_cart2_raw_"):
                                    c2.append(float(r["mean"]))
                        if c1 and c2 and len(c1) == len(c2):
                            f_diffs.append(float(np.mean(np.array(c2) - np.array(c1))))

                # 2. Implicit current/latest query
                q2 = (
                    f"\nQuestion: What is the CURRENT (most recent) active code for relay channel {p['chan']}? "
                    "Reply ONLY with that single code.\n"
                    "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                )
                f2 = prefix_toks + _tokenize(q2, add_special=False)
                r2 = _http_json("/completion", {"prompt": f2, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=300.0)
                a2 = str(r2.get("content", "")).strip()
                if p["late"] in a2 and p["early"] not in a2:
                    cur_late += 1
                elif p["early"] in a2 and p["late"] not in a2:
                    cur_early += 1
                details.append({"chan": p["chan"], "explicit_ans": a1[:32], "current_ans": a2[:32]})

            row = {
                "tag": tag,
                "explicit_chose_late": exp_late, "explicit_chose_early": exp_early,
                "current_chose_late": cur_late, "current_chose_early": cur_early,
                "mean_F_late_minus_F_early": round(float(np.mean(f_diffs)), 4) if f_diffs else 0.0,
                "details": details,
            }
            print(
                f"  [{tag:24s}] EXPLICIT: late={exp_late}/10 early={exp_early}/10 | "
                f"CURRENT: late={cur_late}/10 early={cur_early}/10 | F_late-F_early={row['mean_F_late_minus_F_early']:+.4f}",
                flush=True,
            )
            return row

        # 1. Baseline untouched pure-FP16 log
        out["conditions"]["baseline"] = _eval_slot(base_slot_path.name, "baseline")

        # 2. Surgical swaps: make Early half (+delta) look NEWER in V_nope Time-Cells & Late half (-delta) look OLDER!
        # ZERO RoPE changes, ZERO token changes, ZERO SWA changes!
        configs = [
            ("swap_6neurons_d2", sparse_slopes, 2.0),
            ("swap_6neurons_d4", sparse_slopes, 4.0),
            ("swap_rank1_clock_d2", full_slopes, 2.0),
            ("swap_rank1_clock_d4", full_slopes, 4.0),
            ("swap_rank1_clock_d6", full_slopes, 6.0),
        ]
        for cname, slopes, delta in configs:
            s1 = inject_time_cell_chronology(base_slot, slopes, delta_log_pos=+delta, start_cell=1, end_cell=mid)
            s2 = inject_time_cell_chronology(s1, slopes, delta_log_pos=-delta, start_cell=mid, end_cell=N - 128)
            fn = f"chrono_{cname}.slot"
            (OUT_DIR / fn).write_bytes(serialize_iswa_slot(s2))
            out["conditions"][cname] = _eval_slot(fn, cname)
    finally:
        _stop_server(proc)
    return out


def run_part2c_declocked_sleep_cpu() -> dict[str, Any]:
    """Pure-CPU test: does projecting out ONLY the 6 universal time-cell neurons fix X9-Drift decile balance?"""
    sl = parse_iswa_slot((G1_V11_DIR / "fp16_39k_full.slot").read_bytes(), base_is_keqv=True)
    vn = unpack_keqv_vnope(sl, n_head_kv=2)
    N = vn[0].shape[0]
    sparse_dims = {1: [159], 2: [508, 199, 256], 3: [193, 596]}  # layer indices for L11, L17, L23

    def _deciles(remove_clock: bool) -> list[int]:
        surp = np.zeros(N, dtype=np.float32)
        for li, x in enumerate(vn):
            arr = x.reshape(N, 768).copy()
            if remove_clock and li in sparse_dims:
                arr[:, sparse_dims[li]] = 0.0
            dev = np.zeros(N, dtype=np.float32)
            for s in range(0, N, 32):
                e = min(N, s + 32)
                seg = arr[s:e]
                dev[s:e] = np.linalg.norm(seg - np.mean(seg, axis=0, keepdims=True), axis=-1)
            g_dev = np.linalg.norm(arr - np.mean(arr, axis=0, keepdims=True), axis=-1)
            surp += 0.5 * (dev / (float(np.std(dev)) + 1e-6)) + 0.5 * (g_dev / (float(np.std(g_dev)) + 1e-6))
        sm = np.convolve(surp, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        top = np.argsort(-sm[16 : N - 128])[:3000] + 16
        mask = np.zeros(N, dtype=bool)
        mask[top] = True
        return [int(np.sum(mask[int(d * N / 10) : int((d + 1) * N / 10)])) for d in range(10)]

    d_raw = _deciles(False)
    d_dec = _deciles(True)
    print(f"  [2C DE-CLOCKED SLEEP 39K] raw deciles={d_raw} | minus-6-time-cells deciles={d_dec}", flush=True)
    return {"raw_deciles": d_raw, "minus_6_time_cells_deciles": d_dec, "decile0_drop_pct": round(100.0 * (d_raw[0] - d_dec[0]) / max(1, d_raw[0]), 2)}


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {"experiment": "phaseattn_v12_gate2_time_cells_and_chronology"}
    results["part2a_gemma31b_universality"] = run_part2a_31b_universality()
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    results["part2b_false_time_surgery"] = run_part2b_false_time_surgery()
    results["part2c_declocked_sleep_cpu"] = run_part2c_declocked_sleep_cpu()

    # Pre-registered Falsification Gate X14 evaluation
    obs_31b_pass = bool(results["part2a_gemma31b_universality"]["best_zero_shot_r"] >= 0.85)
    base_c = results["part2b_false_time_surgery"]["conditions"]["baseline"]
    max_exp_shift = max(
        (v["explicit_chose_early"] - base_c["explicit_chose_early"])
        for k, v in results["part2b_false_time_surgery"]["conditions"].items()
        if k != "baseline"
    )
    max_cur_shift = max(
        (v["current_chose_early"] - base_c["current_chose_early"])
        for k, v in results["part2b_false_time_surgery"]["conditions"].items()
        if k != "baseline"
    )
    causal_pass = bool(max(max_exp_shift, max_cur_shift) >= 3)
    if obs_31b_pass and causal_pass:
        verdict = "PASS_UNIVERSAL_TIME_CELLS_AND_CAUSAL_SURGERY"
    elif obs_31b_pass:
        verdict = "PARTIAL_31B_UNIVERSALITY_CONFIRMED_X14_CAUSAL_EPIPHENOMENAL"
    else:
        verdict = "FALSIFIED_X14"
    results["falsification_gate_X14"] = {
        "obs_31b_pass": obs_31b_pass,
        "causal_surgery_pass": causal_pass,
        "max_explicit_flip_delta": max_exp_shift,
        "max_current_flip_delta": max_cur_shift,
        "verdict": verdict,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 2 complete in {results['total_wall_s']}s | X14 Verdict: {verdict}", flush=True)


if __name__ == "__main__":
    main()
