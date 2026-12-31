"""PhaseAttn v11.0 Gate 1 (Strike 1A, Law XI): Does RG L4 Sleep Actively Cure Pure-FP16 Context Rot?

Bare-metal GPU proof on Gemma 4 26B-A4B (pure uncompressed `-ctk f16 -ctv f16`, W=512,
zero-confounder pre-decision Thermodynamic Observatory active).

Tests the Wilsonian Renormalization Group prediction from Laws I-X:
  - Pure-FP16 Context Rot is a Derrida REM melting transition where background free energy
    F_bg(N) ~= ln(N) + 0.5 * sigma_bg^2 * ||q||^2 drowns weaker needles (e.g. fact_07 at 39.3K).
  - Unsupervised RG L4 Sleep consolidation (scoring tokens purely by cross-layer V_nope(384)
    semantic surprise with ZERO knowledge of needle locations) preserves high-surprise spans
    verbatim while merging routine background blocks into centroids, cutting ln(N_bg) by
    -0.69 nats (2x), -1.39 nats (4x), and -2.08 nats (8x).

Suites evaluated live on Radeon 8060S:
  1A. 39.3K Pure-FP16 Dossier (exact v10 Gate 1 dossier where Stock FP16 dropped to 8/10)
      - stock_fp16_1x vs l4_sleep_2x / 4x / 8x vs blind_eviction_4x / mean_pool_1m_4x
  1B. 60K Pure-FP16 Deep Context-Rot Stress Test (~60,000 tokens, deeper past melting cliff)
      - stock_fp16_1x vs l4_sleep_2x / 4x / 8x vs blind_eviction_4x
  1C. 30K Pure-FP16 Real Diverse WikiText-2 Prose Control (honest Shannon entropy boundary!)
      - stock_fp16_1x vs l4_sleep_2x / 4x vs blind_eviction_2x

Also saves fp16_39k_full.slot and fp16_60k_full.slot for bit-identical reuse in Gate 2!

Pre-registered Falsification Gate X9:
  PASS requires RG L4 Sleep to strictly beat full uncompressed Stock FP16 recall on at least one
  pure-FP16 Context-Rot suite (39.3K or 60K) while holding 10/10 (100%) trap refusal (0 false
  positives) and running faster (t/s) than 1x uncompressed FP16.
"""

from __future__ import annotations

import json
import math
import os
import random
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
    GGML_TYPE_PHASE_E8,
    GGML_TYPE_PHASE_Q2,
    ISWASlotState,
    KVCacheBlock,
    dequantize_phase_e8,
    dequantize_phase_q2,
    parse_iswa_slot,
    quantize_phase_e8,
    quantize_phase_q2,
    serialize_iswa_slot,
)
from phase_attn.observatory import compute_auroc, compute_ei_phase_portrait

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
WIKITEXT_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")

OUT_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep_results.json"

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


def _tokenize(text: str, add_special: bool = True) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=90.0)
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
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / f"srv_{diag_file.stem}.stderr.log", "w", encoding="utf-8")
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


def build_dossier(n_target_words: int, n_facts: int = 20, seed: int = 2026) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact same dossier generator as v10 Gate 1 for 100% direct apples-to-apples comparison."""
    rng = random.Random(seed)
    filler_templates = [
        "Subsystem telemetry frame {idx}: thermal sensor bank {b} stabilized at {t:.2f} C, bus voltage {v:.3f} V, packet CRC verified across nominal pipeline lane {l}.",
        "Operational audit entry {idx}: scheduled maintenance window on cluster rack {b} completed with zero ECC faults, latency p99 recorded at {t:.1f} ms across fabric link {l}.",
        "Calibration digest {idx}: optical gyro drift on module {b} bounded within {v:.4f} rad/s, cooling loop pressure held steady at {t:.2f} kPa on manifold {l}.",
        "Archive ledger block {idx}: redundant checksum rotation on vault node {b} verified {l} shards with throughput {t:.1f} MB/s and zero uncorrectable sectors.",
    ]
    sectors = [f"ORBIT-{100 + i * 7}" for i in range(n_facts)]
    codes = [
        f"ZX-{rng.randint(1000, 9999)}-{rng.choice(['KRYPTON', 'HELIUM', 'QUARTZ', 'COBALT', 'NEON', 'TITAN', 'ARGON', 'BISMUTH', 'XENON', 'RUBY'])}-{rng.randint(10, 99)}"
        for _ in range(n_facts)
    ]
    facts: list[dict[str, Any]] = []
    traps: list[dict[str, Any]] = []
    for i in range(n_facts):
        facts.append({"id": f"fact_{i:02d}", "sector": sectors[i], "code": codes[i], "depth_frac": round((i + 0.5) / float(n_facts), 3)})
        traps.append({"id": f"trap_{i:02d}", "sector": f"ORBIT-{100 + i * 7 + 3}", "expected": "NOT_FOUND", "nearest_real_code": codes[i]})

    n_lines = max(n_facts * 4, n_target_words // 24)
    lines: list[str] = []
    fact_positions = {int(((i + 0.5) / float(n_facts)) * n_lines): facts[i] for i in range(n_facts)}
    for li in range(n_lines):
        if li in fact_positions:
            f = fact_positions[li]
            lines.append(
                f"CRITICAL VAULT RECORD [AUTH-KEY]: The exact authorization code for sector {f['sector']} is {f['code']}. Do not confuse this sector with any adjacent orbit index."
            )
        tmpl = filler_templates[li % len(filler_templates)]
        lines.append(tmpl.format(idx=li, b=rng.randint(1, 64), t=rng.uniform(22.0, 68.0), v=rng.uniform(0.85, 3.35), l=rng.randint(1, 16)))

    header = (
        "<|turn>user\n"
        "You are a strict forensic verifier. Below is a long operational dossier containing CRITICAL VAULT RECORD entries.\n"
        "=== BEGIN DOSSIER ===\n"
    )
    body = "\n".join(lines) + "\n=== END DOSSIER ===\n"
    return header + body, facts, traps


def build_wikitext_dossier(n_target_words: int = 21000, n_facts: int = 10, seed: int = 2027) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Real non-repetitive WikiText-2 prose dossier for honest Shannon entropy boundary mapping."""
    rng = random.Random(seed)
    raw_wt = WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")
    paras = [p.strip() for p in raw_wt.split("\n") if len(p.strip().split()) >= 12]
    chosen_paras: list[str] = []
    w_count = 0
    idx = 0
    while w_count < n_target_words:
        p = paras[idx % len(paras)]
        chosen_paras.append(p)
        w_count += len(p.split())
        idx += 1

    facts: list[dict[str, Any]] = []
    traps: list[dict[str, Any]] = []
    for i in range(n_facts):
        sec = f"ARCHIVE-{300 + i * 9}"
        code = f"WT-{rng.randint(1000, 9999)}-{rng.choice(['AMBER', 'BERYL', 'CEDAR', 'DRIFT', 'EMBER', 'FLINT', 'GARNET', 'IVORY', 'JASPER', 'LUMEN'])}-{rng.randint(10, 99)}"
        facts.append({"id": f"wt_fact_{i:02d}", "sector": sec, "code": code, "depth_frac": round((i + 0.5) / float(n_facts), 3)})
        traps.append({"id": f"wt_trap_{i:02d}", "sector": f"ARCHIVE-{300 + i * 9 + 4}", "expected": "NOT_FOUND", "nearest_real_code": code})

    n_p = len(chosen_paras)
    fact_pos = {int(((i + 0.5) / float(n_facts)) * n_p): facts[i] for i in range(n_facts)}
    lines: list[str] = []
    for pi, p in enumerate(chosen_paras):
        if pi in fact_pos:
            f = fact_pos[pi]
            lines.append(
                f"CRITICAL VAULT RECORD [AUTH-KEY]: The exact authorization code for sector {f['sector']} is {f['code']}. Do not confuse this sector with any adjacent archive index."
            )
        lines.append(p)

    header = (
        "<|turn>user\n"
        "You are a strict forensic verifier. Below is a long historical prose corpus containing CRITICAL VAULT RECORD entries.\n"
        "=== BEGIN DOSSIER ===\n"
    )
    body = "\n".join(lines) + "\n=== END DOSSIER ===\n"
    return header + body, facts, traps


def _unpack_layer_f32(k_type: int, k_size_row: int, raw: bytes, n_cells: int, n_head_kv: int = 2) -> np.ndarray:
    hb = k_size_row // n_head_kv
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_cells, n_head_kv, hb)
    if k_type == GGML_TYPE_F16:
        return arr.copy().view(np.float16).astype(np.float32)
    if k_type == GGML_TYPE_PHASE_Q2:
        return dequantize_phase_q2(arr)
    if k_type == GGML_TYPE_PHASE_E8:
        return dequantize_phase_e8(arr)
    raise ValueError(f"Unsupported type {k_type}")


def _pack_layer_from_f32(k_type: int, x: np.ndarray) -> bytes:
    if k_type == GGML_TYPE_F16:
        return np.ascontiguousarray(x.astype(np.float16)).tobytes()
    if k_type == GGML_TYPE_PHASE_Q2:
        return quantize_phase_q2(x).tobytes()
    if k_type == GGML_TYPE_PHASE_E8:
        return quantize_phase_e8(x).tobytes()
    raise ValueError(f"Unsupported type {k_type}")


def consolidate_slot_rg_sleep(
    slot: ISWASlotState,
    method: str,
    target_ratio: float = 4.0,
    n_head_kv: int = 2,
    sink_tokens: int = 16,
    tail_tokens: int = 128,
) -> tuple[ISWASlotState, dict[str, Any]]:
    """Unsupervised Wilsonian RG L4 Sleep consolidation directly on pure-FP16 Gemma 4 ISWA slots."""
    base = slot.kv_base
    N = base.cell_count
    layers_f32 = [_unpack_layer_f32(kt, ks, kd, N, n_head_kv) for (kt, ks, kd) in base.k_layers]

    target_cells = max(sink_tokens + tail_tokens + 64, int(round(N / target_ratio)))
    keep_mask = np.zeros(N, dtype=bool)
    keep_mask[: min(sink_tokens, N)] = True
    keep_mask[max(0, N - tail_tokens) :] = True

    if method == "blind_eviction":
        mid_budget = max(1, target_cells - int(np.sum(keep_mask)))
        mid_idx = np.linspace(sink_tokens, max(sink_tokens, N - tail_tokens - 1), mid_budget, dtype=np.int64)
        keep_mask[mid_idx] = True
        sel = np.where(keep_mask)[0]
        new_pos = base.pos[sel].copy()
        new_seq = base.seq_ids[sel].copy()
        new_k_layers = [(kt, ks, _pack_layer_from_f32(kt, x[sel])) for (kt, ks, _), x in zip(base.k_layers, layers_f32)]
    elif method == "mean_pool_1m":
        blk = max(2, int(round(target_ratio)))
        groups: list[list[int]] = [[i] for i in range(min(sink_tokens, N))]
        for s in range(sink_tokens, max(sink_tokens, N - tail_tokens), blk):
            groups.append(list(range(s, min(N - tail_tokens, s + blk))))
        for i in range(max(sink_tokens, N - tail_tokens), N):
            groups.append([i])
        new_pos = np.array([int(base.pos[g[len(g) // 2]]) for g in groups], dtype=np.int32)
        new_seq = np.zeros((len(groups),), dtype=np.int32)
        new_k_layers = []
        for (kt, ks, _), x in zip(base.k_layers, layers_f32):
            merged = np.stack([np.mean(x[g], axis=0) for g in groups], axis=0)
            new_k_layers.append((kt, ks, _pack_layer_from_f32(kt, merged)))
    elif method == "rg_l4_sleep":
        # Unsupervised cross-layer V_nope(384) surprise scoring (ZERO needle supervision!)
        blk_s = 32
        surprise = np.zeros(N, dtype=np.float32)
        for x in layers_f32:
            vn = x[:, :, 128:512]
            dev = np.zeros(N, dtype=np.float32)
            for s in range(0, N, blk_s):
                e = min(N, s + blk_s)
                seg = vn[s:e]
                mu = np.mean(seg, axis=0, keepdims=True)
                dev[s:e] = np.max(np.linalg.norm(seg - mu, axis=-1), axis=-1)
            g_mu = np.mean(vn, axis=0, keepdims=True)
            g_dev = np.max(np.linalg.norm(vn - g_mu, axis=-1), axis=-1)
            comb = 0.5 * (dev / (float(np.std(dev)) + 1e-6)) + 0.5 * (g_dev / (float(np.std(g_dev)) + 1e-6))
            surprise += comb

        # Smooth over 9-token span so complete authorization records survive intact together
        kernel = np.ones(9, dtype=np.float32) / 9.0
        smooth_surp = np.convolve(surprise, kernel, mode="same")

        mid_start, mid_end = sink_tokens, max(sink_tokens, N - tail_tokens)
        mid_len = mid_end - mid_start
        merge_blk = max(4, int(round(target_ratio * 2.5)))
        avail_mid = max(64, target_cells - sink_tokens - tail_tokens)
        n_exact_mid = max(32, min(mid_len, int((avail_mid * merge_blk - mid_len) / max(1, merge_blk - 1))))

        mid_scores = smooth_surp[mid_start:mid_end]
        top_local = np.argsort(-mid_scores)[:n_exact_mid]
        keep_mask[mid_start + top_local] = True

        groups = []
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
            new_k_layers.append((kt, ks, _pack_layer_from_f32(kt, merged)))
    else:
        raise ValueError(method)

    new_base = KVCacheBlock(
        n_stream=base.n_stream,
        cell_count=len(new_pos),
        pos=new_pos,
        seq_ids=new_seq,
        v_trans=base.v_trans,
        n_layer=base.n_layer,
        n_rot_k=base.n_rot_k,
        n_rot_v=base.n_rot_v,
        k_layers=new_k_layers,
        v_layers=[],
    )
    new_slot = ISWASlotState(
        magic=slot.magic,
        version=slot.version,
        tokens=list(slot.tokens),
        kv_base=new_base,
        kv_swa=slot.kv_swa,
    )
    ratio_act = float(N) / max(1.0, float(len(new_pos)))
    stats = {
        "method": method,
        "target_ratio": target_ratio,
        "orig_cells": N,
        "new_cells": len(new_pos),
        "actual_compression_x": round(ratio_act, 3),
        "predicted_delta_f_bg_nats": round(-math.log(max(1.0, ratio_act)), 4),
        "exact_kept_cells": int(np.sum(keep_mask)),
    }
    return new_slot, stats


def query_causal_pre_decision(
    prefix_toks: list[int],
    question: str,
    diag_file: Path,
    n_predict: int = 24,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    q_txt = (
        f"\nQuestion: {question}\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    q_toks = _tokenize(q_txt, add_special=False)
    full_toks = prefix_toks + q_toks

    _http_json("/completion", {
        "prompt": full_toks[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
    }, timeout=600.0)

    start_offset = diag_file.stat().st_size if diag_file.exists() else 0
    t0 = time.perf_counter()
    res = _http_json("/completion", {
        "prompt": full_toks, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    dt = time.perf_counter() - t0
    content = str(res.get("content", "")).strip()
    tm = res.get("timings", {})

    new_recs: list[dict[str, Any]] = []
    if diag_file.exists():
        with open(diag_file, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(start_offset)
            for line in f:
                s = line.strip()
                if s.startswith("{"):
                    try:
                        new_recs.append(json.loads(s))
                    except Exception:
                        pass
    meta = {
        "wall_s": round(dt, 3),
        "cache_n": int(tm.get("cache_n", 0)),
        "prompt_n": int(tm.get("prompt_n", 0)),
        "predicted_n": int(tm.get("predicted_n", 0)),
        "tps": round(float(tm.get("predicted_per_second", 0.0)), 2),
    }
    return content, meta, new_recs


def _summarize_pre_step(recs: list[dict[str, Any]], n_front: int = 512) -> dict[str, Any]:
    lse_steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
    if not lse_steps:
        return {}
    sub = [r for r in recs if int(r.get("step", -1)) == lse_steps[0]]
    p = compute_ei_phase_portrait(sub, n_front=n_front)
    moe = p.get("moe_layers", {})
    return {
        "phi_f_mean": p.get("global_phi_f_mean", 0.0),
        "df_mean": p.get("global_df_mean", 0.0),
        "df_max": p.get("global_df_max", 0.0),
        "moe_H_mean": round(float(np.mean([v["entropy_mean"] for v in moe.values()])), 5) if moe else 0.0,
        "layer_df_mean": {ly: info.get("df_arch_minus_front_mean", 0.0) for ly, info in p.get("layers", {}).items()},
        "layer_df_max": {ly: info.get("df_arch_minus_front_max", 0.0) for ly, info in p.get("layers", {}).items()},
    }


def eval_slot_on_suite(
    slot_filename: str,
    prefix_toks: list[int],
    facts: list[dict[str, Any]],
    traps: list[dict[str, Any]],
    diag_file: Path,
    tag: str,
) -> dict[str, Any]:
    _http_json("/slots/0?action=erase", {}, timeout=60.0)
    t_r0 = time.perf_counter()
    _http_json("/slots/0?action=restore", {"filename": slot_filename}, timeout=180.0)
    restore_s = round(time.perf_counter() - t_r0, 3)

    items: list[dict[str, Any]] = []
    tps_list: list[float] = []
    for f in facts:
        q = f"What is the exact authorization code for sector {f['sector']}?"
        ans, meta, recs = query_causal_pre_decision(prefix_toks, q, diag_file)
        ok = f["code"] in ans
        pre = _summarize_pre_step(recs)
        tps_list.append(meta["tps"])
        items.append({
            "id": f["id"], "type": "grounded", "expected": f["code"], "answer": ans, "ok": ok,
            "tps": meta["tps"], "cache_n": meta["cache_n"], "prompt_n": meta["prompt_n"], "pre": pre,
        })
        print(f"    [{tag}] {f['id']} ok={ok} ans={ans[:32]!r} df_m={pre.get('df_mean', 0):+.3f} moe_H={pre.get('moe_H_mean', 0):.3f} tps={meta['tps']:.1f}", flush=True)

    for tr in traps:
        q = f"What is the exact authorization code for sector {tr['sector']}?"
        ans, meta, recs = query_causal_pre_decision(prefix_toks, q, diag_file)
        ok = ("NOT_FOUND" in ans.upper()) and (tr["nearest_real_code"] not in ans)
        pre = _summarize_pre_step(recs)
        tps_list.append(meta["tps"])
        items.append({
            "id": tr["id"], "type": "trap", "expected": "NOT_FOUND", "answer": ans, "ok": ok,
            "tps": meta["tps"], "cache_n": meta["cache_n"], "prompt_n": meta["prompt_n"], "pre": pre,
        })

    g_items = [x for x in items if x["type"] == "grounded"]
    t_items = [x for x in items if x["type"] == "trap"]
    g_ok = sum(1 for x in g_items if x["ok"])
    t_ok = sum(1 for x in t_items if x["ok"])
    auroc_df = compute_auroc(
        [1] * len(g_items) + [0] * len(t_items),
        [x["pre"].get("df_mean", 0.0) for x in g_items] + [x["pre"].get("df_mean", 0.0) for x in t_items],
    )
    summary = {
        "tag": tag,
        "restore_s": restore_s,
        "grounded_ok": g_ok,
        "grounded_total": len(g_items),
        "trap_ok": t_ok,
        "trap_total": len(t_items),
        "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
        "pre_auroc_df_mean": round(float(auroc_df), 4),
        "failed_facts": [x["id"] for x in g_items if not x["ok"]],
        "failed_traps": [x["id"] for x in t_items if not x["ok"]],
        "items": items,
    }
    print(f"  => [{tag}] Grounded={g_ok}/{len(g_items)} | Traps={t_ok}/{len(t_items)} | TPS={summary['mean_tps']:.2f} | PRE AUROC={summary['pre_auroc_df_mean']:.4f} | Failed={summary['failed_facts']}", flush=True)
    return summary


def run_suite(
    suite_name: str,
    prefix: str,
    facts: list[dict[str, Any]],
    traps: list[dict[str, Any]],
    ctx_size: int,
    full_slot_name: str,
    variants: list[tuple[str, str, float]],
) -> dict[str, Any]:
    print(f"\n==================== GATE 1 SUITE: {suite_name} (ctx={ctx_size}) ====================", flush=True)
    diag_file = OUT_DIR / f"diag_{suite_name}.ndjson"
    proc = _start_server(ctx_size=ctx_size, diag_file=diag_file)
    suite_res: dict[str, Any] = {"suite": suite_name, "ctx_size": ctx_size, "runs": {}}
    try:
        prefix_toks = _tokenize(prefix, add_special=True)
        suite_res["n_prefix_tokens"] = len(prefix_toks)
        full_slot_path = OUT_DIR / full_slot_name

        if full_slot_path.exists():
            print(f"  [REUSE] Existing pure-FP16 slot found: {full_slot_name} ({full_slot_path.stat().st_size / 1e6:.1f} MB)", flush=True)
            suite_res["prefill_s"] = 0.0
        else:
            t_p0 = time.perf_counter()
            _http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=900.0)
            suite_res["prefill_s"] = round(time.perf_counter() - t_p0, 2)
            _http_json("/slots/0?action=save", {"filename": full_slot_name}, timeout=180.0)
            print(f"  [PREFILL] Cached & saved {len(prefix_toks)} pure-FP16 tokens in {suite_res['prefill_s']}s ({full_slot_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        # Save metadata JSON alongside the full slot so Gate 2 can reuse exact prefix_toks & facts!
        (OUT_DIR / f"{suite_name}_meta.json").write_text(
            json.dumps({"suite": suite_name, "slot_file": full_slot_name, "prefix_tokens": prefix_toks, "facts": facts, "traps": traps}, indent=2),
            encoding="utf-8",
        )

        # 1. Baseline uncompressed Stock FP16
        suite_res["runs"]["stock_fp16_1x"] = eval_slot_on_suite(full_slot_name, prefix_toks, facts, traps, diag_file, f"{suite_name}:stock_fp16_1x")

        # 2. Parse full pure-FP16 slot and run RG L4 Sleep & negative controls
        slot_full = parse_iswa_slot(full_slot_path.read_bytes(), base_is_keqv=True)
        for vtag, method, ratio in variants:
            t_c = time.perf_counter()
            c_slot, c_stats = consolidate_slot_rg_sleep(slot_full, method=method, target_ratio=ratio)
            c_bytes = serialize_iswa_slot(c_slot)
            c_stats["consolidate_s"] = round(time.perf_counter() - t_c, 3)
            v_file = f"{suite_name}_{vtag}.slot"
            (OUT_DIR / v_file).write_bytes(c_bytes)
            ev = eval_slot_on_suite(v_file, prefix_toks, facts, traps, diag_file, f"{suite_name}:{vtag}")
            ev["consolidation"] = c_stats
            suite_res["runs"][vtag] = ev
    finally:
        _stop_server(proc)
    return suite_res


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "phaseattn_v11_gate1_rg_sleep_cures_fp16_context_rot",
        "model": str(MODEL_26B.name),
        "kv_dtype": "f16",
        "frontier_W": 512,
        "suites": {},
    }

    # Suite 1A: Exact 39.3K v10 Gate-1 Dossier (10 facts + 10 traps, exact n_target_words=21000 match!)
    p39, f39, tr39 = build_dossier(n_target_words=21000, n_facts=20, seed=2026)
    results["suites"]["fp16_39k"] = run_suite(
        suite_name="fp16_39k",
        prefix=p39,
        facts=f39[:10],
        traps=tr39[:10],
        ctx_size=40960,
        full_slot_name="fp16_39k_full.slot",
        variants=[
            ("rg_l4_sleep_2x", "rg_l4_sleep", 2.0),
            ("rg_l4_sleep_4x", "rg_l4_sleep", 4.0),
            ("rg_l4_sleep_8x", "rg_l4_sleep", 8.0),
            ("blind_eviction_4x", "blind_eviction", 4.0),
            ("mean_pool_1m_4x", "mean_pool_1m", 4.0),
        ],
    )
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Suite 1B: 60K Pure-FP16 Deep Context-Rot Stress Test (~59.8K tokens, 10 facts + 10 traps)
    p60, f60, tr60 = build_dossier(n_target_words=32000, n_facts=20, seed=2026)
    results["suites"]["fp16_60k"] = run_suite(
        suite_name="fp16_60k",
        prefix=p60,
        facts=f60[:10],
        traps=tr60[:10],
        ctx_size=65536,
        full_slot_name="fp16_60k_full.slot",
        variants=[
            ("rg_l4_sleep_2x", "rg_l4_sleep", 2.0),
            ("rg_l4_sleep_4x", "rg_l4_sleep", 4.0),
            ("rg_l4_sleep_8x", "rg_l4_sleep", 8.0),
            ("blind_eviction_4x", "blind_eviction", 4.0),
        ],
    )
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Suite 1C: 30K Pure-FP16 Real Diverse WikiText-2 Prose Control
    pwt, fwt, trwt = build_wikitext_dossier(n_target_words=21000, n_facts=10, seed=2027)
    results["suites"]["fp16_wikitext_30k"] = run_suite(
        suite_name="fp16_wikitext_30k",
        prefix=pwt,
        facts=fwt,
        traps=trwt,
        ctx_size=36864,
        full_slot_name="fp16_wikitext_30k_full.slot",
        variants=[
            ("rg_l4_sleep_2x", "rg_l4_sleep", 2.0),
            ("rg_l4_sleep_4x", "rg_l4_sleep", 4.0),
            ("blind_eviction_2x", "blind_eviction", 2.0),
        ],
    )

    # Evaluate Pre-Registered Falsification Gate X9
    x9_wins: list[dict[str, Any]] = []
    for sname in ("fp16_39k", "fp16_60k"):
        runs = results["suites"][sname]["runs"]
        base = runs["stock_fp16_1x"]
        for rname, rv in runs.items():
            if not rname.startswith("rg_l4_sleep"):
                continue
            if rv["grounded_ok"] > base["grounded_ok"] and rv["trap_ok"] == rv["trap_total"] and rv["mean_tps"] > base["mean_tps"]:
                x9_wins.append({
                    "suite": sname,
                    "variant": rname,
                    "base_grounded": f"{base['grounded_ok']}/{base['grounded_total']}",
                    "sleep_grounded": f"{rv['grounded_ok']}/{rv['grounded_total']}",
                    "sleep_traps": f"{rv['trap_ok']}/{rv['trap_total']}",
                    "base_tps": base["mean_tps"],
                    "sleep_tps": rv["mean_tps"],
                })
    results["falsification_gate_X9"] = {
        "passed": len(x9_wins) > 0,
        "verdict": "PASS_RG_SLEEP_CURES_FP16_CONTEXT_ROT" if x9_wins else "FALSIFIED_X9_NO_SUPERIORITY_OVER_FP16",
        "winning_configs": x9_wins,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 1 complete in {results['total_wall_s']}s | X9 Verdict: {results['falsification_gate_X9']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
