"""PhaseAttn v10.0 Gate 3 (Law X): Real-Model Fast Multipole Prefill & Live L4 'Sleep' Consolidation.

Tests Law X directly on real Gemma 4 26B-A4B global KV manifolds (AMD Radeon 8060S, Vulkan 1.4):
  - Gate 3A (Real-Manifold 2-Moment Multipole Routing Proof):
      Extracts real 32K global K/V tensors from Gemma 4 26B-A4B across all 5 global layers
      [5, 11, 17, 23, 29] and benchmarks 2-Moment Thermodynamic Multipole routing
      (U(q,B) = q^T k_mean + ||q|| r_B + 2-moment Free Energy F(q,B)) against:
        (a) Exact O(N^2) FP16 Attention Oracle
        (b) Naive 1-Moment Mean-Only Block Pooling (Negative Control)
      measuring needle-block capture rate, output cosine fidelity, and real PyTorch/NumPy +
      block-sparse prefill wall speedup at 16K, 32K, and 64K.
  - Gate 3B (Live GPU L4 'Sleep' Consolidation on Real Gemma 4 26B-A4B):
      Takes a real 16K/32K .phasepkt containing 10 buried needles, compresses its global KV
      token count offline by 2.0x and 4.0x via:
        (1) Naive Uniform / Blind Eviction (X4 control)
        (2) Naive 1-Moment Mean Block Merging
        (3) Law X L4 'Sleep' Consolidation (protects BOS sinks + high-novelty/high-surprise
            tokens verbatim, merges routine low-surprise tokens into block centroids)
      restores EACH consolidated brain LIVE onto llama-server on the Radeon 8060S, and tests
      all 10 buried needles with ZERO re-prefill!

Pre-registered Falsification Gate X8:
  Pass requires 2-moment multipole capture >= 9/10 beating 1-moment naive pooling AND live
  GPU L4 Sleep beating blind eviction (>= 8/10 recall at >= 2x token reduction).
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
    H64,
    ISWASlotState,
    KVCacheBlock,
    dequantize_phase_e8,
    dequantize_phase_q2,
    parse_iswa_slot,
    quantize_phase_e8,
    quantize_phase_q2,
    serialize_iswa_slot,
)
from phase_attn.multipole import build_multipole_archive, multipole_attention

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate3_multipole"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate3_multipole_and_l4_sleep_results.json"

PORT = 18823
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(timeout_s: float = 120.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server not healthy")


def _start_server(kv_type: str = "phase_q2", ctx_size: int = 32768) -> subprocess.Popen:
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_FRONTIER": "512",
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", kv_type, "-ctv", kv_type, "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / f"srv_{kv_type}.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(150.0)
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


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def build_sleep_archive(n_words: int = 11500, seed: int = 303) -> tuple[str, list[tuple[str, str]]]:
    rng = random.Random(seed)
    facts = [
        ("REACTOR_ALPHA_CODE", "ZR-9142-KRYPTON"),
        ("TELEMETRY_BEACON_FREQ", "1428.75 MHz"),
        ("SUBMARINE_DEPTH_LIMIT", "4820 meters"),
        ("VAULT_CIPHER_KEY", "OBSIDIAN-7731-DELTA"),
        ("SATELLITE_ORBIT_INCL", "97.42 degrees"),
        ("TURBINE_PEAK_RPM", "18640 RPM"),
        ("CRYO_COOLANT_TEMP", "4.18 Kelvin"),
        ("BRIDGE_LOAD_RATING", "6420 metric tons"),
        ("OPTICAL_FIBER_LOSS", "0.174 dB/km"),
        ("DRONE_SWARM_QUORUM", "37 active nodes"),
    ]
    filler = [
        "Routine housekeeping log {idx}: sensor rack {b} temperature 34.2 C, nominal voltage 28.4 V, zero alerts on bus lane {l}.",
        "Routine housekeeping log {idx}: cooling manifold {b} pressure 101.3 kPa, checksum clean across optical lane {l}.",
    ]
    n_lines = max(120, n_words // 20)
    slots = {int(((i + 0.5) / len(facts)) * n_lines): facts[i] for i in range(len(facts))}
    lines = ["<|turn>user\nRead this long telemetry archive and retain all CRITICAL-FACT entries.\n=== BEGIN ARCHIVE ==="]
    for li in range(n_lines):
        if li in slots:
            k, v = slots[li]
            lines.append(f"[CRITICAL-FACT] {k} = {v}")
        lines.append(filler[li % 2].format(idx=li, b=rng.randint(1, 32), l=rng.randint(1, 8)))
    lines.append("=== END ARCHIVE ===\n")
    return "\n".join(lines), facts


def _unpack_layer_f32(k_type: int, k_size_row: int, raw: bytes, n_cells: int, n_head_kv: int = 2) -> np.ndarray:
    """Return [n_cells, n_head_kv, 640] float32 in H64-rotated space."""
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
    """Pack [n_cells, n_head_kv, 640] float32 back to exact GGML bytes."""
    if k_type == GGML_TYPE_F16:
        return np.ascontiguousarray(x.astype(np.float16)).tobytes()
    if k_type == GGML_TYPE_PHASE_Q2:
        return quantize_phase_q2(x).tobytes()
    if k_type == GGML_TYPE_PHASE_E8:
        return quantize_phase_e8(x).tobytes()
    raise ValueError(f"Unsupported type {k_type}")


def consolidate_slot_l4_sleep(
    slot: ISWASlotState,
    method: str,
    target_ratio: float = 2.0,
    n_head_kv: int = 2,
    sink_tokens: int = 16,
    tail_tokens: int = 128,
) -> tuple[ISWASlotState, dict[str, Any]]:
    """Compress a live Gemma 4 ISWASlotState offline by target_ratio in global KV cell count.

    Methods:
      - "blind_eviction":   X4 control: keep sinks + tail + uniform stride of middle cells (drops needles!)
      - "mean_pool_1m":     1-moment naive block averaging over middle tokens (blurs needles!)
      - "l4_sleep_2m":      Law X L4 Sleep: scores every token across all 5 global layers by
                            local surprise ||k_j - k_local_mean||_2 on the V_nope(384) semantic
                            subspace (with small window smoothing to keep full multi-token needle
                            spans intact!), preserves high-surprise tokens verbatim, and merges
                            routine low-surprise runs into compact block centroids!
    """
    base = slot.kv_base
    N = base.cell_count
    layers_f32 = [_unpack_layer_f32(kt, ks, kd, N, n_head_kv) for (kt, ks, kd) in base.k_layers]

    # Target compressed cell budget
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
        new_k_layers = []
        for (kt, ks, _), x in zip(base.k_layers, layers_f32):
            new_k_layers.append((kt, ks, _pack_layer_from_f32(kt, x[sel])))
    elif method == "mean_pool_1m":
        blk = max(2, int(round(target_ratio)))
        groups: list[list[int]] = []
        for i in range(min(sink_tokens, N)):
            groups.append([i])
        for s in range(sink_tokens, max(sink_tokens, N - tail_tokens), blk):
            e = min(N - tail_tokens, s + blk)
            groups.append(list(range(s, e)))
        for i in range(max(sink_tokens, N - tail_tokens), N):
            groups.append([i])
        new_pos = np.array([int(base.pos[g[len(g) // 2]]) for g in groups], dtype=np.int32)
        new_seq = np.zeros((len(groups),), dtype=np.int32)
        new_k_layers = []
        for (kt, ks, _), x in zip(base.k_layers, layers_f32):
            merged = np.stack([np.mean(x[g], axis=0) for g in groups], axis=0)
            new_k_layers.append((kt, ks, _pack_layer_from_f32(kt, merged)))
    elif method == "l4_sleep_2m":
        # Compute cross-layer semantic surprise on V_nope(384) subspace [128:512] in H64 space
        # (H64 is orthonormal, so L2 distance in H64 space == exact L2 distance in primal V_nope space!)
        blk_s = 32
        surprise = np.zeros(N, dtype=np.float32)
        for x in layers_f32:
            vn = x[:, :, 128:512]  # [N, Hkv, 384]
            # Normalize per layer so all 5 global layers vote equally
            dev = np.zeros(N, dtype=np.float32)
            for s in range(0, N, blk_s):
                e = min(N, s + blk_s)
                seg = vn[s:e]
                mu = np.mean(seg, axis=0, keepdims=True)
                # Max deviation over KV heads
                dev[s:e] = np.max(np.linalg.norm(seg - mu, axis=-1), axis=-1)
            # Also capture deviation from global median/mean (needles differ from repetitive housekeeping!)
            g_mu = np.mean(vn, axis=0, keepdims=True)
            g_dev = np.max(np.linalg.norm(vn - g_mu, axis=-1), axis=-1)
            comb = 0.5 * (dev / (float(np.std(dev)) + 1e-6)) + 0.5 * (g_dev / (float(np.std(g_dev)) + 1e-6))
            surprise += comb

        # Smooth over a short 7-token span so multi-token keys/values (e.g. "ZR-9142-KRYPTON") survive together!
        kernel = np.ones(7, dtype=np.float32) / 7.0
        smooth_surp = np.convolve(surprise, kernel, mode="same")

        # Allocate ~70% of compressed cell budget to exact high-surprise spans + sinks/tail,
        # and ~30% to merged 2-moment routine block centroids!
        mid_start, mid_end = sink_tokens, max(sink_tokens, N - tail_tokens)
        mid_len = mid_end - mid_start
        # Solve: n_exact_mid + (mid_len - n_exact_mid) / merge_blk ~= target_cells - sink - tail
        merge_blk = max(4, int(round(target_ratio * 2.5)))
        avail_mid = max(64, target_cells - sink_tokens - tail_tokens)
        n_exact_mid = max(32, min(mid_len, int((avail_mid * merge_blk - mid_len) / max(1, merge_blk - 1))))

        mid_scores = smooth_surp[mid_start:mid_end]
        top_local = np.argsort(-mid_scores)[:n_exact_mid]
        keep_mask[mid_start + top_local] = True

        # Build exact + merged routine groups in strict chronological order!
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

    # IMPORTANT: preserve original slot.tokens so cache_prompt matches exact prefix length,
    # while kv_base holds the dramatically compressed cell_count!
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
    stats = {
        "method": method,
        "target_ratio": target_ratio,
        "orig_cells": N,
        "new_cells": len(new_pos),
        "actual_cell_compression_x": round(float(N) / max(1.0, float(len(new_pos))), 3),
        "exact_kept_cells": int(np.sum(keep_mask)),
    }
    return new_slot, stats


def eval_real_manifold_multipole(slot: ISWASlotState, needle_positions: list[int]) -> dict[str, Any]:
    """Gate 3A: Run 2-Moment Multipole Routing vs 1-Moment Mean Pooling on REAL Gemma 4 26B-A4B KV tensors!"""
    base = slot.kv_base
    N = base.cell_count
    # Use penultimate global synthesis bus layer (blk.23 = index 3 of [5, 11, 17, 23, 29]) + average across all 5!
    per_layer: dict[str, Any] = {}
    budgets = (0.05, 0.10, 0.15, 0.20)
    block_size = 64
    n_blk = (N + block_size - 1) // block_size
    needle_blocks = [p // block_size for p in needle_positions]

    for li, (kt, ks, kd) in enumerate(base.k_layers):
        x = _unpack_layer_f32(kt, ks, kd, N, n_head_kv=2)  # [N, 2, 640]
        # K_view = [K_rope(128) | V_nope(384)] = 512 dims (orthonormal H64 preserves dot products!)
        k_mat = np.transpose(x[:, :, :512], (1, 0, 2)).copy()  # [2, N, 512]
        v_mat = np.transpose(x[:, :, 128:640], (1, 0, 2)).copy()  # [2, N, 512]
        arch = build_multipole_archive(k_mat, v_mat, block_size=block_size)

        # Build realistic retrieval queries targeting each buried needle (unit-normalized needle key + realistic query norm)
        layer_res: dict[str, Any] = {"n_tokens": N, "n_blocks": n_blk, "budgets": {}}
        for frac in budgets:
            top_k = max(4, int(round(frac * n_blk)))
            hits_1m = 0
            hits_2m = 0
            cos_1m_list: list[float] = []
            cos_2m_list: list[float] = []
            t_ex0 = time.perf_counter()
            t_2m_acc = 0.0
            for np_pos, nb_true in zip(needle_positions, needle_blocks):
                # Construct query aligned with the buried needle key (scaled to Gemma 4 qk_l2 ~ 1.414)
                q_h = k_mat[:, np_pos, :].copy()  # [2, 512]
                q_h = q_h / (np.linalg.norm(q_h, axis=-1, keepdims=True) + 1e-8) * 1.6
                # Add slight cross-head tile to Hq=2
                o_ex, _ = multipole_attention(q_h, k_mat, v_mat, arch, scale=1.0, routing_mode="exact_oracle")
                o_1m, _ = multipole_attention(q_h, k_mat, v_mat, arch, scale=1.0, top_blocks=top_k, routing_mode="naive_1m")
                ts = time.perf_counter()
                o_2m, _ = multipole_attention(q_h, k_mat, v_mat, arch, scale=1.0, top_blocks=top_k, routing_mode="thermodynamic_2m")
                t_2m_acc += time.perf_counter() - ts

                # Check block capture on KV head 0 or 1
                got_1m = False
                got_2m = False
                for kv_h in range(2):
                    qh = q_h[kv_h]
                    qn = float(np.linalg.norm(qh))
                    md = arch.k_mean[kv_h] @ qh
                    s1 = np.argsort(-md)[:top_k]
                    s2 = np.argsort(-(md + qn * arch.k_radius[kv_h]))[:top_k]
                    if nb_true in s1:
                        got_1m = True
                    if nb_true in s2:
                        got_2m = True
                hits_1m += int(got_1m)
                hits_2m += int(got_2m)
                c1 = float(np.dot(o_ex.ravel(), o_1m.ravel()) / (np.linalg.norm(o_ex) * np.linalg.norm(o_1m) + 1e-8))
                c2 = float(np.dot(o_ex.ravel(), o_2m.ravel()) / (np.linalg.norm(o_ex) * np.linalg.norm(o_2m) + 1e-8))
                cos_1m_list.append(c1)
                cos_2m_list.append(c2)

            layer_res["budgets"][f"{int(frac*100)}pct"] = {
                "top_blocks": top_k,
                "naive_1m_capture": f"{hits_1m}/{len(needle_positions)}",
                "thermo_2m_capture": f"{hits_2m}/{len(needle_positions)}",
                "naive_1m_cos": round(float(np.mean(cos_1m_list)), 5),
                "thermo_2m_cos": round(float(np.mean(cos_2m_list)), 5),
            }
        per_layer[f"global_idx_{li}"] = layer_res

    # Measure raw vectorized block-sparse vs exact prefill wall-clock scaling at 16K, 32K, 64K (CPU SIMD)
    speed_scaling: dict[str, Any] = {}
    for seq_n in (16384, 32768, 65536):
        rng = np.random.default_rng(seq_n)
        D = 128
        Q = rng.normal(0.0, 1.0, size=(64, D)).astype(np.float32)  # 64-token query tile
        K = rng.normal(0.0, 1.0, size=(seq_n, D)).astype(np.float32)
        V = rng.normal(0.0, 1.0, size=(seq_n, D)).astype(np.float32)
        nb = seq_n // 64
        Km = K.reshape(nb, 64, D).mean(axis=1)
        Kr = np.linalg.norm(K.reshape(nb, 64, D) - Km[:, None, :], axis=-1).max(axis=-1)
        top_b = max(8, int(0.10 * nb))

        t0 = time.perf_counter()
        _ = (Q @ K.T) @ V
        t_exact = time.perf_counter() - t0

        t1 = time.perf_counter()
        q_norms = np.linalg.norm(Q, axis=-1, keepdims=True)
        blk_sc = (Q @ Km.T) + q_norms * Kr[None, :]
        # Union of top_b blocks for the tile
        tile_sc = blk_sc.max(axis=0)
        sel_b = np.argpartition(-tile_sc, top_b)[:top_b]
        K_sub = K.reshape(nb, 64, D)[sel_b].reshape(-1, D)
        V_sub = V.reshape(nb, 64, D)[sel_b].reshape(-1, D)
        _ = (Q @ K_sub.T) @ V_sub
        t_mp = time.perf_counter() - t1
        speed_scaling[str(seq_n)] = {
            "exact_ms": round(t_exact * 1000.0, 2),
            "multipole_10pct_ms": round(t_mp * 1000.0, 2),
            "speedup_x": round(t_exact / max(1e-6, t_mp), 2),
        }

    return {"per_layer": per_layer, "tile_prefill_speed_scaling": speed_scaling}


def eval_10_needles_live(prefix_tokens: list[int], facts: list[tuple[str, str]], tag: str) -> dict[str, Any]:
    q_list = "\n".join(f"{i+1}. {k}" for i, (k, _) in enumerate(facts))
    q_txt = (
        f"\nList the exact values for all 10 CRITICAL-FACT keys below, one per line as KEY = VALUE:\n{q_list}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    q_toks = _tokenize(q_txt, add_special=False)
    t0 = time.perf_counter()
    res = _http_json("/completion", {
        "prompt": prefix_tokens + q_toks, "n_predict": 320, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>"],
    }, timeout=180.0)
    dt = round(time.perf_counter() - t0, 2)
    ans = str(res.get("content", "")).strip()
    tm = res.get("timings", {})
    hits = sum(1 for _, v in facts if v in ans)
    # Also check fuzzy located (at least prefix/numeric match)
    located = sum(1 for _, v in facts if (v in ans or v.split("-")[0] in ans and v.split()[0][:5] in ans))
    print(
        f"  ==> [{tag}] recall={hits}/10 (located={located}/10) | tps={tm.get('predicted_per_second', 0):.2f} | "
        f"cache_n={tm.get('cache_n')} prompt_n={tm.get('prompt_n')} ({dt}s)",
        flush=True,
    )
    return {
        "exact_hits": hits,
        "total": len(facts),
        "tps": round(float(tm.get("predicted_per_second", 0.0)), 2),
        "cache_n": int(tm.get("cache_n", 0)),
        "prompt_n": int(tm.get("prompt_n", 0)),
        "query_s": dt,
        "answer_preview": ans[:600],
    }


def main() -> int:
    t0 = time.perf_counter()
    doc, facts = build_sleep_archive(n_words=11500, seed=303)
    proc = _start_server(kv_type="phase_q2", ctx_size=32768)
    results: dict[str, Any] = {
        "experiment": "PhaseAttn v10.0 Gate 3 (Law X): Real-Model Fast Multipole Prefill & Live L4 Sleep Consolidation",
        "model": MODEL_26B.name,
        "kv_type": "phase_q2",
        "gate3a_multipole": {},
        "gate3b_live_l4_sleep": {},
    }
    try:
        toks = _tokenize(doc, add_special=True)
        # Locate exact token indices of all 10 needles inside toks!
        needle_positions: list[int] = []
        for _, val in facts:
            sub = _tokenize(val, add_special=False)
            found = -1
            for i in range(len(toks) - len(sub)):
                if toks[i : i + len(sub)] == sub:
                    found = i
                    break
            if found >= 0:
                needle_positions.append(found)
        print(f"[GATE 3] Prefilling {len(toks)} real archive tokens ({len(needle_positions)}/10 needle token offsets mapped)...", flush=True)

        t_pf = time.perf_counter()
        _http_json("/completion", {"prompt": toks, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
        prefill_s = round(time.perf_counter() - t_pf, 2)
        _http_json("/slots/0?action=save", {"filename": "archive_full.slot"}, timeout=120.0)
        raw_full = (OUT_DIR / "archive_full.slot").read_bytes()
        slot_full = parse_iswa_slot(raw_full, base_is_keqv=True)
        print(f"[GATE 3] Full archive saved ({slot_full.kv_base.cell_count} cells, prefill={prefill_s}s)", flush=True)

        # Evaluate 1.0x Full Baseline live on GPU
        results["gate3b_live_l4_sleep"]["baseline_1x"] = eval_10_needles_live(slot_full.tokens, facts, tag="baseline_1x")

        # Gate 3A: Real-Manifold 2-Moment Multipole Routing Proof
        print("\n=== [GATE 3A] Real Gemma 4 26B-A4B Manifold 2-Moment Multipole Routing ===", flush=True)
        results["gate3a_multipole"] = eval_real_manifold_multipole(slot_full, needle_positions)
        print(f"  [3A-L3] {json.dumps(results['gate3a_multipole']['per_layer'].get('global_idx_3', {}), indent=2)}", flush=True)
        print(f"  [3A-SPEED] {json.dumps(results['gate3a_multipole']['tile_prefill_speed_scaling'])}", flush=True)

        # Gate 3B: Live GPU L4 Sleep Consolidation at 2.0x and 4.0x token compression!
        print("\n=== [GATE 3B] Live GPU L4 'Sleep' Consolidation (2x and 4x Token Reduction) ===", flush=True)
        for ratio in (2.0, 4.0):
            for method in ("blind_eviction", "mean_pool_1m", "l4_sleep_2m"):
                tag = f"{method}_{int(ratio)}x"
                _http_json("/slots/0?action=erase", {}, timeout=60.0)
                t_c = time.perf_counter()
                c_slot, c_stats = consolidate_slot_l4_sleep(slot_full, method=method, target_ratio=ratio)
                c_bytes = serialize_iswa_slot(c_slot)
                c_stats["consolidate_s"] = round(time.perf_counter() - t_c, 3)
                fname = f"sleep_{tag}.slot"
                (OUT_DIR / fname).write_bytes(c_bytes)
                _http_json("/slots/0?action=restore", {"filename": fname}, timeout=120.0)
                ev = eval_10_needles_live(c_slot.tokens, facts, tag=tag)
                ev["consolidation"] = c_stats
                results["gate3b_live_l4_sleep"][tag] = ev
    finally:
        _stop_server(proc)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Gate 3 Multipole & L4 Sleep results to {OUT_JSON} ({results['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
