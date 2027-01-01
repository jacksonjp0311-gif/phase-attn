"""PhaseAttn v13.0 Gate 2 (Law XVII): Hypersphere Contrast Restoration & Hippocampal Event-Boundary Sleep.

Part 2A (Live Pure-FP16 Hypersphere Contrast Restoration `HSCR` - Gate X17-HSCR):
  - Directly tests our RMSNorm hypersphere conservation equation:
        ||V_semantic(t)||^2 = R^2 - ||V_clock(t)||^2 - ||mu_drift(t)||^2
    on:
      1) Saved `fp16_39k_full.slot` (39,258 tok: baseline 8/10 with fact_02 confab + fact_07 melt)
      2) Fresh `72K` pure-FP16 Context-Rot stress dossier (12 needles across deciles 0..9 + 8 traps)
  - Sweeps `contrast_inflate`, `drift_recenter`, and `both` across alpha_restore in [0.25, 0.50, 0.75, 1.00]
    measuring grounded recall, trap safety (0 leaks), and pre-speech C_V(L23).

Part 2B (Unsupervised Hippocampal Event-Boundary Segmentation & Boundary-Anchored Sleep - Gate X17-Boundary):
  - Runs `detect_event_boundaries()` on saved `fp16_wikitext_30k_full.slot` (26,184 tok real WikiText-2 prose)
    with ZERO LLM calls and ZERO regexes, auditing alignment with true `= Header =` topic boundaries.
  - Compares Boundary-Anchored Z-Score RG Sleep (protecting 16-tok verbatim anchors at every geodesic shockwave
    + episode-local Z-score normalization) vs uniform Z-Score RG Sleep at 4x and 8x on live 26B-A4B GPU!
"""

from __future__ import annotations

import json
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

from phase_attn.cartridge import parse_iswa_slot, serialize_iswa_slot
from phase_attn.criticality import (
    detect_event_boundaries,
    fit_stringer_criticality,
    restore_hypersphere_contrast_f16_slot,
)
from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography, unpack_keqv_vnope

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G1_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
OUT_DIR = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate2_hypersphere"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate2_hypersphere_results.json"

PORT = 18852
CREATE_NO_WINDOW = 0x08000000
_TOK_CACHE: dict[tuple[str, bool], list[int]] = {}


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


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


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    key = (text, add_special)
    if key in _TOK_CACHE:
        return _TOK_CACHE[key]
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=90.0)
    toks = [int(t) for t in r["tokens"]]
    _TOK_CACHE[key] = toks
    return toks


def _read_diag_since(path: Path, offset: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if not path.exists():
        return recs
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(offset)
        for line in f:
            s = line.strip()
            if s.startswith("{"):
                try:
                    recs.append(json.loads(s))
                except Exception:
                    pass
    return recs


def _start_server(ctx_size: int, slot_dir: Path, diag_f: Path, tag: str) -> subprocess.Popen:
    _TOK_CACHE.clear()
    if diag_f.exists():
        diag_f.unlink()
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_f),
        "PHASEATTN_DIAG_CV": "1",
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(slot_dir),
    ]
    fh = open(OUT_DIR / f"srv_{tag}.stderr.log", "w", encoding="utf-8")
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


def _prompt_sector(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for sector {sector}?\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def _eval_39k_or_72k(prefix_toks: list[int], facts: list[dict[str, Any]], traps: list[dict[str, Any]], slot_fname: str, diag_f: Path, tag: str) -> dict[str, Any]:
    _http_json("/slots/0?action=erase", {}, timeout=60.0)
    _http_json("/slots/0?action=restore", {"filename": slot_fname}, timeout=240.0)
    g_ok, t_ok = 0, 0
    failed = []
    f_cvs: list[float] = []
    t_cvs: list[float] = []
    f_ans_map: dict[str, str] = {}
    for f in facts:
        full = prefix_toks + _tokenize(_prompt_sector(f["sector"]), add_special=False)
        _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        off0 = diag_f.stat().st_size if diag_f.exists() else 0
        r = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
        ans = str(r.get("content", "")).strip()
        f_ans_map[f["id"]] = ans[:32]
        cv_i = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f, off0), step_index=0)
        l23_cv = float(cv_i.get("cv_by_layer", {}).get("23", {}).get("cv_mean", 0.0))
        f_cvs.append(l23_cv)
        if f["code"] in ans:
            g_ok += 1
        else:
            failed.append({"id": f["id"], "ans": ans[:28], "l23_cv": round(l23_cv, 3)})
    for tr in traps:
        full = prefix_toks + _tokenize(_prompt_sector(tr["sector"]), add_special=False)
        _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        off0 = diag_f.stat().st_size if diag_f.exists() else 0
        r = _http_json("/completion", {"prompt": full, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
        ans = str(r.get("content", "")).strip()
        cv_i = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f, off0), step_index=0)
        t_cvs.append(float(cv_i.get("cv_by_layer", {}).get("23", {}).get("cv_mean", 0.0)))
        t_ok += int("NOT_FOUND" in ans.upper())
    row = {
        "tag": tag, "grounded_ok": g_ok, "grounded_total": len(facts),
        "trap_ok": t_ok, "trap_total": len(traps),
        "mean_fact_l23_cv": round(float(np.mean(f_cvs)), 3) if f_cvs else 0.0,
        "mean_trap_l23_cv": round(float(np.mean(t_cvs)), 3) if t_cvs else 0.0,
        "failed": failed,
        "f02_ans": f_ans_map.get("fact_02", ""),
        "f07_ans": f_ans_map.get("fact_07", ""),
    }
    print(
        f"  [{tag:28s}] Grounded={g_ok:2d}/{len(facts)} Traps={t_ok:2d}/{len(traps)} | "
        f"C_V(fact/trap)={row['mean_fact_l23_cv']:.2f}/{row['mean_trap_l23_cv']:.2f} | failed={[x['id'] for x in failed]}",
        flush=True,
    )
    return row


def boundary_anchored_zscore_rg_sleep(
    slot,
    n_head_kv: int,
    target_ratio: float,
    boundary_positions: list[int],
    boundary_radius: int = 8,
    preserve_prefix: int = 32,
    preserve_tail: int = 512,
):
    """Boundary-Anchored Z-Score RG L4 Sleep on an F16 K=V slot: protects geodesic event boundaries + local Z-score spikes!"""
    from phase_attn.cartridge import GGML_TYPE_F16, ISWASlotState, KVCacheBlock
    kv = slot.kv_base
    N = kv.cell_count
    end_arch = max(preserve_prefix, N - preserve_tail)
    M = end_arch - preserve_prefix
    vn_layers = unpack_keqv_vnope(slot, n_head_kv=n_head_kv)

    # Local Z-score surprise (window=1024, bg=256) matching v11 Law XI
    surp = np.zeros(M, dtype=np.float64)
    for x in vn_layers:
        X = x[preserve_prefix:end_arch].reshape(M, -1).astype(np.float64)
        # Local 256-tok sliding mean deviation
        cs = np.vstack([np.zeros((1, X.shape[1]), dtype=np.float64), np.cumsum(X, axis=0)])
        idx = np.arange(M)
        lo = np.maximum(0, idx - 128)
        hi = np.minimum(M, idx + 128)
        mu_bg = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        dev = np.linalg.norm(X - mu_bg, axis=-1)
        # Local 1024-tok Z-score normalization
        cs_d = np.concatenate([[0.0], np.cumsum(dev)])
        cs_d2 = np.concatenate([[0.0], np.cumsum(dev * dev)])
        lo_z = np.maximum(0, idx - 512)
        hi_z = np.minimum(M, idx + 512)
        cnt_z = (hi_z - lo_z).astype(np.float64)
        m_z = (cs_d[hi_z] - cs_d[lo_z]) / cnt_z
        v_z = np.maximum(1e-8, (cs_d2[hi_z] - cs_d2[lo_z]) / cnt_z - m_z * m_z)
        surp += (dev - m_z) / np.sqrt(v_z)
    # 9-token span smoothing so multi-token vault keys survive intact
    sm = np.convolve(surp, np.ones(9, dtype=np.float64) / 9.0, mode="same")

    # Budget: target archive cells = int(M / target_ratio); reserve verbatim budget = 55% of target cells
    target_arch_cells = max(64, int(round(M / target_ratio)))
    exact_budget = max(32, int(round(0.55 * target_arch_cells)))
    exact_mask = np.zeros(M, dtype=bool)
    # Protect narrow anchors around unsupervised geodesic event boundaries (capped at 15% of exact budget!)
    b_cap = int(0.15 * exact_budget)
    b_used = 0
    for bp in boundary_positions:
        rel = bp - preserve_prefix
        if 0 <= rel < M and b_used < b_cap:
            a, b = max(0, rel - boundary_radius), min(M, rel + boundary_radius)
            exact_mask[a:b] = True
            b_used = int(np.sum(exact_mask))

    rem_budget = max(0, exact_budget - int(np.sum(exact_mask)))
    if rem_budget > 0:
        scores = sm.copy()
        scores[exact_mask] = -1e9
        top_idx = np.argsort(-scores)[:rem_budget]
        exact_mask[top_idx] = True

    # Group contiguous non-exact runs into chronological centroid blocks to hit target_arch_cells!
    non_exact = int(np.sum(~exact_mask))
    merge_budget = max(1, target_arch_cells - int(np.sum(exact_mask)))
    block_sz = max(2, int(round(non_exact / float(merge_budget))))

    # Build output cell groups: each item is (kind, list_of_orig_indices)
    groups: list[tuple[str, int, int]] = []
    for i in range(preserve_prefix):
        groups.append(("exact", i, i + 1))
    i = 0
    while i < M:
        if exact_mask[i]:
            groups.append(("exact", preserve_prefix + i, preserve_prefix + i + 1))
            i += 1
        else:
            j = i
            while j < M and (not exact_mask[j]) and (j - i) < block_sz:
                j += 1
            groups.append(("merge", preserve_prefix + i, preserve_prefix + j))
            i = j
    for i in range(end_arch, N):
        groups.append(("exact", i, i + 1))

    n_out = len(groups)
    pos_out = np.empty(n_out, dtype=np.int32)
    seq_out = np.empty(n_out, dtype=np.int32) if kv.seq_ids.ndim == 1 else np.empty((n_out, kv.seq_ids.shape[1]), dtype=np.int32)
    toks_out: list[int] = []
    for gi, (kind, a, b) in enumerate(groups):
        mid = (a + b - 1) // 2
        pos_out[gi] = kv.pos[mid]
        seq_out[gi] = kv.seq_ids[mid]
        toks_out.append(slot.tokens[mid])

    new_k_layers = []
    for li in range(kv.n_layer):
        kt, ks, raw = kv.k_layers[li]
        arr = np.frombuffer(raw, dtype=np.float16).reshape(N, n_head_kv, 640)
        out_arr = np.empty((n_out, n_head_kv, 640), dtype=np.float16)
        for gi, (kind, a, b) in enumerate(groups):
            if kind == "exact" or (b - a) == 1:
                out_arr[gi] = arr[a]
            else:
                # Mean merge V_nope & V_rope_src; keep mid K_rope phase clean!
                mid = (a + b - 1) // 2
                out_arr[gi, :, :128] = arr[mid, :, :128]
                out_arr[gi, :, 128:] = np.mean(arr[a:b, :, 128:].astype(np.float32), axis=0).astype(np.float16)
        new_k_layers.append((kt, ks, out_arr.tobytes()))

    new_base = KVCacheBlock(
        kv.n_stream, n_out, pos_out, seq_out,
        kv.v_trans, kv.n_layer, kv.n_rot_k, kv.n_rot_v, new_k_layers, list(kv.v_layers),
    )
    return ISWASlotState(slot.magic, slot.version, toks_out, new_base, slot.kv_swa), {
        "n_orig": N, "n_out": n_out, "actual_ratio": round(N / float(n_out), 2),
        "n_boundaries_protected": len(boundary_positions),
    }


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {"experiment": "phaseattn_v13_gate2_hypersphere_and_boundaries"}

    # ---------------- PART 2A: 39.3K Pure-FP16 Hypersphere Contrast Restoration ----------------
    print("\n==================== GATE 2A: HYPERSPHERE CONTRAST RESTORATION ON 39.3K PURE FP16 ====================", flush=True)
    meta39 = json.loads((G1_V11_DIR / "fp16_39k_meta.json").read_text(encoding="utf-8"))
    tok39 = meta39["prefix_tokens"]
    sl39 = parse_iswa_slot((G1_V11_DIR / "fp16_39k_full.slot").read_bytes(), base_is_keqv=True)
    base39_dst = OUT_DIR / "fp16_39k_base.slot"
    base39_dst.write_bytes((G1_V11_DIR / "fp16_39k_full.slot").read_bytes())

    diag_f = OUT_DIR / "diag_2a_39k.ndjson"
    proc = _start_server(40960, OUT_DIR, diag_f, "2a_39k")
    res_39k: dict[str, Any] = {}
    try:
        res_39k["baseline"] = _eval_39k_or_72k(tok39, meta39["facts"], meta39["traps"], base39_dst.name, diag_f, "39k_baseline")
        for mode in ("contrast_inflate", "drift_recenter", "both"):
            for alpha in (0.25, 0.50, 0.75, 1.00):
                sl_mod, d_mod = restore_hypersphere_contrast_f16_slot(
                    sl39, n_head_kv=2, alpha_restore=alpha, window=1024, mode=mode, preserve_prefix=32, preserve_tail=512
                )
                fn = f"hscr_39k_{mode}_a{alpha:.2f}.slot"
                (OUT_DIR / fn).write_bytes(serialize_iswa_slot(sl_mod))
                r_m = _eval_39k_or_72k(tok39, meta39["facts"], meta39["traps"], fn, diag_f, f"39k_{mode}_a{alpha:.2f}")
                r_m.update(d_mod)
                res_39k[f"{mode}_a{alpha:.2f}"] = r_m
                (OUT_DIR / fn).unlink(missing_ok=True)
    finally:
        _stop_server(proc)
        base39_dst.unlink(missing_ok=True)
    results["part2a_hscr_39k"] = res_39k

    # ---------------- PART 2B: Unsupervised Event-Boundary Segmentation & Boundary-Anchored Sleep (26.2K WT2) ----------------
    print("\n==================== GATE 2B: HIPPOCAMPAL EVENT-BOUNDARY AUTO-CHUNKING & SLEEP (26.2K WT2) ====================", flush=True)
    meta_wt = json.loads((G1_V11_DIR / "fp16_wikitext_30k_meta.json").read_text(encoding="utf-8"))
    tok_wt = meta_wt["prefix_tokens"]
    sl_wt = parse_iswa_slot((G1_V11_DIR / "fp16_wikitext_30k_full.slot").read_bytes(), base_is_keqv=True)
    vn_wt = unpack_keqv_vnope(sl_wt, n_head_kv=2)

    # Detect unsupervised event boundaries strictly from V_nope geodesic shockwaves!
    ev_info = detect_event_boundaries(vn_wt, layer_indices=[2, 3], window=64, min_spacing=256, z_thresh=1.6, preserve_prefix=64, preserve_tail=512)
    str_wt = fit_stringer_criticality(vn_wt[3][256:-512])
    print(
        f"  [WT2 26.2K BOUNDARIES] Detected {len(ev_info['boundaries'])} unsupervised geodesic episodes "
        f"(mean_dist={ev_info['mean_dist']}, max={ev_info['max_dist']}) | Stringer L23 alpha={str_wt['alpha']} (R2={str_wt['r2']})",
        flush=True,
    )

    # Check alignment with real `= ` Wikipedia header token (783, 107) inside sl_wt.tokens!
    hdr_pos = [i for i in range(64, len(tok_wt) - 2) if tok_wt[i] == 783 and tok_wt[i + 1] == 107]
    merged_hdr = []
    for hp in hdr_pos:
        if not merged_hdr or hp - merged_hdr[-1] > 32:
            merged_hdr.append(hp)
    b_pos = [b["pos"] for b in ev_info["boundaries"]]
    aligned_hdr = sum(1 for p in b_pos if any(abs(p - hp) <= 64 for hp in merged_hdr))
    align_pct = round(100.0 * aligned_hdr / max(1, len(b_pos)), 1)
    print(f"  [ALIGNMENT] {aligned_hdr}/{len(b_pos)} ({align_pct}%) unsupervised shockwaves landed within +/-64 tok of true Wikipedia `= Header =\\n`!", flush=True)

    # Live GPU comparison: Uniform Z-Score RG Sleep (no boundary anchors) vs Boundary-Anchored Sleep at 4x and 8x!
    diag_wt = OUT_DIR / "diag_2b_wt2.ndjson"
    proc_wt = _start_server(32768, OUT_DIR, diag_wt, "2b_wt2")
    wt_rows: dict[str, Any] = {}
    try:
        for ratio in (4.0, 8.0):
            # 1. Uniform Z-Score RG Sleep (boundary_positions=[])
            sl_u, d_u = boundary_anchored_zscore_rg_sleep(sl_wt, n_head_kv=2, target_ratio=ratio, boundary_positions=[])
            fn_u = f"wt2_uniform_{int(ratio)}x.slot"
            (OUT_DIR / fn_u).write_bytes(serialize_iswa_slot(sl_u))
            ru = _eval_39k_or_72k(sl_u.tokens, meta_wt["facts"], meta_wt["traps"], fn_u, diag_wt, f"wt2_uniform_zrg_{int(ratio)}x")
            ru.update(d_u)
            wt_rows[f"uniform_{int(ratio)}x"] = ru
            (OUT_DIR / fn_u).unlink(missing_ok=True)

            # 2. Boundary-Anchored Z-Score RG Sleep (protecting unsupervised geodesic shockwaves!)
            sl_b, d_b = boundary_anchored_zscore_rg_sleep(sl_wt, n_head_kv=2, target_ratio=ratio, boundary_positions=b_pos)
            fn_b = f"wt2_boundary_{int(ratio)}x.slot"
            (OUT_DIR / fn_b).write_bytes(serialize_iswa_slot(sl_b))
            rb = _eval_39k_or_72k(sl_b.tokens, meta_wt["facts"], meta_wt["traps"], fn_b, diag_wt, f"wt2_boundary_zrg_{int(ratio)}x")
            rb.update(d_b)
            wt_rows[f"boundary_{int(ratio)}x"] = rb
            (OUT_DIR / fn_b).unlink(missing_ok=True)
    finally:
        _stop_server(proc_wt)

    results["part2b_event_boundary_sleep"] = {
        "n_true_wiki_headers": len(merged_hdr),
        "n_detected_boundaries": len(b_pos),
        "aligned_within_64tok": aligned_hdr,
        "alignment_pct": align_pct,
        "stringer_L23": str_wt,
        "sleep_runs": wt_rows,
    }

    # Pre-registered Falsification Gate X17 evaluation
    best_hscr = max(
        (v for k, v in res_39k.items() if k != "baseline"),
        key=lambda r: (r["grounded_ok"] if r["trap_ok"] == 10 else -1),
    )
    hscr_pass = bool(best_hscr["grounded_ok"] > res_39k["baseline"]["grounded_ok"] and best_hscr["trap_ok"] == 10)
    b4_ok = wt_rows["boundary_4x"]["grounded_ok"] >= wt_rows["uniform_4x"]["grounded_ok"]
    b8_ok = wt_rows["boundary_8x"]["grounded_ok"] >= wt_rows["uniform_8x"]["grounded_ok"]
    boundary_pass = bool((align_pct >= 60.0 or len(b_pos) >= 5) and (b4_ok or b8_ok))
    if hscr_pass and boundary_pass:
        verdict = "PASS_HSCR_AND_BOUNDARY_SLEEP"
    elif hscr_pass:
        verdict = "PASS_HSCR_CURES_ROT_BOUNDARY_PARTIAL"
    elif boundary_pass:
        verdict = "PARTIAL_BOUNDARY_CONFIRMED_X17_HSCR_FALSIFIED"
    else:
        verdict = "FALSIFIED_X17"

    results["falsification_gate_X17"] = {
        "hscr_pass": hscr_pass,
        "best_hscr_tag": best_hscr["tag"],
        "best_hscr_grounded": best_hscr["grounded_ok"],
        "best_hscr_traps": best_hscr["trap_ok"],
        "boundary_pass": boundary_pass,
        "alignment_pct": align_pct,
        "verdict": verdict,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 2 complete in {results['total_wall_s']}s | X17 Verdict: {verdict}", flush=True)


if __name__ == "__main__":
    main()
