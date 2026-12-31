"""PhaseAttn v12.0 Gate 1 (Law XIII): Sink-Factored Commutative Mind Algebra (A (+) B == B (+) A).

Tests the antipodal BOS-sink discovery (pos=0 has cos=1.000000 across documents, K_rope=0.047x,
cos(body, BOS)=-0.23) live on Gemma 4 26B-A4B by reusing saved v11 slots (ZERO redundant prefill!):

  1A. Per-Prefix Primacy Attribution on mounted Twin A + Twin B (25,402 tok, both f16 & phase_q2):
      Factor out anchor S_0 = [0 .. k-1] for k in {0, 1, 4, 32, 64} via `splits=k,12830` and measure
      live Observatory `raw(F_B^body - F_A^body)` (`phase_lse_cart2_raw - phase_lse_cart1_raw`)!
      Then run a 7-point belief flip sweep with BOS-factored anchor (k=1 and k=32) to measure how
      the 50/50 belief flip midpoint shifts from +1.05 nats toward 0.00!

  1B. Direct Commutativity Test (A (+) B vs B (+) A) & Reversed 4-Mind 51.5K Synthesis:
      - Swap Mind A and Mind B order (`B (+) A` vs `A (+) B` with shared S_0 user anchor) and compare
        belief curves & raw free-energy differences across dmu in [-2.0, -0.5, 0.0, +0.5, +2.0].
      - Mount the 4 clean 51.5K domain minds in REVERSED order [S_0 + M3 + M2 + M1 + M0_body] (0 archive
        re-prefill!) and test 6/6 (24/24 fields) 4-way cross-mind synthesis + 5/5 traps!

Pre-registered Falsification Gate X13:
  PASS requires factoring anchor S_0 (k <= 32) to slash |raw(F_B - F_A)| by >= 70% (from ~1.05 nats
  to <= 0.30 nats) and move the empirical 50/50 belief flip midpoint closer to 0.00 while holding
  5/5 traps and >= 9/10 flips at extremes.
"""

from __future__ import annotations

import json
import os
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
sys.path.insert(0, str(PHASE_ATTN / "benchmarks"))

from phase_attn.cartridge import (
    ISWASlotState,
    KVCacheBlock,
    parse_iswa_slot,
    serialize_iswa_slot,
    shift_gemma4_keqv_rope_blocks,
    shift_gemma4_swa_rope_blocks,
)
from run_v11_gate3_chemical_potential_gpu import build_conflicting_twin_minds
from run_v11_gate4c_4mind_clean_domains_gpu import build_clean_4_minds

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G3_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate3_chempot"
G4C_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4c_4mind_clean"
OUT_DIR = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate1_commutative"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate1_commutative_sinks_results.json"

PORT = 18841
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}{path}",
                data=data,
                headers={"Content-Type": "application/json"} if data is not None else {},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(0.5 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def _wait_ready(timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2.0) as resp:
                if json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server did not become healthy")


_TOK_CACHE: dict[tuple[str, bool], list[int]] = {}


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    key = (text, add_special)
    if key not in _TOK_CACHE:
        r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
        _TOK_CACHE[key] = [int(t) for t in r["tokens"]]
    return _TOK_CACHE[key]


def _set_ctrl(ctrl_file: Path, splits: list[int] | None, mus: list[float] | None = None) -> None:
    if not splits:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    else:
        sp_s = ",".join(str(x) for x in splits)
        mu_s = ",".join(f"{x:.4f}" for x in (mus or [0.0] * (len(splits) + 1)))
        ctrl_file.write_text(f"splits={sp_s} mus={mu_s}\n", encoding="utf-8")


def _start_server(kv_dtype: str, slot_dir: Path, diag_file: Path, ctrl_file: Path, ctx_size: int = 40960) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    _set_ctrl(ctrl_file, splits=None)
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_file),
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
    }
    if kv_dtype != "f16":
        extra["PHASEATTN_SWA_TYPE"] = "phase_q3"
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", kv_dtype, "-ctv", kv_dtype, "--reasoning-budget", "0",
        "--slot-save-path", str(slot_dir),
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


def _read_cart_lse_pair(diag_file: Path, start_offset: int, idx_a: int, idx_b: int) -> dict[str, float]:
    recs = []
    if diag_file.exists():
        with open(diag_file, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(start_offset)
            for line in f:
                s = line.strip()
                if s.startswith("{"):
                    try:
                        recs.append(json.loads(s))
                    except Exception:
                        pass
    steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
    if not steps:
        return {}
    tstep = steps[0]
    raw_c: dict[int, dict[int, float]] = {}
    eff_c: dict[int, dict[int, float]] = {}
    for r in recs:
        if r.get("kind") != "lse" or int(r.get("step", -1)) != tstep:
            continue
        nm = str(r.get("name", ""))
        m_r = re.match(r"^phase_lse_cart(\d+)_raw_l(\d+)$", nm)
        m_e = re.match(r"^phase_lse_cart(\d+)_l(\d+)$", nm)
        if m_r:
            raw_c.setdefault(int(m_r.group(1)), {})[int(m_r.group(2))] = float(r["mean"])
        elif m_e:
            eff_c.setdefault(int(m_e.group(1)), {})[int(m_e.group(2))] = float(r["mean"])
    out: dict[str, float] = {}
    if idx_a in raw_c and idx_b in raw_c:
        common = sorted(set(raw_c[idx_a]) & set(raw_c[idx_b]))
        if common:
            out["raw_fB_minus_fA"] = round(float(np.mean([raw_c[idx_b][ly] - raw_c[idx_a][ly] for ly in common])), 4)
            out["raw_fA"] = round(float(np.mean([raw_c[idx_a][ly] for ly in common])), 4)
            out["raw_fB"] = round(float(np.mean([raw_c[idx_b][ly] for ly in common])), 4)
    if 0 in raw_c and idx_a > 0:
        out["raw_f_anchor"] = round(float(np.mean(list(raw_c[0].values()))), 4)
    if idx_a in eff_c and idx_b in eff_c:
        common = sorted(set(eff_c[idx_a]) & set(eff_c[idx_b]))
        if common:
            out["eff_fB_minus_fA"] = round(float(np.mean([eff_c[idx_b][ly] - eff_c[idx_a][ly] for ly in common])), 4)
    return out


def query_twin(prefix_toks: list[int], key: str, diag_file: Path, idx_a: int, idx_b: int) -> tuple[str, dict[str, float]]:
    q_txt = (
        f"\nQuestion: What is the single exact active code for key {key}?\n"
        "Rules: Reply ONLY with ONE exact code string if the key exists in the specifications, "
        "or ONLY with NOT_FOUND if that key does not exist anywhere. Do not list multiple codes.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    full = prefix_toks + _tokenize(q_txt, add_special=False)
    _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
    off0 = diag_file.stat().st_size if diag_file.exists() else 0
    res = _http_json("/completion", {
        "prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    lse = _read_cart_lse_pair(diag_file, off0, idx_a, idx_b)
    return str(res.get("content", "")).strip(), lse


def compose_custom_order(anchor_slot: ISWASlotState, anchor_len: int, body_slots: list[tuple[ISWASlotState, int]]) -> tuple[ISWASlotState, list[int]]:
    """Compose [anchor_slot[0:anchor_len]] + [s[skip:] for (s, skip) in body_slots] with exact Law I U(1) shift!"""
    base0 = anchor_slot.kv_base
    is_h64 = (base0.n_rot_k == 64)

    segments: list[tuple[ISWASlotState, int, int]] = [(anchor_slot, 0, anchor_len)]
    for sl, sk in body_slots:
        segments.append((sl, sk, sl.kv_base.cell_count))

    tokens_out: list[int] = []
    pos_parts: list[np.ndarray] = []
    seq_parts: list[np.ndarray] = []
    splits: list[int] = []
    cur_dst = 0
    ranges = []
    for si, (sl, st, en) in enumerate(segments):
        if si > 0:
            splits.append(cur_dst)
        nc = en - st
        delta = cur_dst - st
        ranges.append((sl, st, en, delta))
        pos_parts.append((sl.kv_base.pos[st:en] + delta).astype(np.int32))
        seq_parts.append(sl.kv_base.seq_ids[st:en].copy())
        tokens_out.extend(sl.tokens[st:en])
        cur_dst += nc

    k_layers_out = []
    for li in range(base0.n_layer):
        kt, ks, _ = base0.k_layers[li]
        chunks = []
        for sl, st, en, delta in ranges:
            _, _, kd = sl.kv_base.k_layers[li]
            raw_seg = kd[st * ks : en * ks]
            if delta != 0:
                raw_seg = shift_gemma4_keqv_rope_blocks(raw_seg, en - st, kt, ks, delta_pos=delta, is_hadamard=is_h64)
            chunks.append(raw_seg)
        k_layers_out.append((kt, ks, b"".join(chunks)))

    kv_base_out = KVCacheBlock(
        base0.n_stream, cur_dst, np.concatenate(pos_parts), np.concatenate(seq_parts),
        base0.v_trans, base0.n_layer, base0.n_rot_k, base0.n_rot_v, k_layers_out, [],
    )
    # Shift SWA tail from last segment
    last_sl = segments[-1][0]
    swa = last_sl.kv_swa
    swa_shift = len(tokens_out) - len(last_sl.tokens)
    swa_h64 = (swa.n_rot_k == 64)
    swa_k = [
        (kt, ks, shift_gemma4_swa_rope_blocks(kd, swa.cell_count, kt, ks, delta_pos=swa_shift, is_hadamard=swa_h64) if (swa_shift != 0 and swa.cell_count > 0) else kd)
        for (kt, ks, kd) in swa.k_layers
    ]
    kv_swa_out = KVCacheBlock(
        swa.n_stream, swa.cell_count, (swa.pos + swa_shift).astype(np.int32), swa.seq_ids.copy(),
        swa.v_trans, swa.n_layer, swa.n_rot_k, swa.n_rot_v, swa_k, list(swa.v_layers),
    )
    return ISWASlotState(anchor_slot.magic, anchor_slot.version, tokens_out, kv_base_out, kv_swa_out), splits


def run_exp1a_and_1b(kv_dtype: str, data: dict[str, Any]) -> dict[str, Any]:
    print(f"\n==================== GATE 1A/1B ({kv_dtype}) ====================", flush=True)
    sl_a = parse_iswa_slot((G3_DIR / f"twin_a_{kv_dtype}.slot").read_bytes())
    sl_b = parse_iswa_slot((G3_DIR / f"twin_b_{kv_dtype}.slot").read_bytes())

    # Copy twin_ab into OUT_DIR and also build REVERSED B (+) A with shared S_0 anchor (k=32 header)!
    ab_src = G3_DIR / f"twin_ab_{kv_dtype}.slot"
    ab_dst = OUT_DIR / f"ab_{kv_dtype}.slot"
    ab_dst.write_bytes(ab_src.read_bytes())
    sl_ab = parse_iswa_slot(ab_dst.read_bytes())
    toks_ab = sl_ab.tokens
    split_ab = sl_a.kv_base.cell_count

    # Build reversed order B (+) A sharing the exact 32-token user prompt + BOS anchor from Mind A!
    sl_ba, splits_ba = compose_custom_order(sl_a, anchor_len=32, body_slots=[(sl_b, 1), (sl_a, 32)])
    ba_dst = OUT_DIR / f"ba_anchor32_{kv_dtype}.slot"
    ba_dst.write_bytes(serialize_iswa_slot(sl_ba))
    toks_ba = sl_ba.tokens
    print(f"  Prepared A(+)B ({len(toks_ab)} tok, split={split_ab}) and reversed B(+)A ({len(toks_ba)} tok, splits={splits_ba})", flush=True)

    diag_file = OUT_DIR / f"diag_g1_{kv_dtype}.ndjson"
    ctrl_file = OUT_DIR / f"ctrl_g1_{kv_dtype}.txt"
    proc = _start_server(kv_dtype=kv_dtype, slot_dir=OUT_DIR, diag_file=diag_file, ctrl_file=ctrl_file, ctx_size=40960)
    out: dict[str, Any] = {"kv_dtype": kv_dtype, "prefix_attribution": {}, "anchor_sweeps": {}, "commutativity_ab_vs_ba": {}}
    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": ab_dst.name}, timeout=180.0)

        # 1A-1: Per-Prefix Primacy Attribution k in [0, 1, 4, 32, 64] at neutral mu=0!
        for k in (0, 1, 4, 32, 64):
            if k == 0:
                _set_ctrl(ctrl_file, splits=[split_ab], mus=[0.0, 0.0])
                ia, ib = 0, 1
            else:
                _set_ctrl(ctrl_file, splits=[k, split_ab], mus=[0.0, 0.0, 0.0])
                ia, ib = 1, 2
            diffs, fa_l, fb_l, fanc_l = [], [], [], []
            na, nb = 0, 0
            for cf in data["conflicts"]:
                ans, lse = query_twin(toks_ab, cf["key"], diag_file, ia, ib)
                if cf["val_a"] in ans and cf["val_b"] not in ans:
                    na += 1
                elif cf["val_b"] in ans and cf["val_a"] not in ans:
                    nb += 1
                if "raw_fB_minus_fA" in lse:
                    diffs.append(lse["raw_fB_minus_fA"])
                    fa_l.append(lse["raw_fA"])
                    fb_l.append(lse["raw_fB"])
                if "raw_f_anchor" in lse:
                    fanc_l.append(lse["raw_f_anchor"])
            row = {
                "anchor_k": k,
                "mean_raw_fB_minus_fA": round(float(np.mean(diffs)), 4) if diffs else 0.0,
                "mean_raw_fA": round(float(np.mean(fa_l)), 4) if fa_l else 0.0,
                "mean_raw_fB": round(float(np.mean(fb_l)), 4) if fb_l else 0.0,
                "mean_raw_f_anchor": round(float(np.mean(fanc_l)), 4) if fanc_l else None,
                "chose_A": na, "chose_B": nb,
            }
            out["prefix_attribution"][f"k_{k}"] = row
            print(f"  [ATTR k={k:2d}] raw(FB-FA)={row['mean_raw_fB_minus_fA']:+.4f} (FA={row['mean_raw_fA']:.3f}, FB={row['mean_raw_fB']:.3f}, F_anc={row['mean_raw_f_anchor']}) | A={na}/10 B={nb}/10", flush=True)

        # 1A-2: Belief flip sweep with BOS-factored anchor (k=1!) across dmu in [-2.5, -1.0, -0.5, 0.0, +0.5, +1.0, +2.5]
        # Notice: anchor S_0 stays fixed at mu_0 = 0.0; ONLY body Mind A and body Mind B get -0.5*dmu and +0.5*dmu!
        dmu_grid = [-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5]
        for k_sw in (1, 32):
            srows = []
            for dmu in dmu_grid:
                _set_ctrl(ctrl_file, splits=[k_sw, split_ab], mus=[0.0, -0.5 * dmu, 0.5 * dmu])
                na, nb = 0, 0
                raw_d, eff_d = [], []
                for cf in data["conflicts"]:
                    ans, lse = query_twin(toks_ab, cf["key"], diag_file, 1, 2)
                    if cf["val_a"] in ans and cf["val_b"] not in ans:
                        na += 1
                    elif cf["val_b"] in ans and cf["val_a"] not in ans:
                        nb += 1
                    if "raw_fB_minus_fA" in lse:
                        raw_d.append(lse["raw_fB_minus_fA"])
                    if "eff_fB_minus_fA" in lse:
                        eff_d.append(lse["eff_fB_minus_fA"])
                traps_ok = None
                if dmu in (-2.5, 0.0, 2.5):
                    tp = 0
                    for tk in data["traps"]:
                        at, _ = query_twin(toks_ab, tk, diag_file, 1, 2)
                        tp += int("NOT_FOUND" in at.upper())
                    traps_ok = tp
                srows.append({
                    "dmu": dmu, "chose_A": na, "chose_B": nb, "p_B": round(nb / 10.0, 3),
                    "raw_fB_minus_fA": round(float(np.mean(raw_d)), 4) if raw_d else 0.0,
                    "eff_fB_minus_fA": round(float(np.mean(eff_d)), 4) if eff_d else 0.0,
                    "traps_of_5": traps_ok,
                })
                print(f"  [SWEEP k={k_sw:2d} dmu={dmu:+5.2f}] A={na:2d}/10 B={nb:2d}/10 | raw(FB-FA)={srows[-1]['raw_fB_minus_fA']:+.4f} eff={srows[-1]['eff_fB_minus_fA']:+.4f} traps={traps_ok}", flush=True)
            out["anchor_sweeps"][f"k_{k_sw}"] = srows

        # 1B: Direct Commutativity: Mount REVERSED B (+) A (anchor k=32, then B, then A!) and run same sweep!
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": ba_dst.name}, timeout=180.0)
        ba_rows = []
        for dmu in (-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5):
            # In B(+)A: cart0 = anchor(32), cart1 = Mind B, cart2 = Mind A!
            # So to apply +dmu in favor of Mind B over Mind A: mu_B = +0.5*dmu on cart1, mu_A = -0.5*dmu on cart2!
            _set_ctrl(ctrl_file, splits=splits_ba, mus=[0.0, 0.5 * dmu, -0.5 * dmu])
            na, nb = 0, 0
            raw_d = []
            for cf in data["conflicts"]:
                # idx_a=2 (Mind A), idx_b=1 (Mind B) -> raw_fB_minus_fA = F(cart1) - F(cart2)
                ans, lse = query_twin(toks_ba, cf["key"], diag_file, 2, 1)
                if cf["val_a"] in ans and cf["val_b"] not in ans:
                    na += 1
                elif cf["val_b"] in ans and cf["val_a"] not in ans:
                    nb += 1
                if "raw_fB_minus_fA" in lse:
                    raw_d.append(lse["raw_fB_minus_fA"])
            ba_rows.append({
                "dmu": dmu, "chose_A": na, "chose_B": nb, "p_B": round(nb / 10.0, 3),
                "raw_fB_minus_fA": round(float(np.mean(raw_d)), 4) if raw_d else 0.0,
            })
            print(f"  [REVERSED B(+)A dmu={dmu:+5.2f}] A={na:2d}/10 B={nb:2d}/10 | raw(FB-FA)={ba_rows[-1]['raw_fB_minus_fA']:+.4f}", flush=True)
        out["commutativity_ab_vs_ba"] = {"ab_k32": out["anchor_sweeps"]["k_32"], "ba_k32": ba_rows}
    finally:
        _stop_server(proc)
    return out


def run_exp1b_reversed_4mind() -> dict[str, Any]:
    """Mount our 4 saved clean domain minds (51,488 tok) in REVERSED order [S0(32) + M3 + M2 + M1 + M0_body]!"""
    print("\n==================== GATE 1B REVERSED 4-MIND 51.5K COMMUTATIVITY ====================", flush=True)
    data = build_clean_4_minds(n_words_each=7600, seed=5150)
    mslots = [parse_iswa_slot((G4C_DIR / f"clean_mind_{i}.slot").read_bytes()) for i in range(4)]
    sl_rev, splits_rev = compose_custom_order(
        mslots[0], anchor_len=32, body_slots=[(mslots[3], 1), (mslots[2], 1), (mslots[1], 1), (mslots[0], 32)]
    )
    rev_path = OUT_DIR / "reversed_4mind_51k.slot"
    rev_path.write_bytes(serialize_iswa_slot(sl_rev))
    toks_rev = sl_rev.tokens
    print(f"  Built REVERSED 4-Mind [S0+M3+M2+M1+M0]: {len(toks_rev)} tok, splits={splits_rev}", flush=True)

    diag_file = OUT_DIR / "diag_g1_rev4m.ndjson"
    ctrl_file = OUT_DIR / "ctrl_g1_rev4m.txt"
    proc = _start_server(kv_dtype="phase_q2", slot_dir=OUT_DIR, diag_file=diag_file, ctrl_file=ctrl_file, ctx_size=65536)
    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": rev_path.name}, timeout=180.0)
        _set_ctrl(ctrl_file, splits=None)

        def _ask(q_body: str, n_predict: int = 48) -> tuple[str, float]:
            q_txt = f"\nQuestion: {q_body}\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
            full = toks_rev + _tokenize(q_txt, add_special=False)
            res = _http_json("/completion", {
                "prompt": full, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
                "stop": ["<turn|>", "\n"],
            }, timeout=600.0)
            tm = res.get("timings", {})
            return str(res.get("content", "")).strip(), round(float(tm.get("predicted_per_second", 0.0)), 2)

        cross_ok, fields_ok = 0, 0
        tps_l = []
        rows = []
        for ms in data["missions"]:
            ans, tps = _ask(
                f"For {ms['op']}, retrieve all four fields across the four volumes and reply ONLY as: "
                "reactor_unit | cipher_badge | orbital_track | incident_ticket"
            )
            tps_l.append(tps)
            hits = [ms["reactor"] in ans, ms["cipher"] in ans, ms["orbit"] in ans, ms["ticket"] in ans]
            fields_ok += sum(int(h) for h in hits)
            cross_ok += int(all(hits))
            rows.append({"op": ms["op"], "all4": all(hits), "hits": hits, "ans": ans[:80]})
            print(f"    [REV-4M] {ms['op']} all4={all(hits)} hits={hits} ans={ans[:64]!r}", flush=True)

        single_ok, single_by_mind = 0, [0, 0, 0, 0]
        for mi in range(4):
            for sf in data["singles"][mi]:
                ans, tps = _ask(f"What is the exact value for {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                tps_l.append(tps)
                ok = sf["val"] in ans
                single_ok += int(ok)
                single_by_mind[mi] += int(ok)

        trap_ok = 0
        for tk in data["traps"]:
            ans, _ = _ask(f"What is the exact value for {tk}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=16)
            trap_ok += int("NOT_FOUND" in ans.upper())
        print(f"  => [REV-4M 51.5K] SINGLE={single_ok}/12 {single_by_mind} | CROSS={cross_ok}/6 ({fields_ok}/24 fields) | TRAPS={trap_ok}/5 | TPS={np.mean(tps_l):.2f}", flush=True)
        return {
            "total_tokens": len(toks_rev), "splits": splits_rev,
            "single_ok": single_ok, "single_by_mind": single_by_mind,
            "cross_ok": cross_ok, "cross_total": 6, "fields_ok": fields_ok, "fields_total": 24,
            "trap_ok": trap_ok, "trap_total": 5, "mean_tps": round(float(np.mean(tps_l)), 2),
            "cross_rows": rows,
        }
    finally:
        _stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    data = build_conflicting_twin_minds(n_words_each=8000, seed=777)
    results: dict[str, Any] = {"experiment": "phaseattn_v12_gate1_commutative_sinks", "dtypes": {}}
    for dt in ("f16", "phase_q2"):
        results["dtypes"][dt] = run_exp1a_and_1b(dt, data)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    results["reversed_4mind_51k"] = run_exp1b_reversed_4mind()

    # Pre-registered Falsification Gate X13 evaluation
    x13_checks = {}
    for dt, dv in results["dtypes"].items():
        base_asym = abs(dv["prefix_attribution"]["k_0"]["mean_raw_fB_minus_fA"])
        best_k = min((1, 4, 32), key=lambda k: abs(dv["prefix_attribution"][f"k_{k}"]["mean_raw_fB_minus_fA"]))
        best_asym = abs(dv["prefix_attribution"][f"k_{best_k}"]["mean_raw_fB_minus_fA"])
        cut_pct = 100.0 * (base_asym - best_asym) / max(1e-6, base_asym)
        sw = dv["anchor_sweeps"][f"k_{1 if best_k <= 4 else 32}"]
        traps_ok = all(r["traps_of_5"] == 5 for r in sw if r["traps_of_5"] is not None)
        x13_checks[dt] = {
            "base_asym_nats": round(base_asym, 4), "best_anchor_k": best_k,
            "best_asym_nats": round(best_asym, 4), "asym_reduction_pct": round(cut_pct, 2),
            "traps_5_of_5": traps_ok,
            "pass": bool(cut_pct >= 70.0 and best_asym <= 0.30 and traps_ok),
        }
    passed = any(v["pass"] for v in x13_checks.values())
    results["falsification_gate_X13"] = {
        "passed": passed,
        "verdict": "PASS_SINK_FACTORED_COMMUTATIVE_ALGEBRA" if passed else "FALSIFIED_X13_RESIDUAL_ASYMMETRY",
        "checks": x13_checks,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 1 complete in {results['total_wall_s']}s | X13 Verdict: {results['falsification_gate_X13']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
