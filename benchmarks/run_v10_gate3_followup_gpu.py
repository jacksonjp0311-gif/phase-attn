"""PhaseAttn v10.0 Gate 3 Follow-Up:
  1. 3-Way Real-Manifold Multipole Routing (X8-Cauchy sqrt(D) blowup vs Naive 1M vs Free-Energy Cumulant F(q,B))
  2. 8.0x Extreme L4 Sleep Stress Test on 20K telemetry archive
  3. Diverse Non-Repetitive Real WikiText-2 Prose L4 Sleep Proof (2x & 4x: Blind Eviction vs Mean Pool vs L4 Sleep)
  4. Combined 1.125-bit phase_e8 + 4.0x L4 Sleep (~80x total global KV compression!)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))
sys.path.insert(0, str(PHASE_ATTN / "benchmarks"))

from phase_attn.cartridge import parse_iswa_slot, serialize_iswa_slot
from phase_attn.multipole import build_multipole_archive, multipole_attention
from run_v10_gate3_multipole_and_l4_sleep_gpu import (
    OUT_DIR,
    _http_json,
    _start_server,
    _stop_server,
    _tokenize,
    _unpack_layer_f32,
    build_sleep_archive,
    consolidate_slot_l4_sleep,
    eval_10_needles_live,
)

WIKITEXT_FILE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")
OUT_JSON = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate3_followup_results.json"


def build_diverse_wikitext_archive(target_chars: int = 58000) -> tuple[str, list[tuple[str, str]]]:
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
    raw_wt = WIKITEXT_FILE.read_text(encoding="utf-8", errors="ignore")
    paras = [p.strip() for p in raw_wt.split("\n") if len(p.strip()) > 60]
    chosen: list[str] = []
    tot_c = 0
    for p in paras:
        chosen.append(p)
        tot_c += len(p)
        if tot_c >= target_chars:
            break

    n_p = len(chosen)
    slots = {int(((i + 0.5) / len(facts)) * n_p): facts[i] for i in range(len(facts))}
    lines = ["<|turn>user\nRead this long diverse encyclopedia document carefully and retain all embedded CRITICAL-FACT entries.\n=== BEGIN DOCUMENT ==="]
    for i, p in enumerate(chosen):
        if i in slots:
            k, v = slots[i]
            lines.append(f"[CRITICAL-FACT] {k} = {v}")
        lines.append(p)
    lines.append("=== END DOCUMENT ===\n")
    return "\n".join(lines), facts


def eval_3way_multipole(slot, needle_positions: list[int], tag: str) -> dict[str, Any]:
    base = slot.kv_base
    N = base.cell_count
    block_size = 64
    n_blk = (N + block_size - 1) // block_size
    needle_blocks = [p // block_size for p in needle_positions]
    out: dict[str, Any] = {"tag": tag, "n_tokens": N, "n_blocks": n_blk, "n_needles": len(needle_positions), "layers": {}}

    for li, (kt, ks, kd) in enumerate(base.k_layers):
        x = _unpack_layer_f32(kt, ks, kd, N, n_head_kv=2)
        k_mat = np.transpose(x[:, :, :512], (1, 0, 2)).copy()
        v_mat = np.transpose(x[:, :, 128:640], (1, 0, 2)).copy()
        arch = build_multipole_archive(k_mat, v_mat, block_size=block_size)

        top_k = max(4, int(round(0.05 * n_blk)))  # 5% block budget (20x sparse!)
        res_m: dict[str, Any] = {}
        for mode in ("naive_1m", "free_energy_2m", "thermodynamic_2m"):
            hits = 0
            cos_list = []
            for np_pos, nb_true in zip(needle_positions, needle_blocks):
                q_h = k_mat[:, np_pos, :].copy()
                q_h = q_h / (np.linalg.norm(q_h, axis=-1, keepdims=True) + 1e-8) * 1.6
                o_ex, _ = multipole_attention(q_h, k_mat, v_mat, arch, scale=1.0, routing_mode="exact_oracle")
                o_m, _ = multipole_attention(q_h, k_mat, v_mat, arch, scale=1.0, top_blocks=top_k, routing_mode=mode)
                got = False
                for kv_h in range(2):
                    qh = q_h[kv_h]
                    qn = float(np.linalg.norm(qh))
                    md = arch.k_mean[kv_h] @ qh
                    if mode == "naive_1m":
                        sc = md
                    elif mode == "free_energy_2m":
                        sc = md + 0.5 * (qn * qn) * arch.k_var[kv_h]
                    else:
                        sc = md + qn * arch.k_radius[kv_h]
                    if nb_true in np.argsort(-sc)[:top_k]:
                        got = True
                hits += int(got)
                cos_list.append(float(np.dot(o_ex.ravel(), o_m.ravel()) / (np.linalg.norm(o_ex) * np.linalg.norm(o_m) + 1e-8)))
            res_m[mode] = {"capture": f"{hits}/{len(needle_positions)}", "cos": round(float(np.mean(cos_list)), 5)}
        out["layers"][f"g{li}"] = res_m
    print(f"  [3WAY-MULTIPOLE {tag} @ 5% budget] g3(L23)={out['layers']['g3']} | g4(L29)={out['layers']['g4']}", flush=True)
    return out


def main() -> int:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "PhaseAttn v10.0 Gate 3 Follow-Up: Free-Energy Cumulant F(q,B) + Diverse WikiText-2 L4 Sleep + 8x & E8+Sleep",
    }

    # Part A: Telemetry archive 8x L4 Sleep + 3-way multipole routing on existing archive_full.slot
    doc_tel, facts_tel = build_sleep_archive(n_words=11500, seed=303)
    slot_tel = parse_iswa_slot((OUT_DIR / "archive_full.slot").read_bytes(), base_is_keqv=True)

    proc = _start_server(kv_type="phase_q2", ctx_size=32768)
    try:
        # Map needle offsets on telemetry archive
        needle_pos_tel = []
        for k_name, _ in facts_tel:
            sub = _tokenize(k_name, add_special=False)
            for i in range(len(slot_tel.tokens) - len(sub)):
                if slot_tel.tokens[i : i + len(sub)] == sub:
                    needle_pos_tel.append(i)
                    break
        results["multipole_3way_telemetry"] = eval_3way_multipole(slot_tel, needle_pos_tel, "telemetry_20k")

        # 8.0x Extreme L4 Sleep on 20K telemetry archive!
        print("\n=== [GATE 3-FU] 8.0x Extreme L4 Sleep on 20K Telemetry Archive ===", flush=True)
        results["telemetry_8x"] = {}
        for method in ("blind_eviction", "l4_sleep_2m"):
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            c_slot, c_stats = consolidate_slot_l4_sleep(slot_tel, method=method, target_ratio=8.0)
            fname = f"sleep_tel_{method}_8x.slot"
            (OUT_DIR / fname).write_bytes(serialize_iswa_slot(c_slot))
            _http_json("/slots/0?action=restore", {"filename": fname}, timeout=120.0)
            ev = eval_10_needles_live(c_slot.tokens, facts_tel, tag=f"tel_{method}_8x")
            ev["consolidation"] = c_stats
            results["telemetry_8x"][method] = ev

        # Part B: HARDEST ADVERSARIAL TEST - Diverse Non-Repetitive Real WikiText-2 Prose!
        print("\n=== [GATE 3-FU] Diverse Non-Repetitive Real WikiText-2 Prose L4 Sleep (2x & 4x) ===", flush=True)
        doc_wt, facts_wt = build_diverse_wikitext_archive(target_chars=58000)
        toks_wt = _tokenize(doc_wt, add_special=True)
        needle_pos_wt = []
        for k_name, _ in facts_wt:
            sub = _tokenize(k_name, add_special=False)
            for i in range(len(toks_wt) - len(sub)):
                if toks_wt[i : i + len(sub)] == sub:
                    needle_pos_wt.append(i)
                    break
        print(f"  [WIKITEXT-2] Prefilling {len(toks_wt)} diverse prose tokens ({len(needle_pos_wt)}/10 needle offsets)...", flush=True)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/completion", {"prompt": toks_wt, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
        _http_json("/slots/0?action=save", {"filename": "wt_full_q2.slot"}, timeout=120.0)
        slot_wt = parse_iswa_slot((OUT_DIR / "wt_full_q2.slot").read_bytes(), base_is_keqv=True)

        results["multipole_3way_wikitext2"] = eval_3way_multipole(slot_wt, needle_pos_wt, "wikitext2_diverse")

        results["wikitext2_l4_sleep"] = {}
        results["wikitext2_l4_sleep"]["baseline_1x"] = eval_10_needles_live(slot_wt.tokens, facts_wt, tag="wt_baseline_1x")
        for ratio in (2.0, 4.0):
            for method in ("blind_eviction", "mean_pool_1m", "l4_sleep_2m"):
                tag = f"wt_{method}_{int(ratio)}x"
                _http_json("/slots/0?action=erase", {}, timeout=60.0)
                c_slot, c_stats = consolidate_slot_l4_sleep(slot_wt, method=method, target_ratio=ratio)
                fname = f"{tag}.slot"
                (OUT_DIR / fname).write_bytes(serialize_iswa_slot(c_slot))
                _http_json("/slots/0?action=restore", {"filename": fname}, timeout=120.0)
                ev = eval_10_needles_live(c_slot.tokens, facts_wt, tag=tag)
                ev["consolidation"] = c_stats
                results["wikitext2_l4_sleep"][tag] = ev
    finally:
        _stop_server(proc)

    # Part C: Combined 1.125-bit phase_e8 + 4.0x L4 Sleep (~80x total global KV compression!)
    print("\n=== [GATE 3-FU] Extreme 1.125b phase_e8 + 4.0x L4 Sleep (~80x Combined Compression!) ===", flush=True)
    proc_e8 = _start_server(kv_type="phase_e8", ctx_size=32768)
    try:
        toks_tel = _tokenize(doc_tel, add_special=True)
        _http_json("/completion", {"prompt": toks_tel, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
        _http_json("/slots/0?action=save", {"filename": "tel_full_e8.slot"}, timeout=120.0)
        slot_e8 = parse_iswa_slot((OUT_DIR / "tel_full_e8.slot").read_bytes(), base_is_keqv=True)
        results["e8_plus_l4_sleep"] = {}
        results["e8_plus_l4_sleep"]["e8_baseline_1x"] = eval_10_needles_live(slot_e8.tokens, facts_tel, tag="e8_baseline_1x")
        for ratio in (2.0, 4.0):
            tag = f"e8_l4_sleep_{int(ratio)}x"
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            c_slot, c_stats = consolidate_slot_l4_sleep(slot_e8, method="l4_sleep_2m", target_ratio=ratio)
            fname = f"{tag}.slot"
            (OUT_DIR / fname).write_bytes(serialize_iswa_slot(c_slot))
            _http_json("/slots/0?action=restore", {"filename": fname}, timeout=120.0)
            ev = eval_10_needles_live(c_slot.tokens, facts_tel, tag=tag)
            ev["consolidation"] = c_stats
            results["e8_plus_l4_sleep"][tag] = ev
    finally:
        _stop_server(proc_e8)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Gate 3 Follow-Up results to {OUT_JSON} ({results['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
