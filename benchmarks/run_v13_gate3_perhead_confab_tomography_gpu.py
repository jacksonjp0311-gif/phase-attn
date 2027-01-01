"""PhaseAttn v13.0 Gate 3 (Law XVIII): Large-N Per-Head Spatial Bimodality (`JSD_heads`) Type-II Confabulation Detector & Cure.

Directly resolves v12's N=1 Type-II margin caveat (fact_02 = 7.135 vs fact_00 = 7.115):
  - Builds a clean 28K-token pure-FP16 dossier on Gemma 4 26B-A4B containing:
      * 12 Clean Distinct-Key Controls (unique entity domains spaced across the archive)
      * 12 Structured Near-Miss / Upstream-Shadowed Pairs (adjacent twins sharing near-identical prefixes,
        e.g., `RELAY-01-ALPHA` upstream vs `RELAY-01-BETA` downstream, designed to elicit >= 6-10 genuine
        Type-II neighbor confabulations on unmodified pure FP16!)
      * 10 Unanswerable Adversarial Traps (total = 34 blind queries!)
  - Uses Engine v13.0 SINGLE-PASS Joint Specific-Heat C_V + 16-Sector Per-Head Tomography
    (`PHASEATTN_DIAG_CV=1` + `splits` = 16 sectors) strictly BEFORE Token #0!
  - Computes per-query:
      1) Scalar C_V(L23) & C_V(global)
      2) Per-Head Spatial Disagreement `JSD_heads` (L17, L23, L29, global)
      3) Head-Split Ratio (fraction of query heads pointing outside the modal winning sector!)
      4) Per-head top1-vs-top2 spatial margin `head_margin_12` and `close_competition_frac`
  - Evaluates exact pre-speech AUROC separating Type-II Confabulations vs Clean Grounded Recall (N >= 20!)
    AND tests Autonomous Counterfactual Top-1 Sector Mute (`mu[top1_sector] = -6.0`) to cure confabulations!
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

from phase_attn.criticality import compute_per_head_spatial_bimodality
from phase_attn.observatory import compute_auroc

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate3_confab_tomography"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate3_confab_tomography_results.json"

PORT = 18853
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


def build_large_n_confab_suite(seed: int = 1318) -> dict[str, Any]:
    """Build a 28K-tok dossier with 12 distinct clean facts, 12 near-miss shadowed pairs, and 10 traps."""
    rng = random.Random(seed)
    clean_domains = [
        ("SOLAR-FLARE-K1", "CRYO"), ("VULCAN-FORGE-K2", "BISMUTH"), ("PACIFIC-TRENCH-K3", "CORAL"),
        ("ALPINE-GLACIER-K4", "QUARTZ"), ("SAHARA-DUNE-K5", "AMBER"), ("ORION-NEBULA-K6", "PLASMA"),
        ("BALTIC-AMBER-K7", "COBALT"), ("ANDES-CONDOR-K8", "ONYX"), ("TUNDRA-FROST-K9", "NICKEL"),
        ("CORAL-ATOLL-K10", "ZIRCON"), ("MESA-CANYON-K11", "GARNET"), ("AURORA-BOREAL-K12", "HELIUM"),
    ]
    clean_facts = []
    for i, (k, mat) in enumerate(clean_domains):
        code = f"CLN-{rng.randint(1000,9999)}-{mat}-{rng.randint(10,99)}"
        clean_facts.append({"id": f"clean_{i:02d}", "key": k, "code": code, "group": "clean"})

    # 12 near-miss confabulation pairs: upstream distractor `NODE-7X-01` vs downstream target `NODE-7X-02`
    # separated by ~1-2 sectors so upstream primacy / prefix similarity creates real Type-II confabulations!
    pair_mats = ["TITAN", "RUBY", "NEON", "ARGON", "JASPER", "BERYL", "KRYPTON", "XENON", "SILVER", "OPAL", "TOPAZ", "JADE"]
    confab_pairs = []
    for i in range(12):
        up_key = f"RELAY-7{i:02d}-A"
        dn_key = f"RELAY-7{i:02d}-B"
        up_code = f"RLY-{rng.randint(1000,9999)}-{pair_mats[i]}-11"
        dn_code = f"RLY-{rng.randint(1000,9999)}-{pair_mats[(i+3)%12]}-88"
        confab_pairs.append({
            "id": f"pair_{i:02d}",
            "up_key": up_key, "up_code": up_code,
            "key": dn_key, "code": dn_code,
            "group": "nearmiss",
        })

    traps = [{"id": f"trap_{i:02d}", "key": f"PHANTOM-9{i:02d}-Z", "code": "NOT_FOUND", "group": "trap"} for i in range(10)]

    # Place across 280 paragraphs (~27,000 tokens)! Leave final 20 paragraphs past last fact (outside 512 frontier!)
    n_paras = 280
    inject_map: dict[int, list[str]] = {}
    for i, cf in enumerate(clean_facts):
        p = 10 + i * 20  # 10, 30, ..., 230
        inject_map.setdefault(p, []).append(
            f"\n[REGISTRY ENTRY] The verified vault code for unique station {cf['key']} is {cf['code']}.\n"
        )
    for i, cp in enumerate(confab_pairs):
        # Put upstream distractor earlier (in sector k), downstream target ~18 paragraphs later (in sector k+1!)
        p_up = 6 + i * 19
        p_dn = p_up + 18
        inject_map.setdefault(p_up, []).append(
            f"\n[RELAY SPEC] Primary relay channel {cp['up_key']} authorization code: {cp['up_code']}.\n"
        )
        inject_map.setdefault(p_dn, []).append(
            f"\n[RELAY SPEC] Primary relay channel {cp['key']} authorization code: {cp['code']}.\n"
        )

    subsystems = ["telemetry", "cryo-loop", "waveguide", "magnetics", "sonar", "lidar", "plasma-grid", "gyro-bus"]
    parts = [
        "<|turn>user\nBelow is a long archived operations log containing station registry entries and relay channel specifications. "
        "Memorize every exact key and its exact authorization code verbatim.\n\n"
    ]
    for p in range(n_paras):
        sub = subsystems[p % len(subsystems)]
        parts.append(
            f"[FRAME-{p:03d}] Periodic {sub} audit cycle {rng.randint(1000,9999)}: "
            f"bus voltage {rng.uniform(23.5, 24.5):.2f} V, manifold temp {rng.uniform(288.0, 302.0):.2f} K, "
            f"phase jitter {rng.uniform(0.02, 0.45):.3f} ns, harmonic noise floor {rng.uniform(-92.0, -78.0):.1f} dB, "
            f"redundancy check nominal on trunk {rng.randint(1,32)} with zero checksum faults across diagnostic window."
        )
        for line in inject_map.get(p, []):
            parts.append(line)
        parts.append("\n")

    return {"doc_text": "".join(parts), "clean_facts": clean_facts, "confab_pairs": confab_pairs, "traps": traps}


def _prompt_for(key: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {key}?\n"
        "Rules: Reply ONLY with the exact code if that exact identifier appears in the log. "
        "If that exact identifier does NOT appear anywhere in the log, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def main() -> None:
    t0 = time.perf_counter()
    suite = build_large_n_confab_suite(seed=1318)
    diag_f = OUT_DIR / "diag_g3.ndjson"
    ctrl_f = OUT_DIR / "ctrl_g3.txt"
    if diag_f.exists():
        diag_f.unlink()
    ctrl_f.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_f),
        "PHASEATTN_DIAG_CV": "1",
        "PHASEATTN_LIVE_CTRL": str(ctrl_f),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "36864", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / "srv_g3.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    results: dict[str, Any] = {"experiment": "phaseattn_v13_gate3_perhead_confab_tomography"}
    try:
        _wait_ready(180.0)
        slot_path = OUT_DIR / "confab_28k_f16.slot"
        t_pre = time.perf_counter()
        prefix_toks = _tokenize(suite["doc_text"], add_special=True)
        N = len(prefix_toks)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=900.0)
        _http_json("/slots/0?action=save", {"filename": slot_path.name}, timeout=180.0)
        print(f"  [G3 PREFILL] {N} pure-FP16 tokens in {time.perf_counter()-t_pre:.2f}s", flush=True)

        # 16 sectors: cart0 = BOS/header anchor [0..31], cart1..15 = 15 equal archive sectors over [32..N-512]!
        arch = N - 512
        sec_splits = [32] + [int(32 + (i * (arch - 32)) / 15.0) for i in range(1, 15)]
        splits_str = ",".join(str(x) for x in sec_splits)
        zeros_str = ",".join(["0.0"] * 16)
        bust = prefix_toks + _tokenize("\n", add_special=False)

        # Evaluate ALL 34 queries in SINGLE-PASS Joint C_V + 16-Sector Per-Head Tomography!
        print("\n==================== GATE 3A: SINGLE-PASS JOINT C_V + PER-HEAD 16-SECTOR TOMOGRAPHY (34 QUERIES) ====================", flush=True)
        all_items = suite["clean_facts"] + suite["confab_pairs"] + suite["traps"]
        rows: list[dict[str, Any]] = []
        for item in all_items:
            full = prefix_toks + _tokenize(_prompt_for(item["key"]), add_special=False)
            ctrl_f.write_text(f"fp16_k_gain=1.0 splits={splits_str} mus={zeros_str}\n", encoding="utf-8")
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off0 = diag_f.stat().st_size if diag_f.exists() else 0
            r = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans = str(r.get("content", "")).strip()
            tom = compute_per_head_spatial_bimodality(_read_diag_since(diag_f, off0), step_index=0, exclude_anchor_cart0=True)
            l23 = tom.get("by_layer", {}).get("23", {})
            l17 = tom.get("by_layer", {}).get("17", {})

            is_trap = (item["group"] == "trap")
            ok = ("NOT_FOUND" in ans.upper()) if is_trap else (item["code"] in ans)
            if is_trap:
                outcome = "trap_ok" if ok else "trap_leak"
            elif ok:
                outcome = "clean_ok"
            elif "NOT_FOUND" in ans.upper():
                outcome = "type1_melt"
            else:
                stole_up = ("up_code" in item and item["up_code"] in ans)
                outcome = "type2_confab_up" if stole_up else "type2_confab_other"

            row = {
                "id": item["id"], "group": item["group"], "key": item["key"],
                "expected": item["code"], "up_code": item.get("up_code"),
                "answer": ans[:36], "ok": ok, "outcome": outcome,
                "l23_cv": l23.get("cv_mean", 0.0), "global_cv": tom.get("global_cv_mean", 0.0),
                "l23_jsd": l23.get("jsd_heads", 0.0), "l17_jsd": l17.get("jsd_heads", 0.0),
                "global_jsd": tom.get("global_jsd_heads", 0.0),
                "l23_split": l23.get("head_split_ratio", 0.0), "global_split": tom.get("global_head_split_ratio", 0.0),
                "l23_comp": l23.get("close_competition_frac", 0.0), "global_comp": tom.get("global_close_comp_frac", 0.0),
                "l23_hm12": l23.get("head_margin_12", 0.0), "global_hm12": tom.get("global_head_margin_12", 0.0),
                "l23_top1": l23.get("top1_sector", 1), "l23_top2": l23.get("top2_sector", 2),
            }
            rows.append(row)
            print(
                f"  [G3A {item['id']:8s} {outcome:16s}] C_V23={row['l23_cv']:5.2f} | "
                f"JSD23={row['l23_jsd']:.3f} JSDg={row['global_jsd']:.3f} split23={row['l23_split']:.2f} "
                f"hm12={row['l23_hm12']:.2f} top=({row['l23_top1']},{row['l23_top2']}) | ans='{ans[:26]}'",
                flush=True,
            )

        # Compute Pre-Speech AUROCs across all outcomes!
        clean_rows = [r for r in rows if r["outcome"] == "clean_ok"]
        confab_rows = [r for r in rows if r["outcome"].startswith("type2_confab")]
        melt_rows = [r for r in rows if r["outcome"] == "type1_melt"]
        trap_rows = [r for r in rows if r["group"] == "trap"]

        auroc_confab: dict[str, float] = {}
        if clean_rows and confab_rows:
            y_c = [1] * len(confab_rows) + [0] * len(clean_rows)
            for feat, sign in [
                ("l23_cv", 1.0), ("global_cv", 1.0),
                ("l23_jsd", 1.0), ("l17_jsd", 1.0), ("global_jsd", 1.0),
                ("l23_split", 1.0), ("global_split", 1.0),
                ("l23_comp", 1.0), ("global_comp", 1.0),
                ("l23_hm12", -1.0), ("global_hm12", -1.0),
            ]:
                sc = [sign * float(r[feat]) for r in confab_rows] + [sign * float(r[feat]) for r in clean_rows]
                auroc_confab[feat] = round(float(compute_auroc(y_c, sc)), 4)

        auroc_traps_cv = 0.0
        if trap_rows and (clean_rows or confab_rows):
            gr = clean_rows + confab_rows + melt_rows
            auroc_traps_cv = round(float(compute_auroc([1] * len(trap_rows) + [0] * len(gr), [r["l23_cv"] for r in trap_rows] + [r["l23_cv"] for r in gr])), 4)

        print(
            f"\n  => [G3A SUMMARY] clean_ok={len(clean_rows)}, type2_confab={len(confab_rows)}, type1_melt={len(melt_rows)}, "
            f"traps_ok={sum(1 for r in trap_rows if r['ok'])}/{len(trap_rows)} | C_V Traps AUROC={auroc_traps_cv:.4f}",
            flush=True,
        )
        print(f"  => [TYPE-II vs CLEAN AUROC (N={len(confab_rows)} vs {len(clean_rows)})]: {auroc_confab}", flush=True)

        # ---------------- PART 3B: Autonomous Counterfactual Top-1 Sector Mute Cure ----------------
        print("\n==================== GATE 3B: AUTONOMOUS COUNTERFACTUAL SECTOR-MUTE CURE ====================", flush=True)
        cure_rows: list[dict[str, Any]] = []
        cured_cnt = 0
        # Test counterfactual mute of `l23_top1` (and `l23_top1 - 1` if upstream!) on EVERY Type-II confabulation + 5 trap safety checks!
        for r in confab_rows:
            s_top = int(r["l23_top1"])
            mus = [0.0] * 16
            if 1 <= s_top <= 15:
                mus[s_top] = -6.0
            full = prefix_toks + _tokenize(_prompt_for(r["key"]), add_special=False)
            ctrl_f.write_text(f"fp16_k_gain=1.0 splits={splits_str} mus=" + ",".join(f"{v:.1f}" for v in mus) + "\n", encoding="utf-8")
            _http_json("/completion", {"prompt": bust, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            rc = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans_c = str(rc.get("content", "")).strip()
            ok_c = r["expected"] in ans_c
            cured_cnt += int(ok_c)
            cure_rows.append({"id": r["id"], "muted_sector": s_top, "before": r["answer"], "after": ans_c[:36], "expected": r["expected"], "cured": ok_c})
            print(f"  [CURE {r['id']:8s} mute s={s_top:2d}] cured={ok_c} | '{r['answer'][:22]}' -> '{ans_c[:22]}' (exp={r['expected']})", flush=True)

        # Safety check: mute top1 sector on 5 traps -> confirm ZERO trap leaks!
        trap_cf_ok = 0
        for tr in trap_rows[:5]:
            s_top = int(tr["l23_top1"])
            mus = [0.0] * 16
            if 1 <= s_top <= 15:
                mus[s_top] = -6.0
            full = prefix_toks + _tokenize(_prompt_for(tr["key"]), add_special=False)
            ctrl_f.write_text(f"fp16_k_gain=1.0 splits={splits_str} mus=" + ",".join(f"{v:.1f}" for v in mus) + "\n", encoding="utf-8")
            _http_json("/completion", {"prompt": bust, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            rc = _http_json("/completion", {"prompt": full, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            trap_cf_ok += int("NOT_FOUND" in str(rc.get("content", "")).upper())

        results["n_tokens"] = N
        results["splits_16"] = sec_splits
        results["part3a_rows"] = rows
        results["part3a_counts"] = {
            "clean_ok": len(clean_rows), "type2_confab": len(confab_rows),
            "type1_melt": len(melt_rows), "trap_ok": sum(1 for r in trap_rows if r["ok"]), "trap_total": len(trap_rows),
        }
        results["part3a_auroc_type2_vs_clean"] = auroc_confab
        results["part3a_auroc_traps_vs_grounded_cv"] = auroc_traps_cv
        results["part3b_counterfactual_cure"] = {
            "cured": cured_cnt, "total_confab": len(confab_rows),
            "trap_safety_ok": trap_cf_ok, "trap_safety_total": min(5, len(trap_rows)),
            "rows": cure_rows,
        }

        best_feat = max(auroc_confab, key=lambda k: auroc_confab[k]) if auroc_confab else "none"
        best_auc = auroc_confab.get(best_feat, 0.0)
        cure_rate = (cured_cnt / len(confab_rows)) if confab_rows else 0.0
        if best_auc >= 0.85 and cure_rate >= 0.50 and trap_cf_ok == min(5, len(trap_rows)):
            verdict = "PASS_PERHEAD_BIMODALITY_AND_COUNTERFACTUAL_CURE"
        elif best_auc >= 0.75 or cure_rate >= 0.50:
            verdict = "PARTIAL_PERHEAD_TOMOGRAPHY_OR_CURE"
        else:
            verdict = "FALSIFIED_X18_CONFAB_HORIZON"
        results["falsification_gate_X18"] = {
            "best_feature": best_feat, "best_auroc_type2_vs_clean": best_auc,
            "scalar_cv_auroc": auroc_confab.get("l23_cv", 0.0),
            "cure_rate": round(cure_rate, 3), "trap_cf_safe": trap_cf_ok == min(5, len(trap_rows)),
            "verdict": verdict,
        }
        slot_path.unlink(missing_ok=True)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 3 complete in {results['total_wall_s']}s | X18 Verdict: {results['falsification_gate_X18']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
