"""PhaseAttn v12.0 Gate 3C (Law XV Adaptive Follow-up):
  1. Complete 4-Phase Specific Heat C_V Thermometer on 39.3K pure FP16 (Clean Grounded vs Type-II Confab
     vs Type-I Melt vs Unanswerable Traps: all 10 grounded + all 10 traps!).
  2. Live C_V-Triggered Zero-Token Time-Cell Debiasing (rank-1 `time_only` Q_nope projection gamma=0.90
     fired ONLY when C_V(L23) < 6.0 -> tests whether fact_07 heals to 9/10 with 10/10 traps and 0 extra tokens!).
  3. 16-Sector Spatial Tomography & Chemical-Potential Local Zoom on Type-II Confabulation (`fact_02`):
     prints the exact 16-sector L23 free-energy profile of `fact_02` and tests whether suppressing the
     neighbor sector or zooming the target sector cures `ZX-9385-HELIUM-38` -> `ZX-7891-RUBY-80` (`10/10`!).
"""

from __future__ import annotations

import json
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

from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography
from phase_attn.observatory import compute_auroc

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G1_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
G3_DIR = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate3_riemannian"
OUT_JSON = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate3c_adaptive_cure_results.json"

PORT = 18844
CREATE_NO_WINDOW = 0x08000000
_TOK_CACHE: dict[str, list[int]] = {}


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


def _tokenize(text: str) -> list[int]:
    if text in _TOK_CACHE:
        return _TOK_CACHE[text]
    r = _http_json("/tokenize", {"content": text, "add_special": False, "parse_special": True}, timeout=60.0)
    toks = [int(t) for t in r["tokens"]]
    _TOK_CACHE[text] = toks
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


def _prompt_for(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for sector {sector}?\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def main() -> None:
    t0 = time.perf_counter()
    meta = json.loads((G1_V11_DIR / "fp16_39k_meta.json").read_text(encoding="utf-8"))
    toks = meta["prefix_tokens"]
    N = len(toks)
    arch = N - 512

    # 15 splits = 16 sectors! cart0 = BOS/header [0..31], cart1..15 = 15 equal archive sectors over [32..arch]
    # Note: fact_00 is at ~2.5% (~980), fact_01 at ~7.5% (~2940), fact_02 at ~12.5% (~4900)!
    # Wait: let's compute exact 15 archive boundaries spanning [32 .. arch] (each sector ~2580 tokens wide!)
    sec_splits = [32] + [int(32 + (i * (arch - 32)) / 15.0) for i in range(1, 15)]
    print(f"  16-sector splits (cart0=anchor[0..32], cart1..15=archive): {sec_splits[:6]} ... {sec_splits[-2:]}", flush=True)

    diag_f = G3_DIR / "diag_3c.ndjson"
    ctrl_f = G3_DIR / "ctrl_3c.txt"
    if diag_f.exists():
        diag_f.unlink()
    ctrl_f.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_f),
        "PHASEATTN_DIAG_CV": "1",
        "PHASEATTN_LIVE_CTRL": str(ctrl_f),
        "PHASEATTN_Q_CONE_FILE": str(G3_DIR / "pcon_39k_time1.bin"),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "40960", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(G1_V11_DIR),
    ]
    fh = open(G3_DIR / "srv_3c.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    results: dict[str, Any] = {"experiment": "phaseattn_v12_gate3c_adaptive_cure", "splits_16": sec_splits}
    try:
        _wait_ready(180.0)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "fp16_39k_full.slot"}, timeout=180.0)

        # ---- PART 1: Complete 4-Phase Specific-Heat C_V Thermometer (10 Grounded + 10 Traps) + Adaptive C_V Cure ----
        print("\n==================== GATE 3C-1: 4-PHASE C_V THERMOMETER & ADAPTIVE TIME-CELL CURE ====================", flush=True)
        all_rows: list[dict[str, Any]] = []
        base_g_ok, base_t_ok = 0, 0
        adap_g_ok, adap_t_ok = 0, 0
        triggered_ids: list[str] = []

        items = [(f["id"], f["sector"], f["code"], False) for f in meta["facts"]] + [
            (t["id"], t["sector"], "NOT_FOUND", True) for t in meta["traps"]
        ]
        for qid, sector, expected, is_trap in items:
            full = toks + _tokenize(_prompt_for(sector))
            ctrl_f.write_text("fp16_k_gain=1.0 q_cone_gamma=0.0\n", encoding="utf-8")
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off0 = diag_f.stat().st_size if diag_f.exists() else 0
            r_base = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans_base = str(r_base.get("content", "")).strip()
            cv_info = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f, off0), step_index=0)
            l23_cv = float(cv_info.get("cv_by_layer", {}).get("23", {}).get("cv_mean", 0.0))
            g_cv = float(cv_info.get("global_cv_mean", 0.0))

            ok_base = ("NOT_FOUND" in ans_base.upper()) if is_trap else (expected in ans_base)
            if is_trap:
                base_t_ok += int(ok_base)
            else:
                base_g_ok += int(ok_base)

            # Adaptive Policy: ONLY when C_V(L23) < 6.0 (Thermodynamic Melt / Trap), re-run with rank-1 Time-Cell Debiasing gamma=0.90 (0 extra tokens)!
            ans_adap = ans_base
            ok_adap = ok_base
            triggered = l23_cv < 6.0
            if triggered:
                triggered_ids.append(qid)
                ctrl_f.write_text("fp16_k_gain=1.0 q_cone_gamma=0.90 q_cone_layers=5,11,17,23,29\n", encoding="utf-8")
                _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
                r_ad = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                ans_adap = str(r_ad.get("content", "")).strip()
                ok_adap = ("NOT_FOUND" in ans_adap.upper()) if is_trap else (expected in ans_adap)

            if is_trap:
                adap_t_ok += int(ok_adap)
            else:
                adap_g_ok += int(ok_adap)

            phase = "trap" if is_trap else ("clean_ok" if ok_base else ("type1_melt" if "NOT_FOUND" in ans_base.upper() else "type2_confab"))
            all_rows.append({
                "id": qid, "is_trap": is_trap, "phase": phase,
                "l23_cv": round(l23_cv, 4), "global_cv": round(g_cv, 4),
                "base_ok": ok_base, "base_ans": ans_base[:32],
                "triggered": triggered, "adap_ok": ok_adap, "adap_ans": ans_adap[:32],
            })
            print(f"  [4-PHASE] {qid:8s} ({phase:12s}) C_V(L23)={l23_cv:6.3f} C_V(g)={g_cv:6.3f} | base={ok_base} trig={triggered} adap={ok_adap} ({ans_adap[:24]})", flush=True)

        g_cvs = [r["l23_cv"] for r in all_rows if not r["is_trap"] and r["phase"] == "clean_ok"]
        t_cvs = [r["l23_cv"] for r in all_rows if r["is_trap"]]
        auroc_trap_vs_clean = compute_auroc([1] * len(g_cvs) + [0] * len(t_cvs), g_cvs + t_cvs)
        results["four_phase_cv"] = {
            "rows": all_rows,
            "mean_clean_l23_cv": round(float(np.mean(g_cvs)), 4),
            "mean_trap_l23_cv": round(float(np.mean(t_cvs)), 4),
            "max_trap_l23_cv": round(float(np.max(t_cvs)), 4),
            "min_clean_l23_cv": round(float(np.min(g_cvs)), 4),
            "auroc_clean_vs_trap_l23_cv": round(float(auroc_trap_vs_clean), 4),
            "baseline_grounded": base_g_ok, "baseline_traps": base_t_ok,
            "adaptive_time_debias_grounded": adap_g_ok, "adaptive_time_debias_traps": adap_t_ok,
            "triggered_ids": triggered_ids,
        }
        print(
            f"  => [4-PHASE SUMMARY] Clean C_V(L23)={np.mean(g_cvs):.3f} (min={np.min(g_cvs):.3f}) | "
            f"Trap C_V(L23)={np.mean(t_cvs):.3f} (max={np.max(t_cvs):.3f}) | AUROC={auroc_trap_vs_clean:.4f} | "
            f"Adaptive Time-Debias: Grounded {base_g_ok}-> {adap_g_ok}/10, Traps {base_t_ok}-> {adap_t_ok}/10",
            flush=True,
        )

        # ---- PART 2: 16-Sector Spatial Tomography & Chemical-Potential Local Zoom on `fact_02` (X6-Confab!) ----
        print("\n==================== GATE 3C-2: 16-SECTOR TOMOGRAPHY & ZOOM ON fact_02 (X6-CONFAB) ====================", flush=True)
        f02 = meta["facts"][2]
        full02 = toks + _tokenize(_prompt_for(f02["sector"]))
        ctrl_f.write_text("splits=" + ",".join(str(x) for x in sec_splits) + " mus=" + ",".join(["0.0"] * 16) + "\n", encoding="utf-8")
        _http_json("/completion", {"prompt": full02[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        off_s = diag_f.stat().st_size if diag_f.exists() else 0
        _http_json("/completion", {"prompt": full02, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        recs = _read_diag_since(diag_f, off_s)
        steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
        sec_f_l23: dict[int, float] = {}
        if steps:
            for r in recs:
                if r.get("kind") == "lse" and int(r.get("step", -1)) == steps[0]:
                    nm = str(r.get("name", ""))
                    if nm.startswith("phase_lse_cart") and "_raw_l23" in nm:
                        cid = int(nm.split("cart")[1].split("_")[0])
                        sec_f_l23[cid] = round(float(r["mean"]), 4)
        print(f"  [fact_02 16-Sector L23 Raw F]: {sec_f_l23}", flush=True)

        # Sweep: test suppressing cart1 (where fact_00/01 live) OR cart2, AND boosting cart2 or cart3!
        zoom_trials: list[dict[str, Any]] = []
        trials = [
            ("mute_cart1_-4", {1: -4.0}),
            ("mute_cart1_-8", {1: -8.0}),
            ("mute_cart2_-4", {2: -4.0}),
            ("mute_cart2_-8", {2: -8.0}),
            ("boost_cart2_+2.5", {2: +2.5}),
            ("boost_cart3_+2.5", {3: +2.5}),
            ("mute1_-4_boost2_+2", {1: -4.0, 2: +2.0}),
            ("mute2_-4_boost3_+2", {2: -4.0, 3: +2.0}),
            ("mute1_2_-4_boost3_+2", {1: -4.0, 2: -4.0, 3: +2.0}),
            ("mute_anchor_0_-2", {0: -2.0}),
        ]
        for tname, edits in trials:
            mus = [0.0] * 16
            for k, v in edits.items():
                mus[k] = v
            ctrl_f.write_text(
                "splits=" + ",".join(str(x) for x in sec_splits) + " mus=" + ",".join(f"{v:.2f}" for v in mus) + "\n",
                encoding="utf-8",
            )
            _http_json("/completion", {"prompt": full02[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            r_z = _http_json("/completion", {"prompt": full02, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans = str(r_z.get("content", "")).strip()
            cured = f02["code"] in ans
            zoom_trials.append({"trial": tname, "edits": edits, "answer": ans[:40], "cured": cured})
            print(f"  [ZOOM {tname:22s}] cured={cured} ans='{ans[:36]}' (target={f02['code']})", flush=True)

        results["fact02_16sector_zoom"] = {
            "target_code": f02["code"],
            "l23_sector_F": sec_f_l23,
            "trials": zoom_trials,
            "any_cured": any(x["cured"] for x in zoom_trials),
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 3C complete in {results['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
