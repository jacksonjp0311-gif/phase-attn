"""PhaseAttn v13.0 Gate 3B (45s Follow-up): Large-N (7 Real Type-II Confabs vs 5 Clean + 5 Traps)
Per-Head Spatial Bimodality (`JSD_heads`, `head_split_ratio`, `C_V`) & Autonomous Counterfactual Cure
directly on saved `composed_4mind_cpp.slot` (63.6K X12-Collision, zero re-prefill!)."""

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
sys.path.insert(0, str(PHASE_ATTN / "benchmarks"))

from phase_attn.cartridge import parse_iswa_slot
from phase_attn.criticality import compute_per_head_spatial_bimodality
from phase_attn.observatory import compute_auroc
from run_v11_gate4_4mind_native_cpp_gpu import build_4_minds

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G4_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4_4mind"
OUT_DIR = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate3_confab_tomography"
OUT_JSON = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate3b_63k_perhead_results.json"

PORT = 18855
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
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json", "Connection": "close"} if data is not None else {"Connection": "close"},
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


def _prompt_solo(key: str) -> str:
    return (
        f"\nQuestion: What is the exact value for key {key}? Reply ONLY with the exact value or NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def main() -> None:
    t0 = time.perf_counter()
    data4 = build_4_minds(n_words_each=9200, seed=4040)
    sl4 = parse_iswa_slot((G4_V11_DIR / "composed_4mind_cpp.slot").read_bytes())
    tok4 = sl4.tokens
    # Exact 4-mind boundaries: cart0=anchor[0..32], cart1=M0, cart2=M1, cart3=M2, cart4=M3!
    m_splits = [32, 15285, 31578, 47347]
    sp_str = ",".join(str(x) for x in m_splits)

    diag_f = OUT_DIR / "diag_g3b_63k.ndjson"
    ctrl_f = OUT_DIR / "ctrl_g3b_63k.txt"
    if diag_f.exists():
        diag_f.unlink()
    ctrl_f.write_text(f"splits={sp_str} mus=0.0,0.0,0.0,0.0,0.0\n", encoding="utf-8")

    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_DIAG_FILE": str(diag_f),
        "PHASEATTN_DIAG_CV": "1",
        "PHASEATTN_LIVE_CTRL": str(ctrl_f),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "phase_q2", "-ctv", "phase_q2", "--reasoning-budget", "0",
        "--slot-save-path", str(G4_V11_DIR),
    ]
    fh = open(OUT_DIR / "srv_g3b.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    out: dict[str, Any] = {"experiment": "phaseattn_v13_gate3b_63k_collision_perhead"}
    try:
        _wait_ready(180.0)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "composed_4mind_cpp.slot"}, timeout=180.0)
        bust = tok4 + _tokenize("\n")

        rows: list[dict[str, Any]] = []
        solo_items = [(m_i, sf["key"], sf["val"], False) for m_i in range(4) for sf in data4["singles"][m_i]]
        trap_items = [(-1, tk, "NOT_FOUND", True) for tk in data4["traps"]]
        for m_i, key, exp, is_trap in solo_items + trap_items:
            full = tok4 + _tokenize(_prompt_solo(key))
            ctrl_f.write_text(f"splits={sp_str} mus=0.0,0.0,1.1,1.1,1.1\n", encoding="utf-8")
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off0 = diag_f.stat().st_size if diag_f.exists() else 0
            r = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans = str(r.get("content", "")).strip()
            tom = compute_per_head_spatial_bimodality(_read_diag_since(diag_f, off0), step_index=0, exclude_anchor_cart0=True)
            l23 = tom.get("by_layer", {}).get("23", {})
            l17 = tom.get("by_layer", {}).get("17", {})
            ok = ("NOT_FOUND" in ans.upper()) if is_trap else (exp in ans)
            kind = ("trap_ok" if ok else "trap_leak") if is_trap else ("clean_ok" if ok else "type2_confab")
            row = {
                "mind": m_i, "key": key, "expected": exp, "answer": ans[:32], "ok": ok, "kind": kind,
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
                f"  [63K {key:10s} {kind:12s}] C_V23={row['l23_cv']:5.2f} | JSD23={row['l23_jsd']:.3f} JSDg={row['global_jsd']:.3f} "
                f"split23={row['l23_split']:.2f} hm12={row['l23_hm12']:.2f} top=({row['l23_top1']},{row['l23_top2']}) | ans='{ans[:22]}'",
                flush=True,
            )

        clean_r = [r for r in rows if r["kind"] == "clean_ok"]
        confab_r = [r for r in rows if r["kind"] == "type2_confab"]
        trap_r = [r for r in rows if r["mind"] == -1]

        auroc_c = {}
        y_c = [1] * len(confab_r) + [0] * len(clean_r)
        for feat, sign in [
            ("l23_cv", 1.0), ("global_cv", 1.0),
            ("l23_jsd", 1.0), ("l17_jsd", 1.0), ("global_jsd", 1.0),
            ("l23_split", 1.0), ("global_split", 1.0),
            ("l23_comp", 1.0), ("global_comp", 1.0),
            ("l23_hm12", -1.0), ("global_hm12", -1.0),
        ]:
            sc = [sign * float(r[feat]) for r in confab_r] + [sign * float(r[feat]) for r in clean_r]
            auroc_c[feat] = round(float(compute_auroc(y_c, sc)), 4)

        # Counterfactual mute of capturing mind (or boosting target mind) on every Type-II confab!
        cure_rows = []
        cured_top1 = 0
        cured_any = 0
        for r in confab_r:
            # Determine which mind's code was stolen (`VALM<k>` -> cart k+1) and also test blind mute of l23_top1!
            s_top = int(r["l23_top1"])
            mus = [0.0, 0.0, 1.1, 1.1, 1.1]
            if 1 <= s_top <= 4:
                mus[s_top] = -6.0
            full = tok4 + _tokenize(_prompt_solo(r["key"]))
            ctrl_f.write_text(f"splits={sp_str} mus=" + ",".join(f"{v:.1f}" for v in mus) + "\n", encoding="utf-8")
            _http_json("/completion", {"prompt": bust, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            rc = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans1 = str(rc.get("content", "")).strip()
            ok1 = r["expected"] in ans1
            cured_top1 += int(ok1)

            # Also test muting ALL minds except the runner-up sector or muting the stolen mind!
            stolen_m = None
            for mi in range(4):
                if f"VALM{mi}-" in r["answer"] and mi != r["mind"]:
                    stolen_m = mi
            ans2, ok2 = ans1, ok1
            if not ok1 and stolen_m is not None:
                mus2 = [0.0, 0.0, 1.1, 1.1, 1.1]
                mus2[stolen_m + 1] = -6.0
                ctrl_f.write_text(f"splits={sp_str} mus=" + ",".join(f"{v:.1f}" for v in mus2) + "\n", encoding="utf-8")
                _http_json("/completion", {"prompt": bust, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
                rc2 = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                ans2 = str(rc2.get("content", "")).strip()
                ok2 = r["expected"] in ans2
            cured_any += int(ok1 or ok2)
            cure_rows.append({"key": r["key"], "expected": r["expected"], "orig": r["answer"], "blind_mute_s": s_top, "blind_ans": ans1[:28], "blind_cured": ok1, "stolen_mute_ans": ans2[:28], "any_cured": ok1 or ok2})
            print(f"  [63K CURE {r['key']:10s}] blind_mute(s={s_top})={ok1} '{ans1[:20]}' | stolen_mute={ok2} '{ans2[:20]}' (exp={r['expected']})", flush=True)

        auroc_traps = round(float(compute_auroc([1] * len(trap_r) + [0] * (len(clean_r) + len(confab_r)), [r["l23_cv"] for r in trap_r] + [r["l23_cv"] for r in clean_r + confab_r])), 4)
        print(f"\n  => [63K SUMMARY] clean={len(clean_r)}, type2_confab={len(confab_r)}, traps_cv_AUROC={auroc_traps:.4f}", flush=True)
        print(f"  => [63K TYPE-II AUROC]: {auroc_c}", flush=True)
        print(f"  => [63K CURE] blind_top1_mute={cured_top1}/{len(confab_r)}, stolen_mind_mute={cured_any}/{len(confab_r)}", flush=True)

        out["counts"] = {"clean_ok": len(clean_r), "type2_confab": len(confab_r), "trap_ok": sum(1 for r in trap_r if r["ok"])}
        out["auroc_type2_vs_clean"] = auroc_c
        out["auroc_traps_cv"] = auroc_traps
        out["cure"] = {"blind_top1_cured": cured_top1, "stolen_mind_cured": cured_any, "total_confab": len(confab_r), "rows": cure_rows}
        out["rows"] = rows
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    out["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Gate 3B complete in {out['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
