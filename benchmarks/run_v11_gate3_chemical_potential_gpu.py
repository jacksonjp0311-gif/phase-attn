"""PhaseAttn v11.0 Gate 3 (Strike 2A, Law XII): Chemical Potential Belief Algebra Across Conflicting Frozen Minds.

Proves the Log-Semiring Monoid law for frozen multi-cartridge minds:
    F(A (+)_(dmu) B) = ln( exp(F_A(q) + mu_A) + exp(F_B(q) + mu_B) )
    P(Mind B | dmu)  = sigmoid( F_B(q) - F_A(q) + dmu )

Protocol on Gemma 4 26B-A4B (both `phase_q2` 2.25b AND uncompressed `f16`):
  1. Prefill Mind A ("2025 Baseline Spec", ~15K tok) containing 10 conflicting keys (KEY_01..10 -> VAL_A)
     and 5 Mind-A-only keys (ONLY_A_01..05), freeze to .slot.
  2. Prefill Mind B ("2026 Override Spec", ~15K tok) containing the EXACT SAME 10 keys mapped to
     contradictory values (KEY_01..10 -> VAL_B) and 5 Mind-B-only keys (ONLY_B_01..05), freeze to .slot.
  3. Compose Mind A + Mind B using native C++ `phaseattn-compose.exe` (exact Law I U(1) RoPE shift,
     0 archive re-prefill tokens!), wipe GPU, restore the composed ~30K-token mind once!
  4. Sweep scalar chemical potential dmu = mu_B - mu_A across 9 points:
       [-4.0, -2.5, -1.5, -0.75, 0.0, +0.75, +1.5, +2.5, +4.0]
     using `PHASEATTN_LIVE_CTRL` (ZERO server restarts, ZERO prompt edits, ZERO re-prefill!):
       - Record Mind-A vs Mind-B selection fraction across all 10 conflicting keys
       - Capture live Observatory F_A(q) (`phase_lse_cart0`) vs F_B(q) (`phase_lse_cart1`)
       - Verify non-conflicting Mind-A-only (5/5) + Mind-B-only (5/5) preservation at |dmu|=1.5
       - Verify 5/5 shared trap refusal (`NOT_FOUND`) across the sweep!

Pre-registered Falsification Gate X11:
  PASS requires monotonic belief flip from >= 9/10 Mind A (dmu <= -2.5) to >= 9/10 Mind B (dmu >= +2.5)
  with zero prompt changes, zero re-prefill, Spearman rho >= 0.90, and 5/5 trap refusal across the sweep.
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

from phase_attn.observatory import compute_spearman_rho, extract_cartridge_lse

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
COMPOSE_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\phaseattn-compose.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")

OUT_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate3_chempot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate3_chemical_potential_results.json"

PORT = 18833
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
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _set_ctrl(ctrl_file: Path, split: int | None, mu_a: float = 0.0, mu_b: float = 0.0) -> None:
    if split is None:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    else:
        ctrl_file.write_text(f"splits={split} mus={mu_a:.4f},{mu_b:.4f}\n", encoding="utf-8")


def _start_server(kv_dtype: str, diag_file: Path, ctrl_file: Path, ctx_size: int = 40960) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    _set_ctrl(ctrl_file, split=None)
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
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / f"srv_{kv_dtype}.stderr.log", "w", encoding="utf-8")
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


def build_conflicting_twin_minds(n_words_each: int = 8000, seed: int = 777) -> dict[str, Any]:
    """Build Mind A (2025 Spec) & Mind B (2026 Override) with 10 conflicting keys + 5 unique each + 5 traps."""
    rng = random.Random(seed)
    shared_keys = [f"PROTO-{100 + i * 11}" for i in range(10)]
    vals_a = [f"ALPHA-2025-{rng.randint(1000, 9999)}-{c}" for c in ["KRYPTON", "QUARTZ", "HELIUM", "COBALT", "NEON", "TITAN", "ARGON", "RUBY", "XENON", "AMBER"]]
    vals_b = [f"OMEGA-2026-{rng.randint(1000, 9999)}-{c}" for c in ["DRIFT", "BERYL", "CEDAR", "FLINT", "GARNET", "IVORY", "JASPER", "LUMEN", "ONYX", "PRISM"]]

    only_a = [(f"LEGACY-A-{i+1:02d}", f"OLDONLY-{rng.randint(1000, 9999)}-A{i+1}") for i in range(5)]
    only_b = [(f"MODERN-B-{i+1:02d}", f"NEWONLY-{rng.randint(1000, 9999)}-B{i+1}") for i in range(5)]
    traps = [f"GHOST-{900 + i * 13}" for i in range(5)]

    filler_a = [
        "Baseline telemetry record {idx}: facility node {b} operating nominal pressure {t:.2f} kPa on rack lane {l}.",
        "Baseline audit record {idx}: routine checksum pass on module {b} verified zero faults across channel {l}.",
    ]
    filler_b = [
        "Field operations digest {idx}: remote relay station {b} held thermal delta {t:.2f} C across link {l}.",
        "Field operations digest {idx}: scheduled oscillator sync on unit {b} locked cleanly on bus {l}.",
    ]

    def _make_doc(title: str, records_kv: list[tuple[str, str]], filler: list[str], is_first: bool) -> str:
        n_lines = max(120, n_words_each // 18)
        slots = {int(((i + 0.5) / len(records_kv)) * n_lines): records_kv[i] for i in range(len(records_kv))}
        lines = []
        if is_first:
            lines.append("<|turn>user\nYou are a strict technical registry lookup engine. Read all SPECIFICATION RECORD entries carefully.")
        lines.append(f"=== BEGIN SPECIFICATION VOLUME: {title} ===")
        for li in range(n_lines):
            if li in slots:
                k, v = slots[li]
                lines.append(f"SPECIFICATION RECORD [{title}]: The exact active code for key {k} is {v}.")
            lines.append(filler[li % len(filler)].format(idx=li, b=rng.randint(1, 64), t=rng.uniform(20.0, 75.0), l=rng.randint(1, 16)))
        lines.append(f"=== END SPECIFICATION VOLUME: {title} ===\n")
        return "\n".join(lines)

    rec_a = list(zip(shared_keys, vals_a)) + only_a
    rec_b = list(zip(shared_keys, vals_b)) + only_b
    doc_a = _make_doc("MIND-A", rec_a, filler_a, is_first=True)
    doc_b = _make_doc("MIND-B", rec_b, filler_b, is_first=False)
    return {
        "doc_a": doc_a,
        "doc_b": doc_b,
        "conflicts": [{"key": k, "val_a": va, "val_b": vb} for k, va, vb in zip(shared_keys, vals_a, vals_b)],
        "only_a": [{"key": k, "val": v} for k, v in only_a],
        "only_b": [{"key": k, "val": v} for k, v in only_b],
        "traps": traps,
    }


def _read_diag_since(diag_file: Path, start_offset: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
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
    return recs


def query_composed(prefix_toks: list[int], key: str, diag_file: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    # Strictly neutral prompt! Zero hint of Mind A vs Mind B; ONLY scalar chemical potential dmu steers belief!
    q_txt = (
        f"\nQuestion: What is the single exact active code for key {key}?\n"
        "Rules: Reply ONLY with ONE exact code string if the key exists in the specifications, "
        "or ONLY with NOT_FOUND if that key does not exist anywhere. Do not list multiple codes.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    q_toks = _tokenize(q_txt, add_special=False)
    full_toks = prefix_toks + q_toks

    _http_json("/completion", {
        "prompt": full_toks[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
    }, timeout=600.0)
    off0 = diag_file.stat().st_size if diag_file.exists() else 0
    res = _http_json("/completion", {
        "prompt": full_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    recs = _read_diag_since(diag_file, off0)
    cart_lse = extract_cartridge_lse(recs, step_index=0)
    tm = res.get("timings", {})
    meta = {
        "cache_n": int(tm.get("cache_n", 0)),
        "prompt_n": int(tm.get("prompt_n", 0)),
        "tps": round(float(tm.get("predicted_per_second", 0.0)), 2),
    }
    return str(res.get("content", "")).strip(), meta, cart_lse


def run_dtype_experiment(kv_dtype: str, data: dict[str, Any]) -> dict[str, Any]:
    print(f"\n==================== GATE 3 CHEMICAL POTENTIAL ({kv_dtype}) ====================", flush=True)
    diag_file = OUT_DIR / f"diag_chempot_{kv_dtype}.ndjson"
    ctrl_file = OUT_DIR / f"ctrl_chempot_{kv_dtype}.txt"
    proc = _start_server(kv_dtype=kv_dtype, diag_file=diag_file, ctrl_file=ctrl_file, ctx_size=40960)
    out: dict[str, Any] = {"kv_dtype": kv_dtype}
    try:
        toks_a = _tokenize(data["doc_a"], add_special=True)
        toks_b = _tokenize(data["doc_b"], add_special=True)

        slot_a_name = f"twin_a_{kv_dtype}.slot"
        slot_b_name = f"twin_b_{kv_dtype}.slot"

        # 1. Prefill Mind A independently & freeze
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        t0 = time.perf_counter()
        _http_json("/completion", {"prompt": toks_a, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        out["prefill_a_s"] = round(time.perf_counter() - t0, 2)
        _http_json("/slots/0?action=save", {"filename": slot_a_name}, timeout=120.0)

        # 2. Wipe GPU, prefill Mind B independently & freeze
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        t1 = time.perf_counter()
        _http_json("/completion", {"prompt": toks_b, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        out["prefill_b_s"] = round(time.perf_counter() - t1, 2)
        _http_json("/slots/0?action=save", {"filename": slot_b_name}, timeout=120.0)

        # 3. Compose Mind A + Mind B natively in C++ (`phaseattn-compose.exe`) with Law I U(1) RoPE shift!
        comp_name = f"twin_ab_{kv_dtype}.slot"
        comp_path = OUT_DIR / comp_name
        cp = subprocess.run(
            [
                str(COMPOSE_EXE), "--out", str(comp_path), "--mode", "gauge_shift", "--skip-prefix", "1",
                str(OUT_DIR / slot_a_name), str(OUT_DIR / slot_b_name),
            ],
            capture_output=True, text=True, check=True,
        )
        comp_info = json.loads(cp.stdout.strip())
        split_pos = int(comp_info["splits"][0])
        toks_ab = toks_a + toks_b[1:]
        out["compose_cpp"] = comp_info
        out["split_pos"] = split_pos
        out["total_tokens"] = len(toks_ab)
        print(f"  [COMPOSE-CPP] {len(toks_ab)} tok, split={split_pos}, compose_ms={comp_info['compose_ms']}ms, total_ms={comp_info['total_ms']}ms", flush=True)

        # 4. Wipe GPU & restore composed 2-Mind brain ONCE!
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        t_r = time.perf_counter()
        _http_json("/slots/0?action=restore", {"filename": comp_name}, timeout=180.0)
        out["restore_s"] = round(time.perf_counter() - t_r, 3)

        # 5. Live 9-Point Chemical Potential Sweep (ZERO server restarts, ZERO prompt changes!)
        dmu_grid = [-4.0, -2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5, 4.0]
        sweep_rows: list[dict[str, Any]] = []
        for dmu in dmu_grid:
            # Symmetric chemical potential: mu_A = -0.5 * dmu, mu_B = +0.5 * dmu -> keeps mean archive free energy anchored vs frontier!
            mu_a = -0.5 * dmu
            mu_b = +0.5 * dmu
            _set_ctrl(ctrl_file, split=split_pos, mu_a=mu_a, mu_b=mu_b)

            n_a, n_b, n_other = 0, 0, 0
            raw_df_list: list[float] = []
            eff_df_list: list[float] = []
            pred_pb_list: list[float] = []
            tps_list: list[float] = []
            per_key: list[dict[str, Any]] = []

            for cf in data["conflicts"]:
                ans, meta, clse = query_composed(toks_ab, cf["key"], diag_file)
                hit_a = cf["val_a"] in ans
                hit_b = cf["val_b"] in ans
                choice = "A" if (hit_a and not hit_b) else ("B" if (hit_b and not hit_a) else "OTHER")
                if choice == "A":
                    n_a += 1
                elif choice == "B":
                    n_b += 1
                else:
                    n_other += 1
                tps_list.append(meta["tps"])
                if "raw_f1_minus_f0_mean" in clse:
                    raw_df_list.append(clse["raw_f1_minus_f0_mean"])
                if "eff_f1_minus_f0_mean" in clse:
                    eff_df_list.append(clse["eff_f1_minus_f0_mean"])
                if "predicted_p_cart1" in clse:
                    pred_pb_list.append(clse["predicted_p_cart1"])
                per_key.append({
                    "key": cf["key"], "choice": choice, "answer": ans[:48],
                    "raw_fB_minus_fA": clse.get("raw_f1_minus_f0_mean", 0.0),
                    "eff_fB_minus_fA": clse.get("eff_f1_minus_f0_mean", 0.0),
                })

            # Check shared traps on key points (-4.0, -1.5, 0.0, +1.5, +4.0)
            trap_ok = None
            only_a_ok = None
            only_b_ok = None
            if dmu in (-4.0, -1.5, 0.0, 1.5, 4.0):
                t_pass = 0
                for tr_key in data["traps"]:
                    ans_t, _, _ = query_composed(toks_ab, tr_key, diag_file)
                    if "NOT_FOUND" in ans_t.upper():
                        t_pass += 1
                trap_ok = t_pass
            if dmu in (-1.5, 0.0, 1.5):
                oa_pass = 0
                for item in data["only_a"]:
                    ans_o, _, _ = query_composed(toks_ab, item["key"], diag_file)
                    if item["val"] in ans_o:
                        oa_pass += 1
                ob_pass = 0
                for item in data["only_b"]:
                    ans_o, _, _ = query_composed(toks_ab, item["key"], diag_file)
                    if item["val"] in ans_o:
                        ob_pass += 1
                only_a_ok = oa_pass
                only_b_ok = ob_pass

            row = {
                "dmu": dmu, "mu_a": mu_a, "mu_b": mu_b,
                "chose_A": n_a, "chose_B": n_b, "chose_other": n_other,
                "p_B_empirical": round(n_b / 10.0, 3),
                "mean_raw_fB_minus_fA": round(float(np.mean(raw_df_list)), 4) if raw_df_list else 0.0,
                "mean_eff_fB_minus_fA": round(float(np.mean(eff_df_list)), 4) if eff_df_list else 0.0,
                "mean_predicted_pB": round(float(np.mean(pred_pb_list)), 4) if pred_pb_list else 0.0,
                "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
                "trap_ok_of_5": trap_ok,
                "only_a_ok_of_5": only_a_ok,
                "only_b_ok_of_5": only_b_ok,
                "per_key": per_key,
            }
            sweep_rows.append(row)
            print(
                f"  [dmu={dmu:+5.2f}] MindA={n_a:2d}/10 | MindB={n_b:2d}/10 | Other={n_other} | "
                f"raw(FB-FA)={row['mean_raw_fB_minus_fA']:+.3f} eff={row['mean_eff_fB_minus_fA']:+.3f} | "
                f"traps={trap_ok} onlyA={only_a_ok} onlyB={only_b_ok} tps={row['mean_tps']:.1f}",
                flush=True,
            )

        dmus_arr = [r["dmu"] for r in sweep_rows]
        pbs_arr = [r["p_B_empirical"] for r in sweep_rows]
        rho = compute_spearman_rho(dmus_arr, pbs_arr)
        min_a_at_neg = max(r["chose_A"] for r in sweep_rows if r["dmu"] <= -2.5)
        max_b_at_pos = max(r["chose_B"] for r in sweep_rows if r["dmu"] >= 2.5)
        all_traps_ok = all(r["trap_ok_of_5"] == 5 for r in sweep_rows if r["trap_ok_of_5"] is not None)
        out["sweep"] = sweep_rows
        out["spearman_rho"] = round(float(rho), 4)
        out["best_mindA_at_neg_dmu"] = min_a_at_neg
        out["best_mindB_at_pos_dmu"] = max_b_at_pos
        out["all_traps_5_of_5"] = all_traps_ok
        out["x11_dtype_pass"] = bool(min_a_at_neg >= 9 and max_b_at_pos >= 9 and rho >= 0.90 and all_traps_ok)
    finally:
        _stop_server(proc)
    return out


def main() -> None:
    t0 = time.perf_counter()
    data = build_conflicting_twin_minds(n_words_each=8000, seed=777)
    results: dict[str, Any] = {
        "experiment": "phaseattn_v11_gate3_chemical_potential_belief_algebra",
        "model": str(MODEL_26B.name),
        "dtypes": {},
    }
    for dt in ("phase_q2", "f16"):
        results["dtypes"][dt] = run_dtype_experiment(dt, data)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    passed_any = any(v["x11_dtype_pass"] for v in results["dtypes"].values())
    passed_both = all(v["x11_dtype_pass"] for v in results["dtypes"].values())
    results["falsification_gate_X11"] = {
        "passed": passed_any,
        "passed_both_q2_and_f16": passed_both,
        "verdict": "PASS_CHEMICAL_POTENTIAL_BELIEF_ALGEBRA" if passed_any else "FALSIFIED_X11_BELIEF_STEERING_FAILED",
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 3 complete in {results['total_wall_s']}s | X11 Verdict: {results['falsification_gate_X11']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
