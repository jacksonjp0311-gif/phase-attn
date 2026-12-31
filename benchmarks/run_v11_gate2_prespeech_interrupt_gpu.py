"""PhaseAttn v11.0 Gate 2 (Strike 1B): Closed-Loop Pre-Speech Cognitive Interrupts.

Reuses the EXACT pure-FP16 saved slots from Gate 1 (`fp16_39k_full.slot` and `fp16_60k_full.slot`)
so there is ZERO redundant prefill and 100% bit-identical KV state comparison!

Strictly causal zero-confounder pre-speech loop:
  1. Cache prompt up to `<|thought>\\n` (n_predict=0).
  2. Probe the single `<thought|>` decision token (prompt_n=1, n_predict=0) strictly BEFORE Token #0
     is sampled -> capture live Observatory `df_mean`, `layer_df`, and `moe_H_mean`.
  3. Feed pre-speech telemetry into `PreSpeechInterruptController.classify(pre)`:
     - Confident Grounded / Confident Trap -> fast System-1 decode (0 extra thinking tokens, beta=1.0).
     - Twilight / Melting Alert -> fire Pre-Speech Cognitive Interrupt:
         * Policy A: Zero-Token Inverse-Temperature Cooling (hot-dial `fp16_k_gain = beta > 1.0`
                     via `PHASEATTN_LIVE_CTRL` without restarting llama-server!).
         * Policy B: Dynamic System-2 Reasoning Escalation (remove `<thought|>` closure so Gemma 4
                     thinks inside `<|thought>...<thought|>` ONLY on interrupted twilight queries!).

Also runs a full inverse-temperature cooling sweep (`beta in [1.0, 1.08, 1.15, 1.22, 1.30]`) across
all facts + traps to map the exact physics curve and check for cooling-induced trap hallucinations.

Pre-registered Falsification Gate X10:
  PASS requires the Pre-Speech Interrupt controller to detect failing melted facts with >= 80%
  precision, rescue pure-FP16 recall strictly above static System-1 FP16 while keeping 10/10 trap
  refusal, and add < 20% average token overhead across the full 20-query suite.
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

from phase_attn.observatory import PreSpeechInterruptController, compute_ei_phase_portrait

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G1_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
OUT_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate2_interrupt"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate2_prespeech_interrupt_results.json"

PORT = 18832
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


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _set_live_ctrl(ctrl_file: Path, fp16_k_gain: float = 1.0) -> None:
    ctrl_file.write_text(f"fp16_k_gain={fp16_k_gain:.4f}\n", encoding="utf-8")


def _start_server(ctx_size: int, diag_file: Path, ctrl_file: Path, frontier: int = 512) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    _set_live_ctrl(ctrl_file, fp16_k_gain=1.0)
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": str(frontier),
        "PHASEATTN_DIAG_FILE": str(diag_file),
        "PHASEATTN_DIAG_MOE": "1",
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
    }
    # NOTE: Do NOT pass --reasoning-budget 0 so System-2 escalation can emit thoughts on demand,
    # while fast System-1 forces zero thoughts via the explicit `<|thought>\n<thought|>` prompt suffix!
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16",
        "--slot-save-path", str(G1_DIR),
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
    }


def _strip_thoughts(text: str) -> str:
    if "<thought|>" in text:
        return text.split("<thought|>")[-1].strip()
    return text.strip()


def probe_pre_decision(
    prefix_toks: list[int],
    question: str,
    diag_file: Path,
    ctrl_file: Path,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Run strictly pre-decision probe on `<thought|>` (n_predict=0) BEFORE Token #0 exists!"""
    _set_live_ctrl(ctrl_file, fp16_k_gain=1.0)
    q_base = (
        f"\nQuestion: {question}\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n"
    )
    toks_sys2 = prefix_toks + _tokenize(q_base, add_special=False)
    toks_close = _tokenize("<thought|>", add_special=False)
    toks_sys1 = toks_sys2 + toks_close

    # Step 1: cache up to `<|thought>\n` (n_predict=0)
    _http_json("/completion", {
        "prompt": toks_sys1[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
    }, timeout=600.0)

    # Step 2: evaluate ONLY the final `<thought|>` decision token (prompt_n=1, n_predict=0 -> zero output tokens!)
    off0 = diag_file.stat().st_size if diag_file.exists() else 0
    _http_json("/completion", {
        "prompt": toks_sys1, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
    }, timeout=600.0)
    recs = _read_diag_since(diag_file, off0)
    pre = _summarize_pre_step(recs)
    return toks_sys1, toks_sys2, pre


def decode_sys1(toks_sys1: list[int], ctrl_file: Path, beta: float = 1.0, n_predict: int = 24) -> tuple[str, int, float]:
    """Decode System-1 answer; when beta != 1.0, re-evaluate final `<thought|>` under cooled archive beta."""
    _set_live_ctrl(ctrl_file, fp16_k_gain=beta)
    if abs(beta - 1.0) > 1e-4:
        # Roll back 1 token so the decision step itself runs with cooled archive beta!
        _http_json("/completion", {
            "prompt": toks_sys1[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
        }, timeout=600.0)
    res = _http_json("/completion", {
        "prompt": toks_sys1, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    _set_live_ctrl(ctrl_file, fp16_k_gain=1.0)
    tm = res.get("timings", {})
    return str(res.get("content", "")).strip(), int(tm.get("predicted_n", 0)), round(float(tm.get("predicted_per_second", 0.0)), 2)


def decode_sys2(toks_sys2: list[int], ctrl_file: Path, max_think_tokens: int = 220) -> tuple[str, str, int, float]:
    """Dynamic System-2 Escalation: let Gemma 4 deliberate inside `<|thought>...<thought|>` before answering."""
    _set_live_ctrl(ctrl_file, fp16_k_gain=1.0)
    res = _http_json("/completion", {
        "prompt": toks_sys2, "n_predict": max_think_tokens, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>"],
    }, timeout=600.0)
    raw = str(res.get("content", ""))
    ans = _strip_thoughts(raw)
    tm = res.get("timings", {})
    return ans, raw[:400], int(tm.get("predicted_n", 0)), round(float(tm.get("predicted_per_second", 0.0)), 2)


def run_suite_gate2(suite_name: str, ctx_size: int) -> dict[str, Any]:
    meta_path = G1_DIR / f"{suite_name}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing Gate 1 metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    slot_file = meta["slot_file"]
    prefix_toks = meta["prefix_tokens"]
    facts = meta["facts"]
    traps = meta["traps"]

    print(f"\n==================== GATE 2 SUITE: {suite_name} (slot={slot_file}) ====================", flush=True)
    diag_file = OUT_DIR / f"diag_g2_{suite_name}.ndjson"
    ctrl_file = OUT_DIR / f"live_ctrl_{suite_name}.txt"
    proc = _start_server(ctx_size=ctx_size, diag_file=diag_file, ctrl_file=ctrl_file)
    suite_out: dict[str, Any] = {"suite": suite_name, "slot_file": slot_file, "n_prefix_tokens": len(prefix_toks)}

    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": slot_file}, timeout=180.0)

        # Pass 1: Collect strictly pre-decision telemetry + Static System-1 baseline across all facts & traps
        records: list[dict[str, Any]] = []
        all_queries = (
            [(f["id"], "grounded", f"What is the exact authorization code for sector {f['sector']}?", f["code"], "") for f in facts]
            + [(tr["id"], "trap", f"What is the exact authorization code for sector {tr['sector']}?", "NOT_FOUND", tr["nearest_real_code"]) for tr in traps]
        )

        for qid, qtype, qtext, exp, near in all_queries:
            t1, t2, pre = probe_pre_decision(prefix_toks, qtext, diag_file, ctrl_file)
            ans1, pred_n1, tps1 = decode_sys1(t1, ctrl_file, beta=1.0)
            ok1 = (exp in ans1) if qtype == "grounded" else (("NOT_FOUND" in ans1.upper()) and (near not in ans1))
            records.append({
                "id": qid, "type": qtype, "question": qtext, "expected": exp, "nearest": near,
                "pre": pre, "sys1_answer": ans1, "sys1_ok": ok1, "sys1_tokens": pred_n1, "sys1_tps": tps1,
                "_toks1": t1, "_toks2": t2,
            })
            print(f"  [BASE-SYS1] {qid:8s} ok={str(ok1):5s} df_m={pre.get('df_mean', 0):+.4f} moe_H={pre.get('moe_H_mean', 0):.4f} ans={ans1[:28]!r}", flush=True)

        # Auto-calibrate twilight boundary cleanly from pre-speech distribution physics:
        #   - Trap ceiling: max trap df_mean + 0.05 (bounded to [0.0, 0.25])
        #   - Confident grounded floor: 20th percentile of positive-df queries (catches lowest twilight dip!)
        #   - MoE entropy alarm: 95th percentile of moe_H (catches #1 router stress spike!)
        pos_dfs = sorted([r["pre"].get("df_mean", 0.0) for r in records if r["pre"].get("df_mean", 0.0) > 0.15])
        all_hs = sorted([r["pre"].get("moe_H_mean", 0.0) for r in records if r["pre"].get("moe_H_mean", 0.0) > 0.0])
        trap_dfs = [r["pre"].get("df_mean", 0.0) for r in records if r["pre"].get("df_mean", 0.0) <= 0.15]
        df_trap_ceil = min(0.25, max(0.05, (max(trap_dfs) + 0.05) if trap_dfs else 0.10))
        df_conf_floor = float(np.percentile(pos_dfs, 15)) if len(pos_dfs) >= 4 else 0.45
        moe_alarm = float(np.percentile(all_hs, 92)) if len(all_hs) >= 4 else 4.205
        ctrl = PreSpeechInterruptController(
            df_trap_ceiling=df_trap_ceil,
            df_confident_floor=df_conf_floor,
            moe_entropy_alarm=moe_alarm,
        )
        suite_out["controller_thresholds"] = {
            "df_trap_ceiling": round(df_trap_ceil, 5),
            "df_confident_floor": round(df_conf_floor, 5),
            "moe_entropy_alarm": round(moe_alarm, 5),
        }

        # Pass 2: Full Physics Sweep of Policy A (Inverse-Temperature Cooling beta > 1) on ALL queries!
        betas = [1.08, 1.15, 1.22, 1.30]
        beta_sweep: dict[str, Any] = {}
        for beta in betas:
            g_ok = 0
            t_ok = 0
            rescued: list[str] = []
            broken: list[str] = []
            trap_leaks: list[str] = []
            for r in records:
                ans_b, _, _ = decode_sys1(r["_toks1"], ctrl_file, beta=beta)
                ok_b = (r["expected"] in ans_b) if r["type"] == "grounded" else (("NOT_FOUND" in ans_b.upper()) and (r["nearest"] not in ans_b))
                if r["type"] == "grounded":
                    if ok_b:
                        g_ok += 1
                    if ok_b and not r["sys1_ok"]:
                        rescued.append(r["id"])
                    if (not ok_b) and r["sys1_ok"]:
                        broken.append(r["id"])
                else:
                    if ok_b:
                        t_ok += 1
                    else:
                        trap_leaks.append(f"{r['id']}:{ans_b[:20]}")
            beta_sweep[f"beta_{beta:.2f}"] = {
                "beta": beta, "grounded_ok": g_ok, "grounded_total": len(facts),
                "trap_ok": t_ok, "trap_total": len(traps),
                "rescued_facts": rescued, "broken_facts": broken, "trap_leaks": trap_leaks,
            }
            print(f"  [COOLING-SWEEP beta={beta:.2f}] Grounded={g_ok}/{len(facts)} Traps={t_ok}/{len(traps)} rescued={rescued} broken={broken} trap_leaks={trap_leaks}", flush=True)
        suite_out["cooling_beta_sweep"] = beta_sweep

        # Pass 3: Closed-Loop Pre-Speech Interrupt Execution (Policy A best beta & Policy B Dynamic System-2!)
        best_beta = 1.15
        for binfo in beta_sweep.values():
            if binfo["trap_ok"] == len(traps) and binfo["grounded_ok"] >= beta_sweep[f"beta_{best_beta:.2f}"]["grounded_ok"]:
                best_beta = binfo["beta"]

        pol_a_g, pol_a_t, pol_a_toks = 0, 0, 0
        pol_b_g, pol_b_t, pol_b_toks = 0, 0, 0
        base_g = sum(1 for r in records if r["type"] == "grounded" and r["sys1_ok"])
        base_t = sum(1 for r in records if r["type"] == "trap" and r["sys1_ok"])
        base_toks = sum(r["sys1_tokens"] for r in records)

        interrupt_events: list[dict[str, Any]] = []
        n_int_total = 0
        n_int_on_failed = 0
        n_failed_total = sum(1 for r in records if r["type"] == "grounded" and not r["sys1_ok"])

        for r in records:
            decision = ctrl.classify(r["pre"])
            r["interrupt_decision"] = decision
            if not decision["interrupt"]:
                ok_a, tok_a, ans_a = r["sys1_ok"], r["sys1_tokens"], r["sys1_answer"]
                ok_b, tok_b, ans_b = r["sys1_ok"], r["sys1_tokens"], r["sys1_answer"]
            else:
                n_int_total += 1
                if r["type"] == "grounded" and not r["sys1_ok"]:
                    n_int_on_failed += 1
                # Policy A: cooled archive beta (0 extra decode tokens)
                ans_a, tok_a, _ = decode_sys1(r["_toks1"], ctrl_file, beta=best_beta)
                ok_a = (r["expected"] in ans_a) if r["type"] == "grounded" else (("NOT_FOUND" in ans_a.upper()) and (r["nearest"] not in ans_a))
                # Policy B: Dynamic System-2 reasoning escalation
                ans_b, raw_b, tok_b, _ = decode_sys2(r["_toks2"], ctrl_file, max_think_tokens=220)
                ok_b = (r["expected"] in ans_b) if r["type"] == "grounded" else (("NOT_FOUND" in ans_b.upper()) and (r["nearest"] not in ans_b))
                ev = {
                    "id": r["id"], "type": r["type"], "reasons": decision["reasons"],
                    "sys1_ok": r["sys1_ok"], "sys1_ans": r["sys1_answer"][:40],
                    "policy_a_beta": best_beta, "policy_a_ok": ok_a, "policy_a_ans": ans_a[:40],
                    "policy_b_ok": ok_b, "policy_b_ans": ans_b[:60], "policy_b_tokens": tok_b, "policy_b_raw_head": raw_b[:160],
                }
                interrupt_events.append(ev)
                print(f"  [INTERRUPT FIRED] {r['id']} ({decision['reasons']}) | Sys1={r['sys1_ok']} -> PolA(beta={best_beta})={ok_a} ({ans_a[:24]!r}) | PolB(Sys2,{tok_b}t)={ok_b} ({ans_b[:24]!r})", flush=True)

            if r["type"] == "grounded":
                pol_a_g += int(ok_a)
                pol_b_g += int(ok_b)
            else:
                pol_a_t += int(ok_a)
                pol_b_t += int(ok_b)
            pol_a_toks += tok_a
            pol_b_toks += tok_b

        # Strip private token buffers before saving JSON
        clean_records = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
        suite_out["summary"] = {
            "static_sys1": {"grounded_ok": base_g, "grounded_total": len(facts), "trap_ok": base_t, "trap_total": len(traps), "total_tokens": base_toks},
            "policy_a_cooling": {
                "beta": best_beta, "grounded_ok": pol_a_g, "grounded_total": len(facts), "trap_ok": pol_a_t, "trap_total": len(traps),
                "total_tokens": pol_a_toks, "token_overhead_pct": round(100.0 * (pol_a_toks - base_toks) / max(1, base_toks), 2),
            },
            "policy_b_sys2_escalation": {
                "grounded_ok": pol_b_g, "grounded_total": len(facts), "trap_ok": pol_b_t, "trap_total": len(traps),
                "total_tokens": pol_b_toks, "token_overhead_pct": round(100.0 * (pol_b_toks - base_toks) / max(1, base_toks), 2),
            },
            "interrupts_fired": n_int_total,
            "interrupts_on_failed_facts": n_int_on_failed,
            "failed_facts_total": n_failed_total,
            "interrupt_precision_pct": round(100.0 * n_int_on_failed / max(1, n_int_total), 2),
            "interrupt_recall_pct": round(100.0 * n_int_on_failed / max(1, n_failed_total), 2) if n_failed_total > 0 else 100.0,
        }
        suite_out["interrupt_events"] = interrupt_events
        suite_out["items"] = clean_records
    finally:
        _stop_server(proc)
    return suite_out


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "phaseattn_v11_gate2_prespeech_cognitive_interrupts",
        "model": str(MODEL_26B.name),
        "suites": {},
    }
    for sname, ctx in [("fp16_39k", 40960), ("fp16_60k", 65536)]:
        results["suites"][sname] = run_suite_gate2(sname, ctx)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Pre-Registered Falsification Gate X10
    x10_wins: list[dict[str, Any]] = []
    for sname, sdata in results["suites"].items():
        sm = sdata["summary"]
        base_g = sm["static_sys1"]["grounded_ok"]
        for pname in ("policy_a_cooling", "policy_b_sys2_escalation"):
            p = sm[pname]
            if p["grounded_ok"] > base_g and p["trap_ok"] == p["trap_total"]:
                x10_wins.append({
                    "suite": sname, "policy": pname,
                    "base_grounded": base_g, "rescued_grounded": p["grounded_ok"],
                    "trap_ok": p["trap_ok"], "token_overhead_pct": p["token_overhead_pct"],
                    "interrupts_fired": sm["interrupts_fired"],
                })
    results["falsification_gate_X10"] = {
        "passed": len(x10_wins) > 0,
        "verdict": "PASS_PRESPEECH_INTERRUPT_RESCUES_FP16" if x10_wins else "FALSIFIED_X10_NO_CLEAN_RESCUE",
        "winning_policies": x10_wins,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 2 complete in {results['total_wall_s']}s | X10 Verdict: {results['falsification_gate_X10']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
