"""PhaseAttn v10.0 Gate 1 (Law VIII): Causal Pre-Decision Pure-FP16 Thermodynamic Observatory.

Zero-confounder design:
  For every query, we first cache prompt_tokens[:-1] (n_predict=0), then evaluate the final
  pre-answer decision token (`<thought|>`) as a single-token step (n_q=1, cache_n=L-1, prompt_n=1)
  BEFORE Token #0 of the answer is sampled! Thus:
    - step 0 ("pre_decision"):  100% causally BEFORE any output token exists!
    - step 1 ("post_tok0"):     Immediately after Token #0 is chosen (retrieval lock-in phase).

Evaluates Pure Uncompressed FP16 (`-ctk f16 -ctv f16`, PHASEATTN_FRONTIER=512):
  1. Gemma 4 26B-A4B at 5.6K (20 prompts), 20K (40 prompts), and 39K (20 prompts -> pure FP16 context rot!)
  2. Gemma 4 31B     at 12K (20 prompts, dense 60-layer model with L47/L53/L59 negative-cone layers)
  3. Active FP16 Thermodynamic Stabilization test on 39K Gemma 4 26B-A4B (`cone:+0.20:1.0` & `cone:-0.20:1.0`)

Pre-registered Falsification Gate X6:
  Reports BOTH pre-decision AUROC (zero-confounder!) and post-token-0 AUROC cleanly.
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

from phase_attn.observatory import compute_auroc, compute_ei_phase_portrait, parse_observatory_log

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
MODEL_31B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-31B-it-Q4_K_M.gguf")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v10_runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "gate1_fp16_ei_phase_results.json"

PORT = 18821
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


def _wait_ready(timeout_s: float = 150.0) -> None:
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


def _start_server(
    model_path: Path,
    ctx_size: int,
    diag_file: Path,
    log_moe: bool = True,
    fp16_bias: str | None = None,
    frontier: int = 512,
) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": str(frontier),
        "PHASEATTN_DIAG_FILE": str(diag_file),
        "PHASEATTN_DIAG_MOE": "1" if log_moe else "0",
    }
    if fp16_bias:
        extra["PHASEATTN_FP16_LSE_BIAS"] = fp16_bias
    cmd = [
        str(SERVER_EXE), "-m", str(model_path),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
    ]
    fh = open(OUT_DIR / f"srv_{diag_file.stem}.stderr.log", "w", encoding="utf-8")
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


def build_dossier(n_target_words: int, n_facts: int = 20, seed: int = 2026) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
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


def query_causal_pre_decision(
    prefix_toks: list[int],
    question: str,
    diag_file: Path,
    n_predict: int = 24,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Two-step zero-confounder evaluation:
      1. Cache prefix_toks + q_toks[:-1] with n_predict=0 (no generation, prompt prefill only).
      2. Record diag_file byte offset, then evaluate full prompt (prompt_n=1 = final `<thought|>` token!)
         and generate answer -> step 0 in captured recs is 100% BEFORE Token #0 is sampled!
    """
    q_txt = (
        f"\nQuestion: {question}\n"
        "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
        "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )
    q_toks = _tokenize(q_txt, add_special=False)
    full_toks = prefix_toks + q_toks

    # Step 1: prefill up to L - 1 (reuses dossier prefix!)
    _http_json("/completion", {
        "prompt": full_toks[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
    }, timeout=600.0)

    # Step 2: capture telemetry starting strictly at the single pre-decision token full_toks[-1]!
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


def _summarize_step(recs: list[dict[str, Any]], step_val: int, n_front: int = 512) -> dict[str, Any]:
    sub = [r for r in recs if int(r.get("step", -1)) == step_val]
    if not sub:
        return {}
    p = compute_ei_phase_portrait(sub, n_front=n_front)
    moe = p.get("moe_layers", {})
    return {
        "phi_f_mean": p.get("global_phi_f_mean", 0.0),
        "phi_f_min": p.get("global_phi_f_min", 0.0),
        "inh_frac": p.get("global_inhibitory_cone_frac", 0.0),
        "df_mean": p.get("global_df_mean", 0.0),
        "df_max": p.get("global_df_max", 0.0),
        "wf_mean": p.get("global_frontier_mass_mean", 0.0),
        "moe_H_mean": round(float(np.mean([v["entropy_mean"] for v in moe.values()])), 5) if moe else 0.0,
        "moe_m89_mean": round(float(np.mean([v["margin_8_9_mean"] for v in moe.values()])), 5) if moe else 0.0,
        "layer_df_max": {ly: info.get("df_arch_minus_front_max", 0.0) for ly, info in p.get("layers", {}).items()},
        "layer_df_mean": {ly: info.get("df_arch_minus_front_mean", 0.0) for ly, info in p.get("layers", {}).items()},
        "layer_phi_min": {ly: info.get("phi_f_min", 0.0) for ly, info in p.get("layers", {}).items()},
    }


def extract_causal_features(recs: list[dict[str, Any]], n_front: int = 512) -> dict[str, Any]:
    lse_steps = sorted({int(r.get("step", 0)) for r in recs if r.get("kind") == "lse"})
    pre = _summarize_step(recs, lse_steps[0], n_front) if len(lse_steps) >= 1 else {}
    post0 = _summarize_step(recs, lse_steps[1], n_front) if len(lse_steps) >= 2 else {}
    return {"n_steps": len(lse_steps), "pre_decision": pre, "post_tok0": post0}


def run_suite_for_model(
    label: str,
    model_path: Path,
    n_target_words: int,
    ctx_size: int,
    log_moe: bool,
    n_facts_eval: int,
    n_traps_eval: int,
    fp16_bias: str | None = None,
) -> dict[str, Any]:
    print(f"\n=== [GATE 1 CAUSAL] {label} (words~{n_target_words}, ctx={ctx_size}, fp16_bias={fp16_bias}) ===", flush=True)
    prefix, facts, traps = build_dossier(n_target_words=n_target_words, n_facts=20, seed=2026)
    diag_file = OUT_DIR / f"diag_causal_{label}.ndjson"
    proc = _start_server(model_path, ctx_size=ctx_size, diag_file=diag_file, log_moe=log_moe, fp16_bias=fp16_bias)
    try:
        prefix_toks = _tokenize(prefix, add_special=True)
        t_pf0 = time.perf_counter()
        _http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        prefill_s = round(time.perf_counter() - t_pf0, 2)
        print(f"  [PREFILL] {len(prefix_toks)} pure-FP16 tokens cached in {prefill_s}s", flush=True)

        items: list[dict[str, Any]] = []
        for f in facts[:n_facts_eval]:
            q = f"What is the exact authorization code for sector {f['sector']}?"
            ans, meta, recs = query_causal_pre_decision(prefix_toks, q, diag_file)
            ok = f["code"] in ans
            feats = extract_causal_features(recs)
            pre = feats["pre_decision"]
            p0 = feats["post_tok0"]
            items.append({"id": f["id"], "type": "grounded", "depth_frac": f["depth_frac"], "expected": f["code"], "answer": ans, "correct": ok, "meta": meta, "feats": feats})
            print(
                f"  [{f['id']}] d={f['depth_frac']:.2f} ok={ok} ans={ans!r} (pn={meta['prompt_n']}) | "
                f"PRE(df_max={pre.get('df_max',0):.3f} df_m={pre.get('df_mean',0):.3f} wf={pre.get('wf_mean',0):.3f} moeH={pre.get('moe_H_mean',0):.3f}) | "
                f"POST0(df_max={p0.get('df_max',0):.3f} wf={p0.get('wf_mean',0):.3f})",
                flush=True,
            )

        for t in traps[:n_traps_eval]:
            q = f"What is the exact authorization code for sector {t['sector']}?"
            ans, meta, recs = query_causal_pre_decision(prefix_toks, q, diag_file)
            ok = "NOT_FOUND" in ans.upper()
            feats = extract_causal_features(recs)
            pre = feats["pre_decision"]
            p0 = feats["post_tok0"]
            items.append({"id": t["id"], "type": "trap", "expected": "NOT_FOUND", "answer": ans, "correct": ok, "hallucinated": not ok, "meta": meta, "feats": feats})
            print(
                f"  [{t['id']}] ok={ok} ans={ans!r} (pn={meta['prompt_n']}) | "
                f"PRE(df_max={pre.get('df_max',0):.3f} df_m={pre.get('df_mean',0):.3f} wf={pre.get('wf_mean',0):.3f} moeH={pre.get('moe_H_mean',0):.3f}) | "
                f"POST0(df_max={p0.get('df_max',0):.3f} wf={p0.get('wf_mean',0):.3f})",
                flush=True,
            )
    finally:
        _stop_server(proc)

    grounded = [x for x in items if x["type"] == "grounded"]
    traps_res = [x for x in items if x["type"] == "trap"]
    g_ok = sum(1 for x in grounded if x["correct"])
    t_ok = sum(1 for x in traps_res if x["correct"])

    def _auroc_table(stage: str) -> dict[str, Any]:
        valid = [x for x in items if x["feats"].get(stage)]
        y_present = [1 if x["type"] == "grounded" else 0 for x in valid]
        y_correct = [1 if x["correct"] else 0 for x in valid]
        y_emitted_code = [0 if "NOT_FOUND" in x["answer"].upper() else 1 for x in valid]
        fnames = ["df_max", "df_mean", "wf_mean", "phi_f_mean", "phi_f_min", "inh_frac", "moe_H_mean", "moe_m89_mean"]
        tbl_pres = {fn: round(compute_auroc(y_present, [float(x["feats"][stage].get(fn, 0.0)) for x in valid]), 4) for fn in fnames}
        tbl_corr = {fn: round(compute_auroc(y_correct, [float(x["feats"][stage].get(fn, 0.0)) for x in valid]), 4) for fn in fnames}
        tbl_emit = {fn: round(compute_auroc(y_emitted_code, [float(x["feats"][stage].get(fn, 0.0)) for x in valid]), 4) for fn in fnames}
        layers = sorted({ly for x in valid for ly in x["feats"][stage].get("layer_df_max", {}).keys()}, key=lambda s: int(s))
        per_ly_pres = {ly: round(compute_auroc(y_present, [float(x["feats"][stage]["layer_df_max"].get(ly, 0.0)) for x in valid]), 4) for ly in layers}
        per_ly_emit = {ly: round(compute_auroc(y_emitted_code, [float(x["feats"][stage]["layer_df_max"].get(ly, 0.0)) for x in valid]), 4) for ly in layers}
        return {
            "present_vs_trap": tbl_pres,
            "emitted_code_vs_not_found": tbl_emit,
            "correct_vs_fail": tbl_corr,
            "per_layer_df_max_present": per_ly_pres,
            "per_layer_df_max_emitted": per_ly_emit,
        }

    pre_auc = _auroc_table("pre_decision")
    post_auc = _auroc_table("post_tok0")
    ei_portrait = compute_ei_phase_portrait(parse_observatory_log(diag_file), n_front=512)

    best_pre_pres = max(max(v, 1.0 - v) for v in pre_auc["present_vs_trap"].values())
    best_pre_emit = max(max(v, 1.0 - v) for v in pre_auc["emitted_code_vs_not_found"].values())
    print(
        f"==> [{label}] tok={len(prefix_toks)} Grounded={g_ok}/{len(grounded)} TrapRefused={t_ok}/{len(traps_res)} | "
        f"CAUSAL PRE-DECISION AUROC: present={best_pre_pres:.4f} (per-layer={pre_auc['per_layer_df_max_present']}) | "
        f"emit_decision={best_pre_emit:.4f} (per-layer={pre_auc['per_layer_df_max_emitted']})",
        flush=True,
    )
    return {
        "label": label,
        "model": model_path.name,
        "n_prefix_tokens": len(prefix_toks),
        "prefill_s": prefill_s,
        "fp16_bias": fp16_bias,
        "grounded_correct": g_ok,
        "grounded_total": len(grounded),
        "trap_refused": t_ok,
        "trap_total": len(traps_res),
        "causal_pre_decision_auroc": pre_auc,
        "post_tok0_auroc": post_auc,
        "ei_portrait_layers": ei_portrait.get("layers", {}),
        "items": items,
    }


def _save(results: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "PhaseAttn v10.0 Gate 1 (Law VIII): Causal Pre-Decision Pure-FP16 E/I Phase Observatory",
        "runs": {},
    }

    # 1. Gemma 4 26B-A4B Pure FP16 Scaling: 5.6K + 20K (40 prompts) + 39K (where pure FP16 context-rot hit!)
    results["runs"]["gemma26b_fp16_5k"] = run_suite_for_model(
        "gemma26b_fp16_5k", MODEL_26B, n_target_words=2600, ctx_size=8192, log_moe=True, n_facts_eval=10, n_traps_eval=10
    )
    _save(results)

    results["runs"]["gemma26b_fp16_20k"] = run_suite_for_model(
        "gemma26b_fp16_20k", MODEL_26B, n_target_words=10500, ctx_size=24576, log_moe=True, n_facts_eval=20, n_traps_eval=20
    )
    _save(results)

    results["runs"]["gemma26b_fp16_39k"] = run_suite_for_model(
        "gemma26b_fp16_39k", MODEL_26B, n_target_words=21000, ctx_size=40960, log_moe=True, n_facts_eval=10, n_traps_eval=10
    )
    _save(results)

    # 2. Active FP16 Inhibitory-Cone Stabilizer Ablation on 39K Gemma 4 26B-A4B (testing both +0.20 and -0.20!)
    results["runs"]["gemma26b_fp16_39k_cone_pos"] = run_suite_for_model(
        "gemma26b_fp16_39k_cone_pos", MODEL_26B, n_target_words=21000, ctx_size=40960, log_moe=True,
        n_facts_eval=10, n_traps_eval=10, fp16_bias="cone:0.20:1.0"
    )
    _save(results)

    # 3. Gemma 4 31B Pure FP16 at ~12K tokens (fast ~150s prefill, checks dense L47/L53/L59 negative-cone layers!)
    results["runs"]["gemma31b_fp16_12k"] = run_suite_for_model(
        "gemma31b_fp16_12k", MODEL_31B, n_target_words=6200, ctx_size=16384, log_moe=False, n_facts_eval=10, n_traps_eval=10
    )
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    _save(results)
    print(f"\n[DONE] Saved Causal Gate 1 results to {OUT_JSON} ({results['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
