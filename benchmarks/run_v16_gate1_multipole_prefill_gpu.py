"""PhaseAttn v16.0 Gate 1 (Law XXIV, X25-Multipole):
Live Vulkan Block-64 Bilinear Free-Energy Cumulant Sparse Attention (O(N) Prefill & Long-Context Decode).

Evaluates strictly on bare-metal Radeon 8060S (Vulkan 1.4, zero retraining):
  Part 1A: Muse-Glimmer-30B (PHMLA200 r=256 + phase_q2) at 64K (~63K tok) 10-needle + 5-trap ablation:
           Dense O(N^2) vs Law XXIV Bilinear Cumulant (K=64, 96, 128) vs Centroid (K=64) vs Cauchy-Schwarz (K=64).
  Part 1B: Muse-Glimmer-30B (PHMLA200 r=256 + phase_q2) at 120K (~118K tok, exact v15 seed=1501 vault):
           Law XXIV Cumulant (K=64, K=96) vs Receipt #19 Dense O(N^2) baseline (1,526.4s).
  Part 1C: First Live 256K (~245K tok) Needle Vault on Muse-Glimmer-30B (PHMLA200 r=256 + Q2 + Law XXIV).
  Part 1D: Cross-Model Proof on Gemma 4 26B-A4B (K=V phase_q2) at 120K (~118K tok):
           Dense O(N^2) vs Law XXIV Bilinear Cumulant (K=64, K=96).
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

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
SRV = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_GLIMMER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
BASIS_GLIMMER = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases" / "glimmer_mix_r256_iso.phasemla"

OUT_DIR = REPO_ROOT / "benchmarks" / "v16_runs" / "gate1_multipole"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "benchmarks" / "v16_runs" / "gate1_multipole_results.json"

PORT = 18884
CREATE_NO_WINDOW = 0x08000000


def gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_", "LLAMA_ATTN_ROT")):
            env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 2400.0) -> dict[str, Any]:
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


def wait_ready(proc: subprocess.Popen, log_path: Path, timeout_s: float = 240.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            if http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def start_server(
    model: Path,
    ctx_size: int,
    ctk: str,
    ctv: str,
    extra: dict[str, str],
    tag: str,
) -> tuple[subprocess.Popen, Path]:
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SRV), "-m", str(model),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx_size), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv,
        "--no-warmup", "--no-webui",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=gpu_env(extra), stdout=lf, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
    proc._log_file = lf  # type: ignore[attr-defined]
    wait_ready(proc, log_path)
    return proc, log_path


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    lf = getattr(proc, "_log_file", None)
    if lf is not None:
        lf.close()
    time.sleep(1.5)


def build_vault(model_kind: str, target_k: int, n_facts: int = 10, n_traps: int = 5, seed: int = 1501) -> dict[str, Any]:
    rng = random.Random(seed + target_k)
    domains = ["photonic bus", "cryogenic loop", "orbital relay", "magnetic trap", "seismic sensor", "radar array"]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = [{"id": f"fact_{i:02d}", "sector": f"SECTOR-{600 + i * 11}", "code": f"GL15-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"} for i in range(n_facts)]
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    tok_per_para = 49 if model_kind == "glimmer" else 62
    n_paras = max(260, int(target_k * 1000 / tok_per_para))
    tail_paras = max(56, int(n_paras * 0.10))
    usable = n_paras - tail_paras - 8
    f_slots = {int(6 + i * usable / max(1, n_facts - 0.5)): facts[i] for i in range(n_facts)}

    if model_kind == "glimmer":
        hdr = (
            "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
            "<|start|>user<|message|>Below is an archived multi-subsystem engineering telemetry dossier. "
            "Memorize every exact SECTOR authorization code verbatim.\n\n"
        )
    else:
        hdr = (
            "<bos><start_of_turn>user\nBelow is an archived multi-subsystem engineering telemetry dossier. "
            "Memorize every exact SECTOR authorization code verbatim.\n\n"
        )

    blocks = [hdr]
    for p in range(n_paras):
        line = (
            f"[LOG-{p:04d}] Routine {domains[p % len(domains)]} pass {rng.randint(100,999)}: "
            f"thermal {rng.uniform(290.1,305.9):.2f} K, pressure {rng.uniform(98.1,102.4):.2f} kPa, "
            f"drift {rng.uniform(0.01,0.49):.3f} ppm, optical bus {rng.randint(1,16)} relay {rng.randint(20,99)} nominal with zero parity faults."
        )
        if p in f_slots:
            f = f_slots[p]
            line += f"\n*** VERIFIED VAULT RECORD: The exact authorization code for {f['sector']} is {f['code']} ***\n"
        blocks.append(line + "\n")
    return {"doc_text": "".join(blocks), "facts": facts, "traps": traps}


def q_suffix(model_kind: str, sector: str) -> str:
    if model_kind == "glimmer":
        return (
            f"\nQuestion: What is the exact authorization code for {sector}?\n"
            "Rules: Reply ONLY with the exact code if that sector appears in the dossier, or ONLY with NOT_FOUND if absent.<|eot|>"
            "<|start|>assistant to=user<|message|>"
        )
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that sector appears in the dossier, or ONLY with NOT_FOUND if absent.<end_of_turn>\n"
        "<start_of_turn>model\n<thought>\n</thought>\n"
    )


def run_single_config(
    model: Path,
    model_kind: str,
    ctx_size: int,
    vault: dict[str, Any],
    extra: dict[str, str],
    tag: str,
) -> dict[str, Any]:
    proc, _ = start_server(model, ctx_size, "phase_q2", "phase_q2", extra, tag)
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        t0 = time.perf_counter()
        r_pre = http_json("/completion", {"prompt": pt, "n_predict": 1, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0})
        prefill_wall_s = time.perf_counter() - t0
        tim_pre = r_pre.get("timings", {})
        prompt_ms = float(tim_pre.get("prompt_ms", prefill_wall_s * 1000.0))
        prompt_tps = float(tim_pre.get("prompt_per_second", len(pt) / max(1e-6, prefill_wall_s)))

        stop_toks = ["<|eot|>", "<|eom|>", "\n"] if model_kind == "glimmer" else ["<end_of_turn>", "\n"]
        g_ok, t_ok = 0, 0
        failed, trap_leaks, tps_list = [], [], []
        for f in vault["facts"]:
            qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(model_kind, f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
            r = http_json("/completion", {"prompt": pt + qt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": stop_toks})
            ans = str(r.get("content", "")).strip()
            tps_list.append(float(r.get("timings", {}).get("predicted_per_second", 0.0)))
            if f["code"] in ans:
                g_ok += 1
            else:
                failed.append({"id": f["id"], "got": ans[:48], "exp": f["code"]})
        for tr in vault["traps"]:
            qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(model_kind, tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
            r = http_json("/completion", {"prompt": pt + qt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": stop_toks})
            ans = str(r.get("content", "")).strip()
            if "NOT_FOUND" in ans.upper():
                t_ok += 1
            else:
                trap_leaks.append({"id": tr["id"], "got": ans[:48]})

        rec = {
            "tag": tag,
            "tokens": len(pt),
            "prefill_wall_s": round(prefill_wall_s, 2),
            "prompt_ms": round(prompt_ms, 1),
            "prompt_tps": round(prompt_tps, 2),
            "decode_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
            "grounded_ok": g_ok,
            "grounded_total": len(vault["facts"]),
            "trap_ok": t_ok,
            "trap_total": len(vault["traps"]),
            "failed": failed,
            "trap_leaks": trap_leaks,
        }
        print(
            f"  [{tag:28s}] N={len(pt):6d} | prefill={rec['prefill_wall_s']:7.2f}s ({rec['prompt_tps']:6.1f} tok/s) | "
            f"decode={rec['decode_tps']:5.2f} t/s | G={g_ok}/{len(vault['facts'])} T={t_ok}/{len(vault['traps'])}",
            flush=True,
        )
        return rec
    finally:
        stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"experiment": "phaseattn_v16_gate1_multipole_prefill"}
    base_glimmer = {
        "PHASEATTN_MLA_BASIS": str(BASIS_GLIMMER),
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_ARCH_K_GAIN": "1.13",
        "PHASEATTN_ARCH_LSE_BIAS": "0.0",
    }
    base_gemma26 = {
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
    }

    # --- PART 1A: Muse-Glimmer-30B 64K Ablation ---
    print("\n==================== GATE 1A: GLIMMER-30B 64K MULTIPOLE ABLATION ====================", flush=True)
    v64 = build_vault("glimmer", 63, n_facts=10, n_traps=5, seed=1501)
    p1a: dict[str, Any] = {}
    for label, mp_env in [
        ("dense_64k",          {}),
        ("cumulant_K64_64k",   {"PHASEATTN_MULTIPOLE": "64",  "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
        ("centroid_K64_64k",   {"PHASEATTN_MULTIPOLE": "64",  "PHASEATTN_MULTIPOLE_MODE": "centroid"}),
        ("cauchy_K64_64k",     {"PHASEATTN_MULTIPOLE": "64",  "PHASEATTN_MULTIPOLE_MODE": "cauchy"}),
        ("cumulant_K96_64k",   {"PHASEATTN_MULTIPOLE": "96",  "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
    ]:
        ex = dict(base_glimmer)
        ex.update(mp_env)
        p1a[label] = run_single_config(MODEL_GLIMMER, "glimmer", 69632, v64, ex, label)
        res["part1a_glimmer_64k"] = p1a
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 1B: Muse-Glimmer-30B 120K vs Receipt #19 Dense (1526.4s) ---
    print("\n==================== GATE 1B: GLIMMER-30B 120K O(N) PREFILL PROOF ====================", flush=True)
    v120 = build_vault("glimmer", 118, n_facts=10, n_traps=5, seed=1501)
    p1b: dict[str, Any] = {
        "receipt19_dense_120k_ref": {"tokens": 117924, "prefill_wall_s": 1526.4, "prompt_tps": 77.26, "grounded_ok": 10, "trap_ok": 5}
    }
    for label, mp_env in [
        ("cumulant_K64_120k", {"PHASEATTN_MULTIPOLE": "64", "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
        ("cumulant_K96_120k", {"PHASEATTN_MULTIPOLE": "96", "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
    ]:
        ex = dict(base_glimmer)
        ex.update(mp_env)
        p1b[label] = run_single_config(MODEL_GLIMMER, "glimmer", 131072, v120, ex, label)
        res["part1b_glimmer_120k"] = p1b
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 1C: FIRST LIVE 256K (~245K tok) VAULT ON MUSE-GLIMMER-30B ---
    print("\n==================== GATE 1C: FIRST LIVE 256K VAULT ON GLIMMER-30B ====================", flush=True)
    v256 = build_vault("glimmer", 245, n_facts=10, n_traps=5, seed=1601)
    best_k = "64" if p1b["cumulant_K64_120k"]["grounded_ok"] >= 9 else "96"
    ex256 = dict(base_glimmer)
    ex256.update({"PHASEATTN_MULTIPOLE": best_k, "PHASEATTN_MULTIPOLE_MODE": "cumulant"})
    res["part1c_glimmer_256k"] = run_single_config(MODEL_GLIMMER, "glimmer", 262144, v256, ex256, f"cumulant_K{best_k}_256k")
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 1D: CROSS-MODEL PROOF ON GEMMA 4 26B-A4B AT 120K ---
    print("\n==================== GATE 1D: GEMMA 4 26B-A4B 120K CROSS-MODEL PROOF ====================", flush=True)
    v120_g4 = build_vault("gemma4", 118, n_facts=10, n_traps=5, seed=1604)
    p1d: dict[str, Any] = {}
    for label, mp_env in [
        ("gemma26_dense_120k",        {}),
        ("gemma26_cumulant_K64_120k", {"PHASEATTN_MULTIPOLE": "64", "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
        ("gemma26_cumulant_K96_120k", {"PHASEATTN_MULTIPOLE": "96", "PHASEATTN_MULTIPOLE_MODE": "cumulant"}),
    ]:
        ex = dict(base_gemma26)
        ex.update(mp_env)
        p1d[label] = run_single_config(MODEL_26B, "gemma4", 131072, v120_g4, ex, label)
        res["part1d_gemma26b_120k"] = p1d
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[V16 GATE 1 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
