"""PhaseAttn v14.0 Gate 1 (Law XIX): Live Bare-Metal Vulkan Zero-Train Post-Hoc MLA on Gemma 4 31B.

Zero decompression in VRAM! Matrix-Absorbed live FlashAttention (HSK=640, HSV=512) with zero-shot
WikiText-2 .phasemla bases (PHMLA100) running unmodified Gemma 4 31B Q4_K_M on Radeon 8060S:
  Part 1A: Exact 256K (262,144 tok) live KV VRAM allocation (Stock vs 4.00x MLA-F16 vs 28.44x MLA+Q2 vs 56.89x MLA+E8)
  Part 1B: Live 16K (~14.5K tok) 10-Needle + 5-Trap Vault (all needles buried strictly BEFORE the FP16 frontier!):
           - baseline_keqv_f16 (Uncompressed FP16 K=V Oracle)
           - live_mla_r512_f16 (4.00x pure-FP16 live Vulkan MLA)
           - live_mla_r512_iso_q2_w512 (Flagship 28.44x archive / 0.713 GiB global ISO-MLA + phase_q2 + W=512)
           - live_mla_r512_raw_q2_w512 (Causal Ablation X19-Iso: Raw PCA U_r + phase_q2 + W=512)
           - live_mla_r512_iso_e8_w1024 (Extreme Frontier X19-Floor: 56.89x archive / 0.371 GiB global ISO-MLA + phase_e8 + W=1024)
  Part 1C: Official llama-bench Live 16K & 32K Decode Speed (tg32) head-to-head
  Part 1D: Blind CODE-EXEC-24 Python Execution Suite on Flagship ISO-MLA + phase_q2 (0.713 GiB @ 256K)
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
BIN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin")
SRV = BIN / "llama-server.exe"
BENCH = BIN / "llama-bench.exe"
COMP = BIN / "llama-completion.exe"
MODEL_31B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-31B-it-Q4_K_M.gguf")
BLIND_SCRIPT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\scripts\bench_blind_intelligence.py")

BASES_DIR = PHASE_ATTN / "benchmarks" / "v14_runs" / "bases"
B31_ISO = BASES_DIR / "gemma31b_wt2_r512_iso.phasemla"
B31_RAW = BASES_DIR / "gemma31b_wt2_r512_raw.phasemla"

OUT_DIR = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate1_31b_mla"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate1_live_mla_31b_results.json"

PORT = 18861
CREATE_NO_WINDOW = 0x08000000


def gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_", "LLAMA_ATTN_ROT")):
            env.pop(k, None)
    env.update(extra)
    return env


def cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    return env


def http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 1200.0) -> dict[str, Any]:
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


def wait_ready(timeout_s: float = 240.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def start_server(ctx_size: int, ctk: str, ctv: str, extra: dict[str, str], tag: str) -> subprocess.Popen:
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SRV), "-m", str(MODEL_31B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx_size), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv,
        "--reasoning-budget", "0", "--no-webui",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=gpu_env(extra), stdout=lf, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
    proc._log_file = lf  # type: ignore[attr-defined]
    wait_ready()
    return proc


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


def build_16k_vault_31b(seed: int = 1414) -> dict[str, Any]:
    """Fresh 15K-token 10-needle + 5-trap technical archive. All 10 needles sit >2,200 tokens before the end."""
    rng = random.Random(seed)
    domains = [
        "orbital telemetry", "cryogenic cooling", "photonic waveguide", "seismic array",
        "magnetic confinement", "acoustic bathymetry", "radar interferometry", "isotope separation",
    ]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = []
    for i in range(10):
        sec = f"SECTOR-{300 + i * 11}"
        code = f"V14-{rng.randint(1000, 9999)}-{materials[i]}-{rng.randint(10, 99)}"
        facts.append({"id": f"fact_{i:02d}", "sector": sec, "code": code})
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{810 + i * 13}"} for i in range(5)]

    blocks: list[str] = [
        "<|turn>user\nBelow is an archived multi-subsystem engineering telemetry dossier. "
        "Memorize every exact SECTOR authorization code verbatim.\n\n"
    ]
    n_paras = 190
    fact_slots = [int(8 + i * 16) for i in range(10)]  # spans 8..152 out of 190 -> leaves ~2,800 tok tail past fact_09!
    fact_by_para = {fact_slots[i]: facts[i] for i in range(10)}
    for p in range(n_paras):
        dom = domains[p % len(domains)]
        line = (
            f"[LOG-{p:03d}] Routine {dom} calibration pass {rng.randint(100,999)}: "
            f"thermal stability {rng.uniform(290.1, 305.9):.2f} K, pressure {rng.uniform(98.1, 102.4):.2f} kPa, "
            f"harmonic drift {rng.uniform(0.01, 0.49):.3f} ppm, flux balance nominal across bus {rng.randint(1,16)} "
            f"and optical relay line {rng.randint(20,99)} with zero parity faults recorded during diagnostic sweep."
        )
        if p in fact_by_para:
            f = fact_by_para[p]
            line += f"\n*** VERIFIED VAULT RECORD: The exact authorization code for {f['sector']} is {f['code']} ***\n"
        blocks.append(line + "\n")
    return {"doc_text": "".join(blocks), "facts": facts, "traps": traps}


def prompt_q(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that exact sector appears in the dossier, "
        "or ONLY with NOT_FOUND if that sector does not appear.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def part_1a_256k_vram() -> list[dict[str, Any]]:
    print("\n==================== GATE 1A: 31B EXACT 256K LIVE KV VRAM ====================", flush=True)
    configs = [
        ("live_mla_r512_f16",         "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(B31_ISO)}),
        ("live_mla_r512_iso_q2_w512", "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_iso_e8_w1024","phase_e8", "phase_e8", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows = []
    for label, ctk, ctv, ex in configs:
        cmd = [
            str(COMP), "-m", str(MODEL_31B), "-ngl", "99", "-fa", "on",
            "-c", "262144", "-b", "512", "-ub", "512",
            "-ctk", ctk, "-ctv", ctv, "--temp", "0", "-n", "4", "-no-cnv", "--verbose", "-p", "Hello",
        ]
        r = subprocess.run(cmd, env=gpu_env(ex), capture_output=True, text=True, timeout=180, creationflags=CREATE_NO_WINDOW)
        glb_mib, swa_mib, basis_mib = None, None, None
        for line in r.stderr.splitlines():
            m = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(262144 cells", line)
            if m:
                glb_mib = float(m.group(1))
            m2 = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*\d+ cells,\s*50 layers", line)
            if m2:
                swa_mib = float(m2.group(1))
            m3 = re.search(r"MLA bases uploaded to GPU.*,\s*([0-9.]+)\s*MiB", line)
            if m3:
                basis_mib = float(m3.group(1))
        tot_gib = round(((glb_mib or 0.0) + (swa_mib or 0.0)) / 1024.0, 3)
        glb_gib = round((glb_mib or 0.0) / 1024.0, 3)
        rec = {
            "label": label, "rc": r.returncode,
            "global_kv_mib": glb_mib, "global_kv_gib": glb_gib,
            "swa_kv_mib": swa_mib, "total_kv_gib": tot_gib,
            "mla_basis_mib": basis_mib,
            "global_cut_vs_f16": round(20480.0 / glb_mib, 2) if glb_mib else None,
            "total_cut_vs_f16": round(21.172 / tot_gib, 2) if tot_gib else None,
        }
        rows.append(rec)
        print(f"  [{label:28s}] glb={glb_mib:.2f} MiB ({glb_gib:.3f} GiB, {rec['global_cut_vs_f16']}x) | swa={swa_mib} MiB | tot={tot_gib:.3f} GiB ({rec['total_cut_vs_f16']}x) | basis={basis_mib} MiB", flush=True)
    return rows


def part_1b_live_16k_vault() -> dict[str, Any]:
    print("\n==================== GATE 1B: 31B LIVE 16K 10-NEEDLE + 5-TRAP VAULT ====================", flush=True)
    vault = build_16k_vault_31b(seed=1414)
    configs = [
        ("baseline_keqv_f16",          "f16",      "f16",      {"PHASEATTN_GEMMA4_KEQV": "1", "PHASEATTN_FRONTIER": "512"}),
        ("live_mla_r512_f16",          "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "512"}),
        ("live_mla_r512_iso_q2_w512",  "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_raw_q2_w512",  "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B31_RAW), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_iso_e8_w1024", "phase_e8", "phase_e8", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows: dict[str, Any] = {}
    n_tok = 0
    for label, ctk, ctv, ex in configs:
        proc = start_server(18432, ctk, ctv, ex, label)
        try:
            tok_r = http_json("/tokenize", {"content": vault["doc_text"], "add_special": True, "parse_special": True})
            prefix_toks = [int(t) for t in tok_r["tokens"]]
            n_tok = len(prefix_toks)
            t_pre = time.perf_counter()
            http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t_pre

            g_ok, t_ok = 0, 0
            failed, trap_leaks, tps_list = [], [], []
            for f in vault["facts"]:
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q(f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + q_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                if f["code"] in ans:
                    g_ok += 1
                else:
                    failed.append({"id": f["id"], "got": ans[:48], "exp": f["code"]})
                tim = r.get("timings", {})
                if tim.get("predicted_per_second"):
                    tps_list.append(float(tim["predicted_per_second"]))

            for tr in vault["traps"]:
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + q_toks, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                if "NOT_FOUND" in ans.upper():
                    t_ok += 1
                else:
                    trap_leaks.append({"id": tr["id"], "got": ans[:48]})

            rec = {
                "label": label, "tokens": n_tok, "prefill_s": round(pre_s, 2),
                "grounded_ok": g_ok, "grounded_total": 10,
                "trap_ok": t_ok, "trap_total": 5,
                "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
                "failed": failed, "trap_leaks": trap_leaks,
            }
            rows[label] = rec
            print(f"  [{label:28s}] {n_tok} tok ({pre_s:.1f}s) | Grounded={g_ok:2d}/10 Traps={t_ok}/5 | tps={rec['mean_tps']:.2f} | failed={[x['id'] for x in failed]}", flush=True)
        finally:
            stop_server(proc)
    return {"vault_tokens": n_tok, "configs": rows}


def part_1c_bench_speed() -> list[dict[str, Any]]:
    print("\n==================== GATE 1C: 31B LIVE LLAMA-BENCH DECODE SPEED (16K & 32K) ====================", flush=True)
    configs = [
        ("stock_f16",                  "f16",      "f16",      {}),
        ("live_mla_r512_f16",          "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(B31_ISO)}),
        ("live_mla_r512_iso_q2_w512",  "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_iso_e8_w1024", "phase_e8", "phase_e8", {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows = []
    for depth in [16384, 32768]:
        for label, ctk, ctv, ex in configs:
            cmd = [
                str(BENCH), "-m", str(MODEL_31B), "-fa", "1", "-ngl", "99",
                "-ctk", ctk, "-ctv", ctv, "-b", "512", "-ub", "512",
                "-p", "0", "-n", "32", "-d", str(depth), "-r", "1", "-o", "json",
            ]
            t0 = time.perf_counter()
            p = subprocess.run(cmd, env=gpu_env(ex), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1500, creationflags=CREATE_NO_WINDOW)
            dt = round(time.perf_counter() - t0, 2)
            tps = None
            if p.returncode == 0 and "[" in p.stdout:
                try:
                    arr = json.loads(p.stdout[p.stdout.find("["):])
                    if arr:
                        tps = round(float(arr[0].get("avg_ts", 0.0)), 2)
                except Exception:
                    pass
            rec = {"depth": depth, "label": label, "rc": p.returncode, "tg32_tps": tps, "wall_s": dt}
            rows.append(rec)
            print(f"  [BENCH d={depth:5d} {label:28s}] rc={p.returncode} tg32={tps} t/s wall={dt}s", flush=True)
    return rows


def part_1d_code_exec_24() -> dict[str, Any]:
    print("\n==================== GATE 1D: 31B BLIND CODE-EXEC-24 ON FLAGSHIP MLA+Q2 (0.713 GiB) ====================", flush=True)
    label = "live_mla_r512_iso_q2_w512"
    out_json = OUT_DIR / f"v14_31b_code24_{label}.json"
    if out_json.exists():
        out_json.unlink()
    ex = {"PHASEATTN_MLA_BASIS": str(B31_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}
    proc = start_server(16384, "phase_q2", "phase_q2", ex, f"code24_{label}")
    try:
        t0 = time.perf_counter()
        p = subprocess.run(
            [sys.executable, "-u", str(BLIND_SCRIPT), "--base-url", f"http://127.0.0.1:{PORT}", "--label", label, "--out", str(out_json), "--suites", "code"],
            env=cpu_env(), creationflags=CREATE_NO_WINDOW,
        )
        dt = round(time.perf_counter() - t0, 2)
        if out_json.exists():
            data = json.loads(out_json.read_text(encoding="utf-8"))
            c = data["suites"]["code_exec_24"]
            rec = {
                "label": label, "passed": c["passed"], "total": c["total"], "pct": c["pct"],
                "wall_s": dt, "failed_ids": [d["id"] for d in c.get("details", []) if not d.get("ok")],
                "stock_f16_v7_ref": {"passed": 22, "total": 24, "pct": 91.67, "wall_s": 611.28},
            }
        else:
            rec = {"label": label, "rc": p.returncode, "wall_s": dt}
        print(f"  [CODE-24 31B {label}] {rec.get('passed')}/{rec.get('total')} ({rec.get('pct')}%) in {dt}s failed={rec.get('failed_ids')}", flush=True)
        return rec
    finally:
        stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"experiment": "phaseattn_v14_gate1_live_mla_31b"}
    res["part1a_256k_vram"] = part_1a_256k_vram()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part1b_live_16k_vault"] = part_1b_live_16k_vault()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part1c_llama_bench"] = part_1c_bench_speed()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part1d_code_exec_24"] = part_1d_code_exec_24()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 1 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
