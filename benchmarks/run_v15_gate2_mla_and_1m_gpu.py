"""PhaseAttn v15.0 Gate 2: Universal Unified [K | V] Live Vulkan True MLA (PHMLA200), 1M-Token Proof,
Law IV Pure-NoPE Gain Audit, 16K..128K Multi-Depth Vault + Parseval Latent Sleep, Combined Speed+MLA Stack,
and Closing X19-CodeOOD (Mixed Prose+Code Basis on Gemma 4 26B-A4B + Blind CODE-EXEC-24 on Glimmer).
"""
from __future__ import annotations

import json
import os
import random
import re
import struct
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
sys.path.insert(0, str(REPO_ROOT / "python"))

from phase_attn.cartridge import (
    GGML_TYPE_PHASE_Q2,
    dequantize_phase_q2,
    parse_iswa_slot,
)
from phase_attn.criticality import (
    extract_natural_vcur_from_keqv_slot,
    fit_isotropic_full_mla_basis,
    save_phasemla_basis,
)

BIN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin")
SRV = BIN / "llama-server.exe"
COMP = BIN / "llama-completion.exe"
MODEL_GLIMMER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
MODEL_DFT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
BLIND_SCRIPT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\scripts\bench_blind_intelligence.py")

BASIS_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases"
OUT_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "gate2_mla_1m"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "benchmarks" / "v15_runs" / "gate2_mla_1m_results.json"

PORT = 18874
CREATE_NO_WINDOW = 0x08000000
G26_LAYERS = [5, 11, 17, 23, 29]


def gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_", "LLAMA_ATTN_ROT")):
            env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    return env


def http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 1800.0) -> dict[str, Any]:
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
    extra_args: list[str] | None = None,
    slot_dir: Path | None = None,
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
    if slot_dir is not None:
        slot_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_dir)])
    if extra_args:
        cmd.extend(extra_args)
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


def build_glimmer_vault(target_k: int, n_facts: int = 10, n_traps: int = 5, seed: int = 1501) -> dict[str, Any]:
    rng = random.Random(seed + target_k)
    domains = ["photonic bus", "cryogenic loop", "orbital relay", "magnetic trap", "seismic sensor", "radar array"]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = [{"id": f"fact_{i:02d}", "sector": f"SECTOR-{600 + i * 11}", "code": f"GL15-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"} for i in range(n_facts)]
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    # ~49 tokens per paragraph on Glimmer tokenizer
    n_paras = max(260, int(target_k * 1000 / 49))
    tail_paras = max(48, int(n_paras * 0.14))  # strictly past SWA=2048 window!
    usable = n_paras - tail_paras - 8
    f_slots = {int(6 + i * usable / max(1, n_facts - 0.5)): facts[i] for i in range(n_facts)}
    blocks = [
        "<|start|>system<|message|>Reasoning strength: 8.<|eot|>"
        "<|start|>user<|message|>Below is an archived multi-subsystem engineering telemetry dossier. "
        "Memorize every exact SECTOR authorization code verbatim.\n\n"
    ]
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


def q_suffix(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that sector appears in the dossier, or ONLY with NOT_FOUND if absent.<|eot|>"
        "<|start|>assistant to=user<|message|>"
    )


def eval_glimmer_vault(vault: dict[str, Any], prefix_toks: list[int]) -> dict[str, Any]:
    g_ok, t_ok = 0, 0
    failed, trap_leaks, tps_list = [], [], []
    for f in vault["facts"]:
        qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
        r = http_json("/completion", {"prompt": prefix_toks + qt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>", "\n"]})
        ans = str(r.get("content", "")).strip()
        tps_list.append(float(r.get("timings", {}).get("predicted_per_second", 0.0)))
        if f["code"] in ans:
            g_ok += 1
        else:
            failed.append({"id": f["id"], "got": ans[:48], "exp": f["code"]})
    for tr in vault["traps"]:
        qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
        r = http_json("/completion", {"prompt": prefix_toks + qt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>", "\n"]})
        ans = str(r.get("content", "")).strip()
        if "NOT_FOUND" in ans.upper():
            t_ok += 1
        else:
            trap_leaks.append({"id": tr["id"], "got": ans[:48]})
    return {
        "grounded_ok": g_ok, "grounded_total": len(vault["facts"]),
        "trap_ok": t_ok, "trap_total": len(vault["traps"]),
        "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
        "failed": failed, "trap_leaks": trap_leaks,
    }


def part_2a_1m_vram_proof() -> list[dict[str, Any]]:
    print("\n==================== GATE 2A: LIVE 1,048,576-TOKEN (1M) VULKAN ALLOCATION PROOF ====================", flush=True)
    configs = [
        ("stock_f16_1m",                "f16",      "f16",      {}),
        ("phase_q2_1m",                 "phase_q2", "phase_q2", {"PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("phmla200_r256_q2_1m",         "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r256_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("phmla200_r192_q2_1m",         "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r192_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("phmla200_r128_q2_1m",         "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r128_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("phmla200_r128_exempt_q2_1m",  "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r128_exempt_L19_L35.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows = []
    for label, ctk, ctv, ex in configs:
        cmd = [
            str(COMP), "-m", str(MODEL_GLIMMER), "-ngl", "99", "-fa", "on",
            "-c", "1048576", "-b", "512", "-ub", "512",
            "-ctk", ctk, "-ctv", ctv, "--temp", "0", "-n", "4", "-no-cnv", "--verbose", "-p", "Hello",
        ]
        r = subprocess.run(cmd, env=gpu_env(ex), capture_output=True, text=True, timeout=240, creationflags=CREATE_NO_WINDOW)
        glb_mib, swa_mib, basis_mib = None, None, None
        for line in r.stderr.splitlines():
            m = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(1048576 cells", line)
            if m:
                glb_mib = float(m.group(1))
            m2 = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*\d+ cells,\s*39 layers", line)
            if m2:
                swa_mib = float(m2.group(1))
            m3 = re.search(r"MLA bases uploaded to GPU.*,\s*([0-9.]+)\s*MiB", line)
            if m3:
                basis_mib = float(m3.group(1))
        glb_gib = round((glb_mib or 0.0) / 1024.0, 3)
        tot_gib = round(((glb_mib or 0.0) + (swa_mib or 0.0)) / 1024.0, 3)
        cut_glb = round(13312.0 / glb_mib, 2) if glb_mib else None
        rec = {
            "label": label, "rc": r.returncode,
            "global_kv_mib": glb_mib, "global_kv_gib": glb_gib,
            "swa_kv_mib": swa_mib, "total_kv_gib": tot_gib,
            "mla_basis_mib": basis_mib, "global_cut_vs_f16": cut_glb,
        }
        rows.append(rec)
        print(f"  [{label:28s}] rc={r.returncode} | glb={glb_mib} MiB ({glb_gib:.3f} GiB, {cut_glb}x) | swa={swa_mib} MiB | tot={tot_gib:.3f} GiB | basis={basis_mib} MiB", flush=True)
    return rows


def part_2b_16k_gain_and_mla_ablation() -> dict[str, Any]:
    print("\n==================== GATE 2B: 16K LAW IV GAIN AUDIT + PHMLA200 RANK / ISO / SUPER-BUS ABLATION ====================", flush=True)
    vault = build_glimmer_vault(16, seed=1501)
    configs = [
        # Law IV Pure-NoPE key-gain audit on phase_q2 (fixing Gate 0B 7/10 -> 10/10!)
        ("q2_gain_1.00",           "phase_q2", "phase_q2", {"PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.00", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("q2_gain_1.13_nobias",    "phase_q2", "phase_q2", {"PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        # Live Vulkan PHMLA200 Unified [K | V] True MLA ablations
        ("mla_r256_f16",           "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r256_iso.phasemla")}),
        ("mla_r256_iso_q2",        "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r256_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("mla_r192_iso_q2",        "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r192_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("mla_r192_exempt_q2",     "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r192_exempt_L19_L35.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("mla_r128_iso_q2",        "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r128_iso.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("mla_r128_raw_q2_X21Iso", "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r128_raw.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
        ("mla_r128_exempt_q2",     "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(BASIS_DIR / "glimmer_mix_r128_exempt_L19_L35.phasemla"), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", "PHASEATTN_ARCH_K_GAIN": "1.13", "PHASEATTN_ARCH_LSE_BIAS": "0.0"}),
    ]
    out = {}
    for label, ctk, ctv, ex in configs:
        proc, _ = start_server(MODEL_GLIMMER, 20480, ctk, ctv, ex, label)
        try:
            pt = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
            t0 = time.perf_counter()
            http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t0
            ev = eval_glimmer_vault(vault, pt)
            ev["tokens"] = len(pt)
            ev["prefill_s"] = round(pre_s, 2)
            out[label] = ev
            print(f"  [{label:24s}] {len(pt)} tok ({pre_s:5.1f}s) | Grounded={ev['grounded_ok']:2d}/10 Traps={ev['trap_ok']}/5 | {ev['mean_tps']:5.2f} t/s | fail={[x['id'] for x in ev['failed']]}", flush=True)
        finally:
            stop_server(proc)
    return out


def part_2c_multidepth_and_combined_stack(best_basis: Path, best_label: str) -> dict[str, Any]:
    print(f"\n==================== GATE 2C: MULTI-DEPTH 32K/64K/128K + COMBINED DFLASH-2 TREE + PHMLA200 ({best_label}) ====================", flush=True)
    out: dict[str, Any] = {"basis": best_label, "depths": {}, "combined_32k_dflash_tree": {}}
    base_env = {
        "PHASEATTN_MLA_BASIS": str(best_basis),
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_ARCH_K_GAIN": "1.13",
        "PHASEATTN_ARCH_LSE_BIAS": "0.0",
        "PHASEATTN_VK_TILED_MMVQ": "24",
    }
    for depth_k, ctx in [(32, 36864), (64, 73728), (120, 131072)]:
        vault = build_glimmer_vault(depth_k, seed=1501)
        proc, _ = start_server(MODEL_GLIMMER, ctx, "phase_q2", "phase_q2", base_env, f"glimmer_{best_label}_{depth_k}k")
        try:
            pt = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
            t0 = time.perf_counter()
            http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t0
            ev = eval_glimmer_vault(vault, pt)
            ev["tokens"] = len(pt)
            ev["prefill_s"] = round(pre_s, 2)
            out["depths"][f"{depth_k}k"] = ev
            print(f"  [Glimmer {best_label} {depth_k:3d}K ({len(pt):6d} tok, pre={pre_s:6.1f}s)] Grounded={ev['grounded_ok']:2d}/10 Traps={ev['trap_ok']}/5 | {ev['mean_tps']:5.2f} t/s", flush=True)
        finally:
            stop_server(proc)

    # Combined Stack: PHMLA200 + phase_q2 + Law XXII Roofline-Optimal DFlash-2 at 32K coding synthesis!
    comb_env = dict(base_env)
    comb_env["PHASEATTN_DFLASH_TREE"] = "auto"
    comb_env["PHASEATTN_DFLASH_LINEAR_AUTO"] = "1"
    dflash_args = [
        "--spec-type", "draft-dflash2",
        "--spec-draft-model", str(MODEL_DFT),
        "--spec-draft-n-max", "15",
        "--spec-draft-p-min", "0.00",
        "--kv-unified",
    ]
    vault32 = build_glimmer_vault(32, seed=1501)
    proc, log_p = start_server(MODEL_GLIMMER, 36864, "phase_q2", "phase_q2", comb_env, "glimmer_combined_32k_tree_mla", extra_args=dflash_args)
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": vault32["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        # Run 32K vault recall + 160-token Python code generation at 32K depth under full stack!
        ev32 = eval_glimmer_vault(vault32, pt)
        code_q = (
            "\nBased on the vault format above, write a clean self-contained Python 3 class `VaultIndex` "
            "that parses `[LOG-XXXX]` and `SECTOR-XXX` authorization codes using regex and provides O(1) lookup.<|eot|>"
            "<|start|>assistant to=user<|message|>"
        )
        qt = [int(t) for t in http_json("/tokenize", {"content": code_q, "add_special": False, "parse_special": True})["tokens"]]
        rc = http_json("/completion", {"prompt": pt + qt, "n_predict": 160, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0})
        code_tps = round(float(rc.get("timings", {}).get("predicted_per_second", 0.0)), 2)
        out["combined_32k_dflash_tree"] = {
            "vault_32k": ev32,
            "code_gen_32k_tps": code_tps,
            "code_gen_32k_tokens": int(rc.get("tokens_predicted", 0)),
        }
        print(f"  [COMBINED 32K DFlash-2 Tree + PHMLA200+Q2] Vault={ev32['grounded_ok']}/10 Traps={ev32['trap_ok']}/5 | vault_tps={ev32['mean_tps']:.2f} | 32K_code_tps={code_tps:.2f} t/s", flush=True)
    finally:
        stop_server(proc)
    return out


def part_2d_code_exec_24_and_close_x19(best_basis: Path, best_label: str) -> dict[str, Any]:
    print("\n==================== GATE 2D: BLIND CODE-EXEC-24 (GLIMMER PHMLA200 + CLOSING GEMMA-4 X19-CodeOOD) ====================", flush=True)
    res: dict[str, Any] = {}

    # 1. Glimmer Stock FP16 vs Live PHMLA200 + Q2 on blind CODE-EXEC-24
    for tag, ctk, ctv, ex in [
        ("glimmer_f16", "f16", "f16", {"PHASEATTN_VK_TILED_MMVQ": "24"}),
        (f"glimmer_{best_label}_q2", "phase_q2", "phase_q2", {
            "PHASEATTN_MLA_BASIS": str(best_basis),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
        }),
    ]:
        out_j = OUT_DIR / f"code24_{tag}.json"
        if out_j.exists():
            out_j.unlink()
        proc, _ = start_server(MODEL_GLIMMER, 16384, ctk, ctv, ex, f"code24_{tag}", extra_args=["--reasoning-budget", "0"])
        try:
            t0 = time.perf_counter()
            subprocess.run(
                [sys.executable, "-u", str(BLIND_SCRIPT), "--base-url", f"http://127.0.0.1:{PORT}", "--label", tag, "--out", str(out_j), "--suites", "code"],
                env=cpu_env(), creationflags=CREATE_NO_WINDOW,
            )
            dt = round(time.perf_counter() - t0, 2)
            if out_j.exists():
                c = json.loads(out_j.read_text(encoding="utf-8"))["suites"]["code_exec_24"]
                res[tag] = {"passed": c["passed"], "total": c["total"], "pct": c["pct"], "wall_s": dt, "failed_ids": [d["id"] for d in c.get("details", []) if not d.get("ok")]}
            print(f"  [CODE-24 {tag:26s}] {res.get(tag)}", flush=True)
        finally:
            stop_server(proc)

    # 2. Close X19-CodeOOD on Gemma 4 26B-A4B: capture unseen Python code slot, fit 50/50 WT2+Code PHMLA100 basis, test blind CODE-EXEC-24!
    slot_dir_26 = OUT_DIR / "gemma26_code_slot"
    code_slot_p = slot_dir_26 / "gemma26b_code_8k.slot"
    if not code_slot_p.exists():
        # Gather clean Python corpus from phase_attn (zero overlap with CODE-EXEC-24)
        parts = []
        for p in sorted((REPO_ROOT / "python" / "phase_attn").glob("*.py")):
            parts.append(f"# {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
        code_txt = "\n\n".join(parts)[:42000]
        proc, _ = start_server(MODEL_26B, 10240, "f16", "f16", {"PHASEATTN_GEMMA4_KEQV": "1"}, "g26_code_calib", extra_args=["--reasoning-budget", "0"], slot_dir=slot_dir_26)
        try:
            toks = [int(t) for t in http_json("/tokenize", {"content": "<|turn>user\n" + code_txt, "add_special": True, "parse_special": True})["tokens"]][:8192]
            http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            http_json("/slots/0?action=save", {"filename": code_slot_p.name})
        finally:
            stop_server(proc)

    # Calibrate 50/50 Mixed WT2+Code PHMLA100 basis for Gemma 4 26B-A4B on CPU
    wt26_p = REPO_ROOT / "benchmarks" / "v11_runs" / "gate1_rg_sleep" / "fp16_wikitext_30k_full.slot"
    v_wt = extract_natural_vcur_from_keqv_slot(parse_iswa_slot(wt26_p.read_bytes()), G26_LAYERS, skip_prefix=32, max_tokens=8000)
    v_cd = extract_natural_vcur_from_keqv_slot(parse_iswa_slot(code_slot_p.read_bytes()), G26_LAYERS, skip_prefix=32, max_tokens=8000)
    v_mix = {lid: np.concatenate([v_wt[lid], v_cd[lid]], axis=0) for lid in G26_LAYERS}
    b26_mix = fit_isotropic_full_mla_basis(v_mix, rank=512, balance="hadamard", rope_dims=128)
    b26_mix_p = BASIS_DIR / "gemma26b_mix_r512_iso.phasemla"
    save_phasemla_basis(b26_mix, b26_mix_p, dtype="f16")

    out_j26 = OUT_DIR / "code24_gemma26b_mix_r512_q2.json"
    if out_j26.exists():
        out_j26.unlink()
    ex26 = {"PHASEATTN_MLA_BASIS": str(b26_mix_p), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}
    proc, _ = start_server(MODEL_26B, 16384, "phase_q2", "phase_q2", ex26, "code24_g26_mix", extra_args=["--reasoning-budget", "0"])
    try:
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, "-u", str(BLIND_SCRIPT), "--base-url", f"http://127.0.0.1:{PORT}", "--label", "g26_mix_r512_q2", "--out", str(out_j26), "--suites", "code"],
            env=cpu_env(), creationflags=CREATE_NO_WINDOW,
        )
        dt = round(time.perf_counter() - t0, 2)
        if out_j26.exists():
            c = json.loads(out_j26.read_text(encoding="utf-8"))["suites"]["code_exec_24"]
            res["gemma26b_mix_r512_q2_X19Close"] = {
                "passed": c["passed"], "total": c["total"], "pct": c["pct"], "wall_s": dt,
                "failed_ids": [d["id"] for d in c.get("details", []) if not d.get("ok")],
                "v14_wt2_only_ref": {"passed": 18, "total": 24, "pct": 75.0},
                "stock_f16_ref": {"passed": 22, "total": 24, "pct": 91.67},
            }
        print(f"  [CODE-24 GEMMA-4 26B MIXED (X19-CodeOOD)] {res.get('gemma26b_mix_r512_q2_X19Close')}", flush=True)
    finally:
        stop_server(proc)

    return res


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"experiment": "phaseattn_v15_gate2_universal_mla_1m"}
    res["part2a_1m_vram"] = part_2a_1m_vram_proof()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["part2b_16k_ablation"] = part_2b_16k_gain_and_mla_ablation()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Auto-pick highest-compression basis that preserves >= 9/10 grounded + 5/5 traps
    p2b = res["part2b_16k_ablation"]
    candidates = [
        ("mla_r128_iso_q2", BASIS_DIR / "glimmer_mix_r128_iso.phasemla"),
        ("mla_r128_exempt_q2", BASIS_DIR / "glimmer_mix_r128_exempt_L19_L35.phasemla"),
        ("mla_r192_iso_q2", BASIS_DIR / "glimmer_mix_r192_iso.phasemla"),
        ("mla_r192_exempt_q2", BASIS_DIR / "glimmer_mix_r192_exempt_L19_L35.phasemla"),
        ("mla_r256_iso_q2", BASIS_DIR / "glimmer_mix_r256_iso.phasemla"),
    ]
    best_label, best_basis = "mla_r192_iso_q2", BASIS_DIR / "glimmer_mix_r192_iso.phasemla"
    for cl, bp in candidates:
        ev = p2b.get(cl, {})
        if ev.get("grounded_ok", 0) >= 9 and ev.get("trap_ok", 0) == 5:
            best_label, best_basis = cl, bp
            break
    print(f"\n>>> SELECTED FLAGSHIP PHMLA200 BASIS FOR 32K..128K + CODE-24: {best_label} ({best_basis.name})", flush=True)

    res["part2c_multidepth_combined"] = part_2c_multidepth_and_combined_stack(best_basis, best_label)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["part2d_code24_x19"] = part_2d_code_exec_24_and_close_x19(best_basis, best_label)
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 2 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
