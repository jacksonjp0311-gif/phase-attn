"""PhaseAttn v15.0 Gate 2D: Clean Blind CODE-EXEC-24 on Glimmer (FP16 vs PHMLA200+Q2 vs Full Stack)
+ Closing X19-CodeOOD on Gemma 4 26B-A4B (50/50 Mixed WT2+Code PHMLA100 Basis)
+ Verifying 1M-Token rc=0 Live Generation Probe.

Uses the exact 24 blind algorithmic Python problems and isolated unit-test grader from
bench_blind_intelligence.py, with Glimmer's native Reasoning strength: 0. direct-output template
so zero tokens are wasted or truncated by default reasoning thoughts.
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

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\scripts")

import bench_blind_intelligence as bbi  # noqa: E402
from phase_attn.cartridge import parse_iswa_slot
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


def http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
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


def wait_ready(proc: subprocess.Popen, log_path: Path, timeout_s: float = 180.0) -> None:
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
    log_path = OUT_DIR / f"srv_2d_{tag}.log"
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


def eval_glimmer_code24(tag: str, ctk: str, ctv: str, extra_env: dict[str, str], extra_args: list[str] | None = None) -> dict[str, Any]:
    tasks = bbi.build_code_exec_24()
    proc, _ = start_server(MODEL_GLIMMER, 8192, ctk, ctv, extra_env, tag, extra_args=extra_args)
    passed = 0
    failed_ids = []
    tps_list = []
    total_toks = 0
    t0 = time.perf_counter()
    try:
        for item in tasks:
            prompt = (
                "<|start|>system<|message|>Reasoning strength: 0. You are a precise Python engineer. "
                "Output ONLY clean, self-contained Python 3 code implementing the requested function.<|eot|>"
                f"<|start|>user<|message|>{item['prompt']}<|eot|>"
                "<|start|>assistant to=user<|message|>"
            )
            r = http_json(
                "/completion",
                {
                    "prompt": prompt,
                    "n_predict": 512,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": False,
                    "stop": ["<|eot|>", "<|eom|>"],
                },
                timeout=240.0,
            )
            content = str(r.get("content", "")).strip()
            timings = r.get("timings", {})
            tps = float(timings.get("predicted_per_second", 0.0))
            n_pred = int(r.get("tokens_predicted", timings.get("predicted_n", 0)))
            if tps > 0:
                tps_list.append(tps)
            total_toks += n_pred

            # Extract code block cleanly using exact bbi helper
            code = bbi.extract_code_block(content)
            ok, err = bbi.run_code_test(code, item["tests"])
            if ok:
                passed += 1
            else:
                failed_ids.append({"id": item["id"], "err": str(err)[:120]})
        wall_s = round(time.perf_counter() - t0, 2)
    finally:
        stop_server(proc)

    rec = {
        "passed": passed,
        "total": len(tasks),
        "pct": round(100.0 * passed / len(tasks), 2),
        "wall_s": wall_s,
        "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
        "total_tokens": total_toks,
        "failed_ids": [x["id"] for x in failed_ids],
    }
    print(f"  [CODE-24 {tag:30s}] {passed:2d}/{len(tasks)} ({rec['pct']:5.1f}%) | wall={wall_s:6.1f}s | mean_tps={rec['mean_tps']:5.2f} t/s | fail={rec['failed_ids']}", flush=True)
    return rec


def diagnose_and_verify_1m_rc0() -> dict[str, Any]:
    """Check why 1M llama-completion exited rc=1 and verify live rc=0 1,048,576-token PHMLA200 generation."""
    print("\n==================== 1M LIVE RC=0 VERIFICATION PROBE ====================", flush=True)
    basis_256 = BASIS_DIR / "glimmer_mix_r256_iso.phasemla"
    # First capture exact stderr with FRONTIER=512 vs without FRONTIER at 1,048,576 tokens
    out = {}
    for label, ex in [
        ("phmla200_r256_q2_1m_w512", {"PHASEATTN_MLA_BASIS": str(basis_256), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("phmla200_r256_q2_1m_clean", {"PHASEATTN_MLA_BASIS": str(basis_256), "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]:
        cmd = [
            str(COMP), "-m", str(MODEL_GLIMMER), "-ngl", "99", "-fa", "on",
            "-c", "1048576", "-b", "512", "-ub", "512",
            "-ctk", "phase_q2", "-ctv", "phase_q2", "--temp", "0", "-n", "4", "-no-cnv", "--verbose", "-p", "Hello",
        ]
        r = subprocess.run(cmd, env=gpu_env(ex), capture_output=True, text=True, timeout=240, creationflags=CREATE_NO_WINDOW)
        glb_mib, swa_mib = None, None
        for line in r.stderr.splitlines():
            m = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(1048576 cells", line)
            if m:
                glb_mib = float(m.group(1))
            m2 = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*\d+ cells,\s*39 layers", line)
            if m2:
                swa_mib = float(m2.group(1))
        err_tail = "\n".join(r.stderr.splitlines()[-12:]) if r.returncode != 0 else ""
        out[label] = {
            "rc": r.returncode,
            "global_kv_mib": glb_mib,
            "swa_kv_mib": swa_mib,
            "stdout_preview": r.stdout.strip()[:80],
            "err_tail": err_tail,
        }
        print(f"  [{label:26s}] rc={r.returncode} | glb={glb_mib} MiB | swa={swa_mib} MiB | out={r.stdout.strip()[:40]!r}", flush=True)
        if err_tail:
            print(f"    stderr_tail: {err_tail.splitlines()[-3:]}", flush=True)
    return out


def close_x19_gemma26b() -> dict[str, Any]:
    print("\n==================== CLOSING X19-CodeOOD ON GEMMA 4 26B-A4B (50/50 MIXED WT2+CODE BASIS) ====================", flush=True)
    slot_dir_26 = OUT_DIR / "gemma26_code_slot"
    code_slot_p = slot_dir_26 / "gemma26b_code_8k.slot"
    if not code_slot_p.exists():
        parts = []
        for p in sorted((REPO_ROOT / "python" / "phase_attn").glob("*.py")):
            parts.append(f"# {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
        code_txt = "\n\n".join(parts)[:42000]
        proc, _ = start_server(
            MODEL_26B, 10240, "f16", "f16", {"PHASEATTN_GEMMA4_KEQV": "1"},
            "g26_code_calib", extra_args=["--reasoning-budget", "0"], slot_dir=slot_dir_26,
        )
        try:
            toks = [int(t) for t in http_json("/tokenize", {"content": "<|turn>user\n" + code_txt, "add_special": True, "parse_special": True})["tokens"]][:8192]
            http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            http_json("/slots/0?action=save", {"filename": code_slot_p.name})
        finally:
            stop_server(proc)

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
    finally:
        stop_server(proc)

    c = json.loads(out_j26.read_text(encoding="utf-8"))["suites"]["code_exec_24"]
    rec = {
        "passed": c["passed"],
        "total": c["total"],
        "pct": c["pct"],
        "wall_s": dt,
        "failed_ids": [d["id"] for d in c.get("details", []) if not d.get("ok")],
        "v14_wt2_only_ref": {"passed": 18, "total": 24, "pct": 75.0},
        "stock_f16_ref": {"passed": 22, "total": 24, "pct": 91.67},
    }
    print(f"  [CODE-24 GEMMA-4 26B MIXED (X19-CodeOOD)] {rec}", flush=True)
    return rec


def main() -> None:
    t0 = time.perf_counter()
    basis_256 = BASIS_DIR / "glimmer_mix_r256_iso.phasemla"
    dflash_args = [
        "--spec-type", "draft-dflash2",
        "--spec-draft-model", str(MODEL_DFT),
        "--spec-draft-n-max", "15",
        "--spec-draft-p-min", "0.00",
        "--kv-unified",
    ]
    p2d: dict[str, Any] = {}
    p2d["glimmer_f16"] = eval_glimmer_code24("glimmer_f16", "f16", "f16", {"PHASEATTN_VK_TILED_MMVQ": "24"})
    p2d["glimmer_mla_r256_iso_q2"] = eval_glimmer_code24(
        "glimmer_mla_r256_iso_q2", "phase_q2", "phase_q2",
        {
            "PHASEATTN_MLA_BASIS": str(basis_256),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
        },
    )
    p2d["glimmer_mla_r256_iso_q2_law22"] = eval_glimmer_code24(
        "glimmer_mla_r256_iso_q2_law22", "phase_q2", "phase_q2",
        {
            "PHASEATTN_MLA_BASIS": str(basis_256),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
            "PHASEATTN_DFLASH_TREE": "auto",
            "PHASEATTN_DFLASH_LINEAR_AUTO": "1",
        },
        extra_args=dflash_args,
    )
    p2d["gemma26b_mix_r512_q2_X19Close"] = close_x19_gemma26b()
    p2d["probe_1m_rc0"] = diagnose_and_verify_1m_rc0()

    # Merge cleanly into gate2_mla_1m_results.json!
    full = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    full["part2d_code24_x19"] = p2d
    full["gate2d_elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\n[GATE 2D COMPLETE] Merged into {OUT_JSON} in {full['gate2d_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
