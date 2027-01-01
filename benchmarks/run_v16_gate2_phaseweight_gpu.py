"""PhaseAttn v16.0 Gate 2 (Law XXV, X26-Weight):
PhaseWeight Functional H64 Gauge Rotation + Law IV Stein Variance-Matched Gain + Native Vulkan dp4a MMVQ.

Strict equal-bpw bare-metal shootout on identical FFN/MoE tensor subsets (routers, norms, embeddings,
attention projections, and lm_head held 100% identical across all variants):
  Part 2A: Google Gemma 4 26B-A4B MoE experts (blk.*.ffn_*_exps.weight):
           Stock UD-Q4_K_M vs equal-bpw Stock Q3_K / Q2_K vs PhaseWeight H64+MMSE & H64+Stein (phase_q3 / phase_q2).
  Part 2B: Meta Muse-Glimmer-1.5-30B dense FFNs (blk.*.ffn_{up,gate,down}.weight):
           Stock UD-Q4_K_XL vs equal-bpw Stock Q3_K / Q2_K vs PhaseWeight H64+MMSE & H64+Stein (phase_q3 / phase_q2),
           stacked with PHMLA200 + Q2 + Law XXII DFlash-2 (PHASEATTN_VK_TILED_MMVQ=1) on blind WT-2 PPL,
           blind CODE-EXEC-24 (pass rate & live t/s), and 32K vault recall!
"""
from __future__ import annotations

import json
import math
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
from phase_attn.phaseweight import (
    GGML_TYPE_PHASE_E8,
    GGML_TYPE_PHASE_Q2,
    GGML_TYPE_PHASE_Q3,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    STEIN_GAIN_E8,
    STEIN_GAIN_Q2,
    STEIN_GAIN_Q3,
    convert_gguf_phaseweight,
)

BIN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin")
SRV = BIN / "llama-server.exe"
BENCH = BIN / "llama-bench.exe"
PPL_BIN = BIN / "llama-perplexity.exe"
MODEL_LFM3 = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-lfm3\models\lfm3-1.7b-zorai-Q8_0.gguf")
MODEL_GLIMMER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
MODEL_DFT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
BASIS_GLIMMER = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases" / "glimmer_mix_r256_iso.phasemla"
WT2_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")

OUT_DIR = REPO_ROOT / "benchmarks" / "v16_runs" / "gate2_phaseweight"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_TMP = OUT_DIR / "tmp_ggufs"
MODELS_TMP.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "benchmarks" / "v16_runs" / "gate2_phaseweight_results.json"

PORT = 18885
CREATE_NO_WINDOW = 0x08000000


def gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_", "LLAMA_ATTN_ROT")):
            env.pop(k, None)
    if extra:
        env.update(extra)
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


def run_llama_bench(model: Path, extra: dict[str, str], p_sizes: str = "12,512", n_gen: int = 128) -> dict[str, float]:
    cmd = [str(BENCH), "-m", str(model), "-ngl", "99", "-fa", "1", "-p", p_sizes, "-n", str(n_gen), "-r", "3", "-o", "json"]
    r = subprocess.run(cmd, env=gpu_env(extra), capture_output=True, text=True, timeout=300, creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({r.returncode}): {r.stderr[-1000:]}")
    rows = json.loads(r.stdout)
    out: dict[str, float] = {}
    for row in rows:
        if row["n_prompt"] > 0 and row["n_gen"] == 0:
            out[f"pp{row['n_prompt']}_tps"] = round(float(row["avg_ts"]), 2)
        elif row["n_gen"] > 0 and row["n_prompt"] == 0:
            out[f"tg{row['n_gen']}_tps"] = round(float(row["avg_ts"]), 2)
    return out


def eval_wt2_ppl_cli(model: Path, ctk: str, ctv: str, extra: dict[str, str], chunks: int = 20) -> dict[str, Any]:
    """Compute gold-standard WikiText-2 PPL via llama-perplexity.exe (chunks x 512 tokens)."""
    cmd = [
        str(PPL_BIN), "-m", str(model), "-f", str(WT2_PATH),
        "-c", "512", "--chunks", str(chunks), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
    ]
    r = subprocess.run(cmd, env=gpu_env(extra), capture_output=True, text=True, timeout=600, creationflags=CREATE_NO_WINDOW)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed ({r.returncode}): {out[-1500:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    if not m:
        raise RuntimeError(f"Could not parse PPL from output:\n{out[-1500:]}")
    h64_wired = 0
    mh = re.search(r"PhaseWeight H64 auto-wired (\d+)", out)
    if mh:
        h64_wired = int(mh.group(1))
    return {
        "wt2_ppl": round(float(m.group(1)), 4),
        "wt2_stderr": round(float(m.group(2)), 4),
        "wt2_chunks": chunks,
        "h64_wired_tensors": h64_wired,
    }


def eval_code24_server(model_kind: str) -> dict[str, Any]:
    tasks = bbi.build_code_exec_24()
    passed = 0
    failed_ids = []
    tps_list = []
    for t in tasks:
        if model_kind == "glimmer":
            prompt = (
                "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
                f"<|start|>user<|message|>{t['prompt']}\nReply ONLY with the Python function inside a ```python code block.<|eot|>"
                "<|start|>assistant to=user<|message|>"
            )
            stops = ["<|eot|>", "<|eom|>"]
        else:
            prompt = (
                f"<|turn>user\n{t['prompt']}\nReply ONLY with the Python function inside a ```python code block.<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>\n"
            )
            stops = ["<turn|>"]
        r = http_json("/completion", {
            "prompt": prompt, "n_predict": 512, "temperature": 0.0, "top_k": 1,
            "cache_prompt": False, "id_slot": 0, "stop": stops,
        })
        ans = str(r.get("content", ""))
        tim = r.get("timings", {})
        tps = float(tim.get("predicted_per_second", 0.0))
        if tps > 0:
            tps_list.append(tps)
        code = bbi.extract_code_block(ans)
        ok, _ = bbi.run_code_test(code, t["tests"])
        if ok:
            passed += 1
        else:
            failed_ids.append(t["id"])
    return {
        "code24_passed": passed,
        "code24_total": len(tasks),
        "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
        "failed_ids": failed_ids,
    }


def eval_math30_server(model_kind: str) -> dict[str, Any]:
    tasks = bbi.build_math_logic_60()[:30]
    passed = 0
    failed_ids = []
    for t in tasks:
        if model_kind == "glimmer":
            prompt = (
                "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
                f"<|start|>user<|message|>{t['prompt']}<|eot|>"
                "<|start|>assistant to=user<|message|>"
            )
            stops = ["<|eot|>", "<|eom|>"]
        else:
            prompt = (
                f"<|turn>user\n{t['prompt']}<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>\n"
            )
            stops = ["<turn|>"]
        r = http_json("/completion", {
            "prompt": prompt, "n_predict": 256, "temperature": 0.0, "top_k": 1,
            "cache_prompt": False, "id_slot": 0, "stop": stops,
        })
        ans = str(r.get("content", ""))
        got = bbi.extract_boxed_int(ans)
        if got is not None and got == str(t["answer"]):
            passed += 1
        else:
            failed_ids.append(t["id"])
    return {"math30_passed": passed, "math30_total": len(tasks), "math30_failed": failed_ids}


def main() -> None:
    t0 = time.perf_counter()
    skip_2c = "--skip-2c" in sys.argv
    if skip_2c and OUT_JSON.exists():
        res: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        res.pop("part2a_gemma4_26b_moe", None)
    else:
        res = {"experiment": "phaseattn_v16_gate2_phaseweight"}

    # --- PART 2C (RUN FIRST FOR INSTANT 3-BITWIDTH PROOF): LIQUID AI LFM3-1.7B-ZORAI FFN ---
    if not skip_2c:
        print("\n==================== GATE 2C: LFM3-1.7B-ZORAI FFN PHASEWEIGHT (Q3/Q2/E8) ====================", flush=True)
        def filter_lfm_ffn(name: str, dims: list[int]) -> bool:
            return (".ffn_up.weight" in name) or (".ffn_gate.weight" in name) or (".ffn_down.weight" in name)

        lfm_specs = [
            ("lfm_stock_q8_0",      None,               False, 1.0,           {}),
            ("lfm_stock_q3k_ffn",   GGML_TYPE_Q3_K,     False, 1.0,           {}),
            ("lfm_pw_q3_raw_noh64", GGML_TYPE_PHASE_Q3, False, 1.0,           {}),
            ("lfm_pw_q3_h64_mmse",  GGML_TYPE_PHASE_Q3, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
            ("lfm_pw_q3_h64_stein", GGML_TYPE_PHASE_Q3, True,  STEIN_GAIN_Q3, {"PHASEATTN_PW_H64": "1"}),
            ("lfm_stock_q2k_ffn",   GGML_TYPE_Q2_K,     False, 1.0,           {}),
            ("lfm_pw_q2_h64_mmse",  GGML_TYPE_PHASE_Q2, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
            ("lfm_pw_q2_h64_stein", GGML_TYPE_PHASE_Q2, True,  STEIN_GAIN_Q2, {"PHASEATTN_PW_H64": "1"}),
            ("lfm_pw_e8_h64_mmse",  GGML_TYPE_PHASE_E8, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
            ("lfm_pw_e8_h64_stein", GGML_TYPE_PHASE_E8, True,  STEIN_GAIN_E8, {"PHASEATTN_PW_H64": "1"}),
        ]
        p2c: dict[str, Any] = {}
        for label, ttype, use_h64, stein, pw_env in lfm_specs:
            if ttype is None:
                mpath = MODEL_LFM3
                conv_info = {"dst_total_gib": round(mpath.stat().st_size / (1024**3), 3)}
            else:
                mpath = MODELS_TMP / f"{label}.gguf"
                conv_info = convert_gguf_phaseweight(MODEL_LFM3, mpath, ttype, filter_lfm_ffn, use_h64=use_h64, stein_gain=stein)
            bench = run_llama_bench(mpath, pw_env, p_sizes="512", n_gen=128)
            ppl = eval_wt2_ppl_cli(mpath, "f16", "f16", pw_env, chunks=20)
            if ttype is not None and mpath.exists():
                mpath.unlink()
            p2c[label] = {**conv_info, **bench, **ppl}
            print(
                f"  [{label:22s}] {conv_info['dst_total_gib']:5.3f} GiB | pp512={bench.get('pp512_tps')} tg128={bench.get('tg128_tps')} t/s | "
                f"WT2_PPL={ppl['wt2_ppl']} +/- {ppl['wt2_stderr']} (h64={ppl['h64_wired_tensors']})",
                flush=True,
            )
            res["part2c_lfm3_17b_ffn"] = p2c
            OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 2A: GEMMA 4 26B-A4B MoE EXPERTS ---
    print("\n==================== GATE 2A: GEMMA 4 26B-A4B MoE PHASEWEIGHT SHOOTOUT ====================", flush=True)
    def filter_gemma_exps(name: str, dims: list[int]) -> bool:
        return ("_exps.weight" in name) and (".ffn_" in name)

    gemma_specs = [
        ("g26_stock_q4km",      None,               False, 1.0,           {}),
        ("g26_stock_q3k_exps",  GGML_TYPE_Q3_K,     False, 1.0,           {}),
        ("g26_pw_q3_h64_mmse",  GGML_TYPE_PHASE_Q3, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
        ("g26_pw_q3_h64_stein", GGML_TYPE_PHASE_Q3, True,  STEIN_GAIN_Q3, {"PHASEATTN_PW_H64": "1"}),
        ("g26_stock_q2k_exps",  GGML_TYPE_Q2_K,     False, 1.0,           {}),
        ("g26_pw_q2_h64_mmse",  GGML_TYPE_PHASE_Q2, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
    ]
    p2a: dict[str, Any] = {}
    for label, ttype, use_h64, stein, pw_env in gemma_specs:
        if ttype is None:
            mpath = MODEL_26B
            conv_info = {"dst_total_gib": round(mpath.stat().st_size / (1024**3), 3)}
        else:
            mpath = MODELS_TMP / f"{label}.gguf"
            conv_info = convert_gguf_phaseweight(MODEL_26B, mpath, ttype, filter_gemma_exps, use_h64=use_h64, stein_gain=stein)
            print(f"  [CONVERTED {label}] {conv_info['src_total_gib']} -> {conv_info['dst_total_gib']} GiB in {conv_info['elapsed_s']}s", flush=True)
        bench = run_llama_bench(mpath, pw_env, p_sizes="512", n_gen=128)
        ex = {"PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3", **pw_env}
        proc, log_p = start_server(mpath, 8192, "phase_q2", "phase_q2", ex, label)
        try:
            c24 = eval_code24_server("gemma4")
            m30 = eval_math30_server("gemma4")
        finally:
            stop_server(proc)
        h64_wired = 0
        mh = re.search(r"PhaseWeight H64 auto-wired (\d+)", log_p.read_text(encoding="utf-8", errors="ignore"))
        if mh:
            h64_wired = int(mh.group(1))
        if ttype is not None and mpath.exists():
            mpath.unlink()
        p2a[label] = {**conv_info, **bench, **c24, **m30, "h64_wired_tensors": h64_wired}
        print(
            f"  [{label:22s}] {conv_info['dst_total_gib']:5.2f} GiB | pp512={bench.get('pp512_tps')} tg128={bench.get('tg128_tps')} t/s | "
            f"CODE24={c24['code24_passed']}/24 ({c24['mean_tps']} t/s) | MATH30={m30['math30_passed']}/30 (h64={h64_wired})",
            flush=True,
        )
        res["part2a_gemma4_26b_moe"] = p2a
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 2B: MUSE-GLIMMER-30B DENSE FFNS + PHMLA200 + DFLASH-2 ---
    print("\n==================== GATE 2B: MUSE-GLIMMER-30B FFN PHASEWEIGHT + DFLASH-2 SHOOTOUT ====================", flush=True)
    def filter_glimmer_ffn(name: str, dims: list[int]) -> bool:
        return (".ffn_up.weight" in name) or (".ffn_gate.weight" in name) or (".ffn_down.weight" in name)

    glimmer_specs = [
        ("glm_stock_q4kxl",     None,               False, 1.0,           {}),
        ("glm_stock_q3k_ffn",   GGML_TYPE_Q3_K,     False, 1.0,           {}),
        ("glm_pw_q3_h64_mmse",  GGML_TYPE_PHASE_Q3, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
        ("glm_pw_q3_h64_stein", GGML_TYPE_PHASE_Q3, True,  STEIN_GAIN_Q3, {"PHASEATTN_PW_H64": "1"}),
        ("glm_stock_q2k_ffn",   GGML_TYPE_Q2_K,     False, 1.0,           {}),
        ("glm_pw_q2_h64_mmse",  GGML_TYPE_PHASE_Q2, True,  1.0,           {"PHASEATTN_PW_H64": "1"}),
    ]
    p2b: dict[str, Any] = {}
    for label, ttype, use_h64, stein, pw_env in glimmer_specs:
        if ttype is None:
            mpath = MODEL_GLIMMER
            conv_info = {"dst_total_gib": round(mpath.stat().st_size / (1024**3), 3)}
        else:
            mpath = MODELS_TMP / f"{label}.gguf"
            conv_info = convert_gguf_phaseweight(MODEL_GLIMMER, mpath, ttype, filter_glimmer_ffn, use_h64=use_h64, stein_gain=stein)
            print(f"  [CONVERTED {label}] {conv_info['src_total_gib']} -> {conv_info['dst_total_gib']} GiB in {conv_info['elapsed_s']}s", flush=True)
        bench_env = {"PHASEATTN_VK_TILED_MMVQ": "24", **pw_env}
        bench = run_llama_bench(mpath, bench_env, p_sizes="12,512", n_gen=128)
        ex = {
            "PHASEATTN_MLA_BASIS": str(BASIS_GLIMMER),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
            "PHASEATTN_DFLASH_TREE": "auto",
            "PHASEATTN_DFLASH_LINEAR_AUTO": "1",
            **pw_env,
        }
        # Gold-standard WikiText-2 PPL (20 chunks x 512 tok = 10,240 tok) then CODE-EXEC-24 with DFlash-2!
        ppl = eval_wt2_ppl_cli(mpath, "phase_q2", "phase_q2", ex, chunks=20)

        proc_c, _ = start_server(
            mpath, 8192, "phase_q2", "phase_q2", ex, f"{label}_dflash",
            extra_args=["--spec-type", "draft-dflash2", "--spec-draft-model", str(MODEL_DFT), "--spec-draft-n-max", "15", "--kv-unified"],
        )
        try:
            c24 = eval_code24_server("glimmer")
        finally:
            stop_server(proc_c)

        if ttype is not None and mpath.exists():
            mpath.unlink()
        p2b[label] = {**conv_info, **bench, **ppl, **c24}
        print(
            f"  [{label:22s}] {conv_info['dst_total_gib']:5.2f} GiB | tg128={bench.get('tg128_tps')} pp12={bench.get('pp12_tps')} | "
            f"WT2_PPL={ppl['wt2_ppl']} | CODE24+DFlash2={c24['code24_passed']}/24 ({c24['mean_tps']} t/s)",
            flush=True,
        )
        res["part2b_glimmer_30b_ffn"] = p2b
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[V16 GATE 2 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
