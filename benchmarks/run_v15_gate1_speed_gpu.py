"""PhaseAttn v15.0 Gate 1: Law XXII Speed Breakthroughs on Meta Muse-Glimmer-1.5-30B.

Benchmarks on exclusive AMD Radeon 8060S (Vulkan):
  1. base_clean                : Stock UD-Q4_K_XL, no speculation, TILED_MMVQ=0
  2. stock_dflash2_linear      : Stock linear DFlash-2 (n_max=15), TILED_MMVQ=0
  3. tiled_mmvq_dflash2_fast   : Linear DFlash-2 + PhaseAttn Tiled MMVQ + Zero-Waste Selective Inject
  4. roofline_tree_auto        : PhaseAttn Law XXII Roofline-Optimal Adaptive DFlash-2 Lattice-Tree
  5. roofline_tree_fixed16     : Fixed 16-node DFlash-2 Lattice-Tree + Tiled MMVQ
  6. roofline_linear_auto      : Ablation: Roofline-Optimal Adaptive Linear (max_leaves=1)
  7. phasegate_ablation        : X22-Gate closed-gate layer skip & per-head threshold sweep

Verifies exact greedy parity vs base_clean on every prompt and logs branch_hits, mean_nodes, mean_len.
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

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
LLAMA_SERVER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_TGT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
MODEL_DFT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
RUN_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "gate1_speed"
OUT_JSON = REPO_ROOT / "benchmarks" / "v15_runs" / "gate1_speed_results.json"

CREATE_NO_WINDOW = 0x08000000
PORT = 18872

PROMPTS = [
    ("code_dijkstra", "coding", "Write a clean, self-contained Python 3 implementation of Dijkstra's shortest-path algorithm with path reconstruction using heapq. Include type annotations and a small example."),
    ("code_lru", "coding", "Write a clean, self-contained Python 3 LRUCache class with O(1) get and put using a doubly linked list and dictionary (no OrderedDict). Include a brief unit test."),
    ("json_schema", "json", "Output a valid JSON object describing a 6-module spacecraft telemetry schema with fields name, sample_hz, unit, nominal_range, and fault_code for each module. Output JSON only."),
    ("json_audit", "json", "Output a valid JSON array of 5 synthetic software security audit findings with fields id, severity, component, cwe, summary, and remediation. Output JSON only."),
    ("prose_physics", "prose", "Explain in clear, rigorous prose how renormalization group coarse-graining removes irrelevant short-wavelength fluctuations while preserving long-range critical exponents."),
    ("prose_story", "prose", "Write a vivid, atmospheric opening scene of a short story set in a deep-sea listening observatory during an unexpected geomagnetic storm."),
]


def _gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    for k in list(env.keys()):
        if k.startswith("PHASEATTN_") or k.startswith("GGML_VK_"):
            env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def start_server(name: str, extra_args: list[str], extra_env: dict[str, str]) -> tuple[subprocess.Popen, Path]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_DIR / f"srv_{name}.log"
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(MODEL_TGT),
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-ngl", "99",
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
        "-b", "512",
        "-ub", "512",
        "--no-warmup",
    ] + extra_args
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=_gpu_env(extra_env),
        creationflags=CREATE_NO_WINDOW,
    )
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{PORT}/health"
    while time.perf_counter() - t0 < 120.0:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Server {name} exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return proc, log_path
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"Server {name} failed to become ready in 120s")


def stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    time.sleep(1.0)


def run_completion(prompt: str, max_tokens: int = 160) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    timings = resp.get("timings", {})
    return {
        "content": resp.get("content", ""),
        "tokens_predicted": int(resp.get("tokens_predicted", timings.get("predicted_n", 0))),
        "predicted_per_second": float(timings.get("predicted_per_second", 0.0)),
        "predicted_ms": float(timings.get("predicted_ms", 0.0)),
        "prompt_ms": float(timings.get("prompt_ms", 0.0)),
        "wall_s": round(wall_s, 3),
    }


def parse_log_stats(log_text: str) -> list[dict]:
    # Extract per-request draft acceptance and PhaseAttn Tree lines in order
    entries = []
    cur = {}
    for line in log_text.splitlines():
        m_ev = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*,\s*([\d.]+)\s*tokens per second", line)
        if m_ev:
            cur = {
                "eval_ms": float(m_ev.group(1)),
                "eval_toks": int(m_ev.group(2)),
                "eval_tps": float(m_ev.group(3)),
            }
            entries.append(cur)
        m_acc = re.search(r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len\s*=\s*([\d.]+)", line)
        if m_acc and entries:
            entries[-1]["draft_acc_ratio"] = float(m_acc.group(1))
            entries[-1]["draft_accepted"] = int(m_acc.group(2))
            entries[-1]["draft_generated"] = int(m_acc.group(3))
            entries[-1]["mean_len"] = float(m_acc.group(4))
        m_tr = re.search(r"PhaseAttn Tree\s*=\s*steps\s*(\d+),\s*mean nodes\s*([\d.]+),\s*branch hits\s*(\d+)", line)
        if m_tr and entries:
            entries[-1]["tree_steps"] = int(m_tr.group(1))
            entries[-1]["tree_mean_nodes"] = float(m_tr.group(2))
            entries[-1]["tree_branch_hits"] = int(m_tr.group(3))
    return entries


def eval_config(name: str, extra_args: list[str], extra_env: dict[str, str], base_outputs: dict[str, str] | None) -> dict:
    print(f"\n=== RUNNING CONFIG: {name} ===", flush=True)
    proc, log_path = start_server(name, extra_args, extra_env)
    rows = []
    try:
        # 1 tiny warmup request so Vulkan shaders & GPU boost clocks are steady across all configs
        _ = run_completion("Hello, count from 1 to 5:", max_tokens=16)
        for pid, domain, prompt in PROMPTS:
            res = run_completion(prompt, max_tokens=160)
            exact = True if base_outputs is None else (res["content"] == base_outputs[pid])
            prefix_match = 0
            if base_outputs is not None:
                a, b = res["content"], base_outputs[pid]
                for c1, c2 in zip(a, b):
                    if c1 == c2:
                        prefix_match += 1
                    else:
                        break
                prefix_frac = prefix_match / max(1, len(b))
            else:
                prefix_frac = 1.0
            row = {
                "id": pid,
                "domain": domain,
                "tps": round(res["predicted_per_second"], 2),
                "eval_ms": round(res["predicted_ms"], 1),
                "tokens": res["tokens_predicted"],
                "exact_vs_base": exact,
                "prefix_match_frac": round(prefix_frac, 4),
                "content": res["content"],
            }
            rows.append(row)
            print(f"  {pid:14s} [{domain:6s}] : {row['tps']:6.2f} t/s | {row['eval_ms']:7.1f} ms | exact={exact} (pfx={prefix_frac:.3f})", flush=True)
    finally:
        stop_server(proc)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_log_stats(log_text)
    # Skip index 0 (warmup) if len(parsed) == len(PROMPTS) + 1
    stats_slice = parsed[1:] if len(parsed) == len(PROMPTS) + 1 else parsed[-len(PROMPTS):]
    for row, st in zip(rows, stats_slice):
        for k in ("draft_accepted", "draft_generated", "mean_len", "tree_steps", "tree_mean_nodes", "tree_branch_hits"):
            if k in st:
                row[k] = st[k]

    by_domain = {}
    for dom in ("coding", "json", "prose"):
        d_rows = [r for r in rows if r["domain"] == dom]
        by_domain[dom] = round(sum(r["tps"] for r in d_rows) / len(d_rows), 2)
    overall = round(sum(r["tps"] for r in rows) / len(rows), 2)
    n_exact = sum(1 for r in rows if r["exact_vs_base"])
    summary = {
        "config": name,
        "overall_mean_tps": overall,
        "by_domain_tps": by_domain,
        "exact_parity": f"{n_exact}/{len(rows)}",
        "total_branch_hits": sum(int(r.get("tree_branch_hits", 0)) for r in rows),
        "rows": [{k: v for k, v in r.items() if k != "content"} for r in rows],
    }
    print(f"  >> SUMMARY {name}: overall={overall:.2f} t/s | coding={by_domain['coding']:.2f} | json={by_domain['json']:.2f} | prose={by_domain['prose']:.2f} | exact={n_exact}/{len(rows)} | branch_hits={summary['total_branch_hits']}", flush=True)
    return {"summary": summary, "outputs": {r["id"]: r["content"] for r in rows}}


def main() -> None:
    dflash_args = [
        "--spec-type", "draft-dflash2",
        "--spec-draft-model", str(MODEL_DFT),
        "--spec-draft-n-max", "15",
        "--spec-draft-p-min", "0.00",
        "--kv-unified",
    ]
    results = {}

    r_base = eval_config("base_clean", [], {"PHASEATTN_VK_TILED_MMVQ": "0"}, None)
    base_outputs = r_base["outputs"]
    results["base_clean"] = r_base["summary"]

    configs = [
        ("stock_dflash2_linear", dflash_args, {"PHASEATTN_VK_TILED_MMVQ": "0"}),
        ("tiled_mmvq_dflash2_fast", dflash_args, {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_DFLASH_FAST": "1"}),
        ("roofline_linear_auto", dflash_args, {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_DFLASH_TREE": "auto", "PHASEATTN_DFLASH_LINEAR_AUTO": "1"}),
        ("roofline_tree_auto", dflash_args, {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_DFLASH_TREE": "auto"}),
        ("roofline_tree_fixed16", dflash_args, {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_DFLASH_TREE": "16"}),
        ("phasegate_skip_L3", [], {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_GATE_SKIP_LAYERS": "3"}),
        ("phasegate_skip_L3_39_43", [], {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_GATE_SKIP_LAYERS": "3,39,43"}),
        ("phasegate_tau_010", [], {"PHASEATTN_VK_TILED_MMVQ": "24", "PHASEATTN_GATE_SKIP": "0.10"}),
    ]

    for cname, cargs, cenv in configs:
        r = eval_config(cname, cargs, cenv, base_outputs)
        results[cname] = r["summary"]
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ GATE 1 FINAL SPEED TABLE ================", flush=True)
    base_tps = results["base_clean"]["overall_mean_tps"]
    for cname, s in results.items():
        bd = s["by_domain_tps"]
        spd = s["overall_mean_tps"] / max(0.01, base_tps)
        print(f"{cname:25s} | all={s['overall_mean_tps']:6.2f} ({spd:4.2f}x) | code={bd['coding']:6.2f} | json={bd['json']:6.2f} | prose={bd['prose']:6.2f} | exact={s['exact_parity']} | br_hits={s['total_branch_hits']}", flush=True)


if __name__ == "__main__":
    main()
