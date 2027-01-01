"""PhaseAttn v15.0 Gate 0: Meta Muse-Glimmer-1.5-30B Live Baselines, DFlash-2 Speed, & Pure-NoPE + Gated-Attention Silicon X-Ray.

Runs on unmodified Apache 2.0 Meta Muse-Glimmer-1.5-30B-UD-Q4_K_XL (52 dense layers: 39 SWA-2048 RoPE + 13 Global
100% Pure-NoPE layers L3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51; 2 KV heads x 128; Sigmoid Gated Attention;
1M+ native context) + official DFlash-2 drafter (dflash-Muse-Glimmer-1.5-30B-Q4_K_M, block_size=16, selector_top_k=16):

  Part 0A: Autoregressive Base vs Stock Linear DFlash-2 across Coding / JSON / Prose + Live PHASEATTN_DIAG_GATE=1
           per-head sigmoid(gate) sparsity audit across all 52 layers.
  Part 0B: Live 16K 10-Needle + 5-Trap Vault (Stock FP16 vs Instant Zero-Calibration phase_q2).
  Part 0C: Unseen 8K WikiText-2 + 8K Python-Code Pure-FP16 Slot X-Ray across all 13 Global Pure-NoPE layers:
           Stringer criticality, spontaneous K<->V convergence & Super-Bus detection, Joint [K|V] True MLA
           (r=128/192/256) vs separate K+V SVD, Prose vs Code subspace transfer, Sigmoid-Gate BOS Sink audit
           (X21-Sink), and Pure-NoPE K vs V Time-Cells past 2,048 tokens!
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import parse_iswa_slot
from phase_attn.criticality import fit_stringer_criticality

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
DFLASH_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
WIKITEXT_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")

OUT_DIR = PHASE_ATTN / "benchmarks" / "v15_runs" / "gate0_glimmer_xray"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v15_runs" / "gate0_glimmer_xray_results.json"

PORT = 18870
CREATE_NO_WINDOW = 0x08000000
GLOBAL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


def gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_")):
            env.pop(k, None)
    env.update(extra)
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
    raise RuntimeError("Muse-Glimmer llama-server did not become healthy")


def start_glimmer(
    ctx: int,
    ctk: str,
    ctv: str,
    extra: dict[str, str],
    tag: str,
    use_dflash: bool = False,
    slot_dir: Path | None = None,
    ctx_checkpoints: int | None = None,
) -> subprocess.Popen:
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_PATH),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv, "--no-webui",
    ]
    if use_dflash:
        cmd.extend(["-md", str(DFLASH_PATH), "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15"])
    if ctx_checkpoints is not None:
        cmd.extend(["--ctx-checkpoints", str(ctx_checkpoints)])
    if slot_dir is not None:
        slot_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_dir)])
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


def glimmer_prompt(user_msg: str, reasoning_strength: int = 8) -> str:
    return (
        f"<|start|>system<|message|>Reasoning strength: {reasoning_strength}.<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|>"
        f"<|start|>assistant to=user<|message|>"
    )


def part_0a_dflash_and_gate_sparsity() -> dict[str, Any]:
    print("\n==================== GATE 0A: AUTOREGRESSIVE VS DFLASH-2 SPEED & LIVE SIGMOID-GATE SPARSITY ====================", flush=True)
    prompts = [
        ("code_dijkstra", "coding", "Write a clean, complete Python implementation of Dijkstra's shortest path algorithm using heapq with path reconstruction and type annotations. Output only the Python code."),
        ("code_lru", "coding", "Write a clean, complete Python implementation of an O(1) LRU Cache using a custom doubly linked list and dictionary (do not use OrderedDict). Output only the Python code."),
        ("json_schema", "json", "Return a valid JSON object representing a 6-node distributed cluster inventory with fields hostname, ip, region, cpu_cores, memory_gb, and services (array of strings). Output only raw JSON."),
        ("json_audit", "json", "Return a valid JSON array of 5 security audit findings, each with id, severity, component, summary, and remediation_steps (array of 2 strings). Output only raw JSON."),
        ("prose_physics", "prose", "Explain in two clear, detailed paragraphs how phase transitions in statistical mechanics relate to attention entropy and memory capacity in large transformer models."),
        ("prose_story", "prose", "Write a vivid two-paragraph short story about an astronomer working alone in an Antarctic observatory who detects an unusual rhythmic radio pulse beneath the ice."),
    ]
    diag_path = OUT_DIR / "diag_gate_sparsity.ndjson"
    if diag_path.exists():
        diag_path.unlink()

    base_out: dict[str, Any] = {}
    proc = start_glimmer(8192, "f16", "f16", {"PHASEATTN_DIAG_GATE": "1", "PHASEATTN_DIAG_FILE": str(diag_path)}, "0a_base_gate")
    try:
        for pid, dom, msg in prompts:
            p = glimmer_prompt(msg, reasoning_strength=8)
            r = http_json("/completion", {"prompt": p, "n_predict": 160, "temperature": 0.0, "top_k": 1, "cache_prompt": False, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>"]})
            tim = r.get("timings", {})
            tps = float(tim.get("predicted_per_second", 0.0))
            n_pred = int(tim.get("predicted_n", 0))
            base_out[pid] = {"domain": dom, "n_pred": n_pred, "tps": round(tps, 2), "text": str(r.get("content", ""))}
            print(f"  [BASE   {pid:14s}] n={n_pred:3d} | {tps:6.2f} t/s", flush=True)
    finally:
        stop_server(proc)

    # Analyze live per-head sigmoid(gate) RMS across all 52 layers!
    swa_vals, glb_vals = [], []
    by_layer: dict[int, list[float]] = {}
    if diag_path.exists():
        for line in diag_path.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("{"):
                continue
            rec = json.loads(line)
            if rec.get("kind") != "gate":
                continue
            lid = int(str(rec["name"]).rsplit("-", 1)[1])
            vals = [float(x) for x in rec["head_rms"]]
            by_layer.setdefault(lid, []).extend(vals)
            if lid in GLOBAL_LAYERS:
                glb_vals.extend(vals)
            else:
                swa_vals.extend(vals)

    def summarize_gate(arr: list[float]) -> dict[str, Any]:
        if not arr:
            return {}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n_samples": int(a.size),
            "mean": round(float(np.mean(a)), 5),
            "median": round(float(np.median(a)), 5),
            "p10": round(float(np.percentile(a, 10)), 5),
            "p25": round(float(np.percentile(a, 25)), 5),
            "p75": round(float(np.percentile(a, 75)), 5),
            "p90": round(float(np.percentile(a, 90)), 5),
            "frac_lt_002": round(float(np.mean(a < 0.02)), 4),
            "frac_lt_005": round(float(np.mean(a < 0.05)), 4),
            "frac_lt_010": round(float(np.mean(a < 0.10)), 4),
            "frac_lt_020": round(float(np.mean(a < 0.20)), 4),
            "frac_lt_030": round(float(np.mean(a < 0.30)), 4),
        }

    gate_summary = {
        "global_13_layers": summarize_gate(glb_vals),
        "swa_39_layers": summarize_gate(swa_vals),
        "global_per_layer_mean_and_lt010": {
            str(l): {
                "mean": round(float(np.mean(by_layer[l])), 4),
                "lt_005": round(float(np.mean(np.asarray(by_layer[l]) < 0.05)), 4),
                "lt_010": round(float(np.mean(np.asarray(by_layer[l]) < 0.10)), 4),
                "lt_020": round(float(np.mean(np.asarray(by_layer[l]) < 0.20)), 4),
            }
            for l in GLOBAL_LAYERS if l in by_layer
        },
    }
    print(f"  [SIGMOID GATE] Global 13L: {gate_summary['global_13_layers']}", flush=True)
    print(f"  [SIGMOID GATE] SWA    39L: {gate_summary['swa_39_layers']}", flush=True)

    # Stock Linear DFlash-2 Run (measure exact t/s, speedup, acceptance, & 100% greedy text match!)
    dflash_out: dict[str, Any] = {}
    proc2 = start_glimmer(8192, "f16", "f16", {}, "0a_dflash2_linear", use_dflash=True)
    try:
        for pid, dom, msg in prompts:
            p = glimmer_prompt(msg, reasoning_strength=8)
            r = http_json("/completion", {"prompt": p, "n_predict": 160, "temperature": 0.0, "top_k": 1, "cache_prompt": False, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>"]})
            tim = r.get("timings", {})
            tps = float(tim.get("predicted_per_second", 0.0))
            n_pred = int(tim.get("predicted_n", 0))
            d_n = int(tim.get("draft_n", 0))
            d_acc = int(tim.get("draft_n_accepted", 0))
            txt = str(r.get("content", ""))
            exact_match = (txt == base_out[pid]["text"])
            spd = tps / max(1e-6, base_out[pid]["tps"])
            dflash_out[pid] = {
                "domain": dom, "n_pred": n_pred, "tps": round(tps, 2),
                "speedup_x": round(spd, 2), "draft_n": d_n, "draft_accepted": d_acc,
                "accept_rate": round(d_acc / max(1, d_n), 4),
                "exact_greedy_match": exact_match,
            }
            print(f"  [DFLASH {pid:14s}] n={n_pred:3d} | {tps:6.2f} t/s ({spd:4.2f}x) | acc={d_acc}/{d_n} | exact={exact_match}", flush=True)
    finally:
        stop_server(proc2)

    # Strip full text from saved JSON
    base_clean = {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in base_out.items()}
    return {"base": base_clean, "dflash2_linear": dflash_out, "gate_sparsity": gate_summary}


def build_glimmer_vault(n_paras: int = 210, n_facts: int = 10, n_traps: int = 5, seed: int = 1501) -> dict[str, Any]:
    rng = random.Random(seed + n_paras)
    domains = ["photonic bus", "cryogenic loop", "orbital relay", "magnetic trap", "seismic sensor", "radar array"]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = [{"id": f"fact_{i:02d}", "sector": f"SECTOR-{600 + i * 11}", "code": f"GL15-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"} for i in range(n_facts)]
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    tail_paras = max(35, int(n_paras * 0.18))  # guarantee all facts strictly past SWA=2048 window!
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


def part_0b_16k_vault_f16_vs_q2() -> dict[str, Any]:
    print("\n==================== GATE 0B: LIVE 16K VAULT (STOCK FP16 VS INSTANT ZERO-CALIB PHASE_Q2) ====================", flush=True)
    vault = build_glimmer_vault(n_paras=260, n_facts=10, n_traps=5, seed=1501)
    out = {}
    for label, ctk, ctv, ex in [
        ("glimmer_16k_f16", "f16", "f16", {}),
        ("glimmer_16k_q2_w512", "phase_q2", "phase_q2", {"PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]:
        proc = start_glimmer(20480, ctk, ctv, ex, label)
        try:
            prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
            t0 = time.perf_counter()
            http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t0
            g_ok, t_ok, tps_list = 0, 0, []
            failed = []
            for f in vault["facts"]:
                qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + qt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                tps_list.append(float(r.get("timings", {}).get("predicted_per_second", 0.0)))
                if f["code"] in ans:
                    g_ok += 1
                else:
                    failed.append({"id": f["id"], "got": ans[:40], "exp": f["code"]})
            for tr in vault["traps"]:
                qt = [int(t) for t in http_json("/tokenize", {"content": q_suffix(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + qt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "<|eom|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                t_ok += int("NOT_FOUND" in ans.upper())
            out[label] = {
                "tokens": len(prefix_toks), "prefill_s": round(pre_s, 2),
                "grounded_ok": g_ok, "grounded_total": 10,
                "trap_ok": t_ok, "trap_total": 5,
                "mean_tps": round(float(np.mean(tps_list)), 2),
                "failed": failed,
            }
            print(f"  [{label:22s}] {len(prefix_toks)} tok ({pre_s:.1f}s) | Grounded={g_ok}/10 Traps={t_ok}/5 | {out[label]['mean_tps']:.2f} t/s", flush=True)
        finally:
            stop_server(proc)
    return out


def collect_python_code_corpus(max_chars: int = 42000) -> str:
    """Gather clean, unseen Python source from phase_attn/ and stdlib (zero overlap with CODE-EXEC-24!)."""
    parts = []
    for p in sorted((PHASE_ATTN / "python" / "phase_attn").glob("*.py")):
        parts.append(f"# FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
        if sum(len(x) for x in parts) >= max_chars:
            break
    return "\n\n".join(parts)[:max_chars]


def locate_glimmer_global_kv(b: bytes) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Locate the 13 contiguous Pure-NoPE Global K blocks + 13 V blocks (type=1 [F16], row=512 bytes) in a Glimmer .slot."""
    hdr = struct.pack("<iQ", 1, 512)
    hits: list[int] = []
    pos = 0
    while True:
        idx = b.find(hdr, pos)
        if idx < 0:
            break
        hits.append(idx)
        pos = idx + 1
    hset = set(hits)
    for h0 in hits:
        for h1 in hits:
            if h1 <= h0:
                continue
            st = h1 - h0
            if st >= 12 + 4096 * 512 and (st - 12) % 512 == 0 and all((h0 + k * st) in hset for k in range(26)):
                n_cells = (st - 12) // 512
                k_spans = [(h0 + k * st + 12, n_cells * 512) for k in range(13)]
                v_spans = [(h0 + (13 + k) * st + 12, n_cells * 512) for k in range(13)]
                return n_cells, k_spans, v_spans
    raise RuntimeError(f"Could not locate 26 contiguous (1,512) Glimmer global KV blocks (hits={len(hits)})")


def part_0c_pure_nope_13layer_xray() -> dict[str, Any]:
    print("\n==================== GATE 0C: 13-LAYER PURE-NOPE & SINK SILICON X-RAY (WT2 + PYTHON CODE) ====================", flush=True)
    slot_dir = OUT_DIR / "slots_xray"
    slot_dir.mkdir(parents=True, exist_ok=True)
    wt_fn = "glimmer_wt2_8k_f16.slot"
    cd_fn = "glimmer_code_8k_f16.slot"

    if not ((slot_dir / wt_fn).exists() and (slot_dir / cd_fn).exists()):
        proc = start_glimmer(10240, "f16", "f16", {}, "0c_xray_f16", slot_dir=slot_dir, ctx_checkpoints=0)
        try:
            for fn, raw_txt in [
                (wt_fn, WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")[:42000]),
                (cd_fn, collect_python_code_corpus(42000)),
            ]:
                sp = slot_dir / fn
                toks = [int(t) for t in http_json("/tokenize", {"content": "<|start|>user<|message|>" + raw_txt, "add_special": True, "parse_special": True})["tokens"]][:8192]
                http_json("/slots/0?action=erase", {})
                t0 = time.perf_counter()
                http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                http_json("/slots/0?action=save", {"filename": fn})
                print(f"  Saved {fn}: {len(toks)} tok in {time.perf_counter()-t0:.1f}s ({sp.stat().st_size/1e6:.1f} MB)", flush=True)
        finally:
            stop_server(proc)

    bw = (slot_dir / wt_fn).read_bytes()
    bc = (slot_dir / cd_fn).read_bytes()
    n_wt, kw_sp, vw_sp = locate_glimmer_global_kv(bw)
    n_cd, kc_sp, vc_sp = locate_glimmer_global_kv(bc)
    print(f"  Located 13 Pure-NoPE Global layers: n_wt={n_wt}, n_cd={n_cd}", flush=True)

    layer_xray: dict[str, Any] = {}
    for li, lid in enumerate(GLOBAL_LAYERS):
        Kw = np.frombuffer(bw, dtype=np.float16, count=n_wt * 256, offset=kw_sp[li][0]).reshape(n_wt, 2, 128).astype(np.float32)
        Vw = np.frombuffer(bw, dtype=np.float16, count=n_wt * 256, offset=vw_sp[li][0]).reshape(n_wt, 2, 128).astype(np.float32)
        Kc = np.frombuffer(bc, dtype=np.float16, count=n_cd * 256, offset=kc_sp[li][0]).reshape(n_cd, 2, 128).astype(np.float32)
        Vc = np.frombuffer(bc, dtype=np.float16, count=n_cd * 256, offset=vc_sp[li][0]).reshape(n_cd, 2, 128).astype(np.float32)

        # 1. Sigmoid-Gate BOS Sink Audit (X21-Sink)
        def cos_vec(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        bos_k_cos = cos_vec(Kw[0], Kc[0])
        bos_v_cos = cos_vec(Vw[0], Vc[0])
        bos_k_vs_body = cos_vec(Kw[0], np.mean(Kw[64:], axis=0))
        bos_v_vs_body = cos_vec(Vw[0], np.mean(Vw[64:], axis=0))
        bos_k_norm = float(np.linalg.norm(Kw[0]))
        body_k_norm = float(np.mean(np.linalg.norm(Kw[64:].reshape(-1, 256), axis=1)))
        bos_v_norm = float(np.linalg.norm(Vw[0]))
        body_v_norm = float(np.mean(np.linalg.norm(Vw[64:].reshape(-1, 256), axis=1)))

        # 2. Stringer criticality on K and V (WT2 tokens [32..6032])
        Kw_b = Kw[32:6032].reshape(-1, 256)
        Vw_b = Vw[32:6032].reshape(-1, 256)
        Kc_b = Kc[32:6032].reshape(-1, 256)
        Vc_b = Vc[32:6032].reshape(-1, 256)
        st_k = fit_stringer_criticality(Kw_b)
        st_v = fit_stringer_criticality(Vw_b)

        # 3. Cross-head & K <-> V R^2 (fit on WT2[:4000], eval held-out WT2[4000:])
        def ridge_r2(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, Yte: np.ndarray) -> float:
            W = np.linalg.solve(Xtr.T @ Xtr + 1e-1 * np.eye(Xtr.shape[1], dtype=np.float32), Xtr.T @ Ytr)
            return 1.0 - float(np.sum((Yte - Xte @ W) ** 2) / (np.sum((Yte - Yte.mean(0)) ** 2) + 1e-12))

        r2_kh = ridge_r2(Kw[32:4032, 1], Kw[32:4032, 0], Kw[4032:6032, 1], Kw[4032:6032, 0])
        r2_vh = ridge_r2(Vw[32:4032, 1], Vw[32:4032, 0], Vw[4032:6032, 1], Vw[4032:6032, 0])
        r2_k2v = ridge_r2(Kw_b[:4000], Vw_b[:4000], Kw_b[4000:], Vw_b[4000:])
        r2_v2k = ridge_r2(Vw_b[:4000], Kw_b[:4000], Vw_b[4000:], Kw_b[4000:])

        # 4. Joint [K | V] True MLA (r=128 = 4x, r=192 = 2.67x) vs separate K+V SVD (WT2 held-out & Code blind & Mixed!)
        sk = float(np.sqrt(np.mean(Kw_b[:4000] ** 2))) + 1e-8
        sv = float(np.sqrt(np.mean(Vw_b[:4000] ** 2))) + 1e-8
        J_wtr = np.concatenate([Kw_b[:4000] / sk, Vw_b[:4000] / sv], axis=1)
        J_wte = np.concatenate([Kw_b[4000:] / sk, Vw_b[4000:] / sv], axis=1)
        J_cte = np.concatenate([Kc_b[4000:] / sk, Vc_b[4000:] / sv], axis=1)
        J_mix = np.concatenate([J_wtr[:2000], np.concatenate([Kc_b[:2000] / sk, Vc_b[:2000] / sv], axis=1)], axis=0)

        def svd_err(tr: np.ndarray, te: np.ndarray, r: int) -> tuple[float, float]:
            C = (tr.T @ tr) / len(tr)
            ev, ec = np.linalg.eigh(C)
            U = ec[:, np.argsort(ev)[::-1][:r]]
            rec = (te @ U) @ U.T
            ek = float(np.linalg.norm(te[:, :256] - rec[:, :256]) / (np.linalg.norm(te[:, :256]) + 1e-12))
            ev_e = float(np.linalg.norm(te[:, 256:] - rec[:, 256:]) / (np.linalg.norm(te[:, 256:]) + 1e-12))
            return ek, ev_e

        ek128_w, ev128_w = svd_err(J_wtr, J_wte, 128)
        ek192_w, ev192_w = svd_err(J_wtr, J_wte, 192)
        ek192_c_wt2, ev192_c_wt2 = svd_err(J_wtr, J_cte, 192)
        ek192_c_mix, ev192_c_mix = svd_err(J_mix, J_cte, 192)

        # Equal-budget separate r=64 K + r=64 V (same 128 total!)
        Ck = (Kw_b[:4000].T @ Kw_b[:4000]) / 4000; _, Uka = np.linalg.eigh(Ck); Uk64 = Uka[:, -64:]
        Cv = (Vw_b[:4000].T @ Vw_b[:4000]) / 4000; _, Uva = np.linalg.eigh(Cv); Uv64 = Uva[:, -64:]
        ek128_sep = float(np.linalg.norm(Kw_b[4000:] - (Kw_b[4000:] @ Uk64) @ Uk64.T) / (np.linalg.norm(Kw_b[4000:]) + 1e-12))
        ev128_sep = float(np.linalg.norm(Vw_b[4000:] - (Vw_b[4000:] @ Uv64) @ Uv64.T) / (np.linalg.norm(Vw_b[4000:]) + 1e-12))

        # 5. Pure-NoPE Time-Cells past SWA=2048 boundary (positions [2048..8000]!)
        pos_w = np.log(np.arange(2048, min(n_wt, 8000), dtype=np.float64))
        pos_c = np.log(np.arange(2048, min(n_cd, 8000), dtype=np.float64))

        def best_time_cell(Aw: np.ndarray, Ac: np.ndarray) -> dict[str, Any]:
            X = Aw[2048 : 2048 + len(pos_w)].reshape(len(pos_w), -1).astype(np.float64)
            Y = Ac[2048 : 2048 + len(pos_c)].reshape(len(pos_c), -1).astype(np.float64)
            px = pos_w - pos_w.mean()
            xc = X - X.mean(0, keepdims=True)
            rs_w = (px @ xc) / (np.linalg.norm(px) * (np.linalg.norm(xc, axis=0) + 1e-12))
            best_i = int(np.argmax(np.abs(rs_w)))
            py = pos_c - pos_c.mean()
            yc = Y[:, best_i] - Y[:, best_i].mean()
            r_c = float(np.dot(py, yc) / (np.linalg.norm(py) * (np.linalg.norm(yc) + 1e-12)))
            n_cells_gt05 = int(np.sum(np.abs(rs_w) > 0.50))
            return {"neuron": best_i, "r_wt2": round(float(rs_w[best_i]), 4), "r_code_zeroshot": round(r_c, 4), "n_gt_050": n_cells_gt05}

        tc_k = best_time_cell(Kw, Kc)
        tc_v = best_time_cell(Vw, Vc)

        layer_xray[str(lid)] = {
            "bos_k_cos_wt2_vs_code": round(bos_k_cos, 5),
            "bos_v_cos_wt2_vs_code": round(bos_v_cos, 5),
            "bos_k_vs_body_cos": round(bos_k_vs_body, 4),
            "bos_v_vs_body_cos": round(bos_v_vs_body, 4),
            "bos_v_norm_ratio": round(bos_v_norm / max(1e-6, body_v_norm), 3),
            "stringer_K_alpha": round(float(st_k["alpha"]), 4),
            "stringer_K_r2": round(float(st_k["r2"]), 4),
            "stringer_V_alpha": round(float(st_v["alpha"]), 4),
            "stringer_V_r2": round(float(st_v["r2"]), 4),
            "r2_K_head1_to_0": round(r2_kh, 4),
            "r2_V_head1_to_0": round(r2_vh, 4),
            "r2_K_to_V": round(r2_k2v, 4),
            "r2_V_to_K": round(r2_v2k, 4),
            "mla128_joint_K_err": round(ek128_w, 4),
            "mla128_joint_V_err": round(ev128_w, 4),
            "mla128_sep_K_err": round(ek128_sep, 4),
            "mla128_sep_V_err": round(ev128_sep, 4),
            "mla192_wt2_K_V_err": [round(ek192_w, 4), round(ev192_w, 4)],
            "mla192_code_from_wt2_err": [round(ek192_c_wt2, 4), round(ev192_c_wt2, 4)],
            "mla192_code_from_mix_err": [round(ek192_c_mix, 4), round(ev192_c_mix, 4)],
            "time_cell_K_gt2048": tc_k,
            "time_cell_V_gt2048": tc_v,
        }
        print(
            f"  L{lid:2d}: Str(K={st_k['alpha']:.2f},V={st_v['alpha']:.2f}) | "
            f"H1->0(K={r2_kh:.2f},V={r2_vh:.2f}) | K<->V({r2_k2v:.2f}/{r2_v2k:.2f}) | "
            f"MLA128 J({ek128_w:.3f},{ev128_w:.3f}) vs S({ek128_sep:.3f},{ev128_sep:.3f}) | "
            f"BOS_V={bos_v_cos:.3f}({bos_v_vs_body:+.2f}) | TC_K={tc_k['r_wt2']:+.2f}/{tc_k['r_code_zeroshot']:+.2f} TC_V={tc_v['r_wt2']:+.2f}/{tc_v['r_code_zeroshot']:+.2f}",
            flush=True,
        )
    return {"n_wt": n_wt, "n_cd": n_cd, "layers": layer_xray}


def main() -> None:
    t0 = time.perf_counter()
    if "--only-0c" in sys.argv and OUT_JSON.exists():
        res: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        res["part0c_pure_nope_xray"] = part_0c_pure_nope_13layer_xray()
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n[GATE 0C COMPLETE] Updated {OUT_JSON} in {time.perf_counter()-t0:.1f}s", flush=True)
        return
    res = {"experiment": "phaseattn_v15_gate0_glimmer_xray"}
    res["part0a_dflash_and_gate"] = part_0a_dflash_and_gate_sparsity()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part0b_16k_vault"] = part_0b_16k_vault_f16_vs_q2()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part0c_pure_nope_xray"] = part_0c_pure_nope_13layer_xray()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 0 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
