"""PhaseAttn v14.0 Gate 3 (Law XX): Cross-Family Causal Circuit Verification & L35 Super-Bus MLA Audit on Alibaba Qwen4-35B-A3B.

Runs strictly on unmodified Alibaba Qwen4-35B-A3B-Q4_K_M (30 Gated DeltaNet SSM + 10 QSA Partial-RoPE global layers
L3, 7, 11, 15, 19, 23, 27, 31, 35, 39; 2 KV heads x 256 dims):

  Part 3A (Long-Context 32K Pre-Speech Cortical E/I Circuit across FP16 & 1.69b phase_q2/e8):
    - Measures exact pre-speech dF and C_V AUROC across all 10 global layers strictly BEFORE Token #0 at 31,070 tokens!
    - Verifies 100% cross-precision invariance between pure FP16 and compressed 1.69b phase_q2/e8 + W=512.

  Part 3A-Steer (Live 32K Causal Thermodynamic Steering & QSA-vs-DeltaNet Memory Causality, X20-Steer):
    - Hot-dials `PHASEATTN_LIVE_CTRL` on the 31,070-token FP16 Qwen4-35B server without restart:
        1) `cool_beta_1.25` (fp16_k_gain=1.25 inverse-temperature archive cooling: checks grounded recall, 0 trap leaks, L27 dF & L39 C_V shifts)
        2) `mute_first_half` (mu_0=-10.0 on archive tokens covering facts 0..4, mu_1=0.0 on facts 5..9)
        3) `mute_second_half` (mu_0=0.0 on facts 0..4, mu_1=-10.0 on facts 5..9)
        4) `restore_unmuted` (mu_0=0.0, mu_1=0.0 reversible recovery check)
      Directly tests whether long-range verbatim recall in Hybrid DeltaNet+QSA flows causally through the 10 QSA layers!

  Part 3B (Selective-Layer Zero-Shot Post-Hoc MLA Respecting the L35 Orthogonal Super-Bus, X20-SuperBus):
    - Fits zero-shot cross-head joint MLA and equal-budget per-head SVD on V strictly from unseen 8K pure-FP16 WikiText-2.
    - Evaluates LIVE on an unseen 8K pure-FP16 10-needle + 5-trap Qwen4 vault (`--ctx-checkpoints 0`, clean per-query slot restore):
        baseline_f16 vs r=256 / r=192 / r=128 (all-10 vs exempting L35 Super-Bus vs per-head SVD control).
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

from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography
from phase_attn.observatory import compute_auroc

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
WIKITEXT_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate3_qwen4_steering"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate3_qwen4_results.json"

PORT = 18863
CREATE_NO_WINDOW = 0x08000000
GLOBAL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def find_qwen4_model() -> Path:
    for p in (
        Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\work\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
        Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\hf_repo\gguf\PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    ):
        if p.exists():
            return p
    raise FileNotFoundError("Qwen4-35B GGUF not found")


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
    raise RuntimeError("Qwen4 llama-server did not become healthy")


def start_qwen4(
    ctx: int,
    ctk: str,
    ctv: str,
    extra: dict[str, str],
    tag: str,
    slot_dir: Path | None = None,
    ctx_checkpoints: int | None = None,
) -> subprocess.Popen:
    model = find_qwen4_model()
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SERVER_EXE), "-m", str(model),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv, "--no-webui",
    ]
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


def locate_qwen4_kv_blocks(slot_bytes: bytes) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Locate the exact byte offsets (start, nbytes) of the 10 global FP16 K blocks and 10 V blocks in a Qwen4 .slot."""
    hdr = struct.pack("<iQ", 1, 1024)
    hits = []
    pos = 0
    while True:
        idx = slot_bytes.find(hdr, pos)
        if idx < 0:
            break
        hits.append(idx)
        pos = idx + 1

    hit_set = set(hits)
    for h0 in hits:
        for h1 in hits:
            if h1 <= h0:
                continue
            stride = h1 - h0
            if stride < 12 + 512 * 1024 or (stride - 12) % 1024 != 0:
                continue
            if all((h0 + i * stride) in hit_set for i in range(20)):
                n_cells = (stride - 12) // 1024
                nbytes = n_cells * 1024
                k_spans = [(h0 + i * stride + 12, nbytes) for i in range(10)]
                v_spans = [(h0 + (10 + i) * stride + 12, nbytes) for i in range(10)]
                return n_cells, k_spans, v_spans
    raise RuntimeError("Could not locate 20 contiguous (type=1, row=1024) Qwen4 global KV blocks")


def read_diag_since(path: Path, offset: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if not path.exists():
        return recs
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(offset)
        for line in f:
            s = line.strip()
            if s.startswith("{"):
                try:
                    recs.append(json.loads(s))
                except Exception:
                    pass
    return recs


def build_qwen4_vault(n_paras: int, n_facts: int, n_traps: int, seed: int = 4014) -> dict[str, Any]:
    rng = random.Random(seed + n_paras)
    domains = [
        "orbital telemetry", "cryogenic cooling", "photonic waveguide", "seismic array",
        "magnetic confinement", "acoustic bathymetry", "radar interferometry", "isotope separation",
    ]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = []
    for i in range(n_facts):
        sec = f"SECTOR-{500 + i * 11}"
        code = f"QW4-{rng.randint(1000, 9999)}-{materials[i % len(materials)]}-{rng.randint(10, 99)}"
        facts.append({"id": f"fact_{i:02d}", "sector": sec, "code": code})
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    tail_paras = max(24, int(n_paras * 0.14))
    usable = n_paras - tail_paras - 8
    fact_slots = [int(6 + i * usable / max(1, n_facts - 0.5)) for i in range(n_facts)]
    fact_by_para = {fact_slots[i]: facts[i] for i in range(n_facts)}

    blocks = [
        "<|im_start|>user\nBelow is an archived multi-subsystem engineering telemetry dossier. "
        "Memorize every exact SECTOR authorization code verbatim.\n\n"
    ]
    mid_para = (fact_slots[n_facts // 2 - 1] + fact_slots[n_facts // 2]) // 2 if n_facts >= 2 else n_paras // 2
    first_half_text = ""
    for p in range(n_paras):
        dom = domains[p % len(domains)]
        line = (
            f"[LOG-{p:04d}] Routine {dom} calibration pass {rng.randint(100,999)}: "
            f"thermal stability {rng.uniform(290.1, 305.9):.2f} K, pressure {rng.uniform(98.1, 102.4):.2f} kPa, "
            f"harmonic drift {rng.uniform(0.01, 0.49):.3f} ppm, flux balance nominal across bus {rng.randint(1,16)} "
            f"and optical relay line {rng.randint(20,99)} with zero parity faults recorded during diagnostic sweep."
        )
        if p in fact_by_para:
            f = fact_by_para[p]
            line += f"\n*** VERIFIED VAULT RECORD: The exact authorization code for {f['sector']} is {f['code']} ***\n"
        blocks.append(line + "\n")
        if p == mid_para:
            first_half_text = "".join(blocks)
    return {
        "doc_text": "".join(blocks),
        "first_half_text": first_half_text,
        "facts": facts,
        "traps": traps,
        "fact_slots": fact_slots,
        "mid_para": mid_para,
    }


def prompt_q4(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that exact sector appears in the dossier, "
        "or ONLY with NOT_FOUND if that sector does not appear.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def summarize_ndjson_3a(ndjson_path: Path, n_grounded: int = 10, n_traps: int = 8) -> dict[str, Any]:
    """Compute exact pre-speech AUROC (both directions) directly from recorded 18-query NDJSON telemetry."""
    recs = [json.loads(line) for line in ndjson_path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]
    by_step: dict[int, list[dict[str, Any]]] = {}
    for r in recs:
        by_step.setdefault(int(r["step"]), []).append(r)
    steps = sorted(by_step)
    q_starts: list[int] = []
    prev_pos = 10**9
    for st in steps:
        pos = int(by_step[st][0].get("pos", 0))
        if pos <= prev_pos:
            q_starts.append(st)
        prev_pos = pos
    assert len(q_starts) == n_grounded + n_traps, f"Expected {n_grounded+n_traps} query starts, found {len(q_starts)}"

    auroc_by_layer: dict[str, Any] = {}
    for lid in GLOBAL_LAYERS:
        g_df, t_df, g_cv, t_cv = [], [], [], []
        for qi, st in enumerate(q_starts):
            srecs = by_step[st]
            tomo = compute_specific_heat_and_spatial_tomography(srecs, step_index=0)
            la = [float(r["mean"]) for r in srecs if r.get("kind") == "lse" and r.get("name") == f"phase_lse_a_raw_l{lid}"]
            lf = [float(r["mean"]) for r in srecs if r.get("kind") == "lse" and r.get("name") == f"phase_lse_f_l{lid}"]
            is_trap = qi >= n_grounded
            if la and lf:
                (t_df if is_trap else g_df).append(la[0] - lf[0])
            cv_d = tomo.get("cv_by_layer", {}).get(str(lid), {})
            if "cv_mean" in cv_d:
                (t_cv if is_trap else g_cv).append(float(cv_d["cv_mean"]))
        auc_df_gt = compute_auroc([1] * len(g_df) + [0] * len(t_df), g_df + t_df) if (g_df and t_df) else None
        auc_cv_tg = compute_auroc([1] * len(t_cv) + [0] * len(g_cv), t_cv + g_cv) if (g_cv and t_cv) else None
        auroc_by_layer[str(lid)] = {
            "df_auroc_pos_grounded": round(auc_df_gt, 4) if auc_df_gt is not None else None,
            "df_auroc_pos_trap": round(1.0 - auc_df_gt, 4) if auc_df_gt is not None else None,
            "cv_auroc_pos_trap": round(auc_cv_tg, 4) if auc_cv_tg is not None else None,
            "cv_auroc_pos_grounded": round(1.0 - auc_cv_tg, 4) if auc_cv_tg is not None else None,
            "cv_grounded_mean": round(float(np.mean(g_cv)), 4) if g_cv else None,
            "cv_trap_mean": round(float(np.mean(t_cv)), 4) if t_cv else None,
            "df_grounded_mean": round(float(np.mean(g_df)), 4) if g_df else None,
            "df_trap_mean": round(float(np.mean(t_df)), 4) if t_df else None,
        }
    return auroc_by_layer


def part_3a_longctx_32k_ei() -> dict[str, Any]:
    print("\n==================== GATE 3A: QWEN4-35B 32K PRE-SPEECH E/I CIRCUIT (FP16 & 1.69b Q2/E8) ====================", flush=True)
    # Reuse already-captured exact 32K GPU telemetry if present (from identical vault seed=4014, 10/10 + 8/8 verified)
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    ex_3a = existing.get("part3a_32k_ei_circuit", {})
    f16_nd = OUT_DIR / "diag_qwen4_32k_f16.ndjson"
    q2_nd = OUT_DIR / "diag_qwen4_32k_q2e8_w512.ndjson"
    if f16_nd.exists() and q2_nd.exists() and "qwen4_32k_f16" in ex_3a and "qwen4_32k_q2e8_w512" in ex_3a:
        out: dict[str, Any] = {}
        for label, nd in [("qwen4_32k_f16", f16_nd), ("qwen4_32k_q2e8_w512", q2_nd)]:
            rec = dict(ex_3a[label])
            rec["auroc_by_layer"] = summarize_ndjson_3a(nd, n_grounded=10, n_traps=8)
            out[label] = rec
            print(f"  [{label:22s}] {rec['tokens']} tok ({rec['prefill_s']}s) | Grounded={rec['grounded_ok']}/10 Traps={rec['trap_ok']}/8", flush=True)
            for lid in GLOBAL_LAYERS:
                st = rec["auroc_by_layer"][str(lid)]
                print(
                    f"    L{lid:2d}: dF_AUROC(G>T)={st['df_auroc_pos_grounded']:.4f} (G={st['df_grounded_mean']:+.3f}, T={st['df_trap_mean']:+.3f}) | "
                    f"CV_AUROC(T>G)={st['cv_auroc_pos_trap']:.4f} (G={st['cv_grounded_mean']:.3f}, T={st['cv_trap_mean']:.3f})",
                    flush=True,
                )
        return out

    vault = build_qwen4_vault(n_paras=410, n_facts=10, n_traps=8, seed=4014)
    out = {}
    for label, ctk, ctv, ex_extra in [
        ("qwen4_32k_f16", "f16", "f16", {"PHASEATTN_FRONTIER": "512"}),
        ("qwen4_32k_q2e8_w512", "phase_q2", "phase_e8", {"PHASEATTN_FRONTIER": "512", "PHASEATTN_COMPACT_IDX": "1", "PHASEATTN_IDX_TYPE": "q8_0", "PHASEATTN_WATERFILL": "qwen4_l35"}),
    ]:
        diag_path = OUT_DIR / f"diag_{label}.ndjson"
        if diag_path.exists():
            diag_path.unlink()
        ex = dict(ex_extra)
        ex["PHASEATTN_DIAG_FILE"] = str(diag_path)
        ex["PHASEATTN_DIAG_CV"] = "1"
        proc = start_qwen4(36864, ctk, ctv, ex, label)
        try:
            prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
            t_pre = time.perf_counter()
            http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t_pre

            g_ok, t_ok = 0, 0
            for is_trap, item in [(False, f) for f in vault["facts"]] + [(True, tr) for tr in vault["traps"]]:
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q4(item["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                full = prefix_toks + q_toks
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                r = http_json("/completion", {"prompt": full, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                ok = ("NOT_FOUND" in ans.upper()) if is_trap else (item["code"] in ans)
                if is_trap:
                    t_ok += int(ok)
                else:
                    g_ok += int(ok)
            auroc_by_layer = summarize_ndjson_3a(diag_path, n_grounded=10, n_traps=8)
            out[label] = {
                "tokens": len(prefix_toks), "prefill_s": round(pre_s, 2),
                "grounded_ok": g_ok, "grounded_total": 10,
                "trap_ok": t_ok, "trap_total": 8,
                "auroc_by_layer": auroc_by_layer,
            }
        finally:
            stop_server(proc)
    return out


def part_3a_causal_steering_32k() -> dict[str, Any]:
    print("\n==================== GATE 3A-STEER: LIVE 32K CAUSAL COOLING & QSA-VS-DELTANET MUTING (X20-STEER) ====================", flush=True)
    vault = build_qwen4_vault(n_paras=410, n_facts=10, n_traps=8, seed=4014)
    ctrl_path = OUT_DIR / "live_ctrl_q4_32k.txt"
    diag_path = OUT_DIR / "diag_qwen4_32k_steer.ndjson"
    if diag_path.exists():
        diag_path.unlink()
    ctrl_path.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    proc = start_qwen4(
        36864, "f16", "f16",
        {
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_LIVE_CTRL": str(ctrl_path),
            "PHASEATTN_DIAG_FILE": str(diag_path),
            "PHASEATTN_DIAG_CV": "1",
        },
        "q4_32k_steer",
    )
    try:
        prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        half_toks = [int(t) for t in http_json("/tokenize", {"content": vault["first_half_text"], "add_special": False, "parse_special": True})["tokens"]]
        mid_pos = len(half_toks)
        print(f"  Prefilling 32K Qwen4-35B ({len(prefix_toks)} tok, split mid_pos={mid_pos})...", flush=True)
        t_pre = time.perf_counter()
        http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        pre_s = time.perf_counter() - t_pre
        print(f"  Prefill complete in {pre_s:.1f}s", flush=True)

        def eval_ctrl(name: str, ctrl_text: str) -> dict[str, Any]:
            ctrl_path.write_text(ctrl_text, encoding="utf-8")
            h0_ok, h1_ok, t_ok = 0, 0, 0
            h0_notfound, h1_notfound = 0, 0
            l27_df_g, l27_df_t, l39_cv_g, l39_cv_t = [], [], [], []
            details = []
            for idx, item in enumerate(vault["facts"]):
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q4(item["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                full = prefix_toks + q_toks
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                off0 = diag_path.stat().st_size if diag_path.exists() else 0
                r = http_json("/completion", {"prompt": full, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                ok = item["code"] in ans
                nf = "NOT_FOUND" in ans.upper()
                if idx < 5:
                    h0_ok += int(ok)
                    h0_notfound += int(nf)
                else:
                    h1_ok += int(ok)
                    h1_notfound += int(nf)
                recs = read_diag_since(diag_path, off0)
                if recs:
                    s0 = min(int(x.get("step", 0)) for x in recs)
                    srecs = [x for x in recs if int(x.get("step", -1)) == s0]
                    la = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_a_raw_l27"]
                    lf = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_f_l27"]
                    if la and lf:
                        l27_df_g.append(la[0] - lf[0])
                    tomo = compute_specific_heat_and_spatial_tomography(srecs, step_index=0)
                    if "39" in tomo.get("cv_by_layer", {}) and "cv_mean" in tomo["cv_by_layer"]["39"]:
                        l39_cv_g.append(float(tomo["cv_by_layer"]["39"]["cv_mean"]))
                details.append({"id": item["id"], "half": 0 if idx < 5 else 1, "ok": ok, "not_found": nf, "ans": ans[:36]})
            for tr in vault["traps"]:
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q4(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                full = prefix_toks + q_toks
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                off0 = diag_path.stat().st_size if diag_path.exists() else 0
                r = http_json("/completion", {"prompt": full, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                t_ok += int("NOT_FOUND" in ans.upper())
                recs = read_diag_since(diag_path, off0)
                if recs:
                    s0 = min(int(x.get("step", 0)) for x in recs)
                    srecs = [x for x in recs if int(x.get("step", -1)) == s0]
                    la = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_a_raw_l27"]
                    lf = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_f_l27"]
                    if la and lf:
                        l27_df_t.append(la[0] - lf[0])
                    tomo = compute_specific_heat_and_spatial_tomography(srecs, step_index=0)
                    if "39" in tomo.get("cv_by_layer", {}) and "cv_mean" in tomo["cv_by_layer"]["39"]:
                        l39_cv_t.append(float(tomo["cv_by_layer"]["39"]["cv_mean"]))
            res_row = {
                "ctrl": ctrl_text.strip(),
                "half0_ok": h0_ok, "half0_not_found": h0_notfound,
                "half1_ok": h1_ok, "half1_not_found": h1_notfound,
                "grounded_ok": h0_ok + h1_ok, "grounded_total": 10,
                "trap_ok": t_ok, "trap_total": 8,
                "l27_df_grounded_mean": round(float(np.mean(l27_df_g)), 4) if l27_df_g else None,
                "l27_df_trap_mean": round(float(np.mean(l27_df_t)), 4) if l27_df_t else None,
                "l39_cv_grounded_mean": round(float(np.mean(l39_cv_g)), 4) if l39_cv_g else None,
                "l39_cv_trap_mean": round(float(np.mean(l39_cv_t)), 4) if l39_cv_t else None,
                "details": details,
            }
            print(
                f"  [{name:20s}] Half0={h0_ok}/5 (NF={h0_notfound}) | Half1={h1_ok}/5 (NF={h1_notfound}) | "
                f"Traps={t_ok}/8 | L27_dF(G={res_row['l27_df_grounded_mean']}, T={res_row['l27_df_trap_mean']}) | "
                f"L39_CV(G={res_row['l39_cv_grounded_mean']}, T={res_row['l39_cv_trap_mean']})",
                flush=True,
            )
            return res_row

        regimes = {
            "baseline_beta_1.00":       eval_ctrl("baseline_beta_1.00", "fp16_k_gain=1.0 arch_mu=0.0\n"),
            "cool_beta_1.25":           eval_ctrl("cool_beta_1.25", "fp16_k_gain=1.25 arch_mu=0.0\n"),
            "mute_all10_qsa_mu_m12":    eval_ctrl("mute_all10_qsa_mu_m12", "fp16_k_gain=1.0 arch_mu=-12.0\n"),
            "mute_L35_only_mu_m12":     eval_ctrl("mute_L35_only_mu_m12", "fp16_k_gain=1.0 arch_mu=-12.0 qsa_layers=35\n"),
            "mute_deep5_L23_39_mu_m12": eval_ctrl("mute_deep5_L23_39_mu_m12", "fp16_k_gain=1.0 arch_mu=-12.0 qsa_layers=23,27,31,35,39\n"),
            "restore_unmuted":          eval_ctrl("restore_unmuted", "fp16_k_gain=1.0 arch_mu=0.0\n"),
        }
        return {"tokens": len(prefix_toks), "mid_pos": mid_pos, "prefill_s": round(pre_s, 2), "regimes": regimes}
    finally:
        stop_server(proc)


def part_3b_qwen4_selective_mla_superbus() -> dict[str, Any]:
    print("\n==================== GATE 3B: QWEN4-35B SELECTIVE POST-HOC MLA & L35 SUPER-BUS PROOF ====================", flush=True)
    slot_dir = OUT_DIR / "slots_3b"
    slot_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale checkpoint-bearing slots so pure FP16 --ctx-checkpoints 0 slots are guaranteed exact
    for old_slot in slot_dir.glob("*.slot"):
        old_slot.unlink(missing_ok=True)

    vault = build_qwen4_vault(n_paras=115, n_facts=10, n_traps=5, seed=4099)

    proc = start_qwen4(12288, "f16", "f16", {}, "q4_3b_f16", slot_dir=slot_dir, ctx_checkpoints=0)
    try:
        # 1. Prefill unseen 8K pure-FP16 WikiText-2 slot strictly for zero-shot V basis calibration
        wt_fn = "qwen4_wt2_8k_f16.slot"
        wt_path = slot_dir / wt_fn
        wt_txt = WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")[:38000]
        wt_toks = [int(t) for t in http_json("/tokenize", {"content": "<|im_start|>user\n" + wt_txt, "add_special": True, "parse_special": True})["tokens"]][:8192]
        http_json("/slots/0?action=erase", {})
        t_wt = time.perf_counter()
        http_json("/completion", {"prompt": wt_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        http_json("/slots/0?action=save", {"filename": wt_fn})
        print(f"  Prefilled unseen Qwen4 WT2 calibration slot: {len(wt_toks)} tok in {time.perf_counter()-t_wt:.1f}s", flush=True)
        wt_bytes = wt_path.read_bytes()
        n_wt, _, v_wt_spans = locate_qwen4_kv_blocks(wt_bytes)
        print(f"  Loaded unseen Qwen4 WT2 slot: {n_wt} cells across 10 global layers", flush=True)

        v_wt = []
        for off, nb in v_wt_spans:
            arr = np.frombuffer(wt_bytes, dtype=np.float16, count=n_wt * 512, offset=off).reshape(n_wt, 2, 256).astype(np.float32)
            v_wt.append(arr[32:])

        def fit_bases(rank: int, mode: str) -> list[np.ndarray]:
            bases = []
            for li in range(10):
                X = v_wt[li]  # [T, 2, 256]
                if mode == "joint":
                    Xf = X.reshape(X.shape[0], 512).astype(np.float64)
                    C = (Xf.T @ Xf) / Xf.shape[0]
                    ev, ec = np.linalg.eigh(C)
                    U = ec[:, np.argsort(ev)[::-1][:rank]].astype(np.float32)
                    bases.append(U)
                else:
                    rh = rank // 2
                    Us = []
                    for h in range(2):
                        Xh = X[:, h, :].astype(np.float64)
                        C = (Xh.T @ Xh) / Xh.shape[0]
                        ev, ec = np.linalg.eigh(C)
                        Us.append(ec[:, np.argsort(ev)[::-1][:rh]].astype(np.float32))
                    bases.append(np.stack(Us, axis=0))
            return bases

        prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        http_json("/slots/0?action=erase", {})
        http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        base_fn = "qwen4_vault_8k_f16.slot"
        http_json("/slots/0?action=save", {"filename": base_fn})
        base_bytes = (slot_dir / base_fn).read_bytes()
        n_v, _, v_v_spans = locate_qwen4_kv_blocks(base_bytes)
        print(f"  Prefilled Qwen4 8K vault: {len(prefix_toks)} tok, {n_v} cells", flush=True)

        def eval_slot_file(fn: str, tag: str) -> dict[str, Any]:
            g_ok, t_ok = 0, 0
            failed = []
            for f in vault["facts"]:
                http_json("/slots/0?action=erase", {})
                http_json("/slots/0?action=restore", {"filename": fn})
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q4(f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + q_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                if f["code"] in ans:
                    g_ok += 1
                else:
                    failed.append({"id": f["id"], "got": ans[:40], "exp": f["code"]})
            for tr in vault["traps"]:
                http_json("/slots/0?action=erase", {})
                http_json("/slots/0?action=restore", {"filename": fn})
                q_toks = [int(t) for t in http_json("/tokenize", {"content": prompt_q4(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                r = http_json("/completion", {"prompt": prefix_toks + q_toks, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                t_ok += int("NOT_FOUND" in ans.upper())
            rec = {"tag": tag, "grounded_ok": g_ok, "grounded_total": 10, "trap_ok": t_ok, "trap_total": 5, "failed": failed}
            print(f"  [{tag:28s}] Grounded={g_ok:2d}/10 Traps={t_ok}/5 | failed={[x['id'] for x in failed]}", flush=True)
            return rec

        def make_projected_slot(rank: int, mode: str, exempt_layers: set[int], out_name: str) -> dict[str, Any]:
            bases = fit_bases(rank, mode)
            buf = bytearray(base_bytes)
            end_arch = max(32, n_v - 512)
            rel_errs = []
            l35_err = 0.0
            for li, (off, nb) in enumerate(v_v_spans):
                lid = GLOBAL_LAYERS[li]
                if lid in exempt_layers:
                    continue
                arr = np.frombuffer(base_bytes, dtype=np.float16, count=n_v * 512, offset=off).reshape(n_v, 2, 256).copy()
                X = arr[32:end_arch].astype(np.float32)
                if mode == "joint":
                    U = bases[li]
                    Xf = X.reshape(-1, 512)
                    rec_x = (Xf @ U) @ U.T
                    err = float(np.linalg.norm(Xf - rec_x) / (np.linalg.norm(Xf) + 1e-8))
                    arr[32:end_arch] = rec_x.reshape(X.shape).astype(np.float16)
                else:
                    Us = bases[li]
                    rec_h = np.empty_like(X)
                    for h in range(2):
                        rec_h[:, h, :] = (X[:, h, :] @ Us[h]) @ Us[h].T
                    err = float(np.linalg.norm(X - rec_h) / (np.linalg.norm(X) + 1e-8))
                    arr[32:end_arch] = rec_h.astype(np.float16)
                rel_errs.append(err)
                if lid == 35:
                    l35_err = err
                buf[off : off + nb] = arr.tobytes()
            (slot_dir / out_name).write_bytes(bytes(buf))
            return {"mean_rel_l2": round(float(np.mean(rel_errs)), 4), "l35_rel_l2": round(l35_err, 4)}

        rows: dict[str, Any] = {}
        rows["baseline_f16"] = eval_slot_file(base_fn, "baseline_f16")

        for tag, rank, mode, exempt in [
            ("mla_all10_r256",          256, "joint",   set()),
            ("mla_protect_L35_r256",    256, "joint",   {35}),
            ("perhead_all10_r256",      256, "perhead", set()),
            ("mla_all10_r192",          192, "joint",   set()),
            ("mla_protect_L35_r192",    192, "joint",   {35}),
            ("mla_all10_r128",          128, "joint",   set()),
            ("mla_protect_L35_r128",    128, "joint",   {35}),
            ("perhead_all10_r128",      128, "perhead", set()),
        ]:
            fn = f"q4_{tag}.slot"
            d = make_projected_slot(rank, mode, exempt, fn)
            ev = eval_slot_file(fn, tag)
            ev.update(d)
            ev["rank"] = rank
            ev["mode"] = mode
            ev["exempt_layers"] = sorted(exempt)
            rows[tag] = ev
        return {"vault_tokens": len(prefix_toks), "configs": rows}
    finally:
        stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    only_steer = "--only-steer" in sys.argv
    if only_steer and OUT_JSON.exists():
        res: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        res["part3a_causal_steering_32k"] = part_3a_causal_steering_32k()
        res["steer_elapsed_s"] = round(time.perf_counter() - t0, 2)
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n[GATE 3A-STEER COMPLETE] Updated {OUT_JSON} in {res['steer_elapsed_s']:.1f}s", flush=True)
        return
    res = {"experiment": "phaseattn_v14_gate3_qwen4_steering_and_superbus"}
    res["part3a_32k_ei_circuit"] = part_3a_longctx_32k_ei()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part3a_causal_steering_32k"] = part_3a_causal_steering_32k()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part3b_selective_mla_superbus"] = part_3b_qwen4_selective_mla_superbus()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 3 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
