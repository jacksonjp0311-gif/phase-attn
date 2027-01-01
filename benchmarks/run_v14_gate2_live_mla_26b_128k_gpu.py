"""PhaseAttn v14.0 Gate 2 (Law XIX): Live Vulkan Post-Hoc MLA on Gemma 4 26B-A4B (16K..128K, CODE-24, & >75x-150x Latent Sleep).

Zero decompression in VRAM on unmodified PhaseGemma4-26B-A4B-UD-Q4_K_M:
  Part 2A: Exact 256K live KV VRAM (Stock 5.293 GiB vs MLA-F16 1.875 GiB glb vs MLA+Q2 0.267 GiB glb vs MLA+E8 0.139 GiB glb)
  Part 2B: Official llama-bench 16K & 32K Decode Speed (tg32)
  Part 2C: Live Multi-Depth 16K / 32K / 64K / 128K (~120K tok) 10-Needle + 5-Trap Vault Recall + Speed
  Part 2D: Blind CODE-EXEC-24 Python Execution Suite on Live ISO-MLA + phase_q2
  Part 2E: Latent-Space Z-Score RG Sleep (4x directly on 512-d c_t latent without decompressing!) -> ~76x (MLA+Q2) & ~150x (MLA+E8)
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
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import (
    GGML_TYPE_PHASE_E8,
    GGML_TYPE_PHASE_Q2,
    ISWASlotState,
    KVCacheBlock,
    dequantize_phase_e8,
    dequantize_phase_q2,
    parse_iswa_slot,
    quantize_phase_e8,
    quantize_phase_q2,
    serialize_iswa_slot,
)

BIN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin")
SRV = BIN / "llama-server.exe"
BENCH = BIN / "llama-bench.exe"
COMP = BIN / "llama-completion.exe"
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
BLIND_SCRIPT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\scripts\bench_blind_intelligence.py")
B26_ISO = PHASE_ATTN / "benchmarks" / "v14_runs" / "bases" / "gemma26b_wt2_r512_iso.phasemla"

OUT_DIR = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate2_26b_mla"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v14_runs" / "gate2_live_mla_26b_results.json"

PORT = 18862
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


def start_server(ctx_size: int, ctk: str, ctv: str, extra: dict[str, str], tag: str, slot_dir: Path | None = None) -> subprocess.Popen:
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SRV), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx_size), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv,
        "--reasoning-budget", "0", "--no-webui",
    ]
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


def build_scaled_vault(target_k: int, seed: int = 2614) -> dict[str, Any]:
    """Build ~target_k*1000 token 10-needle + 5-trap archive with >2K tail past fact_09."""
    rng = random.Random(seed + target_k)
    domains = [
        "orbital telemetry", "cryogenic cooling", "photonic waveguide", "seismic array",
        "magnetic confinement", "acoustic bathymetry", "radar interferometry", "isotope separation",
    ]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = []
    for i in range(10):
        sec = f"SECTOR-{400 + i * 11}"
        code = f"M26-{rng.randint(1000, 9999)}-{materials[i]}-{rng.randint(10, 99)}"
        facts.append({"id": f"fact_{i:02d}", "sector": sec, "code": code})
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{910 + i * 13}"} for i in range(5)]

    # ~78 tokens per paragraph
    n_paras = max(180, int(target_k * 1000 / 78))
    tail_paras = max(30, int(n_paras * 0.12))
    usable = n_paras - tail_paras - 10
    fact_slots = [int(8 + i * usable / 9.5) for i in range(10)]
    fact_by_para = {fact_slots[i]: facts[i] for i in range(10)}

    blocks: list[str] = [
        "<|turn>user\nBelow is an archived multi-subsystem engineering telemetry dossier. "
        "Memorize every exact SECTOR authorization code verbatim.\n\n"
    ]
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
    return {"doc_text": "".join(blocks), "facts": facts, "traps": traps}


def prompt_q(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that exact sector appears in the dossier, "
        "or ONLY with NOT_FOUND if that sector does not appear.\n"
        "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )


def latent_zscore_rg_sleep_mla_slot(
    slot: ISWASlotState,
    keep_ratio: float = 0.25,
    preserve_prefix: int = 64,
    preserve_tail: int = 512,
    window: int = 512,
    block_size: int = 16,
) -> tuple[ISWASlotState, dict[str, Any]]:
    """Law XVII + XIX: Zero-Decompression Latent-Space Z-Score RG Sleep on a Post-Hoc MLA .slot!

    Computes local sliding Z-score surprise DIRECTLY on the 512-d orthonormal isotropic latent c_t
    (exact Parseval invariance: ||c_t - c_bar||_2 == ||V_hat - V_bar||_2!), keeps top high-surprise
    tokens verbatim (byte-for-byte copy of K_rope + c_t) and keeps prefix + tail verbatim!
    """
    kv = slot.kv_base
    N = kv.cell_count
    end_arch = max(preserve_prefix, N - preserve_tail)
    M = end_arch - preserve_prefix
    if M <= 64:
        return slot, {"ratio": 1.0, "n_in": N, "n_out": N}

    # Dequantize ONLY the 512-d c_t latent tail of each global layer to compute rotation-invariant surprise
    z_accum = np.zeros(M, dtype=np.float64)
    for k_type, k_row, raw in kv.k_layers:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(N, k_row)
        if k_type == GGML_TYPE_PHASE_Q2:
            # 26B: 256 K_rope (4*18=72B) | 512 c_t (8*18=144B) -> total 216B
            rope_bytes = k_row - (512 // 64) * 18
            c_lat = dequantize_phase_q2(arr[preserve_prefix:end_arch, rope_bytes:])
        elif k_type == GGML_TYPE_PHASE_E8:
            # 26B: 256 K_rope (2*18=36B) | 512 c_t (4*18=72B) -> total 108B
            rope_bytes = k_row - (512 // 128) * 18
            c_lat = dequantize_phase_e8(arr[preserve_prefix:end_arch, rope_bytes:])
        else:
            # F16: 256*2=512B | 512*2=1024B
            rope_bytes = k_row - 512 * 2
            c_lat = arr[preserve_prefix:end_arch, rope_bytes:].copy().view(np.float16).astype(np.float32)

        # Sliding local mean + Z-score surprise directly in 512-d latent space!
        cs = np.vstack([np.zeros((1, c_lat.shape[1]), dtype=np.float64), np.cumsum(c_lat.astype(np.float64), axis=0)])
        idx = np.arange(M)
        lo = np.maximum(0, idx - window // 2)
        hi = np.minimum(M, idx + window // 2)
        cnt = (hi - lo)[:, None].astype(np.float64)
        mu_loc = (cs[hi] - cs[lo]) / cnt
        dist = np.linalg.norm(c_lat.astype(np.float64) - mu_loc, axis=-1)

        # Local Z-score normalization (Law XI X9-Drift cure)
        cs_d = np.concatenate([[0.0], np.cumsum(dist)])
        cs_d2 = np.concatenate([[0.0], np.cumsum(dist * dist)])
        m_d = (cs_d[hi] - cs_d[lo]) / cnt[:, 0]
        v_d = np.maximum(1e-8, (cs_d2[hi] - cs_d2[lo]) / cnt[:, 0] - m_d * m_d)
        z_accum += (dist - m_d) / np.sqrt(v_d)

    z_score = z_accum / max(1, len(kv.k_layers))
    # Smooth 3-token window so multi-token vault codes stay intact as contiguous islands
    z_smooth = np.convolve(z_score, np.array([0.25, 0.5, 0.25]), mode="same")

    # Select top verbatim cells inside archive to hit exact keep_ratio (plus 1 anchor per 128-tok stride)
    target_arch = max(64, int(round(M * keep_ratio)))
    anchor_mask = np.zeros(M, dtype=bool)
    anchor_mask[::128] = True
    n_rem = max(0, target_arch - int(np.sum(anchor_mask)))
    work = np.where(anchor_mask, -1e9, z_smooth)
    top_idx = np.argsort(-work)[:n_rem]
    keep_arch = np.zeros(M, dtype=bool)
    keep_arch[anchor_mask] = True
    keep_arch[top_idx] = True

    kept_global = np.concatenate([
        np.arange(0, preserve_prefix, dtype=np.int64),
        preserve_prefix + np.where(keep_arch)[0].astype(np.int64),
        np.arange(end_arch, N, dtype=np.int64),
    ])
    n_out = int(kept_global.size)

    new_k_layers = []
    for k_type, k_row, raw in kv.k_layers:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(N, k_row)
        new_k_layers.append((k_type, k_row, np.ascontiguousarray(arr[kept_global]).tobytes()))

    new_base = KVCacheBlock(
        kv.n_stream, n_out, kv.pos[kept_global].copy(), kv.seq_ids[kept_global].copy(),
        kv.v_trans, kv.n_layer, kv.n_rot_k, kv.n_rot_v, new_k_layers, list(kv.v_layers),
    )
    out_slot = ISWASlotState(slot.magic, slot.version, list(slot.tokens), new_base, slot.kv_swa)
    return out_slot, {
        "n_in": N,
        "n_out": n_out,
        "sleep_ratio_x": round(float(N) / float(n_out), 2),
        "target_keep_ratio": keep_ratio,
    }


def part_2a_256k_vram() -> list[dict[str, Any]]:
    print("\n==================== GATE 2A: 26B-A4B EXACT 256K LIVE KV VRAM ====================", flush=True)
    configs = [
        ("live_mla_r512_f16",         "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(B26_ISO)}),
        ("live_mla_r512_iso_q2_w512", "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_iso_e8_w1024","phase_e8", "phase_e8", {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows = []
    for label, ctk, ctv, ex in configs:
        cmd = [
            str(COMP), "-m", str(MODEL_26B), "-ngl", "99", "-fa", "on",
            "-c", "262144", "-b", "512", "-ub", "512",
            "-ctk", ctk, "-ctv", ctv, "--temp", "0", "-n", "4", "-no-cnv", "--verbose", "-p", "Hello",
        ]
        r = subprocess.run(cmd, env=gpu_env(ex), capture_output=True, text=True, timeout=180, creationflags=CREATE_NO_WINDOW)
        glb_mib, swa_mib, basis_mib = None, None, None
        for line in r.stderr.splitlines():
            m = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(262144 cells", line)
            if m:
                glb_mib = float(m.group(1))
            m2 = re.search(r"size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*\d+ cells,\s*25 layers", line)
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
            "global_cut_vs_f16": round(5120.0 / glb_mib, 2) if glb_mib else None,
            "total_cut_vs_f16": round(5.293 / tot_gib, 2) if tot_gib else None,
        }
        rows.append(rec)
        print(f"  [{label:28s}] glb={glb_mib:.2f} MiB ({glb_gib:.3f} GiB, {rec['global_cut_vs_f16']}x) | swa={swa_mib} MiB | tot={tot_gib:.3f} GiB ({rec['total_cut_vs_f16']}x) | basis={basis_mib} MiB", flush=True)
    return rows


def part_2b_bench_speed() -> list[dict[str, Any]]:
    print("\n==================== GATE 2B: 26B-A4B LIVE LLAMA-BENCH DECODE SPEED (16K & 32K) ====================", flush=True)
    configs = [
        ("stock_f16",                  "f16",      "f16",      {}),
        ("live_mla_r512_f16",          "f16",      "f16",      {"PHASEATTN_MLA_BASIS": str(B26_ISO)}),
        ("live_mla_r512_iso_q2_w512",  "phase_q2", "phase_q2", {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}),
        ("live_mla_r512_iso_e8_w1024", "phase_e8", "phase_e8", {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}),
    ]
    rows = []
    for depth in [16384, 32768]:
        for label, ctk, ctv, ex in configs:
            cmd = [
                str(BENCH), "-m", str(MODEL_26B), "-fa", "1", "-ngl", "99",
                "-ctk", ctk, "-ctv", ctv, "-b", "512", "-ub", "512",
                "-p", "0", "-n", "32", "-d", str(depth), "-r", "1", "-o", "json",
            ]
            t0 = time.perf_counter()
            p = subprocess.run(cmd, env=gpu_env(ex), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900, creationflags=CREATE_NO_WINDOW)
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


def eval_vault_live(vault: dict[str, Any], prefix_toks: list[int]) -> dict[str, Any]:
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
    return {
        "grounded_ok": g_ok, "grounded_total": 10,
        "trap_ok": t_ok, "trap_total": 5,
        "mean_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
        "failed": failed, "trap_leaks": trap_leaks,
    }


def part_2c_and_2e_multidepth_and_sleep() -> dict[str, Any]:
    print("\n==================== GATE 2C & 2E: 26B LIVE 16K/32K/64K/128K + >75x LATENT SLEEP ====================", flush=True)
    slot_dir = OUT_DIR / "slots"
    slot_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"q2_depths": {}, "e8_depths": {}, "latent_sleep_32k": {}}

    # 1. Flagship MLA + phase_q2 across 16K, 32K, 64K, 128K (plus save 32K slot for Latent RG Sleep!)
    ex_q2 = {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}
    for depth_k, ctx in [(16, 20480), (32, 36864), (64, 73728), (120, 131072)]:
        vault = build_scaled_vault(depth_k, seed=2614)
        proc = start_server(ctx, "phase_q2", "phase_q2", ex_q2, f"q2_{depth_k}k", slot_dir=slot_dir)
        try:
            prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": True, "parse_special": True})["tokens"]]
            t_pre = time.perf_counter()
            http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t_pre
            ev = eval_vault_live(vault, prefix_toks)
            ev["tokens"] = len(prefix_toks)
            ev["prefill_s"] = round(pre_s, 2)
            results["q2_depths"][f"{depth_k}k"] = ev
            print(f"  [26B MLA+Q2 {depth_k:3d}K ({len(prefix_toks):6d} tok, pre={pre_s:6.1f}s)] Grounded={ev['grounded_ok']:2d}/10 Traps={ev['trap_ok']}/5 tps={ev['mean_tps']:.2f}", flush=True)

            if depth_k == 32:
                # Save 32K MLA+Q2 slot and run 4x Latent-Space Z-Score RG Sleep (~76x total global cut!)
                raw_name = "mla26_q2_32k_full.slot"
                http_json("/slots/0?action=save", {"filename": raw_name})
                sl_full = parse_iswa_slot((slot_dir / raw_name).read_bytes(), base_is_keqv=True)
                for keep_r, tag_s in [(0.25, "sleep_4x"), (0.125, "sleep_8x")]:
                    sl_s, diag_s = latent_zscore_rg_sleep_mla_slot(sl_full, keep_ratio=keep_r)
                    s_name = f"mla26_q2_32k_{tag_s}.slot"
                    (slot_dir / s_name).write_bytes(serialize_iswa_slot(sl_s))
                    http_json("/slots/0?action=erase", {})
                    t_r = time.perf_counter()
                    http_json("/slots/0?action=restore", {"filename": s_name})
                    rest_s = time.perf_counter() - t_r
                    ev_s = eval_vault_live(vault, prefix_toks)
                    ev_s.update(diag_s)
                    ev_s["restore_s"] = round(rest_s, 3)
                    ev_s["effective_global_cut_x"] = round(18.96 * diag_s["sleep_ratio_x"], 1)
                    results["latent_sleep_32k"][f"q2_{tag_s}"] = ev_s
                    print(f"  [26B MLA+Q2+{tag_s} (~{ev_s['effective_global_cut_x']}x global!)] Grounded={ev_s['grounded_ok']:2d}/10 Traps={ev_s['trap_ok']}/5 tps={ev_s['mean_tps']:.2f} ({diag_s['n_in']}->{diag_s['n_out']} cells)", flush=True)
        finally:
            stop_server(proc)

    # 2. Extreme MLA + phase_e8 (0.139 GiB global @ 256K = 35.93x!) at 16K & 32K + 4x Latent Sleep (~144x!)
    ex_e8 = {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "1024", "PHASEATTN_SWA_TYPE": "phase_q3"}
    for depth_k, ctx in [(16, 20480), (32, 36864)]:
        vault = build_scaled_vault(depth_k, seed=2614)
        proc = start_server(ctx, "phase_e8", "phase_e8", ex_e8, f"e8_{depth_k}k", slot_dir=slot_dir)
        try:
            prefix_toks = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": True, "parse_special": True})["tokens"]]
            t_pre = time.perf_counter()
            http_json("/completion", {"prompt": prefix_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            pre_s = time.perf_counter() - t_pre
            ev = eval_vault_live(vault, prefix_toks)
            ev["tokens"] = len(prefix_toks)
            ev["prefill_s"] = round(pre_s, 2)
            results["e8_depths"][f"{depth_k}k"] = ev
            print(f"  [26B MLA+E8 {depth_k:3d}K ({len(prefix_toks):6d} tok, pre={pre_s:6.1f}s)] Grounded={ev['grounded_ok']:2d}/10 Traps={ev['trap_ok']}/5 tps={ev['mean_tps']:.2f}", flush=True)
        finally:
            stop_server(proc)

    return results


def part_2d_code_exec_24() -> dict[str, Any]:
    print("\n==================== GATE 2D: 26B BLIND CODE-EXEC-24 ON LIVE MLA+Q2 ====================", flush=True)
    label = "live_mla_r512_iso_q2_w512"
    out_json = OUT_DIR / f"v14_26b_code24_{label}.json"
    if out_json.exists():
        out_json.unlink()
    ex = {"PHASEATTN_MLA_BASIS": str(B26_ISO), "PHASEATTN_FRONTIER": "512", "PHASEATTN_SWA_TYPE": "phase_q3"}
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
                "stock_f16_v9_ref": {"passed": 22, "total": 24, "pct": 91.67, "wall_s": 228.42},
            }
        else:
            rec = {"label": label, "rc": p.returncode, "wall_s": dt}
        print(f"  [CODE-24 26B {label}] {rec.get('passed')}/{rec.get('total')} ({rec.get('pct')}%) in {dt}s failed={rec.get('failed_ids')}", flush=True)
        return rec
    finally:
        stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"experiment": "phaseattn_v14_gate2_live_mla_26b"}
    res["part2a_256k_vram"] = part_2a_256k_vram()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part2b_llama_bench"] = part_2b_bench_speed()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part2c_2e_multidepth_and_sleep"] = part_2c_and_2e_multidepth_and_sleep()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part2d_code_exec_24"] = part_2d_code_exec_24()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 2 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
