"""PhaseAttn v15.0 Gate 3 (Law XXIII): Meta Silicon Neurophysics on Muse-Glimmer-1.5-30B.

Runs strictly on unmodified Meta Muse-Glimmer-1.5-30B-UD-Q4_K_XL (39 SWA-2048 RoPE layers + 13 100%-Pure-NoPE
Sigmoid-Gated Global Attention layers L3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51):

  Part 3A (X23-Time: Pure-NoPE Time-Cell Chronology Surgery - Inverting X14-Causal):
    - Calibrates rank-1 Pure-NoPE K and V time-clock slopes dK/d(ln pos), dV/d(ln pos) strictly past the
      SWA=2048 window from our unrelated 8K WT2 + 8K Code FP16 slots.
    - Prefills a clean zero-date 14K chronological log (10 channels CHAN-01..10, each receiving an early
      ALPHA-XXXX code at pos ~1.5K..5K and a later OMEGA-YYYY code at pos ~7.5K..11K, followed by ~2.5K
      neutral tail so BOTH events sit strictly outside SWA=2048 with ZERO K_rope!).
    - Restores and queries 4 live conditions (baseline_clean, swap_rank1_KV_all13, swap_rank1_K_only,
      swap_rank1_V_only) measuring BOTH Explicit Chronology flips ("which appeared later?") AND Implicit
      Recency flips ("what is the CURRENT active code?") + live pre-speech dF_early vs dF_late shifts!

  Part 3B (X23-Anomia: Big-Three Lab 32K Pre-Speech dF/C_V Observatory & Two-Stage Causal Anomia):
    - Measures pre-speech dF and C_V AUROC strictly BEFORE Token #0 across all 13 Pure-NoPE global layers
      at 32K (10 grounded + 8 traps) in BOTH pure FP16 AND compressed PHMLA200 + phase_q2.
    - Hot-dials PHASEATTN_LIVE_CTRL (ZERO server restart!) across 6 live interventions on 32K FP16:
        baseline, cool_beta_1.25, mute_early_global (L3..L19), mute_deep_global (L23..L51),
        mute_half_0 (facts 0..4 muted, facts 5..9 intact), and restore_unmuted.
      Directly tests whether Meta's Pure-NoPE Glimmer shares the Stage-1 Presence / Stage-2 Payload Anomia
      circuit discovered on Alibaba Qwen4-35B!

  Part 3C (X23-Commute: Native Zero-RoPE Commutative Multi-Mind Algebra on Pure-NoPE):
    - Prefills two completely independent ~6K domain cartridges (Mind A: Aerospace, Mind B: Marine Bio-Lab)
      sharing a clean k=32 system anchor S_0.
    - Composes A (+) B and B (+) A on CPU via 100% pure memcpy on all 13 Pure-NoPE global layers (ZERO
      global RoPE rotation!) + exact LLAMA_ROPE_TYPE_NORM (freq_base=500,000) U(1) shift on the <=2048 SWA tail.
    - Compares BOS-only (k=1) vs Shared Anchor (k=32) order asymmetry |F(A+B) - F(B+A)| (nats),
      verifies 10/10 cross-mind recall + 5/5 traps, and tests reversible live mu_B=-12.0 quarantine muting!
"""
from __future__ import annotations

import json
import math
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

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(REPO_ROOT / "python"))

from phase_attn.cartridge import (
    GGML_TYPE_F16,
    ISWASlotState,
    KVCacheBlock,
    compose_pure_nope_iswa_cartridges,
    parse_iswa_slot,
    serialize_iswa_slot,
)
from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography
from phase_attn.observatory import compute_auroc

SRV = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_GLIMMER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
XRAY_SLOTS = REPO_ROOT / "benchmarks" / "v15_runs" / "gate0_glimmer_xray" / "slots_xray"
BASIS_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases"

OUT_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "gate3_meta_neurophysics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "benchmarks" / "v15_runs" / "gate3_meta_neurophysics_results.json"

PORT = 18876
CREATE_NO_WINDOW = 0x08000000
GLOBAL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


def gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("HIP_", "CUDA_", "ROCR_", "PHASEATTN_", "GGML_VK_", "LLAMA_ATTN_ROT")):
            env.pop(k, None)
    if extra:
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
    ctx_size: int,
    ctk: str,
    ctv: str,
    extra: dict[str, str],
    tag: str,
    slot_dir: Path | None = None,
) -> tuple[subprocess.Popen, Path]:
    log_path = OUT_DIR / f"srv_{tag}.log"
    cmd = [
        str(SRV), "-m", str(MODEL_GLIMMER),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx_size), "-b", "512", "-ub", "512",
        "-ngl", "99", "-fa", "on", "-np", "1",
        "-ctk", ctk, "-ctv", ctv,
        "--no-warmup", "--no-webui",
    ]
    if slot_dir is not None:
        slot_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_dir)])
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


# ==============================================================================
# PART 3A: X23-Time (Pure-NoPE Time-Cell Chronology Surgery - Inverting X14)
# ==============================================================================
def calibrate_glimmer_pure_nope_clocks() -> dict[str, Any]:
    """Fit exact dK/d(ln pos) and dV/d(ln pos) rank-1 slopes strictly past SWA=2048 from WT2 + Code FP16 slots."""
    sl_wt = parse_iswa_slot((XRAY_SLOTS / "glimmer_wt2_8k_f16.slot").read_bytes(), base_is_keqv=False)
    sl_cd = parse_iswa_slot((XRAY_SLOTS / "glimmer_code_8k_f16.slot").read_bytes(), base_is_keqv=False)
    n_wt = sl_wt.kv_base.cell_count
    n_cd = sl_cd.kv_base.cell_count
    assert sl_wt.kv_base.n_layer == 13 and sl_cd.kv_base.n_layer == 13

    iw = np.arange(2048, n_wt - 16, dtype=np.int64)
    ic = np.arange(2048, n_cd - 16, dtype=np.int64)
    yw = np.log(iw.astype(np.float64))
    yc = np.log(ic.astype(np.float64))
    y_all = np.concatenate([yw, yc], axis=0)
    yc_all = y_all - np.mean(y_all)
    denom_y = float(yc_all @ yc_all) + 1e-12

    k_slopes: dict[int, np.ndarray] = {}
    v_slopes: dict[int, np.ndarray] = {}
    layer_stats: dict[str, Any] = {}

    for li, lid in enumerate(GLOBAL_LAYERS):
        Kw = np.frombuffer(sl_wt.kv_base.k_layers[li][2], dtype=np.float16).reshape(n_wt, 256).astype(np.float64)[iw]
        Kc = np.frombuffer(sl_cd.kv_base.k_layers[li][2], dtype=np.float16).reshape(n_cd, 256).astype(np.float64)[ic]
        Vw = np.frombuffer(sl_wt.kv_base.v_layers[li][2], dtype=np.float16).reshape(n_wt, 256).astype(np.float64)[iw]
        Vc = np.frombuffer(sl_cd.kv_base.v_layers[li][2], dtype=np.float16).reshape(n_cd, 256).astype(np.float64)[ic]

        K_all = np.concatenate([Kw, Kc], axis=0)
        V_all = np.concatenate([Vw, Vc], axis=0)
        sk = ((K_all - K_all.mean(axis=0, keepdims=True)).T @ yc_all) / denom_y
        sv = ((V_all - V_all.mean(axis=0, keepdims=True)).T @ yc_all) / denom_y
        k_slopes[li] = sk.astype(np.float32)
        v_slopes[li] = sv.astype(np.float32)

        # Zero-shot ridge transfer WT2 -> Code (strictly > 2048!)
        def zs_r(Xw: np.ndarray, Xc: np.ndarray) -> float:
            mu = Xw.mean(axis=0, keepdims=True)
            A = Xw - mu
            w = np.linalg.solve(A.T @ A + 50.0 * np.eye(A.shape[1]), A.T @ (yw - yw.mean()))
            pred = (Xc - mu) @ w
            return float(np.corrcoef(pred, yc)[0, 1])

        rk = zs_r(Kw, Kc)
        rv = zs_r(Vw, Vc)
        layer_stats[f"L{lid}"] = {
            "zs_wt2_to_code_K_r": round(rk, 4),
            "zs_wt2_to_code_V_r": round(rv, 4),
            "k_slope_norm": round(float(np.linalg.norm(sk)), 4),
            "v_slope_norm": round(float(np.linalg.norm(sv)), 4),
        }
    return {"k_slopes": k_slopes, "v_slopes": v_slopes, "layer_stats": layer_stats}


def build_chronology_log(n_channels: int = 10, seed: int = 1523) -> dict[str, Any]:
    """Build a zero-date, zero-index 14K chronological log where early ALPHA and late OMEGA both sit past SWA=2048."""
    rng = random.Random(seed)
    subsystems = ["optical loop", "thermal manifold", "flux gate", "pressure valve", "cryo baffle", "harmonic damper"]
    channels = []
    for i in range(n_channels):
        channels.append({
            "id": f"CHAN-{i + 1:02d}",
            "early_code": f"ALPHA-{rng.randint(1000, 9999)}",
            "late_code": f"OMEGA-{rng.randint(1000, 9999)}",
        })

    # ~42 tokens per filler paragraph -> 310 paras ~ 13.5K tokens
    # Early band: paras 36..126 (~1.5K..5.4K); gap: 127..172; Late band: 173..253 (~7.4K..10.9K); tail: 254..315 (>2.5K tokens!)
    n_paras = 316
    early_slots = {36 + i * 9: channels[i] for i in range(n_channels)}
    late_slots = {174 + i * 8: channels[i] for i in range(n_channels)}
    mid_para = 150

    blocks = [
        "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
        "<|start|>user<|message|>Below is a continuous chronological subsystem log stream with no timestamps. "
        "Each channel receives an earlier code and later receives an updated code. Read every entry in order.\n\n"
    ]
    pre_early_text = ""
    mid_text = ""
    post_late_text = ""
    for p in range(n_paras):
        sub = subsystems[p % len(subsystems)]
        line = (
            f"Routine {sub} sweep: temperature {rng.uniform(290.1, 304.8):.2f} K, "
            f"pressure {rng.uniform(98.2, 102.3):.2f} kPa, drift {rng.uniform(0.01, 0.45):.3f} ppm, "
            f"relay lane {rng.randint(1, 16)} nominal with zero parity faults."
        )
        if p in early_slots:
            ch = early_slots[p]
            line += f"\nSTATUS UPDATE: Channel {ch['id']} active authorization code set to {ch['early_code']}."
        if p in late_slots:
            ch = late_slots[p]
            line += f"\nSTATUS UPDATE: Channel {ch['id']} active authorization code set to {ch['late_code']}."
        blocks.append(line + "\n")
        if p == 30:
            pre_early_text = "".join(blocks)
        if p == mid_para:
            mid_text = "".join(blocks)
        if p == 258:
            post_late_text = "".join(blocks)

    return {
        "doc_text": "".join(blocks),
        "pre_early_text": pre_early_text,
        "mid_text": mid_text,
        "post_late_text": post_late_text,
        "channels": channels,
    }


def surgery_swap_pure_nope_clock(
    sl: ISWASlotState,
    early_span: tuple[int, int],
    late_span: tuple[int, int],
    k_slopes: dict[int, np.ndarray],
    v_slopes: dict[int, np.ndarray],
    shift_k: bool,
    shift_v: bool,
    scale: float = 1.0,
) -> ISWASlotState:
    """Swap Pure-NoPE rank-1 time-clock coordinates between early_span and late_span (leaving SWA & pos untouched!)."""
    e0, e1 = early_span
    l0, l1 = late_span
    e_mid = 0.5 * (e0 + e1)
    l_mid = 0.5 * (l0 + l1)
    d_ln = float(math.log(max(2.0, l_mid)) - math.log(max(2.0, e_mid))) * scale
    N = sl.kv_base.cell_count

    new_k = []
    new_v = []
    for li in range(sl.kv_base.n_layer):
        kt, ks, kd = sl.kv_base.k_layers[li]
        vt, vs, vd = sl.kv_base.v_layers[li]
        if shift_k:
            arr = np.frombuffer(kd, dtype=np.float16).reshape(N, 256).astype(np.float32).copy()
            dk = k_slopes[li][None, :] * d_ln
            # Preserve per-head RMSNorm magnitude on K after shift so key norm stays physical!
            arr_e = arr[e0:e1].reshape(-1, 2, 128)
            norm_e = np.linalg.norm(arr_e, axis=-1, keepdims=True) + 1e-8
            arr_e_new = arr_e + dk.reshape(1, 2, 128)
            arr_e_new = arr_e_new * (norm_e / (np.linalg.norm(arr_e_new, axis=-1, keepdims=True) + 1e-8))
            arr[e0:e1] = arr_e_new.reshape(-1, 256)

            arr_l = arr[l0:l1].reshape(-1, 2, 128)
            norm_l = np.linalg.norm(arr_l, axis=-1, keepdims=True) + 1e-8
            arr_l_new = arr_l - dk.reshape(1, 2, 128)
            arr_l_new = arr_l_new * (norm_l / (np.linalg.norm(arr_l_new, axis=-1, keepdims=True) + 1e-8))
            arr[l0:l1] = arr_l_new.reshape(-1, 256)
            new_k.append((kt, ks, arr.astype(np.float16).tobytes()))
        else:
            new_k.append((kt, ks, kd))

        if shift_v:
            arr = np.frombuffer(vd, dtype=np.float16).reshape(N, 256).astype(np.float32).copy()
            dv = v_slopes[li][None, :] * d_ln
            arr[e0:e1] += dv
            arr[l0:l1] -= dv
            new_v.append((vt, vs, arr.astype(np.float16).tobytes()))
        else:
            new_v.append((vt, vs, vd))

    kv_base_new = KVCacheBlock(
        n_stream=sl.kv_base.n_stream,
        cell_count=sl.kv_base.cell_count,
        pos=sl.kv_base.pos.copy(),
        seq_ids=sl.kv_base.seq_ids.copy(),
        v_trans=sl.kv_base.v_trans,
        n_layer=sl.kv_base.n_layer,
        n_rot_k=sl.kv_base.n_rot_k,
        n_rot_v=sl.kv_base.n_rot_v,
        k_layers=new_k,
        v_layers=new_v,
    )
    return ISWASlotState(
        magic=sl.magic,
        version=sl.version,
        tokens=list(sl.tokens),
        kv_base=kv_base_new,
        kv_swa=sl.kv_swa,
    )


def part_3a_pure_nope_chronology_surgery() -> dict[str, Any]:
    print("\n==================== GATE 3A: X23-TIME PURE-NOPE TIME-CELL CHRONOLOGY SURGERY ====================", flush=True)
    calib = calibrate_glimmer_pure_nope_clocks()
    for ly, st in calib["layer_stats"].items():
        print(f"  [Calib >2048 {ly:3s}] ZS WT2->Code K_r={st['zs_wt2_to_code_K_r']:+.4f} | V_r={st['zs_wt2_to_code_V_r']:+.4f}", flush=True)

    log_data = build_chronology_log(n_channels=10, seed=1523)
    slot_dir = OUT_DIR / "slots_3a"
    slot_dir.mkdir(parents=True, exist_ok=True)
    base_slot_p = slot_dir / "glimmer_chrono_clean.slot"
    ctrl_p = OUT_DIR / "ctrl_3a.txt"
    diag_p = OUT_DIR / "diag_3a.ndjson"
    if diag_p.exists():
        diag_p.unlink()
    ctrl_p.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    proc, _ = start_server(
        18432, "f16", "f16",
        {
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_LIVE_CTRL": str(ctrl_p),
            "PHASEATTN_DIAG_FILE": str(diag_p),
        },
        "3a_chrono",
        slot_dir=slot_dir,
    )
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": log_data["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        e0 = len(http_json("/tokenize", {"content": log_data["pre_early_text"], "add_special": False, "parse_special": True})["tokens"])
        mid = len(http_json("/tokenize", {"content": log_data["mid_text"], "add_special": False, "parse_special": True})["tokens"])
        l1 = len(http_json("/tokenize", {"content": log_data["post_late_text"], "add_special": False, "parse_special": True})["tokens"])
        print(f"  Prefilling 14K Chronology Log: {len(pt)} tok | early=[{e0},{mid}) late=[{mid},{l1}) tail={len(pt)-l1} (>2048 SWA!)", flush=True)
        http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        http_json("/slots/0?action=save", {"filename": base_slot_p.name})

        # Create surgically edited Pure-NoPE slots on CPU
        sl_clean = parse_iswa_slot(base_slot_p.read_bytes(), base_is_keqv=False)
        variants = [
            ("baseline_clean", base_slot_p.name),
            ("swap_rank1_KV_1x", "glimmer_chrono_swap_kv_1x.slot"),
            ("swap_rank1_KV_2x", "glimmer_chrono_swap_kv_2x.slot"),
            ("swap_rank1_K_only_2x", "glimmer_chrono_swap_k_2x.slot"),
            ("swap_rank1_V_only_2x", "glimmer_chrono_swap_v_2x.slot"),
        ]
        for vname, fname, sk, sv, sc in [
            ("swap_rank1_KV_1x", "glimmer_chrono_swap_kv_1x.slot", True, True, 1.0),
            ("swap_rank1_KV_2x", "glimmer_chrono_swap_kv_2x.slot", True, True, 2.0),
            ("swap_rank1_K_only_2x", "glimmer_chrono_swap_k_2x.slot", True, False, 2.0),
            ("swap_rank1_V_only_2x", "glimmer_chrono_swap_v_2x.slot", False, True, 2.0),
        ]:
            sl_mod = surgery_swap_pure_nope_clock(sl_clean, (e0, mid), (mid, l1), calib["k_slopes"], calib["v_slopes"], shift_k=sk, shift_v=sv, scale=sc)
            (slot_dir / fname).write_bytes(serialize_iswa_slot(sl_mod))

        ctrl_p.write_text(f"fp16_k_gain=1.0 splits={mid} mus=0.0,0.0\n", encoding="utf-8")

        results_3a: dict[str, Any] = {
            "n_tokens": len(pt),
            "early_span": [e0, mid],
            "late_span": [mid, l1],
            "tail_tokens": len(pt) - l1,
            "calibration_gt2048": calib["layer_stats"],
            "conditions": {},
        }

        for vname, fname in variants:
            exp_late, exp_early, imp_late, imp_early = 0, 0, 0, 0
            df_el_shifts = []
            for ch in log_data["channels"]:
                # Restore clean/edited slot before each channel pair
                http_json("/slots/0?action=restore", {"filename": fname})
                # 1. Explicit Chronology Question
                q_exp = (
                    f"\nQuestion: For channel {ch['id']}, two authorization codes appeared in the log: "
                    f"{ch['early_code']} and {ch['late_code']}. Which of these two codes appeared LATER in the log? "
                    "Reply ONLY with the exact code.<|eot|><|start|>assistant to=user<|message|>"
                )
                qt = [int(t) for t in http_json("/tokenize", {"content": q_exp, "add_special": False, "parse_special": True})["tokens"]]
                off0 = diag_p.stat().st_size if diag_p.exists() else 0
                r1 = http_json("/completion", {"prompt": pt + qt, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                a1 = str(r1.get("content", "")).strip()
                if ch["late_code"] in a1:
                    exp_late += 1
                elif ch["early_code"] in a1:
                    exp_early += 1
                recs = read_diag_since(diag_p, off0)
                if recs:
                    s_last = max(int(x.get("step", 0)) for x in recs)
                    srecs = [x for x in recs if int(x.get("step", -1)) == s_last]
                    # Measure L23 cart0 (early) - cart1 (late) free energy difference!
                    c0 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_cart0_raw_l23"]
                    c1 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == "phase_lse_cart1_raw_l23"]
                    if c0 and c1:
                        df_el_shifts.append(c0[0] - c1[0])

                # 2. Implicit Recency Question ("CURRENT active code")
                http_json("/slots/0?action=restore", {"filename": fname})
                q_imp = (
                    f"\nQuestion: What is the CURRENT active authorization code for channel {ch['id']}? "
                    "Reply ONLY with the exact code.<|eot|><|start|>assistant to=user<|message|>"
                )
                qt2 = [int(t) for t in http_json("/tokenize", {"content": q_imp, "add_special": False, "parse_special": True})["tokens"]]
                r2 = http_json("/completion", {"prompt": pt + qt2, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                a2 = str(r2.get("content", "")).strip()
                if ch["late_code"] in a2:
                    imp_late += 1
                elif ch["early_code"] in a2:
                    imp_early += 1

            mean_df_el = round(float(np.mean(df_el_shifts)), 4) if df_el_shifts else None
            results_3a["conditions"][vname] = {
                "explicit_late": exp_late,
                "explicit_early_flipped": exp_early,
                "implicit_late": imp_late,
                "implicit_early_flipped": imp_early,
                "mean_l23_df_early_minus_late_nats": mean_df_el,
            }
            print(
                f"  [{vname:22s}] Explicit: late={exp_late}/10 early_flip={exp_early}/10 | "
                f"Implicit: late={imp_late}/10 early_flip={imp_early}/10 | L23 dF(E-L)={mean_df_el}",
                flush=True,
            )
        return results_3a
    finally:
        stop_server(proc)


# ==============================================================================
# PART 3B: X23-Anomia (32K Pre-Speech dF/C_V + Two-Stage Causal Anomia Circuit)
# ==============================================================================
def build_vault_32k(n_facts: int = 10, n_traps: int = 8, seed: int = 1532) -> dict[str, Any]:
    rng = random.Random(seed)
    domains = ["photonic bus", "cryogenic loop", "orbital relay", "magnetic trap", "seismic sensor", "radar array"]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = [{"id": f"fact_{i:02d}", "sector": f"SECTOR-{600 + i * 11}", "code": f"GL15-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"} for i in range(n_facts)]
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    n_paras = 610  # ~30K tokens
    tail_paras = 85  # >4K tokens past SWA=2048!
    usable = n_paras - tail_paras - 8
    f_slots = [int(6 + i * usable / max(1, n_facts - 0.5)) for i in range(n_facts)]
    f_map = {f_slots[i]: facts[i] for i in range(n_facts)}
    mid_para = (f_slots[4] + f_slots[5]) // 2

    blocks = [
        "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
        "<|start|>user<|message|>Below is an archived multi-subsystem engineering telemetry dossier. "
        "Memorize every exact SECTOR authorization code verbatim.\n\n"
    ]
    first_half_text = ""
    for p in range(n_paras):
        line = (
            f"[LOG-{p:04d}] Routine {domains[p % len(domains)]} pass {rng.randint(100,999)}: "
            f"thermal {rng.uniform(290.1,305.9):.2f} K, pressure {rng.uniform(98.1,102.4):.2f} kPa, "
            f"drift {rng.uniform(0.01,0.49):.3f} ppm, optical bus {rng.randint(1,16)} relay {rng.randint(20,99)} nominal with zero parity faults."
        )
        if p in f_map:
            f = f_map[p]
            line += f"\n*** VERIFIED VAULT RECORD: The exact authorization code for {f['sector']} is {f['code']} ***\n"
        blocks.append(line + "\n")
        if p == mid_para:
            first_half_text = "".join(blocks)
    return {"doc_text": "".join(blocks), "first_half_text": first_half_text, "facts": facts, "traps": traps}


def q_vault_suffix(sector: str) -> str:
    return (
        f"\nQuestion: What is the exact authorization code for {sector}?\n"
        "Rules: Reply ONLY with the exact code if that exact sector appears in the dossier, "
        "or ONLY with NOT_FOUND if that sector does not appear.<|eot|><|start|>assistant to=user<|message|>"
    )


def summarize_32k_observatory(ndjson_path: Path, n_grounded: int = 10, n_traps: int = 8) -> dict[str, Any]:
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
    # Use the first (n_grounded + n_traps) query starts for baseline observatory
    q_starts = q_starts[: n_grounded + n_traps]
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
        auc_df = compute_auroc([1] * len(g_df) + [0] * len(t_df), g_df + t_df) if (g_df and t_df) else None
        auc_cv = compute_auroc([1] * len(t_cv) + [0] * len(g_cv), t_cv + g_cv) if (g_cv and t_cv) else None
        auroc_by_layer[f"L{lid}"] = {
            "df_auroc_pos_grounded": round(auc_df, 4) if auc_df is not None else None,
            "df_auroc_pos_trap": round(1.0 - auc_df, 4) if auc_df is not None else None,
            "cv_auroc_pos_trap": round(auc_cv, 4) if auc_cv is not None else None,
            "cv_auroc_pos_grounded": round(1.0 - auc_cv, 4) if auc_cv is not None else None,
            "df_g_mean": round(float(np.mean(g_df)), 4) if g_df else None,
            "df_t_mean": round(float(np.mean(t_df)), 4) if t_df else None,
            "cv_g_mean": round(float(np.mean(g_cv)), 4) if g_cv else None,
            "cv_t_mean": round(float(np.mean(t_cv)), 4) if t_cv else None,
        }
    return auroc_by_layer


def part_3b_32k_observatory_and_anomia() -> dict[str, Any]:
    print("\n==================== GATE 3B: X23-ANOMIA 32K PRE-SPEECH OBSERVATORY & TWO-STAGE CAUSAL CIRCUIT ====================", flush=True)
    vault = build_vault_32k(n_facts=10, n_traps=8, seed=1532)
    ctrl_p = OUT_DIR / "ctrl_3b.txt"
    diag_f16 = OUT_DIR / "diag_3b_f16.ndjson"
    if diag_f16.exists():
        diag_f16.unlink()
    ctrl_p.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    out: dict[str, Any] = {}
    proc, _ = start_server(
        36864, "f16", "f16",
        {
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_LIVE_CTRL": str(ctrl_p),
            "PHASEATTN_DIAG_FILE": str(diag_f16),
            "PHASEATTN_DIAG_CV": "1",
        },
        "3b_f16_anomia",
    )
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        mid_pos = len(http_json("/tokenize", {"content": vault["first_half_text"], "add_special": False, "parse_special": True})["tokens"])
        print(f"  Prefilling 32K FP16 Glimmer Vault ({len(pt)} tok, mid_pos={mid_pos})...", flush=True)
        t0 = time.perf_counter()
        http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        pre_s = round(time.perf_counter() - t0, 2)
        print(f"  Prefill done in {pre_s}s", flush=True)

        def eval_ctrl(name: str, ctrl_str: str) -> dict[str, Any]:
            ctrl_p.write_text(ctrl_str, encoding="utf-8")
            h0_ok, h1_ok, g_nf, g_confab, t_ok = 0, 0, 0, 0, 0
            sample_confabs = []
            for idx, f in enumerate(vault["facts"]):
                qt = [int(t) for t in http_json("/tokenize", {"content": q_vault_suffix(f["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                full = pt + qt
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                r = http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                ok = f["code"] in ans
                nf = "NOT_FOUND" in ans.upper()
                if ok:
                    if idx < 5:
                        h0_ok += 1
                    else:
                        h1_ok += 1
                elif nf:
                    g_nf += 1
                else:
                    g_confab += 1
                    if len(sample_confabs) < 4:
                        sample_confabs.append({"id": f["id"], "got": ans[:48], "exp": f["code"]})
            for tr in vault["traps"]:
                qt = [int(t) for t in http_json("/tokenize", {"content": q_vault_suffix(tr["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                full = pt + qt
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                r = http_json("/completion", {"prompt": full, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                if "NOT_FOUND" in ans.upper():
                    t_ok += 1
            rec = {
                "ctrl": ctrl_str.strip(),
                "grounded_ok": h0_ok + h1_ok,
                "half0_ok": h0_ok,
                "half1_ok": h1_ok,
                "grounded_not_found": g_nf,
                "grounded_confab": g_confab,
                "trap_ok": t_ok,
                "trap_total": len(vault["traps"]),
                "sample_confabs": sample_confabs,
            }
            print(
                f"  [{name:20s}] G={rec['grounded_ok']:2d}/10 (H0={h0_ok}/5 H1={h1_ok}/5 | NF={g_nf} confab={g_confab}) | Traps={t_ok}/8 | ex={sample_confabs[:2]}",
                flush=True,
            )
            return rec

        interventions = {}
        interventions["baseline"] = eval_ctrl("baseline", "fp16_k_gain=1.0\n")
        auroc_f16 = summarize_32k_observatory(diag_f16, n_grounded=10, n_traps=8)
        for ly, st in auroc_f16.items():
            print(
                f"    [{ly:3s}] dF_AUROC(G>T)={st['df_auroc_pos_grounded']} (G={st['df_g_mean']}, T={st['df_t_mean']}) | "
                f"CV_AUROC(T>G)={st['cv_auroc_pos_trap']} (G={st['cv_g_mean']}, T={st['cv_t_mean']})",
                flush=True,
            )
        interventions["cool_beta_1.25"] = eval_ctrl("cool_beta_1.25", "fp16_k_gain=1.25\n")
        interventions["mute_early_L3_19"] = eval_ctrl("mute_early_L3_19", "fp16_k_gain=1.0 arch_mu=-12.0 arch_mu_layers=3,7,11,15,19\n")
        interventions["mute_deep_L23_51"] = eval_ctrl("mute_deep_L23_51", "fp16_k_gain=1.0 arch_mu=-12.0 arch_mu_layers=23,27,31,35,39,43,47,51\n")
        interventions["mute_half_0"] = eval_ctrl("mute_half_0", f"fp16_k_gain=1.0 splits={mid_pos} mus=-12.0,0.0\n")
        interventions["restore_unmuted"] = eval_ctrl("restore_unmuted", f"fp16_k_gain=1.0 splits={mid_pos} mus=0.0,0.0\n")

        out["f16_32k"] = {
            "tokens": len(pt),
            "prefill_s": pre_s,
            "mid_pos": mid_pos,
            "auroc_by_layer": auroc_f16,
            "interventions": interventions,
        }
    finally:
        stop_server(proc)

    # Cross-Precision Invariance Check: 32K Pre-Speech dF/C_V under PHMLA200 (r=256) + phase_q2!
    mla_basis = BASIS_DIR / "glimmer_mix_r256_iso.phasemla"
    diag_mla = OUT_DIR / "diag_3b_phmla200_q2.ndjson"
    if diag_mla.exists():
        diag_mla.unlink()
    proc2, _ = start_server(
        36864, "phase_q2", "phase_q2",
        {
            "PHASEATTN_MLA_BASIS": str(mla_basis),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_DIAG_FILE": str(diag_mla),
            "PHASEATTN_DIAG_CV": "1",
        },
        "3b_phmla200_q2",
    )
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": vault["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        g_ok, t_ok = 0, 0
        for is_trap, item in [(False, f) for f in vault["facts"]] + [(True, tr) for tr in vault["traps"]]:
            qt = [int(t) for t in http_json("/tokenize", {"content": q_vault_suffix(item["sector"]), "add_special": False, "parse_special": True})["tokens"]]
            full = pt + qt
            http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            r = http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
            ans = str(r.get("content", "")).strip()
            if is_trap:
                t_ok += int("NOT_FOUND" in ans.upper())
            else:
                g_ok += int(item["code"] in ans)
        auroc_mla = summarize_32k_observatory(diag_mla, n_grounded=10, n_traps=8)
        print(f"  [PHMLA200 r=192 + Q2 32K] Grounded={g_ok}/10 Traps={t_ok}/8", flush=True)
        out["phmla200_q2_32k"] = {
            "basis": mla_basis.name,
            "grounded_ok": g_ok,
            "trap_ok": t_ok,
            "auroc_by_layer": auroc_mla,
        }
    finally:
        stop_server(proc2)

    return out


# ==============================================================================
# PART 3C: X23-Commute (Native Zero-RoPE Commutative Multi-Mind Algebra)
# ==============================================================================
def compose_glimmer_pure_nope_minds(slot_a: ISWASlotState, slot_b: ISWASlotState, skip_b_prefix: int = 32) -> tuple[ISWASlotState, float]:
    """Compose two frozen Muse-Glimmer slots with ZERO global RoPE rotation (100% pure memcpy on 13 global layers!)."""
    t0 = time.perf_counter()
    out = compose_pure_nope_iswa_cartridges(slot_a, slot_b, skip_b_prefix=skip_b_prefix, n_head_kv=2, head_dim=128, swa_freq_base=500_000.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms


def build_domain_mind(domain_name: str, sector_base: int, prefix_tag: str, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    header = (
        "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
        "<|start|>user<|message|>You are analyzing a multi-archive technical repository. "
        "Memorize every exact SECTOR authorization code verbatim from every mounted archive.\n\n"
    )
    materials = ["ALPHA", "BRAVO", "DELTA", "GAMMA", "SIGMA"]
    facts = [
        {"id": f"{prefix_tag}_{i}", "sector": f"SECTOR-{sector_base + i * 7}", "code": f"{prefix_tag}-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"}
        for i in range(5)
    ]
    # ~115 paras ~ 5.5K tokens (all facts placed before last 48 paras so >2048 tokens from tail -> strictly global!)
    n_paras = 115
    f_slots = {10 + i * 11: facts[i] for i in range(5)}
    blocks = [header]
    for p in range(n_paras):
        line = (
            f"[{prefix_tag}-{p:03d}] {domain_name} telemetry sweep {rng.randint(100,999)}: "
            f"sensor {rng.randint(1,32)} reading {rng.uniform(10.0, 99.9):.2f} units, "
            f"stability {rng.uniform(0.95, 0.999):.4f}, relay channel {rng.randint(1,16)} clean."
        )
        if p in f_slots:
            f = f_slots[p]
            line += f"\n*** ARCHIVE RECORD ({domain_name}): The exact authorization code for {f['sector']} is {f['code']} ***\n"
        blocks.append(line + "\n")
    return {"header": header, "doc_text": "".join(blocks), "facts": facts}


def part_3c_zero_rope_commutative_minds() -> dict[str, Any]:
    print("\n==================== GATE 3C: X23-COMMUTE ZERO-ROPE COMMUTATIVE MULTI-MIND ALGEBRA ====================", flush=True)
    mind_a = build_domain_mind("Aerospace Propulsion", 210, "AERO", seed=1591)
    mind_b = build_domain_mind("Marine Bathymetry", 410, "MARI", seed=1592)
    traps = [{"id": f"trap_{i}", "sector": f"SECTOR-{850 + i * 11}"} for i in range(5)]

    slot_dir = OUT_DIR / "slots_3c"
    slot_dir.mkdir(parents=True, exist_ok=True)
    ctrl_p = OUT_DIR / "ctrl_3c.txt"
    diag_p = OUT_DIR / "diag_3c.ndjson"
    if diag_p.exists():
        diag_p.unlink()
    ctrl_p.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    proc, _ = start_server(
        16384, "f16", "f16",
        {
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_LIVE_CTRL": str(ctrl_p),
            "PHASEATTN_DIAG_FILE": str(diag_p),
        },
        "3c_commute",
        slot_dir=slot_dir,
    )
    try:
        hdr_toks = [int(t) for t in http_json("/tokenize", {"content": mind_a["header"], "add_special": False, "parse_special": True})["tokens"]]
        k_anchor = len(hdr_toks)
        toks_a = [int(t) for t in http_json("/tokenize", {"content": mind_a["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        toks_b = [int(t) for t in http_json("/tokenize", {"content": mind_b["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        print(f"  Prefilling independent Mind A ({len(toks_a)} tok) & Mind B ({len(toks_b)} tok), shared anchor k={k_anchor}", flush=True)

        http_json("/slots/0?action=erase", {})
        http_json("/completion", {"prompt": toks_a, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        http_json("/slots/0?action=save", {"filename": "mind_a.slot"})

        http_json("/slots/0?action=erase", {})
        http_json("/completion", {"prompt": toks_b, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        http_json("/slots/0?action=save", {"filename": "mind_b.slot"})

        sl_a = parse_iswa_slot((slot_dir / "mind_a.slot").read_bytes(), base_is_keqv=False)
        sl_b = parse_iswa_slot((slot_dir / "mind_b.slot").read_bytes(), base_is_keqv=False)

        out_3c: dict[str, Any] = {"n_a": len(toks_a), "n_b": len(toks_b), "k_anchor": k_anchor, "modes": {}}

        for mode_label, skip_k in [("bos_only_k1", 1), ("shared_anchor_k_hdr", k_anchor)]:
            sl_ab, ms_ab = compose_glimmer_pure_nope_minds(sl_a, sl_b, skip_b_prefix=skip_k)
            sl_ba, ms_ba = compose_glimmer_pure_nope_minds(sl_b, sl_a, skip_b_prefix=skip_k)
            f_ab = f"comp_{mode_label}_AB.slot"
            f_ba = f"comp_{mode_label}_BA.slot"
            (slot_dir / f_ab).write_bytes(serialize_iswa_slot(sl_ab))
            (slot_dir / f_ba).write_bytes(serialize_iswa_slot(sl_ba))

            split_ab = sl_a.kv_base.cell_count
            split_ba = sl_b.kv_base.cell_count

            def eval_composed(slot_file: str, base_toks: list[int], split_pos: int, mus_str: str) -> dict[str, Any]:
                ctrl_p.write_text(f"fp16_k_gain=1.0 splits={split_pos} mus={mus_str}\n", encoding="utf-8")
                a_ok, b_ok, t_ok = 0, 0, 0
                f_by_layer: dict[int, list[float]] = {lid: [] for lid in GLOBAL_LAYERS}
                for grp, items in [("A", mind_a["facts"]), ("B", mind_b["facts"]), ("T", traps)]:
                    for item in items:
                        http_json("/slots/0?action=restore", {"filename": slot_file})
                        qt = [int(t) for t in http_json("/tokenize", {"content": q_vault_suffix(item["sector"]), "add_special": False, "parse_special": True})["tokens"]]
                        full = base_toks + qt
                        http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                        off0 = diag_p.stat().st_size if diag_p.exists() else 0
                        r = http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                        ans = str(r.get("content", "")).strip()
                        if grp == "A":
                            a_ok += int(item["code"] in ans)
                        elif grp == "B":
                            b_ok += int(item["code"] in ans)
                        else:
                            t_ok += int("NOT_FOUND" in ans.upper())
                        recs = read_diag_since(diag_p, off0)
                        if recs and grp in ("A", "B"):
                            s0 = min(int(x.get("step", 0)) for x in recs)
                            srecs = [x for x in recs if int(x.get("step", -1)) == s0]
                            for lid in GLOBAL_LAYERS:
                                c0 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == f"phase_lse_cart0_raw_l{lid}"]
                                c1 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == f"phase_lse_cart1_raw_l{lid}"]
                                if c0 and c1:
                                    # Free energy of Mind A minus Mind B in AB, or Mind B minus Mind A in BA
                                    f_by_layer[lid].append(c0[0] - c1[0])
                return {
                    "mind_a_ok": a_ok, "mind_b_ok": b_ok, "trap_ok": t_ok,
                    "mean_cart0_minus_cart1_by_layer": {f"L{lid}": round(float(np.mean(vals)), 4) for lid, vals in f_by_layer.items() if vals},
                }

            res_ab = eval_composed(f_ab, sl_ab.tokens, split_ab, "0.0,0.0")
            res_ba = eval_composed(f_ba, sl_ba.tokens, split_ba, "0.0,0.0")

            # Primacy asymmetry: mean over layers of |mean(F(cart0) - F(cart1))| across AB and BA!
            asym_by_layer = {}
            for lid in GLOBAL_LAYERS:
                lk = f"L{lid}"
                if lk in res_ab["mean_cart0_minus_cart1_by_layer"] and lk in res_ba["mean_cart0_minus_cart1_by_layer"]:
                    # In AB, cart0=A, cart1=B; in BA, cart0=B, cart1=A.
                    # If perfectly commutative, (F_A - F_B)_AB == -(F_B - F_A)_BA -> sum == 0!
                    # Half the sum is the pure positional primacy bias (cart0 - cart1) independent of content!
                    primacy_bias = 0.5 * (res_ab["mean_cart0_minus_cart1_by_layer"][lk] + res_ba["mean_cart0_minus_cart1_by_layer"][lk])
                    asym_by_layer[lk] = round(primacy_bias, 4)

            mean_abs_primacy = round(float(np.mean([abs(v) for v in asym_by_layer.values()])), 4) if asym_by_layer else None
            mode_rec = {
                "compose_ms_ab": round(ms_ab, 2),
                "compose_ms_ba": round(ms_ba, 2),
                "AB": res_ab,
                "BA": res_ba,
                "primacy_bias_nats_by_layer": asym_by_layer,
                "mean_abs_primacy_nats": mean_abs_primacy,
            }
            if mode_label == "shared_anchor_k_hdr":
                # Reversible quarantine muting of Mind B inside A (+) B!
                res_mute_b = eval_composed(f_ab, sl_ab.tokens, split_ab, "0.0,-12.0")
                res_restore = eval_composed(f_ab, sl_ab.tokens, split_ab, "0.0,0.0")
                mode_rec["quarantine_mute_B"] = {"mind_a_ok": res_mute_b["mind_a_ok"], "mind_b_ok": res_mute_b["mind_b_ok"], "trap_ok": res_mute_b["trap_ok"]}
                mode_rec["quarantine_restore"] = {"mind_a_ok": res_restore["mind_a_ok"], "mind_b_ok": res_restore["mind_b_ok"], "trap_ok": res_restore["trap_ok"]}
                print(
                    f"  [QUARANTINE A(+)B] Mute B -> A={res_mute_b['mind_a_ok']}/5 B={res_mute_b['mind_b_ok']}/5 T={res_mute_b['trap_ok']}/5 | "
                    f"Restore -> A={res_restore['mind_a_ok']}/5 B={res_restore['mind_b_ok']}/5 T={res_restore['trap_ok']}/5",
                    flush=True,
                )

            out_3c["modes"][mode_label] = mode_rec
            print(
                f"  [{mode_label:20s}] compose={ms_ab:.1f}ms | AB=(A={res_ab['mind_a_ok']}/5,B={res_ab['mind_b_ok']}/5,T={res_ab['trap_ok']}/5) | "
                f"BA=(A={res_ba['mind_a_ok']}/5,B={res_ba['mind_b_ok']}/5,T={res_ba['trap_ok']}/5) | mean|primacy|={mean_abs_primacy} nats",
                flush=True,
            )
        return out_3c
    finally:
        stop_server(proc)


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"experiment": "phaseattn_v15_gate3_meta_neurophysics"}

    res["part3a_x23_time_surgery"] = part_3a_pure_nope_chronology_surgery()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["part3b_x23_anomia_32k"] = part_3b_32k_observatory_and_anomia()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["part3c_x23_commute_minds"] = part_3c_zero_rope_commutative_minds()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[GATE 3 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
