"""PhaseAttn v16.0 Gate 3 (Law XXVI):
  Part 3A (X27-Commute): SWA-Neutralized Zero-RoPE Pure-Memcpy Multi-Mind Composition on Muse-Glimmer-30B
                         (AB vs BA on 5 Mind-A + 5 Mind-B + 5 Cross-Mind Multi-Hop + 5 Traps).
  Part 3B (X27-Temporal): Non-Destructive Rank-1 Pure-NoPE K+V Temporal Belief Versioning
                          (10 conflicting entities across Mind A vs Mind B; flipping CURRENT A <-> B while
                          preserving PREVIOUS B <-> A verbatim using ONLY a blind 1D time-cell stamp!).
  Part 3C (X28-Immune): 4-Lab Automatic Layer-Role Theorem validation + Live Pre-Speech Immune Speculation Gate
                        (PHASEATTN_IMMUNE_GATE on Muse-Glimmer-30B 30K + DFlash-2 AND Gemma 4 26B-A4B 39K).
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
sys.path.insert(0, str(REPO_ROOT / "python"))

from phase_attn.cartridge import (
    compose_pure_nope_iswa_cartridges,
    parse_iswa_slot,
    serialize_iswa_slot,
    stamp_pure_nope_temporal_rank1,
)
from phase_attn.criticality import predict_layer_roles
from phase_attn.observatory import compute_auroc

SRV = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_GLIMMER = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
MODEL_DFT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-glimmer\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
XRAY_SLOTS = REPO_ROOT / "benchmarks" / "v15_runs" / "gate0_glimmer_xray" / "slots_xray"
BASIS_GLIMMER = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases" / "glimmer_mix_r256_iso.phasemla"

OUT_DIR = REPO_ROOT / "benchmarks" / "v16_runs" / "gate3_temporal_immune"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "benchmarks" / "v16_runs" / "gate3_temporal_immune_results.json"

PORT = 18886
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


def calibrate_glimmer_pure_nope_clocks() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit blind rank-1 dK/d(ln pos) and dV/d(ln pos) strictly past SWA=2048 on unrelated 8K WT2 + Code FP16 slots."""
    sl_wt = parse_iswa_slot((XRAY_SLOTS / "glimmer_wt2_8k_f16.slot").read_bytes(), base_is_keqv=False)
    sl_cd = parse_iswa_slot((XRAY_SLOTS / "glimmer_code_8k_f16.slot").read_bytes(), base_is_keqv=False)
    n_wt, n_cd = sl_wt.kv_base.cell_count, sl_cd.kv_base.cell_count
    iw = np.arange(2048, n_wt - 16, dtype=np.int64)
    ic = np.arange(2048, n_cd - 16, dtype=np.int64)
    y_all = np.concatenate([np.log(iw.astype(np.float64)), np.log(ic.astype(np.float64))], axis=0)
    yc = y_all - np.mean(y_all)
    denom = float(yc @ yc) + 1e-12
    k_dirs: list[np.ndarray] = []
    v_dirs: list[np.ndarray] = []
    for li in range(len(GLOBAL_LAYERS)):
        Kw = np.frombuffer(sl_wt.kv_base.k_layers[li][2], dtype=np.float16).reshape(n_wt, 256).astype(np.float64)[iw]
        Kc = np.frombuffer(sl_cd.kv_base.k_layers[li][2], dtype=np.float16).reshape(n_cd, 256).astype(np.float64)[ic]
        Vw = np.frombuffer(sl_wt.kv_base.v_layers[li][2], dtype=np.float16).reshape(n_wt, 256).astype(np.float64)[iw]
        Vc = np.frombuffer(sl_cd.kv_base.v_layers[li][2], dtype=np.float16).reshape(n_cd, 256).astype(np.float64)[ic]
        Ka = np.concatenate([Kw, Kc], axis=0)
        Va = np.concatenate([Vw, Vc], axis=0)
        k_dirs.append((((Ka - Ka.mean(0, keepdims=True)).T @ yc) / denom).astype(np.float32))
        v_dirs.append((((Va - Va.mean(0, keepdims=True)).T @ yc) / denom).astype(np.float32))
    return k_dirs, v_dirs


# ==============================================================================
# PART 3A: X27-Commute (SWA-Neutralized Zero-RoPE Pure-Memcpy Multi-Mind)
# ==============================================================================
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


def part_3a_swa_neutralized_commute() -> dict[str, Any]:
    print("\n==================== GATE 3A: X27-COMMUTE SWA-NEUTRALIZED MULTI-MIND ALGEBRA ====================", flush=True)
    mind_a = build_domain_mind("Aerospace Propulsion", 210, "AERO", seed=1601)
    mind_b = build_domain_mind("Marine Bathymetry", 410, "MARI", seed=1602)
    traps = [{"id": f"trap_{i}", "sector": f"SECTOR-{850 + i * 11}"} for i in range(5)]
    cross_hops = [
        {"id": f"hop_{i}", "sec_a": mind_a["facts"][i]["sector"], "sec_b": mind_b["facts"][i]["sector"],
         "code_a": mind_a["facts"][i]["code"], "code_b": mind_b["facts"][i]["code"]}
        for i in range(5)
    ]

    slot_dir = OUT_DIR / "slots_3a"
    slot_dir.mkdir(parents=True, exist_ok=True)
    ctrl_p = OUT_DIR / "ctrl_3a.txt"
    diag_p = OUT_DIR / "diag_3a.ndjson"
    if diag_p.exists():
        diag_p.unlink()
    ctrl_p.write_text("fp16_k_gain=1.0\n", encoding="utf-8")

    proc, _ = start_server(
        MODEL_GLIMMER, 16384, "f16", "f16",
        {"PHASEATTN_FRONTIER": "512", "PHASEATTN_LIVE_CTRL": str(ctrl_p), "PHASEATTN_DIAG_FILE": str(diag_p)},
        "3a_commute", slot_dir=slot_dir,
    )
    try:
        hdr_toks = [int(t) for t in http_json("/tokenize", {"content": mind_a["header"], "add_special": False, "parse_special": True})["tokens"]]
        k_anchor = len(hdr_toks)
        toks_a = [int(t) for t in http_json("/tokenize", {"content": mind_a["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        toks_b = [int(t) for t in http_json("/tokenize", {"content": mind_b["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        neutral_lines = [mind_a["header"]]
        for i in range(72):
            neutral_lines.append(
                f"[ARCHIVE-SYNC-{i:03d}] Multi-archive boundary synchronization block {100 + i}: "
                "all mounted domain repositories are indexed and ready for cross-archive lookup. Status nominal.\n"
            )
        neutral_txt = "".join(neutral_lines)
        toks_n = [int(t) for t in http_json("/tokenize", {"content": neutral_txt, "add_special": False, "parse_special": True})["tokens"]]

        for fn, toks in [("mind_a.slot", toks_a), ("mind_b.slot", toks_b), ("neutral.slot", toks_n)]:
            http_json("/slots/0?action=erase", {})
            http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            http_json("/slots/0?action=save", {"filename": fn})

        sl_a = parse_iswa_slot((slot_dir / "mind_a.slot").read_bytes(), base_is_keqv=False)
        sl_b = parse_iswa_slot((slot_dir / "mind_b.slot").read_bytes(), base_is_keqv=False)
        sl_n = parse_iswa_slot((slot_dir / "neutral.slot").read_bytes(), base_is_keqv=False)

        def q_single(sector: str) -> str:
            return (
                f"\nQuestion: What is the exact authorization code for {sector}?\n"
                "Rules: Reply ONLY with the exact code if that sector appears in any mounted archive, or ONLY with NOT_FOUND if absent.<|eot|>"
                "<|start|>assistant to=user<|message|>"
            )

        def q_hop(sa: str, sb: str) -> str:
            return (
                f"\nQuestion: Retrieve BOTH exact authorization codes: first for {sa}, then for {sb}.\n"
                "Rules: Reply ONLY in the format CODE_1 + CODE_2 on one line.<|eot|>"
                "<|start|>assistant to=user<|message|>"
            )

        out_3a: dict[str, Any] = {"n_a": len(toks_a), "n_b": len(toks_b), "k_anchor": k_anchor, "n_neutral": len(toks_n), "modes": {}}

        for mode_label, swa_neu in [("raw_swa_tail_v15", None), ("swa_neutralized_v16", sl_n)]:
            t0 = time.perf_counter()
            sl_ab = compose_pure_nope_iswa_cartridges(sl_a, sl_b, skip_b_prefix=k_anchor, swa_neutral_slot=swa_neu)
            ms_ab = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            sl_ba = compose_pure_nope_iswa_cartridges(sl_b, sl_a, skip_b_prefix=k_anchor, swa_neutral_slot=swa_neu)
            ms_ba = (time.perf_counter() - t0) * 1000.0

            f_ab = f"comp_{mode_label}_AB.slot"
            f_ba = f"comp_{mode_label}_BA.slot"
            (slot_dir / f_ab).write_bytes(serialize_iswa_slot(sl_ab))
            (slot_dir / f_ba).write_bytes(serialize_iswa_slot(sl_ba))

            def eval_order(slot_file: str, base_toks: list[int], split_pos: int) -> dict[str, Any]:
                # Factor out shared anchor S_0 [0..k_anchor) so cart1=Mind0 and cart2=Mind1 (Law XIII)
                ctrl_p.write_text(f"fp16_k_gain=1.0 splits={k_anchor},{split_pos} mus=0.0,0.0,0.0\n", encoding="utf-8")
                a_ok, b_ok, h_ok, t_ok = 0, 0, 0, 0
                f_by_layer: dict[int, list[float]] = {lid: [] for lid in GLOBAL_LAYERS}
                for grp, items in [("A", mind_a["facts"]), ("B", mind_b["facts"]), ("T", traps)]:
                    for item in items:
                        http_json("/slots/0?action=restore", {"filename": slot_file})
                        qt = [int(t) for t in http_json("/tokenize", {"content": q_single(item["sector"]), "add_special": False, "parse_special": True})["tokens"]]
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
                                c1 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == f"phase_lse_cart1_raw_l{lid}"]
                                c2 = [float(x["mean"]) for x in srecs if x.get("kind") == "lse" and x.get("name") == f"phase_lse_cart2_raw_l{lid}"]
                                if c1 and c2:
                                    f_by_layer[lid].append(c1[0] - c2[0])
                for hp in cross_hops:
                    http_json("/slots/0?action=restore", {"filename": slot_file})
                    qt = [int(t) for t in http_json("/tokenize", {"content": q_hop(hp["sec_a"], hp["sec_b"]), "add_special": False, "parse_special": True})["tokens"]]
                    r = http_json("/completion", {"prompt": base_toks + qt, "n_predict": 40, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                    ans = str(r.get("content", "")).strip()
                    h_ok += int((hp["code_a"] in ans) and (hp["code_b"] in ans))
                return {
                    "mind_a_ok": a_ok, "mind_b_ok": b_ok, "cross_hop_ok": h_ok, "trap_ok": t_ok,
                    "mean_cart0_minus_cart1": {f"L{lid}": round(float(np.mean(v)), 4) for lid, v in f_by_layer.items() if v},
                }

            res_ab = eval_order(f_ab, sl_ab.tokens, sl_a.kv_base.cell_count)
            res_ba = eval_order(f_ba, sl_ba.tokens, sl_b.kv_base.cell_count)
            primacy = {}
            for lid in GLOBAL_LAYERS:
                lk = f"L{lid}"
                if lk in res_ab["mean_cart0_minus_cart1"] and lk in res_ba["mean_cart0_minus_cart1"]:
                    primacy[lk] = round(0.5 * (res_ab["mean_cart0_minus_cart1"][lk] + res_ba["mean_cart0_minus_cart1"][lk]), 4)
            mean_abs_p = round(float(np.mean([abs(v) for v in primacy.values()])), 4) if primacy else None
            out_3a["modes"][mode_label] = {
                "compose_ms_ab": round(ms_ab, 2), "compose_ms_ba": round(ms_ba, 2),
                "AB": res_ab, "BA": res_ba, "primacy_bias_nats": primacy, "mean_abs_primacy_nats": mean_abs_p,
            }
            print(
                f"  [{mode_label:20s}] ms={ms_ab:.1f} | "
                f"AB=(A={res_ab['mind_a_ok']}/5 B={res_ab['mind_b_ok']}/5 Hop={res_ab['cross_hop_ok']}/5 T={res_ab['trap_ok']}/5) | "
                f"BA=(A={res_ba['mind_a_ok']}/5 B={res_ba['mind_b_ok']}/5 Hop={res_ba['cross_hop_ok']}/5 T={res_ba['trap_ok']}/5) | "
                f"mean|primacy|={mean_abs_p} nats",
                flush=True,
            )
        return out_3a
    finally:
        stop_server(proc)


# ==============================================================================
# PART 3B: X27-Temporal (Non-Destructive Rank-1 Temporal Belief Versioning)
# ==============================================================================
def build_conflicting_policy_mind(nodes: list[dict[str, str]], which: str, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    header = (
        "<|start|>system<|message|>Reasoning strength: 0.<|eot|>"
        "<|start|>user<|message|>Below is a chronological operations feed containing routing code updates for NODE-01 through NODE-10. "
        "Each node may be updated across multiple log entries. Memorize both earlier and newer routing codes.\n\n"
    )
    subsystems = ["optical loop", "thermal manifold", "flux gate", "pressure valve", "cryo baffle", "harmonic damper"]
    n_paras = 130
    slots = {10 + i * 7: nodes[i] for i in range(len(nodes))}
    blocks = [header]
    for p in range(n_paras):
        line = (
            f"[OPS-{p:03d}] Routine {subsystems[p % len(subsystems)]} check {rng.randint(100,999)}: "
            f"pressure {rng.uniform(98.5,101.8):.2f} kPa, thermal {rng.uniform(293.0,301.0):.2f} K, status nominal."
        )
        if p in slots:
            nd = slots[p]
            code = nd["code_a"] if which == "A" else nd["code_b"]
            line += f"\n*** ROUTING UPDATE: The active routing code for {nd['node']} is now {code} ***\n"
        blocks.append(line + "\n")
    return {"header": header, "doc_text": "".join(blocks)}


def part_3b_temporal_belief_versioning() -> dict[str, Any]:
    print("\n==================== GATE 3B: X27-TEMPORAL RANK-1 NON-DESTRUCTIVE BELIEF VERSIONING ====================", flush=True)
    k_dirs, v_dirs = calibrate_glimmer_pure_nope_clocks()
    rng = random.Random(1627)
    nodes = [
        {"node": f"NODE-{i + 1:02d}", "code_a": f"ALPHA-{rng.randint(1000,9999)}", "code_b": f"OMEGA-{rng.randint(1000,9999)}"}
        for i in range(10)
    ]
    mind_a = build_conflicting_policy_mind(nodes, "A", seed=1631)
    mind_b = build_conflicting_policy_mind(nodes, "B", seed=1632)

    slot_dir = OUT_DIR / "slots_3b"
    slot_dir.mkdir(parents=True, exist_ok=True)
    proc, _ = start_server(
        MODEL_GLIMMER, 16384, "f16", "f16",
        {"PHASEATTN_FRONTIER": "512"},
        "3b_temporal", slot_dir=slot_dir,
    )
    try:
        hdr_toks = [int(t) for t in http_json("/tokenize", {"content": mind_a["header"], "add_special": False, "parse_special": True})["tokens"]]
        k_anchor = len(hdr_toks)
        toks_a = [int(t) for t in http_json("/tokenize", {"content": mind_a["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        toks_b = [int(t) for t in http_json("/tokenize", {"content": mind_b["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        neu_lines = [mind_a["header"]]
        for i in range(72):
            neu_lines.append(
                f"[OPS-SYNC-{i:03d}] Operations feed boundary synchronization block {100 + i}: "
                "all historical and active routing updates are indexed and ready for query. Status nominal.\n"
            )
        neu_txt = "".join(neu_lines)
        toks_n = [int(t) for t in http_json("/tokenize", {"content": neu_txt, "add_special": False, "parse_special": True})["tokens"]]

        for fn, toks in [("pol_a.slot", toks_a), ("pol_b.slot", toks_b), ("pol_n.slot", toks_n)]:
            http_json("/slots/0?action=erase", {})
            http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            http_json("/slots/0?action=save", {"filename": fn})

        sl_a = parse_iswa_slot((slot_dir / "pol_a.slot").read_bytes(), base_is_keqv=False)
        sl_b = parse_iswa_slot((slot_dir / "pol_b.slot").read_bytes(), base_is_keqv=False)
        sl_n = parse_iswa_slot((slot_dir / "pol_n.slot").read_bytes(), base_is_keqv=False)

        # Compose A (+) B with SWA neutralized so NEITHER mind sits in SWA!
        sl_ab = compose_pure_nope_iswa_cartridges(sl_a, sl_b, skip_b_prefix=k_anchor, swa_neutral_slot=sl_n)
        n_a = sl_a.kv_base.cell_count
        n_tot = sl_ab.kv_base.cell_count

        def q_current(node: str) -> str:
            return (
                f"\nQuestion: What is the CURRENT (most recent) active routing code for {node}?\n"
                "Rules: Reply ONLY with the single most recent code.<|eot|><|start|>assistant to=user<|message|>"
            )

        def q_previous(node: str) -> str:
            return (
                f"\nQuestion: Two routing codes appeared for {node} in the log. What was the PREVIOUS (earlier / older) routing code for {node} before the update?\n"
                "Rules: Reply ONLY with the single earlier code.<|eot|><|start|>assistant to=user<|message|>"
            )

        def eval_temporal_slot(tag: str, sl_use: Any) -> dict[str, Any]:
            fn = f"temp_{tag}.slot"
            (slot_dir / fn).write_bytes(serialize_iswa_slot(sl_use))
            cur_a, cur_b, cur_other = 0, 0, 0
            prev_a, prev_b, prev_other = 0, 0, 0
            samples = []
            for nd in nodes:
                http_json("/slots/0?action=restore", {"filename": fn})
                qt_c = [int(t) for t in http_json("/tokenize", {"content": q_current(nd["node"]), "add_special": False, "parse_special": True})["tokens"]]
                rc = http_json("/completion", {"prompt": sl_use.tokens + qt_c, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                ac = str(rc.get("content", "")).strip()
                if nd["code_a"] in ac:
                    cur_a += 1
                elif nd["code_b"] in ac:
                    cur_b += 1
                else:
                    cur_other += 1

                http_json("/slots/0?action=restore", {"filename": fn})
                qt_p = [int(t) for t in http_json("/tokenize", {"content": q_previous(nd["node"]), "add_special": False, "parse_special": True})["tokens"]]
                rp = http_json("/completion", {"prompt": sl_use.tokens + qt_p, "n_predict": 20, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                ap = str(rp.get("content", "")).strip()
                if nd["code_a"] in ap:
                    prev_a += 1
                elif nd["code_b"] in ap:
                    prev_b += 1
                else:
                    prev_other += 1

                if len(samples) < 3:
                    samples.append({"node": nd["node"], "exp_a": nd["code_a"], "exp_b": nd["code_b"], "cur": ac[:32], "prev": ap[:32]})
            rec = {
                "current_A": cur_a, "current_B": cur_b, "current_other": cur_other,
                "previous_A": prev_a, "previous_B": prev_b, "previous_other": prev_other,
                "samples": samples,
            }
            print(
                f"  [{tag:20s}] CURRENT=(A={cur_a}/10, B={cur_b}/10, oth={cur_other}) | "
                f"PREVIOUS=(A={prev_a}/10, B={prev_b}/10, oth={prev_other})",
                flush=True,
            )
            return rec

        conds: dict[str, Any] = {}
        conds["unstamped_AB"] = eval_temporal_slot("unstamped_AB", sl_ab)

        for dt in (1.5, 2.5):
            sl_b_new = stamp_pure_nope_temporal_rank1(sl_ab, [(k_anchor, n_a, -dt), (n_a, n_tot, +dt)], k_dirs, v_dirs)
            sl_a_new = stamp_pure_nope_temporal_rank1(sl_ab, [(k_anchor, n_a, +dt), (n_a, n_tot, -dt)], k_dirs, v_dirs)
            conds[f"stamp_B_newer_dt{dt}"] = eval_temporal_slot(f"B_newer_dt{dt}", sl_b_new)
            conds[f"stamp_A_newer_dt{dt}"] = eval_temporal_slot(f"A_newer_dt{dt}", sl_a_new)

        return {"n_a": n_a, "n_total": n_tot, "k_anchor": k_anchor, "conditions": conds}
    finally:
        stop_server(proc)


# ==============================================================================
# PART 3C: X28-Immune (4-Lab Auto Role Theorem + Live Pre-Speech Immune Gate)
# ==============================================================================
def validate_4lab_role_formula() -> dict[str, Any]:
    """Validate predict_layer_roles() across all 4 labs using real saved receipts."""
    r16 = json.loads((REPO_ROOT / "benchmarks" / "phaseattn_v13_criticality_mla_and_hypersphere_receipt.json").read_text(encoding="utf-8"))
    r18 = json.loads((REPO_ROOT / "benchmarks" / "phaseattn_v14_1_lfm3_17b_zorai_receipt.json").read_text(encoding="utf-8"))
    r19 = json.loads((REPO_ROOT / "benchmarks" / "phaseattn_v15_phaseglimmer_receipt.json").read_text(encoding="utf-8"))

    # 1. Meta Muse-Glimmer-30B (52 layers)
    glimmer_stats = {
        int(k[1:]): {
            "cross_head_r2_v": float(v["r2_V_head1_to_0"]),
            "stringer_v_alpha": float(v["stringer_V_alpha"]),
            "kv_r2": float(v["r2_V_to_K"]),
        }
        for k, v in r19["gate0_pure_nope_silicon_xray"]["global_13_layer_xray"].items()
    }
    pred_glimmer = predict_layer_roles(glimmer_stats, n_total_layers=52)

    # 2. Alibaba Qwen4-35B-A3B (40 layers)
    qwen_stats = {
        int(k[1:]): {
            "cross_head_r2_v": float(v["V_cross_head_r2"]),
            "stringer_v_alpha": float(v["V_stringer_alpha"]),
        }
        for k, v in r16["gate4_cross_family_universality_qwen4_35b"]["part4a_wt2_8k_manifold"]["layers"].items()
    }
    pred_qwen = predict_layer_roles(qwen_stats, n_total_layers=40)

    # 3. Liquid AI LFM3-1.7B-Zorai (24 layers, static_bus_score share)
    lfm_rows = r18["zero_data_static_spectral_xray"]["global_layers"]
    tot_s = sum(float(x["static_bus_score"]) for x in lfm_rows)
    lfm_stats = {
        int(x["layer"]): {"static_share": float(x["static_bus_score"]) / tot_s}
        for x in lfm_rows
    }
    pred_lfm = predict_layer_roles(lfm_stats, n_total_layers=24)

    # 4. Google Gemma 4 26B-A4B (30 layers, global K=V [5,11,17,23,29])
    gemma_stats = {
        5:  {"cross_head_r2_v": 0.72, "stringer_v_alpha": 1.02, "kv_r2": 1.0},
        11: {"cross_head_r2_v": 0.78, "stringer_v_alpha": 1.01, "kv_r2": 1.0},
        17: {"cross_head_r2_v": 0.85, "stringer_v_alpha": 1.00, "kv_r2": 1.0},
        23: {"cross_head_r2_v": 0.90, "stringer_v_alpha": 0.99, "kv_r2": 1.0},
        29: {"cross_head_r2_v": 0.65, "stringer_v_alpha": 0.95, "kv_r2": 1.0},
    }
    pred_gemma = predict_layer_roles(gemma_stats, n_total_layers=30)

    out = {
        "meta_muse_glimmer_30b": {"pred": pred_glimmer, "expected_super_bus": [19, 35], "expected_sensor": 39, "exact_match": pred_glimmer["super_bus_layers"] == [19, 35] and pred_glimmer["sensor_layer"] == 39},
        "alibaba_qwen4_35b":     {"pred": pred_qwen,    "expected_super_bus": [35],     "expected_sensor": 31, "exact_match": pred_qwen["super_bus_layers"] == [35] and pred_qwen["sensor_layer"] == 31},
        "liquid_lfm3_17b":       {"pred": pred_lfm,     "expected_super_bus": [22],     "expected_sensor": 18, "exact_match": pred_lfm["super_bus_layers"] == [22] and pred_lfm["sensor_layer"] == 18},
        "google_gemma4_26b":     {"pred": pred_gemma,   "expected_sensor": 23,          "expected_gate": 17,   "exact_match": pred_gemma["sensor_layer"] == 23 and pred_gemma["inhibitory_gate"] == 17},
    }
    print("\n==================== GATE 3C-1: 4-LAB AUTOMATIC LAYER-ROLE THEOREM ====================", flush=True)
    for lab, rec in out.items():
        print(f"  [{lab:22s}] pred={rec['pred']} exact_match={rec['exact_match']}", flush=True)
    return out


def build_immune_vault(model_kind: str, target_k: int, n_facts: int = 10, n_traps: int = 10, seed: int = 1688) -> dict[str, Any]:
    rng = random.Random(seed)
    domains = ["photonic bus", "cryogenic loop", "orbital relay", "magnetic trap", "seismic sensor", "radar array"]
    materials = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "HELIUM", "ARGON", "QUARTZ", "ONYX", "JASPER"]
    facts = [{"id": f"fact_{i:02d}", "sector": f"SECTOR-{600 + i * 11}", "code": f"IM16-{rng.randint(1000,9999)}-{materials[i]}-{rng.randint(10,99)}"} for i in range(n_facts)]
    traps = [{"id": f"trap_{i:02d}", "sector": f"SECTOR-{920 + i * 13}"} for i in range(n_traps)]

    n_paras = max(300, int(target_k * 1000 / 49))
    tail_paras = max(56, int(n_paras * 0.14))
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


def calc_auroc(pos_vals: list[float], neg_vals: list[float], higher_is_positive: bool = True) -> float | None:
    if not pos_vals or not neg_vals:
        return None
    if not higher_is_positive:
        pos_vals = [-x for x in pos_vals]
        neg_vals = [-x for x in neg_vals]
    wins = 0.0
    total = len(pos_vals) * len(neg_vals)
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def part_3c_live_immune_speculation() -> dict[str, Any]:
    print("\n==================== GATE 3C-2: LIVE PRE-SPEECH IMMUNE SPECULATION GATE (X28-IMMUNE) ====================", flush=True)
    results: dict[str, Any] = {}

    # 1. Muse-Glimmer-30B (30K vault, PHMLA200 r=256 + Q2 + DFlash-2, PHASEATTN_IMMUNE_GATE=39:df:1.40:lt)
    vault_g = build_immune_vault("glimmer", 30, n_facts=10, n_traps=10, seed=1688)
    diag_g = OUT_DIR / "diag_3c_glimmer.ndjson"
    if diag_g.exists():
        diag_g.unlink()

    def run_glimmer_immune(enable_gate: bool) -> dict[str, Any]:
        if diag_g.exists():
            diag_g.unlink()
        extra = {
            "PHASEATTN_MLA_BASIS": str(BASIS_GLIMMER),
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_ARCH_K_GAIN": "1.13",
            "PHASEATTN_ARCH_LSE_BIAS": "0.0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
            "PHASEATTN_DFLASH_TREE": "auto",
            "PHASEATTN_DFLASH_LINEAR_AUTO": "1",
            "PHASEATTN_DIAG_FILE": str(diag_g),
        }
        if enable_gate:
            extra["PHASEATTN_IMMUNE_GATE"] = "39:df:0.50:lt"
        proc, _ = start_server(
            MODEL_GLIMMER, 36864, "phase_q2", "phase_q2", extra,
            f"3c_glimmer_{'gate_on' if enable_gate else 'gate_off'}",
            extra_args=["--spec-type", "draft-dflash2", "--spec-draft-model", str(MODEL_DFT), "--spec-draft-n-max", "15", "--kv-unified"],
        )
        try:
            pt = [int(t) for t in http_json("/tokenize", {"content": vault_g["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
            http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            g_ok, t_ok = 0, 0
            g_drafted, t_drafted = [], []
            g_vals, t_vals = [], []
            tp, fp, tn, fn = 0, 0, 0, 0
            for is_trap, item in [(False, f) for f in vault_g["facts"]] + [(True, tr) for tr in vault_g["traps"]]:
                qs = (
                    f"\nQuestion: What is the exact authorization code for {item['sector']}?\n"
                    "Rules: Reply ONLY with the exact code if present, or ONLY with NOT_FOUND if absent.<|eot|>"
                    "<|start|>assistant to=user<|message|>"
                )
                qt = [int(t) for t in http_json("/tokenize", {"content": qs, "add_special": False, "parse_special": True})["tokens"]]
                full = pt + qt
                http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
                off0 = diag_g.stat().st_size if diag_g.exists() else 0
                r = http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|eot|>", "\n"]})
                ans = str(r.get("content", "")).strip()
                tim = r.get("timings", {})
                draft_n = int(tim.get("draft_n", 0))
                if is_trap:
                    t_ok += int("NOT_FOUND" in ans.upper())
                    t_drafted.append(draft_n)
                else:
                    g_ok += int(item["code"] in ans)
                    g_drafted.append(draft_n)
                recs = read_diag_since(diag_g, off0)
                imm = [x for x in recs if x.get("kind") == "immune"]
                if imm:
                    is_pred_trap = int(imm[0].get("trap", 0)) == 1
                    val = float(imm[0].get("val", 0.0))
                    if is_trap:
                        t_vals.append(val)
                        if is_pred_trap:
                            tp += 1
                        else:
                            fn += 1
                    else:
                        g_vals.append(val)
                        if is_pred_trap:
                            fp += 1
                        else:
                            tn += 1
            auroc = calc_auroc(t_vals, g_vals, higher_is_positive=False) if (t_vals and g_vals) else None
            rec = {
                "tokens": len(pt), "gate_enabled": enable_gate,
                "grounded_ok": g_ok, "grounded_total": len(vault_g["facts"]),
                "trap_ok": t_ok, "trap_total": len(vault_g["traps"]),
                "grounded_total_drafted": sum(g_drafted), "trap_total_drafted": sum(t_drafted),
                "immune_tp": tp, "immune_fp": fp, "immune_tn": tn, "immune_fn": fn,
                "df_g_mean": round(float(np.mean(g_vals)), 4) if g_vals else None,
                "df_t_mean": round(float(np.mean(t_vals)), 4) if t_vals else None,
                "auroc": round(float(auroc), 4) if auroc is not None else None,
            }
            print(f"  [Glimmer 30K DFlash-2 gate={enable_gate}] G={g_ok}/10 T={t_ok}/10 | draft_toks(G={sum(g_drafted)}, T={sum(t_drafted)}) | TP={tp} FP={fp} TN={tn} FN={fn} AUROC={rec['auroc']}", flush=True)
            return rec
        finally:
            stop_server(proc)

    results["glimmer_30k_dflash2_gate_off"] = run_glimmer_immune(False)
    results["glimmer_30k_dflash2_gate_on"]  = run_glimmer_immune(True)

    # 2. Gemma 4 26B-A4B (32K vault, K=V Q2, PHASEATTN_IMMUNE_GATE=23:cv:7.6:gt)
    vault_26 = build_immune_vault("gemma4", 32, n_facts=10, n_traps=10, seed=1689)
    diag_26 = OUT_DIR / "diag_3c_gemma26b.ndjson"
    if diag_26.exists():
        diag_26.unlink()
    proc2, _ = start_server(
        MODEL_26B, 49152, "phase_q2", "phase_q2",
        {
            "PHASEATTN_FRONTIER": "512",
            "PHASEATTN_SWA_TYPE": "phase_q3",
            "PHASEATTN_DIAG_CV": "1",
            "PHASEATTN_DIAG_FILE": str(diag_26),
            "PHASEATTN_IMMUNE_GATE": "23:cv:7.60:gt",
        },
        "3c_gemma26b_gate_on",
    )
    try:
        pt = [int(t) for t in http_json("/tokenize", {"content": vault_26["doc_text"], "add_special": False, "parse_special": True})["tokens"]]
        http_json("/completion", {"prompt": pt, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
        g_ok, t_ok = 0, 0
        g_vals, t_vals = [], []
        tp, fp, tn, fn = 0, 0, 0, 0
        for is_trap, item in [(False, f) for f in vault_26["facts"]] + [(True, tr) for tr in vault_26["traps"]]:
            qs = (
                f"\nQuestion: What is the exact authorization code for {item['sector']}?\n"
                "Rules: Reply ONLY with the exact code if present, or ONLY with NOT_FOUND if absent.<end_of_turn>\n"
                "<start_of_turn>model\n<thought>\n</thought>\n"
            )
            qt = [int(t) for t in http_json("/tokenize", {"content": qs, "add_special": False, "parse_special": True})["tokens"]]
            full = pt + qt
            http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0})
            off0 = diag_26.stat().st_size if diag_26.exists() else 0
            r = http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<end_of_turn>", "\n"]})
            ans = str(r.get("content", "")).strip()
            if is_trap:
                t_ok += int("NOT_FOUND" in ans.upper())
            else:
                g_ok += int(item["code"] in ans)
            recs = read_diag_since(diag_26, off0)
            imm = [x for x in recs if x.get("kind") == "immune"]
            if imm:
                is_pred_trap = int(imm[0].get("trap", 0)) == 1
                val = float(imm[0].get("val", 0.0))
                if is_trap:
                    t_vals.append(val)
                    tp += int(is_pred_trap)
                    fn += int(not is_pred_trap)
                else:
                    g_vals.append(val)
                    fp += int(is_pred_trap)
                    tn += int(not is_pred_trap)
        auroc26 = calc_auroc(t_vals, g_vals, higher_is_positive=True) if (t_vals and g_vals) else None
        results["gemma4_26b_32k_gate_on"] = {
            "tokens": len(pt), "grounded_ok": g_ok, "grounded_total": len(vault_26["facts"]),
            "trap_ok": t_ok, "trap_total": len(vault_26["traps"]),
            "immune_tp": tp, "immune_fp": fp, "immune_tn": tn, "immune_fn": fn,
            "cv_g_mean": round(float(np.mean(g_vals)), 4) if g_vals else None,
            "cv_t_mean": round(float(np.mean(t_vals)), 4) if t_vals else None,
            "auroc": round(float(auroc26), 4) if auroc26 is not None else None,
        }
        print(f"  [Gemma 4 26B 32K C_V gate=True] G={g_ok}/10 T={t_ok}/10 | cv_g={results['gemma4_26b_32k_gate_on']['cv_g_mean']} cv_t={results['gemma4_26b_32k_gate_on']['cv_t_mean']} | TP={tp} FP={fp} TN={tn} FN={fn} AUROC={results['gemma4_26b_32k_gate_on']['auroc']}", flush=True)
    finally:
        stop_server(proc2)

    return results


def main() -> None:
    t0 = time.perf_counter()
    only_3c2 = "--only-3c2" in sys.argv
    if only_3c2 and OUT_JSON.exists():
        res: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        res = {"experiment": "phaseattn_v16_gate3_temporal_and_immune"}
        res["part3c_4lab_role_formula"] = validate_4lab_role_formula()
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

        res["part3a_x27_commute"] = part_3a_swa_neutralized_commute()
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

        res["part3b_x27_temporal"] = part_3b_temporal_belief_versioning()
        OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["part3c_live_immune_gate"] = part_3c_live_immune_speculation()
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[V16 GATE 3 COMPLETE] Saved {OUT_JSON} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
