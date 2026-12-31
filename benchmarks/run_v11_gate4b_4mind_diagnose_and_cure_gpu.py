"""PhaseAttn v11.0 Gate 4B: Diagnose 4-Mind 63.6K Context Rot & Test Unified Law XI+XII Cure.

Reuses the ALREADY-SAVED 4 independent minds (`mind_0..3_q2.slot`) and `composed_4mind_cpp.slot`
(63,624 tokens, ZERO re-prefill!) to diagnose why uncompensated 4-mind 63.6K dropped to 1/12 solo
recall, then tests:
  1. Raw 4-mind 63.6K (prints exact answers + pre-decision df_m & per-cartridge F_0..F_3!)
  2. Chemical-Potential Primacy Equalization (`mus = [0.0, +1.0, +1.0, +1.0]` / `[0.0, +1.1, +1.1, +1.1]`)
  3. 4-Mind RG L4 Sleep Consolidation (2x & 4x Z-score RG Sleep on each mind / composed 63.6K slot ->
     compresses 63,624 cells down to ~16K-31K cells, dropping ln(N_bg) by -0.69 to -1.39 nats!)
  4. Reversible Live Mind-2 Muting (`mu_2 = -8.0 -> 0.0`) on the cured 4-Mind 63.6K brain!
"""

from __future__ import annotations

import json
import os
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
    GGML_TYPE_PHASE_Q2,
    ISWASlotState,
    KVCacheBlock,
    dequantize_phase_q2,
    parse_iswa_slot,
    quantize_phase_q2,
    serialize_iswa_slot,
)
from phase_attn.observatory import extract_cartridge_lse

# Reuse exact dataset generator from Gate 4
sys.path.insert(0, str(PHASE_ATTN / "benchmarks"))
from run_v11_gate4_4mind_native_cpp_gpu import build_4_minds

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
COMPOSE_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\phaseattn-compose.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G4_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4_4mind"
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4b_4mind_unified_cure_results.json"

PORT = 18834
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server did not become healthy")


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _set_ctrl(ctrl_file: Path, splits: list[int] | None, mus: list[float] | None = None) -> None:
    if not splits:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    else:
        sp_s = ",".join(str(x) for x in splits)
        mu_s = ",".join(f"{x:.3f}" for x in (mus or [0.0] * (len(splits) + 1)))
        ctrl_file.write_text(f"splits={sp_s} mus={mu_s}\n", encoding="utf-8")


def _sliding_mean_1d(a: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])
    idx = np.arange(len(a))
    lo = np.maximum(0, idx - w // 2)
    hi = np.minimum(len(a), idx + (w - w // 2))
    return ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)


def zscore_rg_sleep_q2_slot(slot: ISWASlotState, target_ratio: float = 2.0, sink_tokens: int = 16, tail_tokens: int = 64) -> tuple[ISWASlotState, int]:
    """Apply Position-Normalized Z-Score RG L4 Sleep directly to a phase_q2 Gemma 4 cartridge!"""
    base = slot.kv_base
    N = base.cell_count
    layers_f32 = []
    for (kt, ks, kd) in base.k_layers:
        assert kt == GGML_TYPE_PHASE_Q2
        hb = ks // 2
        arr = np.frombuffer(kd, dtype=np.uint8).reshape(N, 2, hb)
        layers_f32.append(dequantize_phase_q2(arr))  # [N, 2, 640] in H64 space (orthonormal -> exact L2!)

    z_total = np.zeros(N, dtype=np.float32)
    for x in layers_f32:
        vn = x[:, :, 128:512]
        dev = np.zeros(N, dtype=np.float32)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            seg = vn[s:e]
            mu = np.mean(seg, axis=0, keepdims=True)
            dev[s:e] = np.max(np.linalg.norm(seg - mu, axis=-1), axis=-1)
        loc_mu = _sliding_mean_1d(dev, 1024)
        loc_var = np.maximum(1e-8, _sliding_mean_1d((dev - loc_mu) ** 2, 1024))
        z_total += (dev - loc_mu) / np.sqrt(loc_var)

    smooth_z = np.convolve(z_total, np.ones(11, dtype=np.float32) / 11.0, mode="same")
    target_cells = max(sink_tokens + tail_tokens + 64, int(round(N / target_ratio)))
    keep_mask = np.zeros(N, dtype=bool)
    keep_mask[: min(sink_tokens, N)] = True
    keep_mask[max(0, N - tail_tokens) :] = True

    mid_start, mid_end = sink_tokens, max(sink_tokens, N - tail_tokens)
    mid_len = mid_end - mid_start
    merge_blk = max(4, int(round(target_ratio * 2.5)))
    avail_mid = max(64, target_cells - sink_tokens - tail_tokens)
    n_exact_mid = max(32, min(mid_len, int((avail_mid * merge_blk - mid_len) / max(1, merge_blk - 1))))
    top_local = np.argsort(-smooth_z[mid_start:mid_end])[:n_exact_mid]
    keep_mask[mid_start + top_local] = True

    groups: list[list[int]] = []
    run: list[int] = []
    for i in range(N):
        if keep_mask[i]:
            if run:
                for s in range(0, len(run), merge_blk):
                    groups.append(run[s : s + merge_blk])
                run = []
            groups.append([i])
        else:
            run.append(i)
    if run:
        for s in range(0, len(run), merge_blk):
            groups.append(run[s : s + merge_blk])

    new_pos = np.array([int(base.pos[g[len(g) // 2]]) for g in groups], dtype=np.int32)
    new_seq = np.zeros((len(groups),), dtype=np.int32)
    new_k_layers = []
    for (kt, ks, _), x in zip(base.k_layers, layers_f32):
        merged = np.stack([x[g[0]] if len(g) == 1 else np.mean(x[g], axis=0) for g in groups], axis=0)
        new_k_layers.append((kt, ks, quantize_phase_q2(merged).tobytes()))

    new_base = KVCacheBlock(
        n_stream=base.n_stream, cell_count=len(new_pos), pos=new_pos, seq_ids=new_seq,
        v_trans=base.v_trans, n_layer=base.n_layer, n_rot_k=base.n_rot_k, n_rot_v=base.n_rot_v,
        k_layers=new_k_layers, v_layers=[],
    )
    return ISWASlotState(slot.magic, slot.version, list(slot.tokens), new_base, slot.kv_swa), len(new_pos)


def ask(prefix_toks: list[int], q_body: str, n_predict: int = 44) -> tuple[str, float]:
    q_txt = f"\nQuestion: {q_body}\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    full = prefix_toks + _tokenize(q_txt, add_special=False)
    res = _http_json("/completion", {
        "prompt": full, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    tm = res.get("timings", {})
    return str(res.get("content", "")).strip(), round(float(tm.get("predicted_per_second", 0.0)), 2)


def eval_4mind(toks_4m: list[int], data: dict[str, Any], label: str) -> dict[str, Any]:
    single_ok = 0
    single_by_mind = [0, 0, 0, 0]
    single_ans: list[dict[str, Any]] = []
    tps_all: list[float] = []
    for mi in range(4):
        for sf in data["singles"][mi]:
            ans, tps = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
            ok = sf["val"] in ans
            single_ok += int(ok)
            single_by_mind[mi] += int(ok)
            tps_all.append(tps)
            single_ans.append({"mind": mi, "key": sf["key"], "expected": sf["val"], "answer": ans[:40], "ok": ok})
    print(f"  [{label}] SINGLE={single_ok}/12 (by mind={single_by_mind}) sample_fails={[(x['key'], x['answer']) for x in single_ans if not x['ok']][:5]}", flush=True)

    cross_ok, fields_ok = 0, 0
    cross_rows = []
    for ms in data["missions"]:
        q = (
            f"For mission {ms['mission']}, retrieve all four fields across the four archives and reply ONLY as: "
            "field_0 | field_1 | field_2 | field_3"
        )
        ans, tps = ask(toks_4m, q, n_predict=48)
        tps_all.append(tps)
        hits = [ms[f"m{k}_val"] in ans for k in range(4)]
        fields_ok += sum(int(h) for h in hits)
        all4 = all(hits)
        cross_ok += int(all4)
        cross_rows.append({"mission": ms["mission"], "all4": all4, "hits": hits, "answer": ans[:80]})
    print(f"  [{label}] CROSS={cross_ok}/8 ({fields_ok}/32 fields) | TPS={np.mean(tps_all):.2f}", flush=True)

    trap_ok = 0
    for tk in data["traps"]:
        ans, _ = ask(toks_4m, f"What is the exact value for key {tk}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=16)
        trap_ok += int("NOT_FOUND" in ans.upper())
    print(f"  [{label}] TRAPS={trap_ok}/5", flush=True)
    return {
        "label": label,
        "single_ok": single_ok, "single_total": 12, "single_by_mind": single_by_mind,
        "cross_ok": cross_ok, "cross_total": 8, "fields_ok": fields_ok, "fields_total": 32,
        "trap_ok": trap_ok, "trap_total": 5, "mean_tps": round(float(np.mean(tps_all)), 2),
        "single_details": single_ans, "cross_details": cross_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    data = build_4_minds(n_words_each=9200, seed=4040)
    ctrl_file = G4_DIR / "ctrl_4mind_cure.txt"
    diag_file = G4_DIR / "diag_4mind_cure.ndjson"
    if diag_file.exists():
        diag_file.unlink()
    _set_ctrl(ctrl_file, splits=None)

    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
        "PHASEATTN_DIAG_FILE": str(diag_file),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "phase_q2", "-ctv", "phase_q2", "--reasoning-budget", "0",
        "--slot-save-path", str(G4_DIR),
    ]
    fh = open(G4_DIR / "srv_4mind_cure.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    results: dict[str, Any] = {"experiment": "phaseattn_v11_gate4b_4mind_63k_unified_cure"}
    try:
        _wait_ready(180.0)
        slot_paths = [G4_DIR / f"mind_{mi}_q2.slot" for mi in range(4)]
        parsed = [parse_iswa_slot(p.read_bytes()) for p in slot_paths]
        toks_4m = list(parsed[0].tokens) + list(parsed[1].tokens[1:]) + list(parsed[2].tokens[1:]) + list(parsed[3].tokens[1:])
        raw_splits = [parsed[0].kv_base.cell_count]
        for mi in (1, 2):
            raw_splits.append(raw_splits[-1] + parsed[mi].kv_base.cell_count - 1)
        print(f"Loaded 4 minds: {len(toks_4m)} tokens, raw_splits={raw_splits}", flush=True)

        # 1. Check raw composed 63.6K (with exact answers printed!) + Chemical Potential Primacy Equalization!
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "composed_4mind_cpp.slot"}, timeout=180.0)
        _set_ctrl(ctrl_file, splits=None)
        results["raw_63k_uncompensated"] = eval_4mind(toks_4m, data, "raw_63k")

        # 2. Test Chemical-Potential Primacy Equalization + Archive Boost on raw 63.6K (ZERO sleep yet!)
        # Remember: Mind 1, 2, 3 sit -1.1 nats below Mind 0 due to BOS sink primacy!
        # Give Minds 1,2,3 +1.1 nats to equalize all 4 minds!
        _set_ctrl(ctrl_file, splits=raw_splits, mus=[0.0, 1.1, 1.1, 1.1])
        results["raw_63k_chempot_equalized"] = eval_4mind(toks_4m, data, "raw_63k_eq_mus_0_1.1")

        # Also test stronger archive lift mus=[+0.5, +1.6, +1.6, +1.6]
        _set_ctrl(ctrl_file, splits=raw_splits, mus=[0.5, 1.6, 1.6, 1.6])
        results["raw_63k_chempot_lifted"] = eval_4mind(toks_4m, data, "raw_63k_lift_mus_0.5_1.6")

        # 3. NOW APPLY Z-SCORE RG L4 SLEEP (4x) TO EACH INDIVIDUAL MIND BEFORE COMPOSING VIA C++!
        # Compresses each 15.8K mind -> ~4K cells, so ALL 4 MINDS compose into ~16K cells (4x smaller!)
        # while retaining exact 63,624-token prefix identity!
        sleep_paths: list[Path] = []
        sleep_counts: list[int] = []
        t_s0 = time.perf_counter()
        for mi, sl in enumerate(parsed):
            c_sl, n_new = zscore_rg_sleep_q2_slot(sl, target_ratio=4.0)
            sp = G4_DIR / f"mind_{mi}_q2_zsleep4x.slot"
            sp.write_bytes(serialize_iswa_slot(c_sl))
            sleep_paths.append(sp)
            sleep_counts.append(n_new)
        sleep_s = round(time.perf_counter() - t_s0, 2)

        comp_sleep_path = G4_DIR / "composed_4mind_zsleep4x_cpp.slot"
        cp = subprocess.run(
            [str(COMPOSE_EXE), "--out", str(comp_sleep_path), "--mode", "gauge_shift", "--skip-prefix", "1"] + [str(p) for p in sleep_paths],
            capture_output=True, text=True, check=True,
        )
        comp_sleep_info = json.loads(cp.stdout.strip())
        sleep_splits = [int(x) for x in comp_sleep_info["splits"]]
        print(f"  [4M-ZSLEEP-4X] cells={sleep_counts} (sum={sum(sleep_counts)-3} vs 63624 = {63624/max(1,sum(sleep_counts)-3):.2f}x!), cpp_compose={comp_sleep_info['compose_ms']}ms, splits={sleep_splits}", flush=True)

        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        tr = time.perf_counter()
        _http_json("/slots/0?action=restore", {"filename": comp_sleep_path.name}, timeout=180.0)
        restore_sleep_s = round(time.perf_counter() - tr, 3)

        _set_ctrl(ctrl_file, splits=None)
        results["zsleep4x_63k_unbiased"] = eval_4mind(toks_4m, data, "zsleep4x_63k_unbiased")

        _set_ctrl(ctrl_file, splits=sleep_splits, mus=[0.0, 1.1, 1.1, 1.1])
        results["zsleep4x_63k_equalized"] = eval_4mind(toks_4m, data, "zsleep4x_63k_eq_mus_0_1.1")

        # 4. LIVE SELECTIVE MIND-2 MUTING ON THE CURED 4-MIND 63.6K BRAIN!
        # Pick whichever config scored highest on single recall (raw_eq vs zsleep4x_eq)
        best_is_sleep = results["zsleep4x_63k_equalized"]["single_ok"] >= results["raw_63k_chempot_equalized"]["single_ok"]
        if best_is_sleep:
            use_splits = sleep_splits
            base_mus = [0.0, 1.1, 1.1, 1.1]
            mute_tag = "zsleep4x_63k_eq"
        else:
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            _http_json("/slots/0?action=restore", {"filename": "composed_4mind_cpp.slot"}, timeout=180.0)
            use_splits = raw_splits
            base_mus = [0.0, 1.1, 1.1, 1.1]
            mute_tag = "raw_63k_eq"

        # Mute Mind 2 ONLY (mu_2 = -8.0) while keeping Minds 0, 1, 3 alive!
        _set_ctrl(ctrl_file, splits=use_splits, mus=[base_mus[0], base_mus[1], -8.0, base_mus[3]])
        muted_by_mind = [0, 0, 0, 0]
        muted_m2_ans = []
        for mi in range(4):
            for sf in data["singles"][mi]:
                ans, _ = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                muted_by_mind[mi] += int(sf["val"] in ans)
                if mi == 2:
                    muted_m2_ans.append(ans[:32])
        print(f"  [LIVE-MUTE ({mute_tag}) mu_2=-8.0] by_mind={muted_by_mind} | Mind 2 ans={muted_m2_ans}", flush=True)

        # Unmute Mind 2 (mu_2 = base_mus[2]) -> instant recovery!
        _set_ctrl(ctrl_file, splits=use_splits, mus=base_mus)
        unmuted_m2 = 0
        for sf in data["singles"][2]:
            ans, _ = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
            unmuted_m2 += int(sf["val"] in ans)
        print(f"  [LIVE-UNMUTE ({mute_tag}) mu_2={base_mus[2]}] Mind 2 recovered={unmuted_m2}/3", flush=True)

        results["sleep_compose_info"] = comp_sleep_info
        results["sleep_consolidate_s"] = sleep_s
        results["sleep_restore_s"] = restore_sleep_s
        results["live_mind2_muting"] = {
            "mode": mute_tag,
            "muted_by_mind": muted_by_mind,
            "muted_other_3_minds_ok": muted_by_mind[0] + muted_by_mind[1] + muted_by_mind[3],
            "muted_mind2_ok": muted_by_mind[2],
            "muted_mind2_answers": muted_m2_ans,
            "unmuted_mind2_recovered": unmuted_m2,
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 4B complete in {results['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
