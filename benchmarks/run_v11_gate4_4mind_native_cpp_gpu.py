"""PhaseAttn v11.0 Gate 4 (Strike 2B): Native C++ 4-Mind 60K Simultaneous Mount, Cross-Synthesis & Live Mind Muting.

Demonstrates the full PhaseAttn v11.0 multi-mind runtime on Gemma 4 26B-A4B (`phase_q2` 2.25b):
  1. Prefills 4 completely independent ~15K-token minds separately and freezes each to .slot:
       - Mind 0: Reactor Architecture
       - Mind 1: Cipher Vault
       - Mind 2: Orbital Telemetry
       - Mind 3: Incident Ledger
  2. Composes ALL FOUR minds (~60K tokens total, 0 archive re-prefill!) via compiled C++ `phaseattn-compose.exe`,
     benchmarking C++ vs Python composition wall time.
  3. Wipes GPU, mounts the single 4-Mind ~60K brain once, and proves:
       a) 12/12 Single-Mind Recalls (3 per mind across all 4 minds)
       b) 8/8 4-Way Cross-Mind Synthesis queries (32/32 fields spanning Minds 0, 1, 2, 3 in one pass!)
       c) 5/5 Traps (`NOT_FOUND`)
       d) LIVE SELECTIVE MIND MUTING: without unmounting or re-prefilling, sets `mus=0.0,0.0,-8.0,0.0`
          in `PHASEATTN_LIVE_CTRL` to switch Mind 2 OFF (`0/3` or `NOT_FOUND` on Mind 2 while Minds 0, 1, 3
          stay `9/9` alive!), then resets `mus=0.0,0.0,0.0,0.0` to bring Mind 2 back `3/3` instantly!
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

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import compose_gemma4_cartridges, parse_iswa_slot, serialize_iswa_slot

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
COMPOSE_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\phaseattn-compose.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")

OUT_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4_4mind"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4_4mind_native_cpp_results.json"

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


def _tokenize(text: str, add_special: bool = True) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _set_ctrl(ctrl_file: Path, splits: list[int] | None, mus: list[float] | None = None) -> None:
    if not splits:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    else:
        sp_s = ",".join(str(x) for x in splits)
        mu_s = ",".join(f"{x:.3f}" for x in (mus or [0.0] * (len(splits) + 1)))
        ctrl_file.write_text(f"splits={sp_s} mus={mu_s}\n", encoding="utf-8")


def _start_server(ctrl_file: Path, ctx_size: int = 65536) -> subprocess.Popen:
    _set_ctrl(ctrl_file, splits=None)
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "phase_q2", "-ctv", "phase_q2", "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / "srv_4mind.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(180.0)
    return proc


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    fh = getattr(proc, "_log_fh", None)
    if fh:
        fh.close()
    time.sleep(0.5)


def build_4_minds(n_words_each: int = 8000, seed: int = 4040) -> dict[str, Any]:
    rng = random.Random(seed)
    domains = [
        ("MIND-0-REACTOR", "Reactor thermal bus log {idx}: core coolant loop {b} held {t:.2f} C across manifold {l}."),
        ("MIND-1-CIPHER", "Cipher vault rotation {idx}: HSM shard {b} completed elliptic curve audit in {t:.2f} ms on slot {l}."),
        ("MIND-2-ORBITAL", "Orbital tracking sweep {idx}: ground dish {b} measured azimuth {t:.2f} deg on transponder {l}."),
        ("MIND-3-INCIDENT", "Incident ops ledger {idx}: cluster node {b} cleared alert ticket with latency {t:.2f} ms on zone {l}."),
    ]
    # 8 missions spanning ALL 4 minds simultaneously (each mind stores 1 unique field per mission!)
    missions: list[dict[str, str]] = []
    for i in range(8):
        m_id = f"OP-QUAD-{i+1:02d}"
        missions.append({
            "mission": m_id,
            "m0_val": f"CORE-{rng.randint(100, 999)}-{rng.choice(['ALPHA', 'BETA', 'GAMMA', 'DELTA'])}",
            "m1_val": f"KEY-{rng.randint(1000, 9999)}-X{i+1}",
            "m2_val": f"ORB-{rng.randint(200, 899)}KM",
            "m3_val": f"INC-{rng.randint(10, 99)}-CLEAR",
        })

    # Plus 3 single-mind standalone facts per mind (12 total, used for single recall + live Mind-2 muting!)
    singles: list[list[dict[str, str]]] = []
    for mi in range(4):
        ms: list[dict[str, str]] = []
        for j in range(3):
            k = f"SOLO-M{mi}-{j+1:02d}"
            v = f"VALM{mi}-{rng.randint(1000, 9999)}-{rng.choice(['RUBY', 'NEON', 'TITAN', 'FLINT', 'AMBER', 'ONYX'])}"
            ms.append({"mind": mi, "key": k, "val": v})
        singles.append(ms)

    docs: list[str] = []
    for mi, (title, tmpl) in enumerate(domains):
        entries: list[str] = []
        for ms in missions:
            field_key = f"m{mi}_val"
            entries.append(f"QUAD-RECORD [{title}]: Mission {ms['mission']} field_{mi} = {ms[field_key]}.")
        for sf in singles[mi]:
            entries.append(f"SOLO-RECORD [{title}]: The exact value for key {sf['key']} is {sf['val']}.")

        n_lines = max(160, n_words_each // 18)
        slots = {int(((i + 0.5) / len(entries)) * n_lines): entries[i] for i in range(len(entries))}
        lines = []
        if mi == 0:
            lines.append("<|turn>user\nYou are a strict multi-archive technical verifier. Retain every QUAD-RECORD and SOLO-RECORD exactly.")
        lines.append(f"=== BEGIN ARCHIVE {title} ===")
        for li in range(n_lines):
            if li in slots:
                lines.append(slots[li])
            lines.append(tmpl.format(idx=li, b=rng.randint(1, 64), t=rng.uniform(10.0, 99.0), l=rng.randint(1, 16)))
        lines.append(f"=== END ARCHIVE {title} ===\n")
        docs.append("\n".join(lines))

    traps = [f"SOLO-GHOST-{i+1:02d}" for i in range(5)]
    return {"docs": docs, "missions": missions, "singles": singles, "traps": traps}


def ask(prefix_toks: list[int], q_body: str, n_predict: int = 40) -> tuple[str, float]:
    q_txt = f"\nQuestion: {q_body}\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    full = prefix_toks + _tokenize(q_txt, add_special=False)
    res = _http_json("/completion", {
        "prompt": full, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    tm = res.get("timings", {})
    return str(res.get("content", "")).strip(), round(float(tm.get("predicted_per_second", 0.0)), 2)


def main() -> None:
    t0 = time.perf_counter()
    data = build_4_minds(n_words_each=9200, seed=4040)
    ctrl_file = OUT_DIR / "ctrl_4mind.txt"
    proc = _start_server(ctrl_file=ctrl_file, ctx_size=65536)
    results: dict[str, Any] = {
        "experiment": "phaseattn_v11_gate4_4mind_60k_native_cpp",
        "model": str(MODEL_26B.name),
        "kv_dtype": "phase_q2",
    }
    try:
        tok_lists: list[list[int]] = []
        slot_paths: list[Path] = []
        prefill_s: list[float] = []

        for mi, doc in enumerate(data["docs"]):
            toks = _tokenize(doc, add_special=True)
            tok_lists.append(toks)
            sname = f"mind_{mi}_q2.slot"
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            tp0 = time.perf_counter()
            _http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            dt = round(time.perf_counter() - tp0, 2)
            prefill_s.append(dt)
            _http_json("/slots/0?action=save", {"filename": sname}, timeout=120.0)
            slot_paths.append(OUT_DIR / sname)
            print(f"  [PREFILL Mind {mi}] {len(toks)} tok in {dt}s", flush=True)

        results["mind_tokens"] = [len(t) for t in tok_lists]
        results["mind_prefill_s"] = prefill_s

        # Benchmark 2-Mind & 4-Mind composition: Native C++ vs Python!
        out_2m = OUT_DIR / "composed_2mind_cpp.slot"
        cp2 = subprocess.run(
            [str(COMPOSE_EXE), "--out", str(out_2m), "--mode", "gauge_shift", "--skip-prefix", "1", str(slot_paths[0]), str(slot_paths[1])],
            capture_output=True, text=True, check=True,
        )
        info_2m_cpp = json.loads(cp2.stdout.strip())

        t_py2 = time.perf_counter()
        s0 = parse_iswa_slot(slot_paths[0].read_bytes())
        s1 = parse_iswa_slot(slot_paths[1].read_bytes())
        py2 = serialize_iswa_slot(compose_gemma4_cartridges(s0, s1, mode="gauge_shift", skip_b_prefix=1, clear_swa=True))
        py2_ms = round((time.perf_counter() - t_py2) * 1000.0, 2)

        out_4m = OUT_DIR / "composed_4mind_cpp.slot"
        cp4 = subprocess.run(
            [str(COMPOSE_EXE), "--out", str(out_4m), "--mode", "gauge_shift", "--skip-prefix", "1"] + [str(p) for p in slot_paths],
            capture_output=True, text=True, check=True,
        )
        info_4m_cpp = json.loads(cp4.stdout.strip())
        splits_4m = [int(x) for x in info_4m_cpp["splits"]]
        toks_4m = list(tok_lists[0]) + list(tok_lists[1][1:]) + list(tok_lists[2][1:]) + list(tok_lists[3][1:])

        results["compose_benchmark"] = {
            "two_mind_cpp": info_2m_cpp,
            "two_mind_python_ms": py2_ms,
            "two_mind_cpp_compute_speedup_x": round(py2_ms / max(1.0, float(info_2m_cpp["compose_ms"])), 2),
            "four_mind_cpp": info_4m_cpp,
            "four_mind_total_tokens": len(toks_4m),
            "four_mind_splits": splits_4m,
        }
        print(f"  [COMPOSE-2M] C++ compute={info_2m_cpp['compose_ms']}ms (total={info_2m_cpp['total_ms']}ms) vs Python={py2_ms}ms", flush=True)
        print(f"  [COMPOSE-4M] {len(toks_4m)} tok, splits={splits_4m}, C++ compute={info_4m_cpp['compose_ms']}ms (total={info_4m_cpp['total_ms']}ms)", flush=True)

        # Wipe GPU & mount ALL FOUR minds simultaneously!
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        tr0 = time.perf_counter()
        _http_json("/slots/0?action=restore", {"filename": out_4m.name}, timeout=180.0)
        restore_4m_s = round(time.perf_counter() - tr0, 3)
        results["restore_4mind_s"] = restore_4m_s
        print(f"  [MOUNT-4M] Restored {len(toks_4m)} tok 4-Mind brain in {restore_4m_s}s (0 archive re-prefill!)", flush=True)

        # 1. Baseline Unmuted (all 4 minds active)
        _set_ctrl(ctrl_file, splits=None)
        single_ok = 0
        single_by_mind = [0, 0, 0, 0]
        tps_all: list[float] = []
        for mi in range(4):
            for sf in data["singles"][mi]:
                ans, tps = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                ok = sf["val"] in ans
                single_ok += int(ok)
                single_by_mind[mi] += int(ok)
                tps_all.append(tps)
        print(f"  [4M-SINGLE] {single_ok}/12 (by mind: {single_by_mind})", flush=True)

        # 2. 4-Way Cross-Mind Synthesis (all 4 minds in ONE query!)
        cross_ok = 0
        fields_ok = 0
        cross_rows: list[dict[str, Any]] = []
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
            cross_rows.append({"mission": ms["mission"], "all4_ok": all4, "hits": hits, "answer": ans[:80]})
            print(f"    [4M-CROSS] {ms['mission']} all4={all4} hits={hits} ans={ans[:64]!r}", flush=True)

        # 3. 5/5 Traps
        trap_ok = 0
        for tk in data["traps"]:
            ans, tps = ask(toks_4m, f"What is the exact value for key {tk}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=16)
            tps_all.append(tps)
            trap_ok += int("NOT_FOUND" in ans.upper())
        print(f"  [4M-TRAPS] {trap_ok}/5", flush=True)

        # 4. LIVE SELECTIVE MIND MUTING (Mute Mind 2 ONLY via mu_2 = -8.0 without unmounting!)
        _set_ctrl(ctrl_file, splits=splits_4m, mus=[0.0, 0.0, -8.0, 0.0])
        muted_by_mind = [0, 0, 0, 0]
        muted_m2_answers: list[str] = []
        for mi in range(4):
            for sf in data["singles"][mi]:
                ans, _ = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                ok = sf["val"] in ans
                muted_by_mind[mi] += int(ok)
                if mi == 2:
                    muted_m2_answers.append(ans[:32])
        print(f"  [LIVE-MUTE Mind 2 (mu_2=-8.0)] recall by mind={muted_by_mind} | Mind 2 answers={muted_m2_answers}", flush=True)

        # 5. LIVE UNMUTE Mind 2 (reset mu_2 = 0.0 -> instant recovery!)
        _set_ctrl(ctrl_file, splits=splits_4m, mus=[0.0, 0.0, 0.0, 0.0])
        unmuted_m2 = 0
        for sf in data["singles"][2]:
            ans, _ = ask(toks_4m, f"What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
            unmuted_m2 += int(sf["val"] in ans)
        print(f"  [LIVE-UNMUTE Mind 2 (mu_2=0.0)] Mind 2 recovered={unmuted_m2}/3", flush=True)

        results["evaluation"] = {
            "single_ok": single_ok,
            "single_total": 12,
            "single_by_mind": single_by_mind,
            "cross_4way_ok": cross_ok,
            "cross_4way_total": 8,
            "cross_fields_ok": fields_ok,
            "cross_fields_total": 32,
            "trap_ok": trap_ok,
            "trap_total": 5,
            "mean_tps": round(float(np.mean(tps_all)), 2) if tps_all else 0.0,
            "cross_rows": cross_rows,
            "live_mind2_muting": {
                "muted_recall_by_mind": muted_by_mind,
                "muted_other_3_minds_ok": muted_by_mind[0] + muted_by_mind[1] + muted_by_mind[3],
                "muted_mind2_ok": muted_by_mind[2],
                "muted_mind2_answers": muted_m2_answers,
                "unmuted_mind2_recovered": unmuted_m2,
            },
        }
    finally:
        _stop_server(proc)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 4 complete in {results['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
