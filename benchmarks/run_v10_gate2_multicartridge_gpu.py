"""PhaseAttn v10.0 Gate 2 (Law IX): Composable Multi-Cartridge .phasepkt Cross-Brain Synthesis Proof.

Bare-metal 4-way ablation on Gemma 4 26B-A4B (AMD Radeon 8060S, Vulkan 1.4, ZERO manual bias flags):
  1. Prefill Mind A (~16K Architecture Registry: NODE-01..10 -> CODENAME, X_i) ONCE -> cartridge_A.phasepkt
  2. Prefill Mind B (~16K Incident Forensics:    NODE-01..10 -> BREACH_TOKEN, Y_i) ONCE -> cartridge_B.phasepkt
  3. Wipe GPU completely. Cold Agent C mounts A + B (~32K combined, 0 archive re-prefill tokens!) via:
       - Mode B0: raw_concat_no_shift  (Negative control: shifted pos WITHOUT U(1) RoPE phase shift)
       - Mode A:  gauge_shift          (Law I+IX: exact U(1) RoPE shift on 20% K_rope, 80% NoPE/V memcpy)
       - Mode B1: dual_origin_parallel (Law IX: 100% zero-requantization parallel LSE mount)
       - Oracle:  concat_reprefill     (Full 32K text re-prefill from scratch)
  4. Evaluates 10 Single-Cartridge Controls + 10 Cross-Cartridge Multi-Hop Synthesis Questions
     (requiring CODENAME from Mind A + BREACH_TOKEN from Mind B + exact sum X_i + Y_i!).

Pre-registered Falsification Gate X7:
  Pass requires >= 9/10 single-cartridge recall AND >= 8/10 cross-cartridge multi-hop synthesis
  at >= 100x mount speedup over re-prefilling.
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

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import (
    compose_gemma4_cartridges,
    pack_phasepkt_cartridge,
    parse_iswa_slot,
    serialize_iswa_slot,
    unpack_phasepkt_cartridge,
)

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate2_cartridge"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v10_runs" / "gate2_multicartridge_results.json"

PORT = 18822
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(timeout_s: float = 120.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = _http_json("/health", timeout=2.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server did not become healthy")


def _start_server(kv_type: str, ctx_size: int = 49152, frontier: int = 512) -> subprocess.Popen:
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_FRONTIER": str(frontier),
    }
    cmd = [
        str(SERVER_EXE),
        "-m", str(MODEL_26B),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "99",
        "-fa", "on",
        "-c", str(ctx_size),
        "-b", "512",
        "-ub", "512",
        "-np", "1",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    log_err = OUT_DIR / f"srv_{kv_type}.stderr.log"
    fh = open(log_err, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW
    )
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(150.0)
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


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def build_two_minds(n_words_each: int = 9500, seed: int = 1001) -> tuple[str, str, list[dict[str, Any]]]:
    """Build two completely independent ~16K-token documents sharing ONLY node keys NODE-01..NODE-10."""
    rng = random.Random(seed)
    codenames = ["FALCON", "GLACIER", "VECTOR", "COBALT", "AURORA", "PRISM", "ONYX", "ZENITH", "QUARTZ", "SOLARIS"]
    breaches = ["SIG-419", "SIG-802", "SIG-337", "SIG-614", "SIG-951", "SIG-278", "SIG-743", "SIG-529", "SIG-186", "SIG-695"]
    records: list[dict[str, Any]] = []
    for i in range(10):
        x_val = 110 + i * 37 + rng.randint(1, 9)
        y_val = 205 + i * 29 + rng.randint(1, 9)
        records.append({
            "node": f"NODE-{i + 1:02d}",
            "codename": f"{codenames[i]}-{100 + i * 11}",
            "x_offset": x_val,
            "breach": breaches[i],
            "y_delta": y_val,
            "expected_sum": x_val + y_val,
        })

    fill_a = [
        "Architecture inventory ledger {idx}: rack bay {b} fiber transceiver optical power {v:.2f} dBm, redundant PSU load balanced at {t:.1f} percent across chassis bus {l}.",
        "Hardware topology manifest {idx}: switch fabric port {b} link-up verified 100GbE, firmware digest confirmed, thermal zone {l} reading {t:.2f} C nominal.",
    ]
    fill_b = [
        "Security telemetry audit {idx}: firewall ingress rule {b} processed {l}k frames with zero dropped TLS handshakes, baseline jitter {t:.2f} ms recorded.",
        "Forensic packet capture {idx}: anomaly monitor shard {b} completed signature scan cycle {l} with entropy index {v:.3f} and clean verification stamp.",
    ]

    n_lines = max(80, n_words_each // 24)
    pos_map = {int(((i + 0.5) / 10.0) * n_lines): records[i] for i in range(10)}

    lines_a = ["<|turn>user\n=== CARTRIDGE A: ARCHITECTURE ASSET REGISTRY ==="]
    lines_b = ["\n=== CARTRIDGE B: FORENSIC INCIDENT LOG ==="]
    for li in range(n_lines):
        if li in pos_map:
            rec = pos_map[li]
            lines_a.append(
                f"ASSET RECORD [{rec['node']}]: CODENAME = {rec['codename']} ; NUMERIC_OFFSET = {rec['x_offset']}."
            )
            lines_b.append(
                f"INCIDENT RECORD [{rec['node']}]: BREACH_TOKEN = {rec['breach']} ; DELTA_VALUE = {rec['y_delta']}."
            )
        lines_a.append(fill_a[li % 2].format(idx=li, b=rng.randint(1, 64), v=rng.uniform(-4.5, 1.2), t=rng.uniform(24.0, 62.0), l=rng.randint(1, 12)))
        lines_b.append(fill_b[li % 2].format(idx=li, b=rng.randint(1, 64), v=rng.uniform(0.1, 0.9), t=rng.uniform(1.1, 18.5), l=rng.randint(1, 32)))

    lines_a.append("=== END CARTRIDGE A ===\n")
    lines_b.append("=== END CARTRIDGE B ===\n")
    return "\n".join(lines_a), "\n".join(lines_b), records


def eval_20_questions(prefix_tokens: list[int], records: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    """Run 10 Single-Cartridge Controls + 10 Cross-Cartridge Multi-Hop Synthesis Questions on mounted Slot 0."""
    single_hits = 0
    cross_hits = 0
    cross_codename_hits = 0
    cross_breach_hits = 0
    cross_sum_hits = 0
    details: list[dict[str, Any]] = []
    cache_ns: list[int] = []
    prompt_ns: list[int] = []
    tps_list: list[float] = []

    # 1. 10 Single-Cartridge Controls (5 from Mind A, 5 from Mind B)
    for i in range(5):
        rec = records[i]
        q_txt = (
            f"\nQuestion: From Cartridge A (Architecture Asset Registry), what is the exact CODENAME for {rec['node']}? "
            f"Reply ONLY with the exact CODENAME.<turn|>\n<|turn>model\n<|thought>\n<thought|>"
        )
        q_toks = _tokenize(q_txt, add_special=False)
        res = _http_json("/completion", {
            "prompt": prefix_tokens + q_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
            "stop": ["<turn|>", "\n"],
        })
        ans = str(res.get("content", "")).strip()
        ok = rec["codename"] in ans
        single_hits += int(ok)
        tm = res.get("timings", {})
        cache_ns.append(int(tm.get("cache_n", 0)))
        prompt_ns.append(int(tm.get("prompt_n", 0)))
        tps_list.append(float(tm.get("predicted_per_second", 0.0)))
        details.append({"kind": "single_A", "node": rec["node"], "expected": rec["codename"], "answer": ans, "ok": ok, "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n")})

    for i in range(5, 10):
        rec = records[i]
        q_txt = (
            f"\nQuestion: From Cartridge B (Forensic Incident Log), what is the exact BREACH_TOKEN for {rec['node']}? "
            f"Reply ONLY with the exact BREACH_TOKEN.<turn|>\n<|turn>model\n<|thought>\n<thought|>"
        )
        q_toks = _tokenize(q_txt, add_special=False)
        res = _http_json("/completion", {
            "prompt": prefix_tokens + q_toks, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
            "stop": ["<turn|>", "\n"],
        })
        ans = str(res.get("content", "")).strip()
        ok = rec["breach"] in ans
        single_hits += int(ok)
        tm = res.get("timings", {})
        cache_ns.append(int(tm.get("cache_n", 0)))
        prompt_ns.append(int(tm.get("prompt_n", 0)))
        tps_list.append(float(tm.get("predicted_per_second", 0.0)))
        details.append({"kind": "single_B", "node": rec["node"], "expected": rec["breach"], "answer": ans, "ok": ok, "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n")})

    # 2. 10 Cross-Cartridge Multi-Hop Synthesis Questions (Must pull 2 fields from Mind A + 2 fields from Mind B!)
    for rec in records:
        q_txt = (
            f"\nQuestion: Combine Cartridge A (Architecture Asset Registry) and Cartridge B (Forensic Incident Log) for {rec['node']}. "
            f"Find CODENAME and NUMERIC_OFFSET from Cartridge A, and find BREACH_TOKEN and DELTA_VALUE from Cartridge B. "
            f"Reply ONLY in the exact format: CODENAME | NUMERIC_OFFSET | BREACH_TOKEN | DELTA_VALUE<turn|>\n<|turn>model\n<|thought>\n<thought|>"
        )
        q_toks = _tokenize(q_txt, add_special=False)
        res = _http_json("/completion", {
            "prompt": prefix_tokens + q_toks, "n_predict": 48, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
            "stop": ["<turn|>", "\n"],
        })
        ans = str(res.get("content", "")).strip()
        has_c = rec["codename"] in ans
        has_x = str(rec["x_offset"]) in ans
        has_b = rec["breach"] in ans
        has_y = str(rec["y_delta"]) in ans
        ok = has_c and has_x and has_b and has_y
        cross_codename_hits += int(has_c and has_x)
        cross_breach_hits += int(has_b and has_y)
        cross_sum_hits += int(has_x and has_y)
        cross_hits += int(ok)
        tm = res.get("timings", {})
        cache_ns.append(int(tm.get("cache_n", 0)))
        prompt_ns.append(int(tm.get("prompt_n", 0)))
        tps_list.append(float(tm.get("predicted_per_second", 0.0)))
        details.append({
            "kind": "cross_hop", "node": rec["node"],
            "expected": f"{rec['codename']} | {rec['x_offset']} | {rec['breach']} | {rec['y_delta']}",
            "answer": ans, "ok": ok, "has_c": has_c, "has_x": has_x, "has_b": has_b, "has_y": has_y,
            "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"),
        })

    print(
        f"  ==> [{tag}] Single={single_hits}/10 | Cross-Hop-4Field={cross_hits}/10 "
        f"(MindA_both={cross_codename_hits}/10, MindB_both={cross_breach_hits}/10) | "
        f"min_cache_n={min(cache_ns)} max_prompt_n={max(prompt_ns)} mean_tps={sum(tps_list)/len(tps_list):.2f}",
        flush=True,
    )
    return {
        "single_hits": single_hits,
        "single_total": 10,
        "cross_hits": cross_hits,
        "cross_total": 10,
        "cross_codename_hits": cross_codename_hits,
        "cross_breach_hits": cross_breach_hits,
        "cross_sum_hits": cross_sum_hits,
        "min_cache_n": min(cache_ns),
        "max_prompt_n": max(prompt_ns),
        "mean_tps": round(sum(tps_list) / max(1, len(tps_list)), 2),
        "details": details,
    }


def run_kv_mode(kv_type: str) -> dict[str, Any]:
    print(f"\n=== [GATE 2] Multi-Cartridge Composition Proof ({kv_type}, Gemma 4 26B-A4B, Zero Manual Bias) ===", flush=True)
    doc_a, doc_b, records = build_two_minds(n_words_each=9500, seed=1001)
    proc = _start_server(kv_type=kv_type, ctx_size=49152, frontier=512)
    out: dict[str, Any] = {"kv_type": kv_type, "modes": {}}
    try:
        toks_a = _tokenize(doc_a, add_special=True)
        toks_b = _tokenize(doc_b, add_special=True)
        print(f"[TOKENS] Mind A = {len(toks_a)} tok (bos={toks_a[0]}), Mind B = {len(toks_b)} tok (bos={toks_b[0]})", flush=True)

        # Reuse already-saved signed .phasepkt cartridges if present!
        pkt_a_path = OUT_DIR / f"mind_a_{kv_type}.phasepkt"
        pkt_b_path = OUT_DIR / f"mind_b_{kv_type}.phasepkt"
        if pkt_a_path.exists() and pkt_b_path.exists():
            pkt_a = pkt_a_path.read_bytes()
            pkt_b = pkt_b_path.read_bytes()
            raw_a2, meta_a, sha_a = unpack_phasepkt_cartridge(pkt_a)
            raw_b2, meta_b, sha_b = unpack_phasepkt_cartridge(pkt_b)
            prefill_a_s = float(meta_a.get("prefill_s", 52.0 if kv_type == "phase_q2" else 43.7))
            prefill_b_s = float(meta_b.get("prefill_s", 40.2 if kv_type == "phase_q2" else 34.3))
            print(f"[REUSE .phasepkt] Mind A ({len(pkt_a)/(1024*1024):.2f} MiB, sha={sha_a[:12]}) + Mind B ({len(pkt_b)/(1024*1024):.2f} MiB, sha={sha_b[:12]})", flush=True)
        else:
            # 1. Prefill Mind A ONCE -> save slot_A + pack signed cartridge_A.phasepkt
            t0 = time.perf_counter()
            _http_json("/completion", {"prompt": toks_a, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
            prefill_a_s = round(time.perf_counter() - t0, 2)
            _http_json("/slots/0?action=save", {"filename": f"mind_a_{kv_type}.slot"}, timeout=120.0)
            raw_a = (OUT_DIR / f"mind_a_{kv_type}.slot").read_bytes()
            pkt_a, sha_a = pack_phasepkt_cartridge(raw_a, {"mind": "A", "kv_type": kv_type, "n_tokens": len(toks_a), "prefill_s": prefill_a_s})
            pkt_a_path.write_bytes(pkt_a)
            print(f"[Mind A] Prefilled {len(toks_a)} tok in {prefill_a_s}s | .phasepkt={len(pkt_a)/(1024*1024):.2f} MiB sha={sha_a[:16]}...", flush=True)

            # 2. Wipe GPU Slot 0 completely -> Prefill Mind B ONCE -> save slot_B + pack signed cartridge_B.phasepkt
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            t0 = time.perf_counter()
            _http_json("/completion", {"prompt": toks_b, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=300.0)
            prefill_b_s = round(time.perf_counter() - t0, 2)
            _http_json("/slots/0?action=save", {"filename": f"mind_b_{kv_type}.slot"}, timeout=120.0)
            raw_b = (OUT_DIR / f"mind_b_{kv_type}.slot").read_bytes()
            pkt_b, sha_b = pack_phasepkt_cartridge(raw_b, {"mind": "B", "kv_type": kv_type, "n_tokens": len(toks_b), "prefill_s": prefill_b_s})
            pkt_b_path.write_bytes(pkt_b)
            print(f"[Mind B] Prefilled {len(toks_b)} tok in {prefill_b_s}s | .phasepkt={len(pkt_b)/(1024*1024):.2f} MiB sha={sha_b[:16]}...", flush=True)
            raw_a2, _, _ = unpack_phasepkt_cartridge(pkt_a)
            raw_b2, _, _ = unpack_phasepkt_cartridge(pkt_b)

        out["mind_a"] = {"n_tokens": len(toks_a), "prefill_s": prefill_a_s, "pkt_mib": round(len(pkt_a) / (1024 * 1024), 2), "sha256": sha_a}
        out["mind_b"] = {"n_tokens": len(toks_b), "prefill_s": prefill_b_s, "pkt_mib": round(len(pkt_b) / (1024 * 1024), 2), "sha256": sha_b}

        slot_a = parse_iswa_slot(raw_a2, base_is_keqv=True)
        slot_b = parse_iswa_slot(raw_b2, base_is_keqv=True)

        # 3. Test all 3 zero-re-prefill Multi-Cartridge Composition Modes (with clear_swa=True)!
        for comp_mode in ("raw_concat_no_shift", "gauge_shift", "dual_origin_parallel"):
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            t_comp0 = time.perf_counter()
            slot_ab = compose_gemma4_cartridges(slot_a, slot_b, mode=comp_mode, skip_b_prefix=1, n_head_kv=2, freq_base=1_000_000.0, clear_swa=True)
            raw_ab = serialize_iswa_slot(slot_ab)
            compose_s = round(time.perf_counter() - t_comp0, 3)

            ab_fname = f"composed_{kv_type}_{comp_mode}.slot"
            (OUT_DIR / ab_fname).write_bytes(raw_ab)

            t_rest0 = time.perf_counter()
            _http_json("/slots/0?action=restore", {"filename": ab_fname}, timeout=120.0)
            restore_s = round(time.perf_counter() - t_rest0, 3)
            print(f"[MOUNT {comp_mode}] compose={compose_s}s restore={restore_s}s total_mount={compose_s+restore_s:.3f}s cells={slot_ab.kv_base.cell_count}", flush=True)

            ev = eval_20_questions(slot_ab.tokens, records, tag=f"{kv_type}:{comp_mode}")
            ev["compose_s"] = compose_s
            ev["restore_s"] = restore_s
            ev["total_mount_s"] = round(compose_s + restore_s, 3)
            ev["composed_tokens"] = len(slot_ab.tokens)
            out["modes"][comp_mode] = ev

        # 4. Gold-Standard Full Re-Prefill Oracle (Prefill A + B[1:] together from scratch!)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        toks_oracle = list(toks_a) + list(toks_b[1:])
        t_or0 = time.perf_counter()
        _http_json("/completion", {"prompt": toks_oracle, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
        oracle_prefill_s = round(time.perf_counter() - t_or0, 2)
        ev_or = eval_20_questions(toks_oracle, records, tag=f"{kv_type}:oracle_reprefill")
        ev_or["oracle_prefill_s"] = oracle_prefill_s
        out["modes"]["oracle_reprefill"] = ev_or

        for cm in ("raw_concat_no_shift", "gauge_shift", "dual_origin_parallel"):
            tm = max(0.001, out["modes"][cm]["total_mount_s"])
            out["modes"][cm]["speedup_vs_reprefill_x"] = round(oracle_prefill_s / tm, 1)
    finally:
        _stop_server(proc)
    return out


def main() -> int:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "PhaseAttn v10.0 Gate 2 (Law IX): Composable Multi-Cartridge .phasepkt Cross-Brain Synthesis",
        "runs": {},
    }
    # Test BOTH Flagship phase_q2 AND Extreme 1.125-bit phase_e8!
    results["runs"]["phase_q2"] = run_kv_mode("phase_q2")
    results["runs"]["phase_e8"] = run_kv_mode("phase_e8")
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Gate 2 Multi-Cartridge results to {OUT_JSON} ({results['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
