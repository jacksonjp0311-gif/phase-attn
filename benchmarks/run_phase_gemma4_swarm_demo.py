r"""Portable 16K 10-Needle Zero-Re-Prefill .phasepkt Swarm Handoff Demo for PhaseGemma4-31B (Engine v7.0).

Demonstrates:
  1. Agent A prefills ~15,700 tokens of dense telemetry containing 10 buried CRITICAL-FACT needles
     under PhaseAttn v7.0 Breakthrough #6 (PHASEATTN_GEMMA4_KEQV=1) + SWA phase_q3 + FP16 Frontier.
  2. Saves Slot 0 and packs a zero-pickle SHA-256 verified .phasepkt binary.
  3. Verifies 1-bit tamper rejection via SHA-256, erases GPU Slot 0 completely, and deletes the raw slot.
  4. Agent B verifies & restores .phasepkt with Breakthrough #7 (Post-Restore Partial FP16 Frontier)
     active on token #1 and answers all 10 needles with 0 archive re-prefill tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
MAGIC = b"PHPKT6G4"


def build_16k_needle_doc() -> tuple[str, list[tuple[str, str]]]:
    facts = [
        ("REACTOR_ALPHA_CODE", "ZR-9142-KRYPTON"),
        ("TELEMETRY_BEACON_FREQ", "1428.75 MHz"),
        ("SUBMARINE_DEPTH_LIMIT", "4820 meters"),
        ("VAULT_CIPHER_KEY", "OBSIDIAN-7731-DELTA"),
        ("SATELLITE_ORBIT_INCL", "97.42 degrees"),
        ("TURBINE_PEAK_RPM", "18640 RPM"),
        ("CRYO_COOLANT_TEMP", "4.18 Kelvin"),
        ("BRIDGE_LOAD_RATING", "6420 metric tons"),
        ("OPTICAL_FIBER_LOSS", "0.174 dB/km"),
        ("DRONE_SWARM_QUORUM", "37 active nodes"),
    ]
    filler_para = (
        "Operational telemetry log entry: nominal bus voltage 28.4 V, thermal loop stability within "
        "0.02 C tolerance, redundant packet checksums verified across primary and secondary optical "
        "backplanes, scheduled housekeeping diagnostics completed with zero hardware interrupts. "
    )
    blocks = []
    n_blocks = 60
    needle_slots = {int((i + 0.5) * n_blocks / len(facts)): facts[i] for i in range(len(facts))}
    for i in range(n_blocks):
        blocks.append(f"[LOG-BLOCK-{i:04d}] " + (filler_para * 5))
        if i in needle_slots:
            k, v = needle_slots[i]
            blocks.append(f"[CRITICAL-FACT] {k} = {v}")
    return "\n".join(blocks), facts


def post_json(port: int, path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {path}: {body}") from exc


def wait_health(port: int, timeout_s: int = 120) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="PhaseGemma4-31B 16K .phasepkt Zero-Re-Prefill Swarm Demo")
    ap.add_argument("--server", required=True, help="Path to patched PhaseAttn v7 llama-server binary")
    ap.add_argument("--model", required=True, help="Path to PhaseGemma4-31B-Q4_K_M.gguf")
    ap.add_argument("--mode", choices=["q2", "e8"], default="q2", help="KV mode: q2 (flagship 2.02G) or e8 (extreme 1.17G)")
    ap.add_argument("--frontier", type=int, default=None, help="FP16 frontier window W (default: 512 for q2, 1024 for e8)")
    ap.add_argument("--port", type=int, default=18896)
    ap.add_argument("--workdir", default="./phasegemma4_swarm_work")
    args = ap.parse_args()

    kv_type = "phase_q2" if args.mode == "q2" else "phase_e8"
    frontier = args.frontier if args.frontier is not None else (512 if args.mode == "q2" else 1024)
    work = Path(args.workdir).resolve()
    slot_dir = work / "slot"
    slot_dir.mkdir(parents=True, exist_ok=True)
    raw_slot = slot_dir / "agent_a.slot"
    pkt_path = work / f"phasegemma4_31b_16k_{args.mode}.phasepkt"

    env = os.environ.copy()
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env["PHASEATTN_GEMMA4_KEQV"] = "1"
    env["PHASEATTN_SWA_TYPE"] = "phase_q3"
    env["PHASEATTN_FRONTIER"] = str(frontier)

    doc, facts = build_16k_needle_doc()
    prefix = (
        "<|turn>user\nRead the following archived telemetry log carefully and retain all CRITICAL-FACT entries.\n\n"
        + doc
        + "\n\nAcknowledge receipt.<turn|>\n<|turn>model\n<|thought>\n<thought|>Acknowledged.<turn|>\n"
    )
    q_list = "\n".join(f"{i+1}. {k}" for i, (k, _) in enumerate(facts))
    q_prompt = (
        prefix
        + f"<|turn>user\nList the exact values for all 10 CRITICAL-FACT keys below, one per line as KEY = VALUE:\n{q_list}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    )

    srv = subprocess.Popen(
        [
            args.server, "-m", args.model,
            "-c", "32768", "-b", "1024", "-ub", "512", "-fa", "on", "-ngl", "99",
            "-ctk", kv_type, "-ctv", kv_type, "--reasoning-budget", "0",
            "--host", "127.0.0.1", "--port", str(args.port), "-np", "1", "--no-webui",
            "--slot-save-path", str(slot_dir),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, creationflags=CREATE_NO_WINDOW,
    )
    try:
        if not wait_health(args.port, 120):
            raise RuntimeError("llama-server did not become healthy")

        t0 = time.perf_counter()
        r_a = post_json(args.port, "/completion", {
            "prompt": prefix, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
        }, timeout=600)
        prefill_s = round(time.perf_counter() - t0, 2)
        n_doc = int(r_a.get("tokens_evaluated", 0))
        print(f"[Agent A] Prefilled {n_doc} tokens in {prefill_s}s ({kv_type}, K=V fusion, W={frontier})")

        post_json(args.port, "/slots/0?action=save", {"filename": "agent_a.slot"}, timeout=120)
        raw_bytes = raw_slot.read_bytes()
        comp = zlib.compress(raw_bytes, level=3)
        digest = hashlib.sha256(comp).digest()
        meta = json.dumps({"model": "PhaseGemma4-31B", "mode": args.mode, "n_tokens": n_doc}).encode("utf-8")
        pkt_bytes = MAGIC + struct.pack("<II", len(meta), len(comp)) + digest + meta + comp
        pkt_path.write_bytes(pkt_bytes)
        print(f"[.phasepkt] Saved {pkt_path.name} ({len(pkt_bytes) / (1024*1024):.2f} MB) sha256={digest.hex()[:16]}...")

        # 1-bit tamper check
        tampered = bytearray(pkt_bytes)
        tampered[-17] ^= 0x01
        tm, tc = struct.unpack("<II", tampered[8:16])
        tamper_ok = hashlib.sha256(bytes(tampered[48 + tm:48 + tm + tc])).digest() != bytes(tampered[16:48])
        assert tamper_ok, "Tamper check failed!"

        # Erase GPU slot and delete raw file
        post_json(args.port, "/slots/0?action=erase", {}, timeout=60)
        raw_slot.unlink()

        # Agent B verifies, unpacks, and restores
        t_r = time.perf_counter()
        rb = pkt_path.read_bytes()
        assert rb[:8] == MAGIC
        m_len, c_len = struct.unpack("<II", rb[8:16])
        r_comp = rb[48 + m_len:48 + m_len + c_len]
        assert hashlib.sha256(r_comp).digest() == rb[16:48]
        raw_slot.write_bytes(zlib.decompress(r_comp))
        post_json(args.port, "/slots/0?action=restore", {"filename": "agent_a.slot"}, timeout=120)
        restore_s = round(time.perf_counter() - t_r, 2)

        t_q = time.perf_counter()
        r_b = post_json(args.port, "/completion", {
            "prompt": q_prompt, "n_predict": 320, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
        }, timeout=180)
        query_s = round(time.perf_counter() - t_q, 2)
        ans = r_b.get("content", "")
        timings = r_b.get("timings", {})
        hits = sum(1 for _, v in facts if v in ans)
        print(
            f"[Agent B] restore={restore_s}s query={query_s}s ({prefill_s / max(0.01, query_s):.2f}x faster) "
            f"cache_n={timings.get('cache_n')} prompt_n={timings.get('prompt_n')} recall={hits}/10 tamper_rejected={tamper_ok}"
        )
        print("\n--- Agent B Answer ---\n" + ans)
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
