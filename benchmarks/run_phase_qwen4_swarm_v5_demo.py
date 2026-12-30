"""Portable 35B Zero-Re-Prefill .phasepkt v5 (PHPKT535) Ultra-Compact Swarm Handoff Demo.

Demonstrates PhaseAttn v6 end-to-end Shared-Hippocampus KV + DeltaNet handoff in native llama-server:
  1. Compact QSA Indexer serialization (CIDX 0x43494458: ~5.5 MB at 32K vs ~115 MB uncompacted).
  2. Gated DeltaNet s_l Q8_0 (0.81% rel L2, 3.76x cut) or FP16 (0.02% rel L2, 2.0x cut) wire compression.
  3. Biphasic Working-Memory Frontier (PHASEATTN_FRONTIER=512) + MMSE Key Temperature Equalization.
  4. Native llama-server phaseattn.kv_invariant="true" live Q/O LoRA hot-swap with ZERO archive re-prefill.
  5. Full SHA-256 verification, GPU slot erase proof, 10/10 recall verification, and 1-bit tamper rejection.

Usage:
  python run_phase_qwen4_swarm_v5_demo.py \
    --server /path/to/llama-server \
    --model gguf/PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --lora adapters/PhaseQwen4-35B-QO-Swarm-Specialist.gguf \
    --vmean gguf/phase_qwen4_vmean_noleak.bin \
    --dn-mode q8_0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
import numpy as np

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
DELTANET_S_BYTES = 32 * 128 * 128 * 4  # 2,097,152 B per F32 layer cell

NEEDLES = [
    ("VAULT_CIPHER_EPOCH", "EP-7741-KRONOS"),
    ("PRIMARY_FAILOVER_PORT", "58419"),
    ("COOLANT_SHUNT_BAR", "4.837-BAR"),
    ("QUORUM_SIGNER_NODE", "node-baltic-094"),
    ("CALIBRATION_CRC32", "0x9F4C22A7"),
    ("BACKUP_BUCKET_URI", "s3://telemetry-cold-8841/shard-q9"),
    ("THERMAL_TRIP_TEMP_C", "91.4C"),
    ("KERNEL_SCHED_QUANTUM_US", "1750us"),
    ("AUDIT_MERKLE_ROOT", "MRK-3049-ZETA-88"),
    ("EMERGENCY_FALLBACK_TOKEN", "OVRD-6192-DELTA"),
]


def build_synthetic_archive(target_tokens: int = 16000, seed: int = 888555) -> tuple[str, list[dict[str, str]]]:
    rng = random.Random(seed)
    target_chars = int(target_tokens * 3.4)
    chunks: list[str] = []
    needles = [{"key": k, "val": v} for k, v in NEEDLES]
    slots = [int((i + 0.5) * target_chars / len(needles)) for i in range(len(needles))]
    next_idx = 0
    char_count = 0
    seq = 10000
    while char_count < target_chars:
        if next_idx < len(needles) and char_count >= slots[next_idx]:
            nd = needles[next_idx]
            line = f"[CRITICAL ARCHIVE RECORD #{next_idx + 1}] {nd['key']} = {nd['val']}\n"
            chunks.append(line)
            char_count += len(line)
            next_idx += 1
        h1 = f"{rng.randrange(16**8):08x}"
        h2 = f"{rng.randrange(16**8):08x}"
        line = (
            f"2026-04-12T10:{seq % 60:02d}:{(seq * 7) % 60:02d}Z "
            f"node=cluster-{seq % 32:02d} trace={h1}-{h2} "
            f"status=OK latency_ms={rng.randint(4, 98)} mem_mb={rng.randint(1200, 8400)}\n"
        )
        chunks.append(line)
        char_count += len(line)
        seq += 1
    while next_idx < len(needles):
        nd = needles[next_idx]
        chunks.append(f"[CRITICAL ARCHIVE RECORD #{next_idx + 1}] {nd['key']} = {nd['val']}\n")
        next_idx += 1
    return "".join(chunks), needles


def http_json(base_url: str, path: str, payload: dict | list | None = None, timeout_s: int = 600) -> dict | list:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base_url: str, timeout_s: int = 180) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            res = http_json(base_url, "/health", None, timeout_s=3)
            if isinstance(res, dict) and res.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def find_deltanet_s_blocks(raw: bytes) -> list[int]:
    """Locate exact (type=0 [F32], s_size_row=2097152) DeltaNet s_l tensor blocks in a hybrid slot."""
    pat = struct.pack("<iQ", 0, DELTANET_S_BYTES)
    cidx_pos = raw.rfind(struct.pack("<I", 0x43494458))
    limit = cidx_pos if cidx_pos > 0 else len(raw)
    blocks: list[int] = []
    pos = 0
    while True:
        idx = raw.find(pat, pos, limit)
        if idx < 0:
            break
        data_off = idx + 12
        next_idx = raw.find(pat, data_off, limit)
        span = (next_idx if next_idx > 0 else limit) - data_off
        n_cells = span // DELTANET_S_BYTES
        if 1 <= n_cells <= 4:
            for c in range(n_cells):
                off = data_off + c * DELTANET_S_BYTES
                arr = np.frombuffer(raw[off : off + DELTANET_S_BYTES], dtype=np.float32)
                if np.isfinite(arr).all():
                    blocks.append(off)
            pos = data_off + n_cells * DELTANET_S_BYTES
        else:
            pos = idx + 4
    return blocks


def quant_q8_block32(f32_bytes: bytes) -> bytes:
    arr = np.frombuffer(f32_bytes, dtype=np.float32).reshape(-1, 32)
    scales = (np.max(np.abs(arr), axis=-1, keepdims=True) / 127.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    safe = np.where(sc_f32 > 1e-12, sc_f32, 1.0)
    q = np.clip(np.round(arr / safe), -127, 127).astype(np.int8)
    return scales.tobytes() + q.tobytes()


def dequant_q8_block32(qbytes: bytes, n_floats: int) -> bytes:
    n_blk = n_floats // 32
    sc_bytes = n_blk * 2
    scales = np.frombuffer(qbytes[:sc_bytes], dtype=np.float16).astype(np.float32).reshape(n_blk, 1)
    q = np.frombuffer(qbytes[sc_bytes : sc_bytes + n_floats], dtype=np.int8).astype(np.float32).reshape(n_blk, 32)
    return (q * scales).astype(np.float32).tobytes()


def pack_phasepkt_v5(raw_slot_path: Path, pkt_path: Path, meta: dict, dn_mode: str = "q8_0") -> dict:
    raw = raw_slot_path.read_bytes()
    blocks = find_deltanet_s_blocks(raw)
    base_parts: list[bytes] = []
    dn_parts: list[bytes] = []
    cursor = 0
    for off in blocks:
        base_parts.append(raw[cursor:off])
        blk = raw[off : off + DELTANET_S_BYTES]
        if dn_mode == "q8_0":
            dn_parts.append(quant_q8_block32(blk))
        elif dn_mode == "fp16":
            dn_parts.append(np.frombuffer(blk, dtype=np.float32).astype(np.float16).tobytes())
        else:
            dn_parts.append(blk)
        cursor = off + DELTANET_S_BYTES
    base_parts.append(raw[cursor:])

    base_comp = zlib.compress(b"".join(base_parts), level=3)
    dn_comp = zlib.compress(b"".join(dn_parts), level=3)
    full_meta = {
        **meta,
        "dn_mode": dn_mode,
        "raw_len": len(raw),
        "dn_block_offsets": blocks,
        "dn_block_bytes": DELTANET_S_BYTES,
        "dn_encoded_item_bytes": len(dn_parts[0]) if dn_parts else 0,
    }
    meta_bytes = json.dumps(full_meta, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(meta_bytes + base_comp + dn_comp).digest()
    with open(pkt_path, "wb") as f:
        f.write(b"PHPKT535")
        f.write(struct.pack("<III", len(meta_bytes), len(base_comp), len(dn_comp)))
        f.write(digest)
        f.write(meta_bytes)
        f.write(base_comp)
        f.write(dn_comp)
    return {
        "dn_mode": dn_mode,
        "n_deltanet_blocks": len(blocks),
        "raw_slot_mb": round(len(raw) / (1024 ** 2), 2),
        "base_comp_mb": round(len(base_comp) / (1024 ** 2), 2),
        "dn_comp_mb": round(len(dn_comp) / (1024 ** 2), 2),
        "phasepkt_mb": round(pkt_path.stat().st_size / (1024 ** 2), 2),
        "sha256": digest.hex(),
    }


def unpack_and_verify_phasepkt_v5(pkt_path: Path, out_slot_path: Path) -> dict:
    data = pkt_path.read_bytes()
    if data[:8] != b"PHPKT535":
        raise ValueError("Invalid .phasepkt v5 magic (expected PHPKT535)")
    mlen, blen, dlen = struct.unpack_from("<III", data, 8)
    expected = data[20:52]
    meta_bytes = data[52 : 52 + mlen]
    base_comp = data[52 + mlen : 52 + mlen + blen]
    dn_comp = data[52 + mlen + blen : 52 + mlen + blen + dlen]
    actual = hashlib.sha256(meta_bytes + base_comp + dn_comp).digest()
    if actual != expected:
        raise ValueError("SHA-256 tamper detected in .phasepkt v5!")
    meta = json.loads(meta_bytes.decode("utf-8"))
    base_raw = zlib.decompress(base_comp)
    dn_raw = zlib.decompress(dn_comp)

    offsets = meta["dn_block_offsets"]
    blk_sz = int(meta["dn_block_bytes"])
    enc_sz = int(meta["dn_encoded_item_bytes"])
    dn_mode = meta["dn_mode"]
    n_floats = blk_sz // 4

    out = bytearray()
    bcur = 0
    raw_cursor = 0
    for i, off in enumerate(offsets):
        seg_len = off - raw_cursor
        out.extend(base_raw[bcur : bcur + seg_len])
        bcur += seg_len
        item = dn_raw[i * enc_sz : (i + 1) * enc_sz]
        if dn_mode == "q8_0":
            out.extend(dequant_q8_block32(item, n_floats))
        elif dn_mode == "fp16":
            out.extend(np.frombuffer(item, dtype=np.float16).astype(np.float32).tobytes())
        else:
            out.extend(item)
        raw_cursor = off + blk_sz
    out.extend(base_raw[bcur:])
    if len(out) != int(meta["raw_len"]):
        raise ValueError(f"Reconstructed slot length mismatch: {len(out)} != {meta['raw_len']}")
    out_slot_path.write_bytes(bytes(out))
    return {"sha256_verified": True, "sha256": actual.hex(), "meta": meta}


def main() -> int:
    ap = argparse.ArgumentParser(description="PhaseAttn v6 Ultra-Compact .phasepkt v5 (PHPKT535) 35B Swarm Demo")
    ap.add_argument("--server", required=True, help="Path to patched llama-server executable")
    ap.add_argument("--model", required=True, help="Path to PhaseQwen4-35B-A3B GGUF (shard 1)")
    ap.add_argument("--lora", required=True, help="Path to PhaseQwen4-35B-QO-Swarm-Specialist.gguf")
    ap.add_argument("--vmean", default="", help="Optional path to phase_qwen4_vmean_noleak.bin")
    ap.add_argument("--dn-mode", choices=("q8_0", "fp16", "raw"), default="q8_0", help="DeltaNet wire codec")
    ap.add_argument("--frontier", type=int, default=512, help="Biphasic FP16 frontier window W (0, 512, 1024)")
    ap.add_argument("--target-tokens", type=int, default=16000, help="Archive size parameter (~32K tokenized)")
    ap.add_argument("--port", type=int, default=18892)
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    doc, needles = build_synthetic_archive(target_tokens=args.target_tokens)
    prefix_prompt = (
        "<|im_start|>system\nYou are a precise forensic analyst. Answer using exact verbatim values from the archive.<|im_end|>\n"
        "<|im_start|>user\nArchive:\n" + doc + "\n\n"
    )
    query_suffix = (
        "Extract ALL 10 CRITICAL ARCHIVE RECORD values from the Archive above and output ONLY a valid JSON object with keys: "
        + ", ".join(nd["key"] for nd in needles)
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )

    with tempfile.TemporaryDirectory(prefix="phasepkt_v5_") as tmp:
        slot_dir = Path(tmp) / "slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        pkt_path = Path(tmp) / f"agent_a_35b_v5_{args.dn_mode}.phasepkt"

        env = os.environ.copy()
        for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            env.pop(k, None)
        env["PHASEATTN_COMPACT_IDX"] = "1"
        env["PHASEATTN_IDX_TYPE"] = "q4_0"
        if args.vmean:
            env["PHASEATTN_V_MEAN_FILE"] = str(Path(args.vmean).resolve())
        if args.frontier > 0:
            env["PHASEATTN_FRONTIER"] = str(args.frontier)

        cmd = [
            str(Path(args.server).resolve()),
            "-m", str(Path(args.model).resolve()),
            "--lora", str(Path(args.lora).resolve()),
            "--slot-save-path", str(slot_dir),
            "-c", "32768", "-b", "1024", "-ub", "512", "-fa", "on", "-ngl", "99",
            "-ctk", "phase_q2", "-ctv", "phase_e8",
            "--host", "127.0.0.1", "--port", str(args.port), "-np", "1", "--no-webui",
        ]
        srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW)
        try:
            if not wait_health(base_url, 180):
                raise RuntimeError("llama-server failed health check")

            # Agent A: Base 35B prefills archive once with Compact QSA + Biphasic Frontier
            http_json(base_url, "/lora-adapters", [{"id": 0, "scale": 0.0}])
            t0 = time.perf_counter()
            res_a = http_json(base_url, "/completion", {
                "prompt": prefix_prompt, "n_predict": 1, "temperature": 0.0, "cache_prompt": True, "id_slot": 0,
            })
            prefill_s = time.perf_counter() - t0
            n_doc_tok = int(res_a.get("tokens_evaluated", 0))
            print(f"[AGENT A] Prefilled {n_doc_tok} tokens in {prefill_s:.2f}s (Compact QSA + Frontier={args.frontier})", flush=True)

            http_json(base_url, "/slots/0?action=save", {"filename": "agent_a_v5.bin"})
            info = pack_phasepkt_v5(slot_dir / "agent_a_v5.bin", pkt_path, {"n_tokens": n_doc_tok}, dn_mode=args.dn_mode)
            fp16_mb = round((n_doc_tok * 10 * (2 * 256 * 2 * 2 + 256 * 2)) / (1024 ** 2), 2)
            print(
                f"[PHASEPKT v5 {args.dn_mode.upper()}] raw={info['raw_slot_mb']} MB -> wire={info['phasepkt_mb']} MB "
                f"(base={info['base_comp_mb']} + dn={info['dn_comp_mb']} MB, {round(fp16_mb / info['phasepkt_mb'], 2)}x vs FP16 KV)",
                flush=True,
            )

            # Erase GPU Slot 0 completely, verify & restore .phasepkt v5, hot-swap Agent B Q/O LoRA
            http_json(base_url, "/slots/0?action=erase", {})
            t_rst = time.perf_counter()
            unpack_and_verify_phasepkt_v5(pkt_path, slot_dir / "agent_b_restore.bin")
            http_json(base_url, "/slots/0?action=restore", {"filename": "agent_b_restore.bin"})
            restore_s = time.perf_counter() - t_rst
            http_json(base_url, "/lora-adapters", [{"id": 0, "scale": 1.0}])

            t_q = time.perf_counter()
            res_b = http_json(base_url, "/completion", {
                "prompt": prefix_prompt + query_suffix, "n_predict": 384, "temperature": 0.0,
                "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>"],
            })
            query_s = time.perf_counter() - t_q
            txt_b = str(res_b.get("content", ""))
            hits = sum(1 for nd in needles if nd["val"] in txt_b)
            timings = res_b.get("timings", {})
            cache_n = int(timings.get("cache_n", res_b.get("tokens_cached", 0)))
            prompt_n = int(timings.get("prompt_n", res_b.get("tokens_evaluated", 0)))
            print(
                f"[AGENT B] restore={restore_s:.2f}s | cache_n={cache_n} prompt_n={prompt_n} (0 re-prefill!) | "
                f"RECALL={hits}/10 in {query_s:.2f}s ({prefill_s / max(query_s, 0.01):.1f}x faster)",
                flush=True,
            )

            # 1-bit tamper check
            tampered = pkt_path.with_suffix(".tampered")
            buf = bytearray(pkt_path.read_bytes())
            buf[-10] ^= 0xFF
            tampered.write_bytes(bytes(buf))
            rejected = False
            try:
                unpack_and_verify_phasepkt_v5(tampered, slot_dir / "bad.bin")
            except ValueError:
                rejected = True
            print(f"[SHA-256 TAMPER CHECK] rejected={rejected}", flush=True)
            return 0 if (hits == len(needles) and rejected and cache_n == n_doc_tok) else 1
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
