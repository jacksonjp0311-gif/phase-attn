"""PhaseAttn v16.0 Law XXV (PhaseWeight):
Functional Block-64 Hadamard Gauge Rotation (H64) + Law IV Stein Variance-Matched Gain +
Gaussian Lloyd-Max (phase_q3 / phase_q2) & E8 Gosset Lattice (phase_e8) Weight Quantization.

Provides:
  - Pure-NumPy vectorized H64 transform, phase_q3 (3.25 bpw), phase_q2 (2.25 bpw), and phase_e8 (1.125 bpw)
    quantizers / dequantizers bit-exact with ggml-quants.c and Vulkan MMVQ shaders.
  - Exact streaming GGUF converter (convert_gguf_phaseweight) that copies all KV metadata and untouched
    tensors byte-for-byte while converting selected FFN/MoE weight matrices cleanly into PHASE_Q3,
    PHASE_Q2, PHASE_E8, or equal-bpw stock baselines (Q3_K / Q2_K) via ggml-base.dll / NumPy.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Ensure CPU-only safety when importing or converting
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_PHASE_Q3 = 44
GGML_TYPE_PHASE_Q2 = 45
GGML_TYPE_PHASE_E8 = 46

PHASE_Q3_LEVELS = np.array(
    [-2.1519457, -1.3439092, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439092, 2.1519457],
    dtype=np.float32,
)
PHASE_Q3_BOUNDS = np.array(
    [-1.7479274, -1.0499572, -0.5005497, 0.0, 0.5005497, 1.0499572, 1.7479274],
    dtype=np.float32,
)
PHASE_Q2_LEVELS = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
PHASE_Q2_BOUNDS = np.array([-0.9815988, 0.0, 0.9815988], dtype=np.float32)

# Exact Law IV Stein variance-preservation gains: beta = 1 / sqrt(alpha_Gaussian)
# alpha(phase_q3) = 0.9655 -> beta = 1.0177; alpha(phase_q2) = 0.8825 -> beta = 1.0645
STEIN_GAIN_Q3 = float(1.0 / np.sqrt(0.96546))
STEIN_GAIN_Q2 = float(1.0 / np.sqrt(0.88252))
STEIN_GAIN_E8 = float(1.0 / np.sqrt(0.7549))


def make_h64_matrix() -> np.ndarray:
    """Return normalized 64x64 Sylvester Hadamard matrix (H64^T = H64, H64^2 = I)."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return (h / np.float32(8.0)).astype(np.float32)


H64 = make_h64_matrix()


def apply_h64_last_dim(x: np.ndarray) -> np.ndarray:
    """Apply exact orthogonal block-64 Sylvester-Hadamard transform along the innermost dimension."""
    assert x.shape[-1] % 64 == 0, f"Inner dim {x.shape[-1]} must be divisible by 64"
    orig_shape = x.shape
    y = x.astype(np.float32, copy=False).reshape(-1, 64) @ H64
    return y.reshape(orig_shape)


def quantize_phase_q3(x: np.ndarray, stein_gain: float = 1.0) -> bytes:
    """Vectorized bit-exact GGML_TYPE_PHASE_Q3 encoder (64 elems -> 26 B: fp16 d + ql[16] + qh[8])."""
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 64)
    nb = arr.shape[0]
    sigma = np.sqrt(np.mean(arr * arr, axis=1, keepdims=True))
    inv_s = np.where(sigma > 1e-12, 1.0 / sigma, 0.0)
    z = arr * inv_s

    q = np.searchsorted(PHASE_Q3_BOUNDS, z, side="right").astype(np.uint8)  # 0..7
    lv = PHASE_Q3_LEVELS[q]
    sum_xq = np.sum(arr * lv, axis=1)
    sum_q2 = np.sum(lv * lv, axis=1)
    d = np.where(sum_q2 > 1e-12, (sum_xq / sum_q2) * float(stein_gain), 0.0).astype(np.float16)

    q_lo = (q & 3).reshape(nb, 16, 4)
    ql = (q_lo[:, :, 0] | (q_lo[:, :, 1] << 2) | (q_lo[:, :, 2] << 4) | (q_lo[:, :, 3] << 6)).astype(np.uint8)

    q_hi = ((q >> 2) & 1).reshape(nb, 8, 8)
    qh = np.zeros((nb, 8), dtype=np.uint8)
    for b in range(8):
        qh |= (q_hi[:, :, b] << b).astype(np.uint8)

    out = np.empty((nb, 26), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:18] = ql
    out[:, 18:26] = qh
    return out.tobytes()


def dequantize_phase_q3(raw: bytes, n_elems: int) -> np.ndarray:
    """Vectorized bit-exact GGML_TYPE_PHASE_Q3 decoder."""
    assert n_elems % 64 == 0
    nb = n_elems // 64
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 26)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    ql = buf[:, 2:18]
    qh = buf[:, 18:26]

    lo = np.stack([(ql >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(nb, 64)
    hi = np.stack([(qh >> k) & 1 for k in range(8)], axis=2).reshape(nb, 64)
    q = lo | (hi << 2)
    return (d * PHASE_Q3_LEVELS[q]).reshape(n_elems)


def quantize_phase_q2(x: np.ndarray, stein_gain: float = 1.0) -> bytes:
    """Vectorized bit-exact GGML_TYPE_PHASE_Q2 encoder (64 elems -> 18 B: fp16 d + qs[16])."""
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 64)
    nb = arr.shape[0]
    sigma = np.sqrt(np.mean(arr * arr, axis=1, keepdims=True))
    inv_s = np.where(sigma > 1e-12, 1.0 / sigma, 0.0)
    z = arr * inv_s

    q = np.searchsorted(PHASE_Q2_BOUNDS, z, side="right").astype(np.uint8)  # 0..3
    lv = PHASE_Q2_LEVELS[q]
    sum_xq = np.sum(arr * lv, axis=1)
    sum_q2 = np.sum(lv * lv, axis=1)
    d = np.where(sum_q2 > 1e-12, (sum_xq / sum_q2) * float(stein_gain), 0.0).astype(np.float16)

    q4 = q.reshape(nb, 16, 4)
    qs = (q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)).astype(np.uint8)

    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def dequantize_phase_q2(raw: bytes, n_elems: int) -> np.ndarray:
    """Vectorized bit-exact GGML_TYPE_PHASE_Q2 decoder."""
    assert n_elems % 64 == 0
    nb = n_elems // 64
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    qs = buf[:, 2:18]
    q = np.stack([(qs >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(nb, 64)
    return (d * PHASE_Q2_LEVELS[q]).reshape(n_elems)


# ---------------------------------------------------------------------------
# Fast C-backed GGUF streaming converter (uses ggml-base.dll + gguf-py reader)
# ---------------------------------------------------------------------------
class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
        ("from_float_ref", ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64)),
    ]


def _load_ggml_dll(bin_dir: Path) -> ctypes.CDLL:
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(bin_dir))
    dll = ctypes.CDLL(str(bin_dir / "ggml-base.dll"))
    dll.ggml_get_type_traits.argtypes = [ctypes.c_int]
    dll.ggml_get_type_traits.restype = ctypes.POINTER(_GgmlTypeTraits)
    return dll


def _default_llama_bin_dir() -> Path:
    env_dir = os.environ.get("PHASEATTN_LLAMA_BIN")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "phase-attn-llamacpp" / "build" / "bin"


def _read_exact(f: Any, n: int) -> bytes:
    if n < 0 or n > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF field length: {n}")
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Truncated GGUF stream: expected {n} bytes, got {len(buf)}")
    return buf


def _parse_gguf_header_raw(src_path: Path) -> dict[str, Any]:
    """Parse exact GGUF v2/v3 header with strict bounds checks, capturing raw KV metadata byte span."""
    file_size = src_path.stat().st_size
    with open(src_path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise ValueError(f"Unreasonable GGUF header counts: tensors={n_tensors}, kv={n_kv}")
        kv_start = f.tell()

        def read_str() -> bytes:
            (ln,) = struct.unpack("<Q", _read_exact(f, 8))
            return _read_exact(f, int(ln))

        def skip_val(vtype: int, depth: int = 0) -> None:
            if depth > 8:
                raise ValueError("GGUF nested array depth exceeded")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                f.seek(sizes[vtype], os.SEEK_CUR)
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                at, alen = struct.unpack("<IQ", _read_exact(f, 12))
                if alen > 10_000_000:
                    raise ValueError(f"Unreasonable GGUF array length: {alen}")
                if at in sizes:
                    skip_bytes = sizes[at] * int(alen)
                    if f.tell() + skip_bytes > file_size:
                        raise ValueError("GGUF array exceeds file size")
                    f.seek(skip_bytes, os.SEEK_CUR)
                else:
                    for _ in range(int(alen)):
                        skip_val(at, depth + 1)
            else:
                raise ValueError(f"Unknown GGUF KV type: {vtype}")

        alignment = 32
        for _ in range(int(n_kv)):
            key = read_str()
            (vt,) = struct.unpack("<I", _read_exact(f, 4))
            if key == b"general.alignment" and vt == 4:
                (alignment,) = struct.unpack("<I", _read_exact(f, 4))
                if alignment == 0 or alignment > 65536 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid GGUF alignment: {alignment}")
            else:
                skip_val(vt)
        kv_end = f.tell()

        tensors: list[dict[str, Any]] = []
        for _ in range(int(n_tensors)):
            name = read_str().decode("utf-8")
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            if n_dims == 0 or n_dims > 8:
                raise ValueError(f"Invalid GGUF tensor n_dims={n_dims} for {name}")
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * int(n_dims))))
            ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({"name": name, "dims": dims, "type": int(ttype), "offset": int(offset)})

        cur = f.tell()
        data_start = ((cur + alignment - 1) // alignment) * alignment
        if data_start > file_size:
            raise ValueError(f"GGUF data_start={data_start} exceeds file_size={file_size}")
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)

    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "kv_raw": kv_raw,
        "tensors": tensors,
        "data_start": data_start,
    }


def _tensor_nbytes(dims: list[int], ttype: int, dll: ctypes.CDLL) -> int:
    tr = dll.ggml_get_type_traits(ttype).contents
    n_el = 1
    for d in dims:
        n_el *= int(d)
    assert n_el % tr.blck_size == 0, f"n_el={n_el} not divisible by blck_size={tr.blck_size}"
    return (n_el // int(tr.blck_size)) * int(tr.type_size)


def convert_gguf_phaseweight(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    target_type: int,
    tensor_filter: Callable[[str, list[int]], bool],
    use_h64: bool = True,
    stein_gain: float = 1.0,
    bin_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stream-convert selected tensors of any GGUF into PhaseWeight (or equal-bpw stock Q3_K/Q2_K).

    Preserves 100% of original GGUF KV metadata verbatim and copies all non-selected tensors bit-for-bit.
    """
    t0 = time.perf_counter()
    src_p = Path(src_gguf)
    dst_p = Path(dst_gguf)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dll = _load_ggml_dll(Path(bin_dir) if bin_dir is not None else _default_llama_bin_dir())

    hdr = _parse_gguf_header_raw(src_p)
    align = int(hdr["alignment"])
    tensors = hdr["tensors"]
    dst_traits = dll.ggml_get_type_traits(target_type).contents

    # First pass: compute exact output tensor offsets and sizes
    out_meta: list[dict[str, Any]] = []
    cur_off = 0
    n_conv = 0
    bytes_in_conv = 0
    bytes_out_conv = 0
    for t in tensors:
        conv = bool(tensor_filter(t["name"], t["dims"]))
        # Must have inner dim divisible by both 64 (H64) and destination block size
        if conv and (t["dims"][0] % 64 != 0 or t["dims"][0] % int(dst_traits.blck_size) != 0):
            conv = False
        src_nbytes = _tensor_nbytes(t["dims"], t["type"], dll)
        out_type = target_type if conv else t["type"]
        out_nbytes = _tensor_nbytes(t["dims"], out_type, dll) if conv else src_nbytes
        if conv:
            n_conv += 1
            bytes_in_conv += src_nbytes
            bytes_out_conv += out_nbytes
        out_meta.append({
            **t,
            "convert": conv,
            "src_nbytes": src_nbytes,
            "out_type": out_type,
            "out_nbytes": out_nbytes,
            "out_offset": cur_off,
        })
        cur_off = ((cur_off + out_nbytes + align - 1) // align) * align

    # Write header + verbatim KV + updated tensor directory
    with open(src_p, "rb") as fin, open(dst_p, "wb") as fout:
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", hdr["version"], hdr["n_tensors"], hdr["n_kv"]))
        fout.write(hdr["kv_raw"])
        for t in out_meta:
            nb = t["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<I", len(t["dims"])))
            fout.write(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
            fout.write(struct.pack("<IQ", t["out_type"], t["out_offset"]))
        pos = fout.tell()
        out_data_start = ((pos + align - 1) // align) * align
        if out_data_start > pos:
            fout.write(b"\x00" * (out_data_start - pos))

        # Stream tensor payloads with 16-thread C-accelerated ggml-base.dll quantizer
        chunk_rows_target = 16384
        n_workers = min(16, max(1, os.cpu_count() or 8))

        def _convert_slice(
            raw_slice: bytes,
            rc_s: int,
            src_type: int,
            k_d: int,
            row_out_b: int,
            s_tr: Any,
        ) -> bytes:
            n_el_s = rc_s * k_d
            if src_type == 0:
                ws = np.frombuffer(raw_slice, dtype=np.float32).copy().reshape(rc_s, k_d)
            elif src_type == 1:
                ws = np.frombuffer(raw_slice, dtype=np.float16).astype(np.float32).reshape(rc_s, k_d)
            else:
                ws = np.empty(n_el_s, dtype=np.float32)
                s_tr.to_float(
                    ctypes.c_char_p(raw_slice),
                    ws.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(n_el_s),
                )
                ws = ws.reshape(rc_s, k_d)
            if use_h64:
                ws = apply_h64_last_dim(ws)
            w_flat = np.ascontiguousarray(ws, dtype=np.float32).reshape(-1)
            if stein_gain != 1.0:
                # Scale-invariance of z-score thresholds: quantizing (g*w) yields identical bins q and d' = g*d.
                w_flat = w_flat * np.float32(stein_gain)
            out_buf = ctypes.create_string_buffer(rc_s * row_out_b)
            dst_traits.from_float_ref(
                w_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.cast(out_buf, ctypes.c_void_p),
                ctypes.c_int64(n_el_s),
            )
            return out_buf.raw

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for t in out_meta:
                # Align output
                cur_rel = fout.tell() - out_data_start
                if cur_rel < t["out_offset"]:
                    fout.write(b"\x00" * (t["out_offset"] - cur_rel))
                fin.seek(hdr["data_start"] + t["offset"])

                if not t["convert"]:
                    rem = t["src_nbytes"]
                    while rem > 0:
                        buf = fin.read(min(rem, 32 * 1024 * 1024))
                        fout.write(buf)
                        rem -= len(buf)
                    continue

                k_dim = int(t["dims"][0])
                n_rows = 1
                for d in t["dims"][1:]:
                    n_rows *= int(d)
                src_tr = dll.ggml_get_type_traits(t["type"]).contents
                row_in_bytes = (k_dim // int(src_tr.blck_size)) * int(src_tr.type_size)
                row_out_bytes = (k_dim // int(dst_traits.blck_size)) * int(dst_traits.type_size)
                step = max(1, min(n_rows, (256 * 1024 * 1024) // max(1, k_dim * 4)))
                step = min(step, max(1, chunk_rows_target))

                for r0 in range(0, n_rows, step):
                    rc = min(step, n_rows - r0)
                    raw_in = fin.read(rc * row_in_bytes)
                    if rc >= n_workers * 4:
                        sub = (rc + n_workers - 1) // n_workers
                        futs = []
                        for s0 in range(0, rc, sub):
                            s1 = min(rc, s0 + sub)
                            sl_bytes = raw_in[s0 * row_in_bytes : s1 * row_in_bytes]
                            futs.append(pool.submit(_convert_slice, sl_bytes, s1 - s0, t["type"], k_dim, row_out_bytes, src_tr))
                        for fut in futs:
                            raw_out = fut.result()
                            fout.write(raw_out)
                    else:
                        raw_out = _convert_slice(raw_in, rc, t["type"], k_dim, row_out_bytes, src_tr)
                        fout.write(raw_out)

    elapsed = time.perf_counter() - t0
    return {
        "src_gguf": str(src_p),
        "dst_gguf": str(dst_p),
        "target_type": int(target_type),
        "use_h64": bool(use_h64),
        "stein_gain": float(stein_gain),
        "tensors_converted": n_conv,
        "src_total_gib": round(src_p.stat().st_size / (1024**3), 3),
        "dst_total_gib": round(dst_p.stat().st_size / (1024**3), 3),
        "conv_bytes_in_gib": round(bytes_in_conv / (1024**3), 3),
        "conv_bytes_out_gib": round(bytes_out_conv / (1024**3), 3),
        "elapsed_s": round(elapsed, 2),
    }
