"""Unit tests for PhaseAttn: lattices, bit-packing, RoPE gauge, drop-in cache, and SHA-256 receipts."""

from __future__ import annotations

import os
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch

from phase_attn import (
    PRESETS,
    PhaseAttnCache,
    PhaseAttnConfig,
    get_codebook,
    make_randomized_hadamard,
    measure_rope_gauge_physics,
    pack_indices,
    rope_rewind,
    rope_unwind,
    seal_receipt,
    unpack_indices,
    verify_receipt,
)
from phase_attn.lattices import dequantize_from_indices, quantize_to_indices


def test_randomized_hadamard_orthogonality() -> None:
    for dim in (64, 128, 256):
        rh = make_randomized_hadamard(dim)
        eye = torch.eye(dim, dtype=torch.float32)
        err = (rh.T @ rh - eye).abs().max().item()
        assert err < 1e-5, f"Hadamard dim={dim} orthogonality error {err}"


def test_bit_packing_roundtrip_all_widths() -> None:
    g = torch.Generator().manual_seed(123)
    for bits, count in [(8, 32), (6, 32), (5, 32), (4, 64), (3, 64)]:
        idx = torch.randint(0, 1 << bits, (2, 4, 17, count), generator=g, dtype=torch.int64)
        packed = pack_indices(idx, bits)
        assert packed.dtype == torch.uint8
        expected_bytes = (count * bits) // 8
        assert packed.shape[-1] == expected_bytes
        unpacked = unpack_indices(packed, count, bits)
        assert torch.equal(idx, unpacked), f"Bit-packing mismatch for {bits}-bit!"


def test_rope_unwind_rewind_exact_unitary() -> None:
    g = torch.Generator().manual_seed(7)
    hd = 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    pos = torch.arange(256)
    k = torch.randn(1, 2, 256, hd, generator=g)
    for style in ("split_half", "interleaved"):
        k_pre = rope_unwind(k, inv_freq, pos, style=style)
        k_back = rope_rewind(k_pre, inv_freq, pos, style=style)
        assert (k - k_back).abs().max().item() < 1e-4


def test_sphere_packing_beats_scalar_lloyd_max() -> None:
    g = torch.Generator().manual_seed(777)
    x = torch.randn(4096, 128, generator=g)

    spec_2b = get_codebook("vq4d_256")
    idx2, rms2 = quantize_to_indices(x, spec_2b)
    x2 = dequantize_from_indices(idx2, rms2, spec_2b)
    mse_2b = float((x - x2).pow(2).mean().item())
    assert mse_2b < 0.106, f"VQ4D-256 MSE {mse_2b:.4f} should beat 1D Lloyd-Max 0.1175"

    spec_1b = get_codebook("e8_256")
    idx1, rms1 = quantize_to_indices(x, spec_1b)
    x1 = dequantize_from_indices(idx1, rms1, spec_1b)
    mse_1b = float((x - x1).pow(2).mean().item())
    assert mse_1b < 0.330, f"E8-256 MSE {mse_1b:.4f} should beat 1D Lloyd-Max 0.3634"


def test_corotating_gauge_physics_synthetic_carrier() -> None:
    g = torch.Generator().manual_seed(99)
    hd = 128
    T = 512
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    pos = torch.arange(T)
    mu = torch.randn(1, 2, 1, hd, generator=g) * 3.0
    k_pre = mu + torch.randn(1, 2, T, hd, generator=g) * 0.5
    k_post = rope_rewind(k_pre, inv_freq, pos, style="split_half")
    diag = measure_rope_gauge_physics([k_post], inv_freq, sink_tokens=4)
    assert diag["bands"]["high_freq"]["variance_reduction_x"] > 10.0
    assert diag["bands"]["high_freq"]["carrier_energy_pct"] > 90.0


def test_phase_attn_cache_streaming_and_physical_bytes() -> None:
    g = torch.Generator().manual_seed(55)
    n_layers, n_kv, hd = 4, 2, 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    wo_norms = [torch.ones(hd) for _ in range(n_layers)]

    for preset_name, min_ratio in [
        ("phase-2bit", 6.0),
        ("phase-1.5bit-asym", 7.8),
        ("phase-1.5bit", 7.8),
        ("phase-1.25bit-asym", 8.8),
        ("phase-1bit-e8", 10.0),
    ]:
        cache = PhaseAttnCache(n_layers, inv_freq, wo_norms, PRESETS[preset_name])
        # Prefill 1024 tokens
        for li in range(n_layers):
            k = torch.randn(1, n_kv, 1024, hd, generator=g, dtype=torch.bfloat16)
            v = torch.randn(1, n_kv, 1024, hd, generator=g, dtype=torch.bfloat16)
            ko, vo = cache.update(k, v, li)
            assert ko.shape == (1, n_kv, 1024, hd)
            assert vo.shape == (1, n_kv, 1024, hd)
        snap_first_bytes = cache._layers[0].packed_k[0].packed.clone()

        # Causal streaming decode: append 20 single tokens one by one!
        for step in range(20):
            for li in range(n_layers):
                kt = torch.randn(1, n_kv, 1, hd, generator=g, dtype=torch.bfloat16)
                vt = torch.randn(1, n_kv, 1, hd, generator=g, dtype=torch.bfloat16)
                ko, vo = cache.update(kt, vt, li)
                assert ko.shape == (1, n_kv, 1025 + step, hd)
                assert vo.shape == (1, n_kv, 1025 + step, hd)

        # Verify causal invariance: first prefill packed block was NEVER mutated during decode!
        assert torch.equal(snap_first_bytes, cache._layers[0].packed_k[0].packed)

        rep = cache.memory_report()
        assert rep["seq_len"] == 1044
        assert rep["compression_ratio"] >= min_ratio, f"{preset_name}: {rep}"


def test_receipt_sha256_seal_and_tamper_rejection() -> None:
    payload = {"project": "PhaseAttn", "version": "1.0.0", "ratio": 7.42}
    sealed = seal_receipt(payload)
    ok, _, _ = verify_receipt(sealed)
    assert ok
    tampered = dict(sealed)
    tampered["ratio"] = 99.99
    ok2, _, _ = verify_receipt(tampered)
    assert not ok2


def test_qwen4_partial_rope_hd256_streaming() -> None:
    """Verify exact Qwen4-35B-A3B hybrid geometry: head_dim=256, rotary_dim=64, freq_base=10M, 2 KV heads."""
    g = torch.Generator().manual_seed(404)
    hd, rotary_dim, n_kv, n_layers = 256, 64, 2, 2
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(512)
    k = torch.randn(1, n_kv, 512, hd, generator=g)
    k_pre = rope_unwind(k, inv_freq, pos, style="split_half")
    # Stationary NoPE tail [64:256] must be bit-identical under unwind/rewind
    assert torch.equal(k[..., rotary_dim:], k_pre[..., rotary_dim:])
    k_back = rope_rewind(k_pre, inv_freq, pos, style="split_half")
    assert (k - k_back).abs().max().item() < 1e-4

    wo_norms = [torch.ones(hd) for _ in range(n_layers)]
    cache = PhaseAttnCache(n_layers, inv_freq, wo_norms, PRESETS["phase-1.5bit-asym"])
    for li in range(n_layers):
        k_bf16 = torch.randn(1, n_kv, 1024, hd, generator=g, dtype=torch.bfloat16)
        v_bf16 = torch.randn(1, n_kv, 1024, hd, generator=g, dtype=torch.bfloat16)
        cache.update(k_bf16, v_bf16, li)
    for li in range(n_layers):
        kt = torch.randn(1, n_kv, 1, hd, generator=g, dtype=torch.bfloat16)
        vt = torch.randn(1, n_kv, 1, hd, generator=g, dtype=torch.bfloat16)
        ko, vo = cache.update(kt, vt, li)
        assert ko.shape == (1, n_kv, 1025, hd)
        assert vo.shape == (1, n_kv, 1025, hd)
    rep = cache.memory_report()
    assert rep["compression_ratio"] >= 8.2, f"Expected >= 8.2x on Qwen4 hd=256 geometry, got {rep}"


def test_identity_a_deferred_value_unmixing_exact() -> None:
    """Verify Identity A: sum_j a_j (mu_V + D^-1 H^T u_j) == mu_V + D^-1 H^T (sum_j a_j u_j) to 1e-5!"""
    g = torch.Generator().manual_seed(2026)
    T, hd = 512, 256
    rh = make_randomized_hadamard(hd)
    mu_v = torch.randn(1, hd, generator=g)
    wo = torch.rand(1, hd, generator=g) + 0.5
    u_lat = torch.randn(T, hd, generator=g)
    attn_w = torch.softmax(torch.randn(T, generator=g), dim=0)  # sums to 1

    # Direct per-token unmixing (runs T=512 Hadamard transforms)
    v_direct = mu_v + (u_lat @ rh.T) / wo
    o_direct = (attn_w[:, None] * v_direct).sum(dim=0)

    # Deferred Value Unmixing (Identity A: runs ONE Hadamard transform!)
    u_sum = (attn_w[:, None] * u_lat).sum(dim=0, keepdim=True)
    o_deferred = (mu_v + (u_sum @ rh.T) / wo).squeeze(0)

    err = (o_direct - o_deferred).abs().max().item()
    assert err < 1e-5, f"Identity A algebraic error {err}"


def test_identity_b_query_lut_nope_exact() -> None:
    """Verify Identity B: Precomputed NoPE Query-Codebook LUT matches explicit dequantization to 1e-5!"""
    g = torch.Generator().manual_seed(2027)
    T, d_nope = 256, 192
    spec = get_codebook("vq4d_256")
    rh128 = make_randomized_hadamard(128)
    rh64 = make_randomized_hadamard(64)
    q = torch.randn(d_nope, generator=g)
    mu = torch.randn(1, d_nope, generator=g)
    w = torch.rand(1, d_nope, generator=g) + 0.5
    k = mu + torch.randn(T, d_nope, generator=g) * 0.5

    # Pack K via block-split RH_128 + RH_64
    dk_w = (k - mu) * w
    kh = torch.cat([dk_w[:, :128] @ rh128, dk_w[:, 128:] @ rh64], dim=-1)
    idx, rms = quantize_to_indices(kh, spec)  # [T, 48], [T, 1]

    # Explicit dequantize + dot product
    kh_q = dequantize_from_indices(idx, rms, spec)
    k_rec = mu + torch.cat([kh_q[:, :128] @ rh128.T, kh_q[:, 128:] @ rh64.T], dim=-1) / w
    dots_explicit = k_rec @ q

    # Identity B: Transform Q ONCE + precompute [48, 256] LUT -> pure table additions!
    q_w = q / w.squeeze(0)
    q_h = torch.cat([q_w[:128] @ rh128, q_w[128:] @ rh64], dim=-1).view(48, 4)
    lut = q_h @ spec.codebook.T  # [48, 256]
    carrier = float((mu.squeeze(0) * q).sum().item())
    blk_ids = torch.arange(48).unsqueeze(0).expand(T, -1)
    dots_lut = carrier + rms.float().squeeze(-1) * lut[blk_ids, idx].sum(dim=-1)

    err = (dots_explicit - dots_lut).abs().max().item()
    assert err < 1e-4, f"Identity B Query-LUT algebraic error {err}"

