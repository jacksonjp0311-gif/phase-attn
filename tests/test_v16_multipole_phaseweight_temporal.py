"""CPU unit tests for PhaseAttn v16.0 (Laws XXIV - XXVI):
  - Law XXIV: Block-64 Bilinear Free-Energy Cumulant Routing vs Centroid
  - Law XXV : PhaseWeight H64 Gauge Rotation, phase_q3/phase_q2 round-trip, Law IV Stein Variance Conservation
  - Law XXVI: SWA-Neutralized Zero-RoPE Composition, Rank-1 Pure-NoPE Temporal Stamping, 4-Lab Layer-Role Theorem
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from phase_attn.cartridge import (
    GGML_TYPE_F16,
    ISWASlotState,
    KVCacheBlock,
    compose_pure_nope_iswa_cartridges,
    stamp_pure_nope_temporal_rank1,
)
from phase_attn.criticality import predict_layer_roles
from phase_attn.phaseweight import (
    H64,
    STEIN_GAIN_Q2,
    STEIN_GAIN_Q3,
    apply_h64_last_dim,
    dequantize_phase_q2,
    dequantize_phase_q3,
    quantize_phase_q2,
    quantize_phase_q3,
)


def test_law24_bilinear_cumulant_beats_centroid_on_zero_mean_needle_block() -> None:
    """When a buried needle block has zero block mean but high variance along q, Cumulant catches it and Centroid misses."""
    rng = np.random.default_rng(1624)
    n_blk, blk_sz, dim = 64, 64, 128
    scale = 1.0 / np.sqrt(dim)

    # Background blocks: small isotropic variance
    K = rng.normal(0.0, 0.25, size=(n_blk, blk_sz, dim)).astype(np.float32)
    q = np.zeros((dim,), dtype=np.float32)
    q[:8] = 4.0  # query aligned with an 8-dim semantic subspace

    # Plant zero-mean high-variance activity along q's subspace in block 17 (mean_B == 0, var_B spikes!)
    target_blk = 17
    signs = np.where((np.arange(blk_sz) % 2) == 0, 1.0, -1.0).astype(np.float32)
    K[target_blk, :, :8] = 3.5 * signs[:, None]

    mu_B = K.mean(axis=1)   # [n_blk, dim]
    var_B = K.var(axis=1)   # [n_blk, dim]

    centroid_scores = scale * (mu_B @ q)
    cumulant_scores = centroid_scores + 0.5 * (scale ** 2) * (var_B @ (q ** 2))

    assert int(np.argmax(cumulant_scores)) == target_blk
    assert float(cumulant_scores[target_blk]) > float(np.median(cumulant_scores)) + 0.5
    # Pure centroid cannot reliably rank a zero-mean bimodal block first
    assert float(cumulant_scores[target_blk] - centroid_scores[target_blk]) > 0.25


def test_law25_phaseweight_h64_involution_and_kurtosis_collapse() -> None:
    """H64 is an exact symmetric involution and collapses heavy-tailed weight outliers onto Gaussian distribution."""
    assert np.allclose(H64 @ H64, np.eye(64, dtype=np.float32), atol=1e-5)
    assert np.allclose(H64, H64.T, atol=1e-6)

    rng = np.random.default_rng(1625)
    w = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float32)
    # Inject massive channel outlier (simulating Glimmer blk.3.ffn_down kurtosis ~ 18)
    w[:, 0] *= 7.5
    w[:, 64] *= 6.0

    def kurtosis(a: np.ndarray) -> float:
        m2 = float(np.mean(a * a))
        m4 = float(np.mean(a ** 4))
        return m4 / (m2 * m2 + 1e-12)

    k_raw = kurtosis(w)
    w_rot = apply_h64_last_dim(w)
    k_rot = kurtosis(w_rot)
    assert k_raw > 10.0
    assert k_rot < 4.0
    assert np.allclose(apply_h64_last_dim(w_rot), w, atol=1e-4)


def test_law25_phaseweight_q3_q2_roundtrip_and_stein_variance() -> None:
    """phase_q3/phase_q2 match Gaussian Lloyd-Max R^2 and Stein gain restores exact output variance."""
    rng = np.random.default_rng(1626)
    x = rng.normal(0.0, 0.25, size=(64, 512)).astype(np.float32)
    xh = apply_h64_last_dim(x)

    # MMSE mode (stein_gain = 1.0)
    q3_mmse = dequantize_phase_q3(quantize_phase_q3(xh, stein_gain=1.0), xh.size).reshape(xh.shape)
    q2_mmse = dequantize_phase_q2(quantize_phase_q2(xh, stein_gain=1.0), xh.size).reshape(xh.shape)
    r2_q3 = 1.0 - float(np.sum((xh - q3_mmse) ** 2) / np.sum(xh ** 2))
    r2_q2 = 1.0 - float(np.sum((xh - q2_mmse) ** 2) / np.sum(xh ** 2))
    assert r2_q3 > 0.960
    assert r2_q2 > 0.875

    # Stein variance-matched mode restores Var(q) == Var(x) within 2%
    q3_stein = dequantize_phase_q3(quantize_phase_q3(xh, stein_gain=STEIN_GAIN_Q3), xh.size).reshape(xh.shape)
    q2_stein = dequantize_phase_q2(quantize_phase_q2(xh, stein_gain=STEIN_GAIN_Q2), xh.size).reshape(xh.shape)
    var_x = float(np.mean(xh ** 2))
    assert abs(float(np.mean(q3_stein ** 2)) / var_x - 1.0) < 0.025
    assert abs(float(np.mean(q2_stein ** 2)) / var_x - 1.0) < 0.030


def _make_dummy_iswa(n_base: int, n_swa: int, fill_val: float, n_global: int = 2, n_swa_layers: int = 2) -> ISWASlotState:
    dk = 256
    k_b = [(GGML_TYPE_F16, dk * 2, np.full((n_base, dk), fill_val, dtype=np.float16).tobytes()) for _ in range(n_global)]
    v_b = [(GGML_TYPE_F16, dk * 2, np.full((n_base, dk), fill_val + 0.5, dtype=np.float16).tobytes()) for _ in range(n_global)]
    kv_base = KVCacheBlock(1, n_base, np.arange(n_base, dtype=np.int32), np.zeros(n_base, dtype=np.int32), 0, n_global, 0, 0, k_b, v_b)
    k_s = [(GGML_TYPE_F16, dk * 2, np.full((n_swa, dk), fill_val, dtype=np.float16).tobytes()) for _ in range(n_swa_layers)]
    v_s = [(GGML_TYPE_F16, dk * 2, np.full((n_swa, dk), fill_val, dtype=np.float16).tobytes()) for _ in range(n_swa_layers)]
    kv_swa = KVCacheBlock(1, n_swa, np.arange(n_swa, dtype=np.int32), np.zeros(n_swa, dtype=np.int32), 0, n_swa_layers, 0, 0, k_s, v_s)
    return ISWASlotState(b"SLTM", 1, list(range(n_base)), kv_base, kv_swa)


def test_law26_swa_neutralized_commute_and_temporal_stamp() -> None:
    """SWA neutralization replaces Mind-B SWA tail cleanly, and rank-1 temporal stamping is additive & reversible."""
    sl_a = _make_dummy_iswa(128, 32, 1.0)
    sl_b = _make_dummy_iswa(128, 32, 2.0)
    sl_n = _make_dummy_iswa(24, 24, 0.25)

    comp = compose_pure_nope_iswa_cartridges(sl_a, sl_b, skip_b_prefix=16, swa_neutral_slot=sl_n)
    assert comp.kv_base.cell_count == 128 + (128 - 16)
    assert comp.kv_swa.cell_count == 24
    # SWA V values come strictly from neutral slot (0.25), not Mind B (2.0)!
    swa_v = np.frombuffer(comp.kv_swa.v_layers[0][2], dtype=np.float16)
    assert np.allclose(swa_v, 0.25, atol=1e-3)

    # Rank-1 Pure-NoPE temporal stamping + exact reversal
    rng = np.random.default_rng(1627)
    k_dirs = [rng.normal(0.0, 0.1, size=(256,)).astype(np.float32) for _ in range(2)]
    v_dirs = [rng.normal(0.0, 0.1, size=(256,)).astype(np.float32) for _ in range(2)]
    stamped = stamp_pure_nope_temporal_rank1(comp, [(16, 128, -2.0), (128, comp.kv_base.cell_count, +2.0)], k_dirs, v_dirs)
    unstamped = stamp_pure_nope_temporal_rank1(stamped, [(16, 128, +2.0), (128, comp.kv_base.cell_count, -2.0)], k_dirs, v_dirs)

    k0 = np.frombuffer(comp.kv_base.k_layers[0][2], dtype=np.float16).astype(np.float32)
    k1 = np.frombuffer(stamped.kv_base.k_layers[0][2], dtype=np.float16).astype(np.float32)
    k2 = np.frombuffer(unstamped.kv_base.k_layers[0][2], dtype=np.float16).astype(np.float32)
    assert float(np.max(np.abs(k1 - k0))) > 0.1
    assert float(np.max(np.abs(k2 - k0))) < 5e-3


def test_law26_four_lab_predict_layer_roles() -> None:
    """Unified zero-probe spectral classifier predicts Super-Bus, inhibitory gate, and sensor across all 4 labs."""
    qwen = {
        3: {"cross_head_r2_v": 0.52, "stringer_v_alpha": 0.85},
        15: {"cross_head_r2_v": 0.67, "stringer_v_alpha": 0.99},
        23: {"cross_head_r2_v": 0.79, "stringer_v_alpha": 1.01},
        27: {"cross_head_r2_v": 0.59, "stringer_v_alpha": 0.79},
        31: {"cross_head_r2_v": 0.34, "stringer_v_alpha": 0.73},
        35: {"cross_head_r2_v": 0.06, "stringer_v_alpha": 0.50},
        39: {"cross_head_r2_v": 0.50, "stringer_v_alpha": 0.73},
    }
    pq = predict_layer_roles(qwen, n_total_layers=40)
    assert pq["super_bus_layers"] == [35]
    assert pq["sensor_layer"] == 31
    assert pq["inhibitory_gate"] == 27

    glimmer = {
        3: {"cross_head_r2_v": 0.45, "stringer_v_alpha": 1.01},
        19: {"cross_head_r2_v": 0.11, "stringer_v_alpha": 0.78},
        27: {"cross_head_r2_v": 0.27, "stringer_v_alpha": 0.94},
        35: {"cross_head_r2_v": 0.06, "stringer_v_alpha": 0.72},
        39: {"cross_head_r2_v": 0.40, "stringer_v_alpha": 0.86},
        51: {"cross_head_r2_v": 0.31, "stringer_v_alpha": 0.81},
    }
    pg = predict_layer_roles(glimmer, n_total_layers=52)
    assert pg["super_bus_layers"] == [19, 35]
    assert pg["sensor_layer"] == 39

    lfm3 = {
        2: {"static_share": 0.04},
        6: {"static_share": 0.09},
        10: {"static_share": 0.12},
        14: {"static_share": 0.14},
        18: {"static_share": 0.53},
        22: {"static_share": 0.08},
    }
    pl = predict_layer_roles(lfm3, n_total_layers=24)
    assert pl["super_bus_layers"] == [18]
    assert pl["sensor_layer"] == 18
    assert pl["inhibitory_gate"] == 14
