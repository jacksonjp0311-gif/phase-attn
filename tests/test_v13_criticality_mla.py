"""CPU unit tests for PhaseAttn v13.0 criticality, Post-Hoc MLA, Hypersphere restoration, and per-head JSD."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_attn.cartridge import GGML_TYPE_F16, ISWASlotState, KVCacheBlock
from phase_attn.criticality import (
    apply_posthoc_mla_to_f16_slot,
    compute_per_head_spatial_bimodality,
    detect_event_boundaries,
    fit_posthoc_mla_basis,
    fit_stringer_criticality,
    restore_hypersphere_contrast_f16_slot,
)


def _make_fake_keqv_slot(n_cells: int = 1280, n_head_kv: int = 4, n_layers: int = 2) -> ISWASlotState:
    rng = np.random.default_rng(1234)
    k_layers = []
    # Shared low-rank latent across heads so Joint MLA beats Per-Head!
    latent = rng.normal(0.0, 1.0, size=(n_cells, 64)).astype(np.float32)
    for li in range(n_layers):
        W = rng.normal(0.0, 1.0, size=(64, n_head_kv * 384)).astype(np.float32)
        vn = (latent @ W + 0.05 * rng.normal(0.0, 1.0, size=(n_cells, n_head_kv * 384)).astype(np.float32)).reshape(n_cells, n_head_kv, 384)
        # Add secular Time-Cell drift + RMSNorm conserved radius!
        t = np.linspace(0.0, 1.0, n_cells, dtype=np.float32)[:, None, None]
        vn = vn * (1.0 - 0.45 * t)
        vn[:, :, 0] += 180.0 * t[:, :, 0]
        vn = 20.0 * vn / (np.linalg.norm(vn, axis=-1, keepdims=True) + 1e-6)
        arr = np.zeros((n_cells, n_head_kv, 640), dtype=np.float16)
        arr[:, :, :128] = rng.normal(0.0, 0.2, size=(n_cells, n_head_kv, 128)).astype(np.float16)
        arr[:, :, 128:512] = vn.astype(np.float16)
        arr[:, :, 512:640] = rng.normal(0.0, 0.5, size=(n_cells, n_head_kv, 128)).astype(np.float16)
        k_layers.append((GGML_TYPE_F16, n_head_kv * 640 * 2, arr.tobytes()))
    kv_base = KVCacheBlock(
        1, n_cells, np.arange(n_cells, dtype=np.int32), np.zeros((n_cells, 1), dtype=np.int32),
        0, n_layers, 128, 0, k_layers, [],
    )
    kv_swa = KVCacheBlock(1, 0, np.zeros((0,), dtype=np.int32), np.zeros((0, 1), dtype=np.int32), 0, 0, 0, 0, [], [])
    return ISWASlotState(0x414D4C4C, 1, list(range(n_cells)), kv_base, kv_swa)


def test_stringer_power_law_recovery() -> None:
    rng = np.random.default_rng(7)
    d = 200
    ks = np.arange(1, d + 1, dtype=np.float64)
    # Construct exact lambda_k = k^-1.0 spectrum -> singular values k^-0.5
    U, _ = np.linalg.qr(rng.normal(size=(500, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    X = (U * (ks ** -0.5)) @ V.T
    out = fit_stringer_criticality(X, k_min=5, k_max=150)
    assert abs(out["alpha"] - 1.0) < 0.03
    assert out["r2"] > 0.995
    assert out["predicted_sleep_ratio"] >= 2.0


def test_posthoc_mla_joint_beats_per_head_and_preserves_krope_bos_frontier() -> None:
    sl = _make_fake_keqv_slot(n_cells=1024, n_head_kv=4, n_layers=2)
    vn = [np.frombuffer(sl.kv_base.k_layers[i][2], dtype=np.float16).reshape(1024, 4, 640)[:, :, 128:512].astype(np.float32) for i in range(2)]
    b_joint = fit_posthoc_mla_basis(vn, rank=64, mode="joint", start_cell=16, end_margin=64)
    b_ph = fit_posthoc_mla_basis(vn, rank=64, mode="per_head", start_cell=16, end_margin=64)
    assert b_joint[0]["var_captured"] > b_ph[0]["var_captured"] + 0.15

    sl_j, diag_j = apply_posthoc_mla_to_f16_slot(sl, b_joint, n_head_kv=4, preserve_prefix=32, preserve_tail=256)
    sl_p, diag_p = apply_posthoc_mla_to_f16_slot(sl, b_ph, n_head_kv=4, preserve_prefix=32, preserve_tail=256)
    assert diag_j["mean_vnope_rel_l2_err"] < diag_p["mean_vnope_rel_l2_err"]

    orig = np.frombuffer(sl.kv_base.k_layers[0][2], dtype=np.float16).reshape(1024, 4, 640)
    proj = np.frombuffer(sl_j.kv_base.k_layers[0][2], dtype=np.float16).reshape(1024, 4, 640)
    # K_rope, V_rope_src, BOS prefix [0:32], and frontier [768:] must be 100% bit-identical!
    assert np.array_equal(orig[:, :, :128], proj[:, :, :128])
    assert np.array_equal(orig[:, :, 512:640], proj[:, :, 512:640])
    assert np.array_equal(orig[:32], proj[:32])
    assert np.array_equal(orig[768:], proj[768:])


def test_hypersphere_contrast_restoration_conserves_radius_and_lifts_tail_contrast() -> None:
    sl = _make_fake_keqv_slot(n_cells=1600, n_head_kv=2, n_layers=1)
    sl_r, diag = restore_hypersphere_contrast_f16_slot(sl, n_head_kv=2, alpha_restore=0.8, window=256, mode="contrast_inflate", preserve_prefix=32, preserve_tail=256)
    assert diag["tail_mean_contrast_gain"] > 1.05
    orig = np.frombuffer(sl.kv_base.k_layers[0][2], dtype=np.float16).reshape(1600, 2, 640)
    rest = np.frombuffer(sl_r.kv_base.k_layers[0][2], dtype=np.float16).reshape(1600, 2, 640)
    # Norms strictly conserved on hypersphere!
    n0 = np.linalg.norm(orig[32:1344, :, 128:512].astype(np.float32), axis=-1)
    n1 = np.linalg.norm(rest[32:1344, :, 128:512].astype(np.float32), axis=-1)
    assert float(np.max(np.abs(n1 - n0) / (n0 + 1e-6))) < 0.01
    # Tail local contrast increased!
    tail0 = orig[1000:1300, 0, 128:512].astype(np.float32)
    tail1 = rest[1000:1300, 0, 128:512].astype(np.float32)
    c0 = float(np.mean(np.linalg.norm(tail0 - tail0.mean(axis=0, keepdims=True), axis=-1)))
    c1 = float(np.mean(np.linalg.norm(tail1 - tail1.mean(axis=0, keepdims=True), axis=-1)))
    assert c1 > c0 * 1.05


def test_event_boundary_detection_finds_synthetic_topic_shifts() -> None:
    rng = np.random.default_rng(99)
    N = 1800
    v = np.zeros((N, 1, 64), dtype=np.float32)
    c1 = rng.normal(size=64).astype(np.float32)
    c2 = -c1
    c3 = rng.normal(size=64).astype(np.float32)
    v[:600, 0] = c1 + 0.2 * rng.normal(size=(600, 64)).astype(np.float32)
    v[600:1150, 0] = c2 + 0.2 * rng.normal(size=(550, 64)).astype(np.float32)
    v[1150:, 0] = c3 + 0.2 * rng.normal(size=(650, 64)).astype(np.float32)
    out = detect_event_boundaries([v], layer_indices=[0], window=48, min_spacing=200, z_thresh=1.5, preserve_prefix=64, preserve_tail=200)
    bpos = [b["pos"] for b in out["boundaries"]]
    assert any(abs(p - 600) <= 20 for p in bpos)
    assert any(abs(p - 1150) <= 20 for p in bpos)


def test_per_head_spatial_bimodality_separates_unanimous_vs_split_heads() -> None:
    # Unanimous: all 8 heads strongly pick sector 2!
    recs_clean = [
        {"kind": "lse", "step": 1, "name": "phase_lse_cart0_raw_l23", "vals": [9.0] * 8},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart1_raw_l23", "vals": [5.0] * 8},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart2_raw_l23", "vals": [8.5] * 8},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart3_raw_l23", "vals": [5.1] * 8},
    ]
    # Split confab: 4 heads lock on sector 1, 4 heads lock on sector 2!
    recs_split = [
        {"kind": "lse", "step": 1, "name": "phase_lse_cart0_raw_l23", "vals": [9.0] * 8},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart1_raw_l23", "vals": [8.5, 8.4, 8.6, 8.3, 5.0, 5.1, 5.0, 5.2]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart2_raw_l23", "vals": [5.0, 5.2, 5.1, 5.0, 8.5, 8.6, 8.4, 8.3]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart3_raw_l23", "vals": [4.9] * 8},
    ]
    oc = compute_per_head_spatial_bimodality(recs_clean)
    os_ = compute_per_head_spatial_bimodality(recs_split)
    assert oc["by_layer"]["23"]["jsd_heads"] < 1e-4
    assert oc["by_layer"]["23"]["head_split_ratio"] == 0.0
    assert os_["by_layer"]["23"]["jsd_heads"] > 0.50
    assert os_["by_layer"]["23"]["head_split_ratio"] == 0.5
