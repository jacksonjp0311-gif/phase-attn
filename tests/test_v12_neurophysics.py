"""CPU unit tests for PhaseAttn v12.0 neurophysics (Time-Cells, PCON Projector, Specific Heat & Spatial Tomography)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from phase_attn.cartridge import GGML_TYPE_F16, ISWASlotState, KVCacheBlock
from phase_attn.neurophysics import (
    PCON_MAGIC,
    compute_specific_heat_and_spatial_tomography,
    export_q_cone_projector,
    extract_time_cell_subspace,
    inject_time_cell_chronology,
    unpack_keqv_vnope,
)


def _make_synthetic_f16_slot(n_cells: int = 256, n_layers: int = 2) -> ISWASlotState:
    rng = np.random.default_rng(7)
    k_layers = []
    pos = np.arange(n_cells, dtype=np.int32)
    t_log = np.log(np.maximum(1.0, pos.astype(np.float32)))
    for _ in range(n_layers):
        x = rng.normal(0.0, 0.5, size=(n_cells, 2, 640)).astype(np.float32)
        # Inject synthetic logarithmic time-cell neuron at head 0 coord 193!
        x[:, 0, 128 + 193] = 2.0 * t_log + rng.normal(0.0, 0.1, size=(n_cells,))
        k_layers.append((GGML_TYPE_F16, 2 * 640 * 2, np.ascontiguousarray(x.astype(np.float16)).tobytes()))
    base = KVCacheBlock(1, n_cells, pos, np.zeros(n_cells, np.int32), 0, n_layers, 0, 0, k_layers, [])
    swa = KVCacheBlock(1, 0, np.zeros(0, np.int32), np.zeros(0, np.int32), 0, 0, 0, 0, [], [])
    return ISWASlotState(1, 1, list(range(n_cells)), base, swa)


def test_time_cell_extraction_and_surgery_preserves_krope() -> None:
    sl = _make_synthetic_f16_slot(n_cells=320, n_layers=2)
    vn = unpack_keqv_vnope(sl)
    tc = extract_time_cell_subspace(vn, layer_ids=[5, 11], neuron_r_thresh=0.50)
    assert tc["layers"]["5"]["max_1dim_abs_r"] > 0.95
    assert tc["layers"]["5"]["top_time_cells"][0]["coord"] == 193

    # Inject +2.0 shift along coord 193 ONLY
    clk = np.zeros((2, 384), dtype=np.float32)
    clk[0, 193] = 1.0
    sl2 = inject_time_cell_chronology(sl, {5: clk}, delta_log_pos=2.0, start_cell=10, end_cell=50, layer_ids=[5, 11])
    x0 = np.frombuffer(sl.kv_base.k_layers[0][2], dtype=np.float16).reshape(320, 2, 640)
    x1 = np.frombuffer(sl2.kv_base.k_layers[0][2], dtype=np.float16).reshape(320, 2, 640)
    # K_rope [0:128] and V_rope_src [512:640] must be 100% bit-identical!
    assert np.array_equal(x0[:, :, :128], x1[:, :, :128])
    assert np.array_equal(x0[:, :, 512:], x1[:, :, 512:])
    # V_nope coord 193 inside [10:50] must shift by +2.0
    diff = x1[10:50, 0, 128 + 193].astype(np.float32) - x0[10:50, 0, 128 + 193].astype(np.float32)
    assert abs(float(np.mean(diff)) - 2.0) < 0.02


def test_export_q_cone_projector_binary_format(tmp_path: Path) -> None:
    sl = _make_synthetic_f16_slot(n_cells=256, n_layers=2)
    out_p = tmp_path / "cone.pcon"
    st = export_q_cone_projector(sl, out_p, rank=8, mode="top_pc", layer_ids=[5, 11])
    raw = out_p.read_bytes()
    magic, n_ent, dim = struct.unpack_from("<III", raw, 0)
    assert magic == PCON_MAGIC and n_ent == 2 and dim == 384
    assert st["bytes"] == len(raw)
    # Check symmetry of exported matrix D
    lid, nhkv = struct.unpack_from("<iI", raw, 12)
    assert lid == 5 and nhkv == 2
    d0 = np.frombuffer(raw, dtype="<f4", count=384 * 384, offset=20).reshape(384, 384)
    assert float(np.max(np.abs(d0 - d0.T))) < 1e-6


def test_specific_heat_and_spatial_tomography() -> None:
    # Exact quadratic check: F(beta) = 10 + 0.5 * 4.0 * (beta - 1)^2 -> C_V = 4.0!
    recs = [
        {"kind": "lse", "step": 1, "name": "phase_lse_cv_lo_l23", "vals": [10.02, 10.02]},
        {"kind": "lse", "step": 1, "name": "phase_lse_a_raw_l23", "vals": [10.00, 10.00]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cv_hi_l23", "vals": [10.02, 10.02]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart0_raw_l23", "vals": [12.0, 12.0]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart1_raw_l23", "vals": [11.9, 9.0]},
        {"kind": "lse", "step": 1, "name": "phase_lse_cart2_raw_l23", "vals": [8.0, 8.0]},
    ]
    out = compute_specific_heat_and_spatial_tomography(recs, step_index=0, delta_beta=0.10)
    assert abs(out["cv_by_layer"]["23"]["cv_mean"] - 4.0) < 1e-3
    assert out["spatial_by_layer"]["23"]["n_sectors"] == 3
    assert abs(out["spatial_by_layer"]["23"]["margin_12_mean"] - 1.55) < 1e-3
