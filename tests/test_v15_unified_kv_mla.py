"""Unit tests for PhaseAttn v15.0 Universal Unified [K | V] Post-Hoc True MLA (PHMLA200)."""

from __future__ import annotations

import numpy as np
import pytest

from phase_attn.criticality import (
    fit_isotropic_unified_kv_mla_basis,
    load_phasemla_basis,
    save_phasemla_basis,
)


def test_unified_kv_mla_matrix_absorption_and_isotropy(tmp_path):
    rng = np.random.default_rng(1501)
    # Simulate Muse-Glimmer global layer: H_kv=2, head_dim=128, pure NoPE (rope_dims=0)
    # K and V have completely different RMS scales (0.25 vs 4.0) and share a 64-d Stringer power-law latent!
    T = 1024
    z = rng.standard_normal((T, 96)).astype(np.float32) * (1.0 / np.sqrt(np.arange(1, 97, dtype=np.float32)))
    wk = rng.standard_normal((96, 256)).astype(np.float32) * 0.25
    wv = rng.standard_normal((96, 256)).astype(np.float32) * 4.0
    K = (z @ wk + rng.standard_normal((T, 256)).astype(np.float32) * 0.01).reshape(T, 2, 128)
    V = (z @ wv + rng.standard_normal((T, 256)).astype(np.float32) * 0.15).reshape(T, 2, 128)

    basis = fit_isotropic_unified_kv_mla_basis({3: K}, {3: V}, rank=128, balance="hadamard", rope_dims=0)
    rec = basis["layers"][3]
    assert rec["var_explained"] > 0.99
    assert rec["blk_rms_ratio_raw"] > 1.8
    assert rec["blk_rms_ratio_iso"] < 1.05

    # Exact Matrix Absorption check in FP64
    u_enc = rec["u_enc"].astype(np.float64)   # [128, 512]
    u_q = rec["u_q"].astype(np.float64)       # [2, 128, 128]
    u_out = rec["u_out"].astype(np.float64)   # [2, 128, 128]

    kv_cat = np.concatenate([K[:16].reshape(16, 256), V[:16].reshape(16, 256)], axis=1).astype(np.float64)
    c_lat = kv_cat @ u_enc.T  # [16, 128]
    q = rng.standard_normal((2, 128)).astype(np.float64)

    for h in range(2):
        # Absorbed key dot product: (U_q[h] @ q[h])^T c_lat
        q_abs = u_q[h] @ q[h]  # [128]
        scores_abs = c_lat @ q_abs
        # Explicit decompressed K_hat: c_lat @ U_q[h]
        k_hat = c_lat @ u_q[h]  # [16, 128]
        scores_exp = k_hat @ q[h]
        assert np.max(np.abs(scores_abs - scores_exp)) < 1e-11

        # Value readout equivalence
        w = np.exp(scores_abs - scores_abs.max())
        w /= w.sum()
        o_abs = u_out[h] @ (w @ c_lat)
        v_hat = c_lat @ u_out[h].T
        o_exp = w @ v_hat
        assert np.max(np.abs(o_abs - o_exp)) < 1e-11

    # PHMLA200 serialization & 1-bit tamper rejection
    out_p = tmp_path / "glimmer_test.phasemla"
    meta = save_phasemla_basis(basis, out_p, dtype="f16")
    assert meta["version"] == 2
    loaded = load_phasemla_basis(out_p)
    assert loaded["version"] == 2
    assert loaded["rank"] == 128
    assert loaded["layers"][3]["u_enc"].shape == (128, 512)
    assert loaded["layers"][3]["u_q"].shape == (2, 128, 128)
    assert loaded["layers"][3]["u_out"].shape == (2, 128, 128)

    bad = bytearray(out_p.read_bytes())
    bad[-1] ^= 0x01
    bad_p = tmp_path / "tampered.phasemla"
    bad_p.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="SHA-256"):
        load_phasemla_basis(bad_p)


def test_unified_kv_mla_superbus_auto_exemption():
    rng = np.random.default_rng(1502)
    T = 600
    z = rng.standard_normal((T, 32)).astype(np.float32)
    k_ent = (z @ rng.standard_normal((32, 256)).astype(np.float32)).reshape(T, 2, 128)
    v_ent = (z @ rng.standard_normal((32, 256)).astype(np.float32)).reshape(T, 2, 128)
    # Orthogonal Super-Bus layer: K and V completely independent!
    k_bus = rng.standard_normal((T, 2, 128)).astype(np.float32)
    v_bus = rng.standard_normal((T, 2, 128)).astype(np.float32)

    basis = fit_isotropic_unified_kv_mla_basis(
        {3: k_ent, 35: k_bus},
        {3: v_ent, 35: v_bus},
        rank=128,
        balance="hadamard",
        rope_dims=0,
        superbus_r2_floor=0.30,
    )
    assert 3 in basis["layers"]
    assert 35 not in basis["layers"]
    assert basis["exempted_layers"] == [35]


def test_pure_nope_swa_norm_rope_group_property_and_composition():
    from phase_attn.cartridge import (
        GGML_TYPE_F16,
        ISWASlotState,
        KVCacheBlock,
        compose_pure_nope_iswa_cartridges,
        shift_swa_rope_norm_f16,
    )

    rng = np.random.default_rng(1503)
    x = rng.standard_normal((16, 2, 128)).astype(np.float16)
    raw = x.tobytes()
    # Exact U(1) group law: R(d1) R(d2) == R(d1 + d2) and R(d) R(-d) == I
    s_fwd = shift_swa_rope_norm_f16(raw, 16, 512, delta_pos=321, n_head_kv=2, head_dim=128, freq_base=500_000.0)
    s_back = shift_swa_rope_norm_f16(s_fwd, 16, 512, delta_pos=-321, n_head_kv=2, head_dim=128, freq_base=500_000.0)
    x_rec = np.frombuffer(s_back, dtype=np.float16).reshape(16, 2, 128).astype(np.float32)
    assert np.max(np.abs(x_rec - x.astype(np.float32))) < 5e-3

    # Pure-NoPE composition: global K and V are 100% bit-identical memcpy!
    def mk_slot(n: int, seed: int) -> ISWASlotState:
        r = np.random.default_rng(seed)
        k_g = r.standard_normal((n, 2, 128)).astype(np.float16).tobytes()
        v_g = r.standard_normal((n, 2, 128)).astype(np.float16).tobytes()
        k_s = r.standard_normal((8, 2, 128)).astype(np.float16).tobytes()
        v_s = r.standard_normal((8, 2, 128)).astype(np.float16).tobytes()
        kb = KVCacheBlock(1, n, np.arange(n, dtype=np.int32), np.zeros(n, np.int32), 0, 1, 0, 0, [(GGML_TYPE_F16, 512, k_g)], [(GGML_TYPE_F16, 512, v_g)])
        ks = KVCacheBlock(1, 8, np.arange(n - 8, n, dtype=np.int32), np.zeros(8, np.int32), 0, 1, 0, 0, [(GGML_TYPE_F16, 512, k_s)], [(GGML_TYPE_F16, 512, v_s)])
        return ISWASlotState(1, 1, list(range(10, 10 + n)), kb, ks)

    sa = mk_slot(48, 10)
    sb = mk_slot(40, 20)
    comp = compose_pure_nope_iswa_cartridges(sa, sb, skip_b_prefix=8)
    assert comp.kv_base.cell_count == 48 + 32
    assert comp.kv_base.k_layers[0][2] == sa.kv_base.k_layers[0][2] + sb.kv_base.k_layers[0][2][8 * 512 :]
    assert comp.kv_base.v_layers[0][2] == sa.kv_base.v_layers[0][2] + sb.kv_base.v_layers[0][2][8 * 512 :]
    assert int(comp.kv_swa.pos[-1]) == 48 + 32 - 1
