"""Unit tests for PhaseAttn v14.0 Live Vulkan Post-Hoc MLA (.phasemla PHMLA100 & Matrix Absorption Algebra)."""

from __future__ import annotations

import numpy as np
import pytest

from phase_attn.criticality import (
    fit_isotropic_full_mla_basis,
    load_phasemla_basis,
    save_phasemla_basis,
)


def _make_entangled_vcur(n_tok: int = 512, n_kv: int = 4, head_dim: int = 512, seed: int = 7) -> np.ndarray:
    """Create synthetic cross-head entangled V_cur with Stringer 1/k eigenspectrum."""
    rng = np.random.default_rng(seed)
    r_true = 192
    # Power-law eigenvalues lambda_k ~ 1 / k^1.1
    sigmas = 1.0 / (np.arange(1, r_true + 1, dtype=np.float32) ** 0.55)
    z = rng.standard_normal((n_tok, r_true)).astype(np.float32) * sigmas[None, :]
    W = rng.standard_normal((r_true, n_kv * head_dim)).astype(np.float32) / np.sqrt(r_true)
    v = (z @ W + 0.01 * rng.standard_normal((n_tok, n_kv * head_dim)).astype(np.float32)).reshape(n_tok, n_kv, head_dim)
    return v


def test_isotropic_hadamard_mla_balancing_and_orthonormality() -> None:
    v = _make_entangled_vcur(n_tok=512, n_kv=4, head_dim=512)
    basis_iso = fit_isotropic_full_mla_basis({5: v}, rank=256, balance="hadamard")
    rec = basis_iso["layers"][5]

    # Exact orthonormality: U_enc @ U_enc^T == I_rank
    u_enc = rec["u_enc"]  # [256, 2048]
    gram = u_enc @ u_enc.T
    assert np.max(np.abs(gram - np.eye(256, dtype=np.float32))) < 2e-4

    # Hadamard balancing collapses Stringer block-RMS imbalance dramatically
    assert rec["blk_rms_ratio_raw"] > 2.5
    assert rec["blk_rms_ratio_iso"] < 1.15
    assert rec["var_explained"] > 0.98


def test_matrix_absorption_exact_attention_equivalence() -> None:
    """Verify exact equivalence between explicit KV decompression and zero-decompression Matrix-Absorbed MLA."""
    rng = np.random.default_rng(42)
    n_kv, n_gqa, head_dim, r_mla = 4, 8, 512, 256
    n_head = n_kv * n_gqa
    n_tok = 64

    v_train = _make_entangled_vcur(n_tok=384, n_kv=n_kv, head_dim=head_dim, seed=11)
    basis = fit_isotropic_full_mla_basis({5: v_train}, rank=r_mla, balance="hadamard")
    rec = basis["layers"][5]
    u_enc = rec["u_enc"].astype(np.float64)   # [r, 2048]
    u_q = rec["u_q"].astype(np.float64)       # [H, r, 384]
    u_out = rec["u_out"].astype(np.float64)   # [H, 512, r]

    # Random test tokens: Q_cur [n_head, 512], K_rope [n_tok, H, 128], V_cur [n_tok, H, 512], gK [512]
    q_cur = rng.standard_normal((n_head, head_dim))
    k_rope = rng.standard_normal((n_tok, n_kv, 128))
    v_cur = _make_entangled_vcur(n_tok=n_tok, n_kv=n_kv, head_dim=head_dim, seed=99).astype(np.float64)
    gK = rng.uniform(0.5, 2.0, size=(head_dim,))

    # 1. Explicit decompressed reconstruction path
    c_t = v_cur.reshape(n_tok, -1) @ u_enc.T  # [n_tok, r]
    v_hat = (c_t @ u_enc).reshape(n_tok, n_kv, head_dim)

    q_rope = np.concatenate([q_cur[:, 0:64], q_cur[:, 256:320]], axis=-1)  # [n_head, 128]
    g_nope = np.concatenate([gK[64:256], gK[320:512]], axis=-1)
    q_nope_g = np.concatenate([q_cur[:, 64:256], q_cur[:, 320:512]], axis=-1) * g_nope[None, :]  # [n_head, 384]

    out_explicit = np.zeros((n_head, head_dim), dtype=np.float64)
    for qh in range(n_head):
        h = qh // n_gqa
        vh_nope = np.concatenate([v_hat[:, h, 64:256], v_hat[:, h, 320:512]], axis=-1)
        logits = k_rope[:, h, :] @ q_rope[qh] + vh_nope @ q_nope_g[qh]
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        out_explicit[qh] = w @ v_hat[:, h, :]

    # 2. Zero-decompression Matrix-Absorbed path (exact llama.cpp v14.0 graph!)
    out_absorbed = np.zeros((n_head, head_dim), dtype=np.float64)
    for qh in range(n_head):
        h = qh // n_gqa
        q_lat = u_q[h] @ q_nope_g[qh]  # [r]
        logits = k_rope[:, h, :] @ q_rope[qh] + c_t @ q_lat
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        o_lat = w @ c_t  # [r]
        out_absorbed[qh] = u_out[h] @ o_lat  # [512]

    max_diff = float(np.max(np.abs(out_explicit - out_absorbed)))
    assert max_diff < 1e-11


def test_phasemla_binary_roundtrip_and_tamper_rejection(tmp_path) -> None:
    v5 = _make_entangled_vcur(n_tok=256, n_kv=2, head_dim=512, seed=1)
    v11 = _make_entangled_vcur(n_tok=256, n_kv=2, head_dim=512, seed=2)
    basis = fit_isotropic_full_mla_basis({5: v5, 11: v11}, rank=256, balance="hadamard")

    p = tmp_path / "test_basis.phasemla"
    meta = save_phasemla_basis(basis, p, dtype="f16")
    assert meta["n_layers"] == 2
    assert len(meta["payload_sha256"]) == 64

    loaded = load_phasemla_basis(p)
    assert loaded["n_head_kv"] == 2
    assert loaded["rank"] == 256
    assert loaded["rope_dims"] == 128
    assert loaded["payload_sha256"] == meta["payload_sha256"]
    assert np.array_equal(loaded["layers"][5]["u_enc"], basis["layers"][5]["u_enc"].astype(np.float16))
    assert np.array_equal(loaded["layers"][11]["u_q"], basis["layers"][11]["u_q"].astype(np.float16))
    assert np.array_equal(loaded["layers"][11]["u_out"], basis["layers"][11]["u_out"].astype(np.float16))

    # 1-bit tamper must fail SHA-256 verification
    bad = bytearray(p.read_bytes())
    bad[-1] ^= 0x01
    p_bad = tmp_path / "tampered.phasemla"
    p_bad.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="SHA-256"):
        load_phasemla_basis(p_bad)
