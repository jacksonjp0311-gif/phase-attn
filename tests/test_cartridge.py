"""Unit tests for PhaseAttn v10.0 Law IX Multi-Cartridge .phasepkt Algebra (Gate 2)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from phase_attn.cartridge import (
    GGML_TYPE_F16,
    GGML_TYPE_PHASE_E8,
    GGML_TYPE_PHASE_Q2,
    GGML_TYPE_PHASE_Q3,
    H64,
    ISWASlotState,
    KVCacheBlock,
    compose_gemma4_cartridges,
    dequantize_phase_e8,
    dequantize_phase_q2,
    dequantize_phase_q3,
    pack_phasepkt_cartridge,
    parse_iswa_slot,
    quantize_phase_e8,
    quantize_phase_q2,
    quantize_phase_q3,
    serialize_iswa_slot,
    shift_gemma4_keqv_rope_blocks,
    shift_gemma4_swa_rope_blocks,
    unpack_phasepkt_cartridge,
)


def test_sylvester_h64_involution_and_e8_codec_roundtrip() -> None:
    err = float(np.max(np.abs(H64 @ H64 - np.eye(64, dtype=np.float32))))
    assert err < 1e-5

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(8, 256)).astype(np.float32)

    q3_b = quantize_phase_q3(x)
    assert q3_b.shape == (8, 4 * 26)
    x_q3 = dequantize_phase_q3(q3_b)
    # 3-bit Lloyd-Max Gaussian SNR: alpha ~ 0.966 -> MSE ~ 0.035
    assert float(np.mean((x - x_q3) ** 2)) < 0.045

    q2_b = quantize_phase_q2(x)
    assert q2_b.shape == (8, 4 * 18)
    x_q2 = dequantize_phase_q2(q2_b)
    # 2-bit Lloyd-Max Gaussian SNR: alpha ~ 0.885 -> MSE ~ 0.117
    assert float(np.mean((x - x_q2) ** 2)) < 0.14

    e8_b = quantize_phase_e8(x)
    assert e8_b.shape == (8, 2 * 18)
    x_e8 = dequantize_phase_e8(e8_b)
    # 1.125-bit E8 spherical packing SNR: alpha ~ 0.68 -> MSE ~ 0.32
    assert float(np.mean((x - x_e8) ** 2)) < 0.36

    # SWA U(1) RoPE phase shift roundtrip (+17476 then -17476 on 8 KV heads x 256 dims)
    xs = rng.normal(0.0, 1.0, size=(4, 8 * 256)).astype(np.float32)
    sf = xs.astype(np.float16).tobytes()
    s1 = shift_gemma4_swa_rope_blocks(sf, 4, GGML_TYPE_F16, 8 * 256 * 2, delta_pos=17476)
    s2 = shift_gemma4_swa_rope_blocks(s1, 4, GGML_TYPE_F16, 8 * 256 * 2, delta_pos=-17476)
    rec = np.frombuffer(s2, dtype=np.float16).astype(np.float32).reshape(4, 8 * 256)
    assert float(np.max(np.abs(rec - xs.astype(np.float16).astype(np.float32)))) < 5e-3


def test_u1_rope_gauge_shift_exact_and_preserves_nope_bytes() -> None:
    rng = np.random.default_rng(2026)
    n_cells, n_hkv = 16, 2
    raw_f32 = rng.normal(0.0, 1.0, size=(n_cells, n_hkv, 640)).astype(np.float32)
    f16_bytes = raw_f32.astype(np.float16).tobytes()
    k_size_row = n_hkv * 640 * 2

    # Forward +1000 then inverse -1000 must recover exact FP16 K_rope AND leave 512 NoPE/V dims bit-identical!
    s_fwd = shift_gemma4_keqv_rope_blocks(f16_bytes, n_cells, GGML_TYPE_F16, k_size_row, delta_pos=1000, n_head_kv=n_hkv)
    s_back = shift_gemma4_keqv_rope_blocks(s_fwd, n_cells, GGML_TYPE_F16, k_size_row, delta_pos=-1000, n_head_kv=n_hkv)

    orig_u8 = np.frombuffer(f16_bytes, dtype=np.uint8).reshape(n_cells, n_hkv, 1280)
    fwd_u8 = np.frombuffer(s_fwd, dtype=np.uint8).reshape(n_cells, n_hkv, 1280)
    # 80% tail [256:1280] = V_nope(384) + V_rope_src(128) MUST be bit-for-bit identical!
    assert np.array_equal(orig_u8[:, :, 256:], fwd_u8[:, :, 256:])

    rec_f32 = np.frombuffer(s_back, dtype=np.float16).astype(np.float32).reshape(n_cells, n_hkv, 640)
    assert float(np.max(np.abs(rec_f32 - raw_f32.astype(np.float16).astype(np.float32)))) < 5e-3


def test_iswa_slot_roundtrip_and_3mode_cartridge_composition() -> None:
    rng = np.random.default_rng(99)

    def make_fake_slot(n_tok: int, seed_off: int) -> ISWASlotState:
        x = rng.normal(0.0, 1.0, size=(n_tok, 2 * 640)).astype(np.float32)
        kb = quantize_phase_e8(x).tobytes()
        ks = 2 * (640 // 128) * 18  # 180 bytes/row
        kv_base = KVCacheBlock(
            n_stream=1,
            cell_count=n_tok,
            pos=np.arange(n_tok, dtype=np.int32),
            seq_ids=np.zeros(n_tok, dtype=np.int32),
            v_trans=0,
            n_layer=2,
            n_rot_k=64,
            n_rot_v=64,
            k_layers=[(GGML_TYPE_PHASE_E8, ks, kb), (GGML_TYPE_PHASE_E8, ks, kb)],
            v_layers=[],
        )
        swa_k = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float16).tobytes()
        kv_swa = KVCacheBlock(
            n_stream=1,
            cell_count=4,
            pos=np.arange(n_tok - 4, n_tok, dtype=np.int32),
            seq_ids=np.zeros(4, dtype=np.int32),
            v_trans=0,
            n_layer=1,
            n_rot_k=64,
            n_rot_v=64,
            k_layers=[(GGML_TYPE_F16, 512, swa_k)],
            v_layers=[(GGML_TYPE_F16, 512, swa_k)],
        )
        return ISWASlotState(magic=0x6C6C7371, version=1, tokens=[2] + [100 + seed_off + i for i in range(n_tok - 1)], kv_base=kv_base, kv_swa=kv_swa)

    sa = make_fake_slot(12, 0)
    sb = make_fake_slot(10, 50)
    raw_a = serialize_iswa_slot(sa)
    sa_rt = parse_iswa_slot(raw_a, base_is_keqv=True)
    assert sa_rt.tokens == sa.tokens
    assert sa_rt.kv_base.cell_count == 12
    assert sa_rt.kv_base.k_layers[0][2] == sa.kv_base.k_layers[0][2]

    for mode in ("gauge_shift", "dual_origin_parallel", "raw_concat_no_shift"):
        sab = compose_gemma4_cartridges(sa, sb, mode=mode, skip_b_prefix=1)
        assert sab.kv_base.cell_count == 12 + 9
        assert len(sab.tokens) == 12 + 9
        if mode == "dual_origin_parallel":
            assert int(sab.kv_base.pos[12]) == 1
        else:
            assert int(sab.kv_base.pos[12]) == 12
        pkt, sha = pack_phasepkt_cartridge(serialize_iswa_slot(sab), {"mode": mode})
        raw_out, meta_out, sha2 = unpack_phasepkt_cartridge(pkt)
        assert sha == sha2 and meta_out["mode"] == mode and len(raw_out) > 100
