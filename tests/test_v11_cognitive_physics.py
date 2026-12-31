"""CPU unit tests for PhaseAttn v11.0 Active Cognitive Physics utilities."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from phase_attn.cartridge import (
    GGML_TYPE_F16,
    shift_gemma4_keqv_rope_blocks,
    shift_gemma4_swa_rope_blocks,
)
from phase_attn.observatory import (
    PreSpeechInterruptController,
    compute_spearman_rho,
    extract_cartridge_lse,
)


def test_prespeech_interrupt_controller_states() -> None:
    ctrl = PreSpeechInterruptController(
        df_trap_ceiling=0.05,
        df_confident_floor=0.45,
        moe_entropy_alarm=4.205,
    )
    trap = ctrl.classify({"df_mean": -0.62, "moe_H_mean": 4.18})
    assert trap["state"] == "confident_trap" and trap["interrupt"] is False

    conf = ctrl.classify({"df_mean": 0.56, "moe_H_mean": 4.17})
    assert conf["state"] == "confident_grounded" and conf["interrupt"] is False

    twi_df = ctrl.classify({"df_mean": 0.398, "moe_H_mean": 4.211})
    assert twi_df["state"] == "twilight_interrupt" and twi_df["interrupt"] is True
    assert len(twi_df["reasons"]) == 2

    twi_moe = ctrl.classify({"df_mean": 0.50, "moe_H_mean": 4.215})
    assert twi_moe["state"] == "twilight_interrupt" and twi_moe["interrupt"] is True


def test_extract_cartridge_lse_and_fermi_dirac_prob() -> None:
    recs = [
        {"kind": "lse", "step": 10, "name": "phase_lse_cart0_raw_l23", "mean": 11.0},
        {"kind": "lse", "step": 10, "name": "phase_lse_cart1_raw_l23", "mean": 11.2},
        {"kind": "lse", "step": 10, "name": "phase_lse_cart0_l23", "mean": 10.0},
        {"kind": "lse", "step": 10, "name": "phase_lse_cart1_l23", "mean": 12.2},
    ]
    out = extract_cartridge_lse(recs, step_index=0)
    assert abs(out["raw_f1_minus_f0_mean"] - 0.2) < 1e-4
    assert abs(out["eff_f1_minus_f0_mean"] - 2.2) < 1e-4
    assert out["predicted_p_cart1"] > 0.89


def test_compute_spearman_rho_monotonic() -> None:
    x = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
    y = [0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.0]
    assert compute_spearman_rho(x, y) > 0.999
    assert compute_spearman_rho(x, list(reversed(y))) < -0.999


def test_f16_unmixed_rope_shift_group_law() -> None:
    """Verify Law I U(1) group law R(+d) o R(-d) == I on primal F16 (is_hadamard=False)."""
    rng = np.random.default_rng(123)
    # Global K=V: 4 cells x 2 heads x 640 dims f16
    x = rng.normal(0.0, 1.0, size=(4, 2, 640)).astype(np.float16)
    raw = x.tobytes()
    s1 = shift_gemma4_keqv_rope_blocks(raw, 4, GGML_TYPE_F16, 2 * 640 * 2, delta_pos=15000, is_hadamard=False)
    s2 = shift_gemma4_keqv_rope_blocks(s1, 4, GGML_TYPE_F16, 2 * 640 * 2, delta_pos=-15000, is_hadamard=False)
    x_rt = np.frombuffer(s2, dtype=np.float16).reshape(4, 2, 640)
    # 80% NoPE/V subspace [128:640] must be 100% bit-identical!
    assert np.array_equal(x[:, :, 128:], x_rt[:, :, 128:])
    # 20% K_rope subspace [0:128] must invert within fp16 rounding!
    assert float(np.max(np.abs(x[:, :, :128].astype(np.float32) - x_rt[:, :, :128].astype(np.float32)))) < 0.02

    # SWA: 4 cells x 8 heads x 256 dims f16
    xs = rng.normal(0.0, 1.0, size=(4, 8, 256)).astype(np.float16)
    r1 = shift_gemma4_swa_rope_blocks(xs.tobytes(), 4, GGML_TYPE_F16, 8 * 256 * 2, delta_pos=15000, is_hadamard=False)
    r2 = shift_gemma4_swa_rope_blocks(r1, 4, GGML_TYPE_F16, 8 * 256 * 2, delta_pos=-15000, is_hadamard=False)
    xs_rt = np.frombuffer(r2, dtype=np.float16).reshape(4, 8, 256)
    assert float(np.max(np.abs(xs.astype(np.float32) - xs_rt.astype(np.float32)))) < 0.02
