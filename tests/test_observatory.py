"""Unit tests for PhaseAttn v10.0 Thermodynamic Intelligence Observatory (Gate 0)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from phase_attn.observatory import (
    compute_auroc,
    compute_ei_phase_portrait,
    parse_observatory_log,
    simulate_moe_router_thermodynamics,
)


def test_parse_ndjson_and_ei_phase_portrait(tmp_path: Path) -> None:
    ln_nf = math.log(512.0)
    log_file = tmp_path / "diag.ndjson"
    rows = [
        # Excitatory layer 5 (phi_f ~ +2.5)
        {"kind": "lse", "step": 0, "pos": 1024, "name": "phase_lse_f_l5", "nh": 4, "vals": [ln_nf + 2.5] * 4},
        {"kind": "lse", "step": 0, "pos": 1024, "name": "phase_lse_a_raw_l5", "nh": 4, "vals": [ln_nf + 2.0] * 4},
        # Inhibitory negative-cone layer 53 (phi_f ~ -0.2, archive dominates)
        {"kind": "lse", "step": 0, "pos": 1024, "name": "phase_lse_f_l53", "nh": 4, "vals": [ln_nf - 0.2] * 4},
        {"kind": "lse", "step": 0, "pos": 1024, "name": "phase_lse_a_raw_l53", "nh": 4, "vals": [ln_nf + 2.5] * 4},
        # MoE router telemetry
        {"kind": "moe", "step": 0, "pos": 1024, "name": "ffn_moe_logits-5", "n_exp": 128, "entropy": 3.42, "top1_p": 0.14, "top8_sum_p": 0.61, "margin_8_9": 0.35},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    recs = parse_observatory_log(log_file)
    assert len(recs) == 5
    portrait = compute_ei_phase_portrait(recs, n_front=512, cone_threshold=1.0)
    assert portrait["n_lse_layers"] == 2
    assert portrait["n_moe_layers"] == 1
    assert portrait["layers"]["5"]["phase"] == "excitatory_aligned"
    assert portrait["layers"]["5"]["inhibitory_cone_frac"] == 0.0
    assert portrait["layers"]["53"]["phase"] == "inhibitory_negative_cone"
    assert portrait["layers"]["53"]["inhibitory_cone_frac"] == 1.0
    assert portrait["layers"]["53"]["df_arch_minus_front_mean"] > 2.0
    assert portrait["moe_layers"]["5"]["entropy_mean"] == 3.42


def test_parse_legacy_stderr_format(tmp_path: Path) -> None:
    log_file = tmp_path / "stderr.log"
    log_file.write_text(
        "[PHASE_DIAG_LSE] name=phase_lse_f_l11 nh=2 mean=8.500000 min=8.000000 max=9.000000 vals=8.0000,9.0000\n"
        "[PHASE_DIAG_LSE] name=phase_lse_a_raw_l11 nh=2 mean=7.500000 min=7.000000 max=8.000000 vals=7.0000,8.0000\n",
        encoding="utf-8",
    )
    recs = parse_observatory_log(log_file)
    assert len(recs) == 2
    assert recs[0]["layer"] == 11
    portrait = compute_ei_phase_portrait(recs, n_front=512)
    assert portrait["layers"]["11"]["phase"] == "excitatory_aligned"


def test_compute_auroc_exact() -> None:
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert abs(compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9


def test_moe_router_thermodynamics_variance_match_preserves_entropy() -> None:
    rng = np.random.default_rng(1234)
    logits = rng.normal(0.0, 2.2, size=(16, 128))
    res = simulate_moe_router_thermodynamics(logits, top_k=8, alpha_values=(0.90, 0.6801), n_trials=48, seed=7)
    assert res["n_experts"] == 128
    row_e8 = res["sweep"][-1]
    # Unscaled quantization shrinks logits -> inflates router entropy; variance-matched beta = alpha^-0.5 restores entropy!
    assert abs(row_e8["entropy_delta_var_matched"]) < abs(row_e8["entropy_delta_raw"])
