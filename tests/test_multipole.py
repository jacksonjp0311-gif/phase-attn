"""Unit tests for PhaseAttn v10.0 Law X Fast Multipole Attention & L4 Sleep Consolidation."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from phase_attn.multipole import (
    attend_l4_consolidated,
    build_multipole_archive,
    consolidate_l4_sleep,
    multipole_attention,
)


def test_2moment_multipole_finds_hidden_needle_that_1moment_misses() -> None:
    """Verify Law X: a rare needle inside 64 noisy keys is caught by 2-moment radius bound but missed by 1-moment mean!"""
    rng = np.random.default_rng(2026)
    hkv, hq, T, D = 2, 4, 4096, 128
    scale = 1.0 / math.sqrt(float(D))

    # Background haystack with slight coherent drift in block 30 (decoy mean!), needle buried in block 7!
    k = rng.normal(0.0, 0.7, size=(hkv, T, D)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(hkv, T, D)).astype(np.float32)

    needle_dir = rng.normal(0.0, 1.0, size=(D,)).astype(np.float32)
    needle_dir /= np.linalg.norm(needle_dir)
    needle_val = np.ones((D,), dtype=np.float32) * 5.0

    # Plant ONE razor-sharp needle at token 7*64 + 19 inside block 7 (mean over 64 tokens gets diluted 64x!)
    needle_tok = 7 * 64 + 19
    k[:, needle_tok, :] = needle_dir * 12.0
    v[:, needle_tok, :] = needle_val

    # Make decoy blocks slightly positively correlated on average so naive 1-moment mean ranks them higher!
    for bi in range(15, 25):
        k[:, bi * 64 : (bi + 1) * 64, :] += needle_dir[None, None, :] * 0.45

    q = np.tile((needle_dir * 6.0)[None, :], (hq, 1))
    arch = build_multipole_archive(k, v, block_size=64)

    o_exact, _ = multipole_attention(q, k, v, arch, scale=scale, routing_mode="exact_oracle")
    o_1m, _ = multipole_attention(q, k, v, arch, scale=scale, top_blocks=6, routing_mode="naive_1m")
    o_2m, meta_2m = multipole_attention(q, k, v, arch, scale=scale, top_blocks=6, routing_mode="thermodynamic_2m")

    err_1m = float(np.mean(np.abs(o_exact - o_1m)))
    err_2m = float(np.mean(np.abs(o_exact - o_2m)))
    assert meta_2m["expanded_frac"] < 0.15
    assert err_2m < 0.05, f"2-moment multipole should recover exact needle output, got err={err_2m}"
    assert err_1m > 10.0 * err_2m, f"1-moment naive pooling should miss needle vs 2-moment ({err_1m} vs {err_2m})"


def test_l4_sleep_consolidation_compresses_and_preserves_needles() -> None:
    rng = np.random.default_rng(77)
    hkv, hq, T, D = 2, 4, 2048, 128
    scale = 1.0 / math.sqrt(float(D))

    k = rng.normal(0.0, 0.5, size=(hkv, T, D)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(hkv, T, D)).astype(np.float32)
    needle_pos = 733
    needle_dir = rng.normal(0.0, 1.0, size=(D,)).astype(np.float32)
    needle_dir /= np.linalg.norm(needle_dir)
    k[:, needle_pos, :] = needle_dir * 8.0
    v[:, needle_pos, :] = 4.0

    l4 = consolidate_l4_sleep(k, v, keep_exact_frac=0.15, block_size=16)
    assert l4["token_compression_x"] >= 4.0
    assert needle_pos in l4["kept_exact_positions"]

    q = np.tile((needle_dir * 5.0)[None, :], (hq, 1))
    arch = build_multipole_archive(k, v, block_size=64)
    o_exact, _ = multipole_attention(q, k, v, arch, scale=scale, routing_mode="exact_oracle")
    o_l4 = attend_l4_consolidated(q, l4, scale=scale)
    cos = float(np.dot(o_exact.ravel(), o_l4.ravel()) / (np.linalg.norm(o_exact) * np.linalg.norm(o_l4) + 1e-8))
    assert cos > 0.995, f"L4 sleep consolidated output should match exact needle retrieval, cos={cos}"
