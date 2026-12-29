"""PhaseAttn: Co-Rotating Pre-RoPE Gauge KV-Cache Compression via Spherical Lattice VQ."""

from phase_attn.cache import PhaseAttnCache, PhaseAttnConfig, PRESETS
from phase_attn.diagnostics import measure_rope_gauge_physics
from phase_attn.gauge import extract_wo_column_norms, rope_rewind, rope_unwind
from phase_attn.lattices import (
    get_codebook,
    make_randomized_hadamard,
    pack_indices,
    unpack_indices,
)
from phase_attn.receipts import canonical_receipt_hash, seal_receipt, verify_receipt

__version__ = "1.1.0"

__all__ = [
    "PRESETS",
    "PhaseAttnCache",
    "PhaseAttnConfig",
    "__version__",
    "canonical_receipt_hash",
    "extract_wo_column_norms",
    "get_codebook",
    "make_randomized_hadamard",
    "measure_rope_gauge_physics",
    "pack_indices",
    "rope_rewind",
    "rope_unwind",
    "seal_receipt",
    "unpack_indices",
    "verify_receipt",
]
