"""PhaseAttn: Co-Rotating Pre-RoPE Gauge KV-Cache Compression, PhaseLoRA, & Shared-Carrier Swarm Memory."""

from phase_attn.cache import PhaseAttnCache, PhaseAttnConfig, PRESETS
from phase_attn.diagnostics import measure_rope_gauge_physics
from phase_attn.gauge import extract_wo_column_norms, rope_rewind, rope_unwind
from phase_attn.lattices import (
    get_codebook,
    make_randomized_hadamard,
    pack_indices,
    unpack_indices,
)
from phase_attn.lora import (
    KV_INVARIANT_TARGET_MODULES,
    PHASE_LORA_TARGET_MODULES,
    STEPhaseAttnCache,
    effective_linear_column_norms,
    is_kv_invariant_lora,
    ste_lattice_quantize,
    ste_llamacpp_e8_quantize,
    unwrap_backbone,
)
from phase_attn.packet import load_phase_packet, save_phase_packet
from phase_attn.receipts import canonical_receipt_hash, seal_receipt, verify_receipt

__version__ = "4.0.0"

__all__ = [
    "KV_INVARIANT_TARGET_MODULES",
    "PHASE_LORA_TARGET_MODULES",
    "PRESETS",
    "PhaseAttnCache",
    "PhaseAttnConfig",
    "STEPhaseAttnCache",
    "__version__",
    "canonical_receipt_hash",
    "effective_linear_column_norms",
    "extract_wo_column_norms",
    "get_codebook",
    "is_kv_invariant_lora",
    "load_phase_packet",
    "make_randomized_hadamard",
    "measure_rope_gauge_physics",
    "pack_indices",
    "rope_rewind",
    "rope_unwind",
    "save_phase_packet",
    "seal_receipt",
    "ste_lattice_quantize",
    "ste_llamacpp_e8_quantize",
    "unpack_indices",
    "unwrap_backbone",
    "verify_receipt",
]
