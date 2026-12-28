# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Configuration primitives for Hybrid CLS-v2 O(1) Constant-Memory KV-Cache."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Tuple

LEGACY_INSECURE_DEFAULT_HMAC_KEY: bytes = b"hybrid-cls-v2-isolation-default-v1"
MIN_ISOLATION_HMAC_KEY_BYTES: int = 16
_PROCESS_EPHEMERAL_HMAC_KEY: bytes = os.urandom(32)


def _default_isolation_hmac_key() -> bytes:
    """Return ``CLSV2_HMAC_KEY`` from env when set, else a per-process 256-bit CSPRNG secret (Issue #13)."""
    env_val = os.environ.get("CLSV2_HMAC_KEY", "").strip()
    if env_val:
        if env_val.startswith("hex:"):
            return bytes.fromhex(env_val[4:].strip())
        return env_val.encode("utf-8")
    return _PROCESS_EPHEMERAL_HMAC_KEY

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


@dataclass
class CLSV2Config:
    """Configuration for Hybrid CLS-v2 O(1) constant-memory serving register.

    Memory partition (strictly independent of context length L):
      - Neocortex fast-weights (Delta W): >= (1 - hippocampus_max_fraction) of budget_bytes (>= 90%)
      - Hippocampus episodic store + WholeSymbolSpillBoundary: <= hippocampus_max_fraction of budget_bytes (<= 10%)
    """

    budget_bytes: int = 32 * 1024 * 1024
    hippocampus_max_fraction: float = 0.10
    tau_noise_bpb: float = 5.5
    bloom_bytes: int = 128
    bloom_saturation_threshold: float = 0.50
    lora_targets: Tuple[str, ...] = DEFAULT_LORA_TARGETS
    fp32_router_guard: bool = True
    ttt_steps: int = 1
    window_span_bytes: int = 24
    session_cache_kv: bool = True
    kv_quant_bits: int = 4

    # Streaming & routing parameters
    salience_mode: str = "hybrid"  # "intrinsic" (0 regex/AST) | "hybrid" | "plugins"
    chunk_size: int = 256
    chunk_overlap: int = 32
    beta_entropy: float = 0.5
    noise_temp: float = 0.35
    flank_inner: int = 16
    flank_outer: int = 64

    # Neocortex adaptation parameters
    ttt_lr: float = 3e-3
    ttt_weight_decay: float = 1e-2
    ttt_grad_clip: float = 1.0
    ttt_micro_chunk_size: int = 0  # 0 = full chunk speed; set e.g. 192 for <24 GiB 35B prefill (RTX 4090)
    lm_head_chunk_size: int = 128
    lora_alpha: float = 1.0
    max_lora_rank: int = 32
    neocortex_dtype: str = "int8"
    use_hypernet_init: bool = True

    # Hippocampus episodic & spill boundary parameters
    tail_fraction: float = 0.20
    max_hippocampus_tokens: int = 1536
    max_episodic_spans: int = 24
    bloom_num_hashes: int = 4
    min_evict_excess_bits: float = 18.0
    excess_bits_spill_threshold: float = 48.0
    noise_dominant_threshold: float = 0.80

    # Per-repo cryptographic isolation & determinism (Issue #13: CSPRNG default, never public constant)
    isolation_hmac_key: bytes = field(
        default_factory=_default_isolation_hmac_key, repr=False
    )
    allow_insecure_dev_hmac_key: bool = False
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.budget_bytes < 1024:
            raise ValueError(f"budget_bytes must be >= 1024, got {self.budget_bytes}")
        if not (0.0 < self.hippocampus_max_fraction <= 0.10):
            raise ValueError(
                f"hippocampus_max_fraction must be in (0, 0.10], got {self.hippocampus_max_fraction}"
            )
        if self.bloom_bytes < 64:
            raise ValueError(
                f"bloom_bytes must be >= 64 (512 bits minimum to avoid saturation), got {self.bloom_bytes}"
            )
        if not (0.05 <= self.bloom_saturation_threshold <= 0.90):
            raise ValueError(
                f"bloom_saturation_threshold must be in [0.05, 0.90], got {self.bloom_saturation_threshold}"
            )
        if self.kv_quant_bits not in (4, 8):
            raise ValueError(f"kv_quant_bits must be 4 or 8, got {self.kv_quant_bits}")
        if self.window_span_bytes < 4:
            raise ValueError(f"window_span_bytes must be >= 4, got {self.window_span_bytes}")
        if self.ttt_steps < 0:
            raise ValueError(f"ttt_steps must be >= 0, got {self.ttt_steps}")
        if self.ttt_micro_chunk_size < 0:
            raise ValueError(
                f"ttt_micro_chunk_size must be >= 0, got {self.ttt_micro_chunk_size}"
            )
        if not isinstance(self.isolation_hmac_key, (bytes, bytearray)) or len(self.isolation_hmac_key) == 0:
            raise ValueError("isolation_hmac_key must be non-empty bytes")
        self.isolation_hmac_key = bytes(self.isolation_hmac_key)
        self.allow_insecure_dev_hmac_key = bool(self.allow_insecure_dev_hmac_key)
        if not self.allow_insecure_dev_hmac_key:
            if self.isolation_hmac_key == LEGACY_INSECURE_DEFAULT_HMAC_KEY:
                raise ValueError(
                    "Refusing public hardcoded legacy default HMAC key; supply a private >=16-byte "
                    "isolation_hmac_key (or set CLSV2_HMAC_KEY env, or allow_insecure_dev_hmac_key=True "
                    "for offline dev fixtures only)."
                )
            if len(self.isolation_hmac_key) < MIN_ISOLATION_HMAC_KEY_BYTES:
                raise ValueError(
                    f"isolation_hmac_key must be >= {MIN_ISOLATION_HMAC_KEY_BYTES} bytes, "
                    f"got {len(self.isolation_hmac_key)}"
                )
        if self.lm_head_chunk_size < 0:
            raise ValueError(
                f"lm_head_chunk_size must be >= 0, got {self.lm_head_chunk_size}"
            )
        if self.neocortex_dtype not in ("int8", "fp8"):
            raise ValueError(
                f"neocortex_dtype must be 'int8' or 'fp8', got {self.neocortex_dtype!r}"
            )
        if self.salience_mode not in ("intrinsic", "hybrid", "plugins"):
            raise ValueError(
                f"salience_mode must be 'intrinsic', 'hybrid', or 'plugins', got {self.salience_mode!r}"
            )
        if not isinstance(self.lora_targets, tuple):
            self.lora_targets = tuple(self.lora_targets)
        if len(self.lora_targets) == 0:
            raise ValueError("lora_targets must be non-empty")
        if self.hippocampus_budget_bytes < self.spill_boundary_bytes:
            raise ValueError(
                f"Hippocampus budget ({self.hippocampus_budget_bytes} B) is smaller than "
                f"spill boundary ({self.spill_boundary_bytes} B). Increase budget_bytes."
            )

    @property
    def spill_boundary_bytes(self) -> int:
        """Exact fixed byte footprint of WholeSymbolSpillBoundary (Bloom + 4x float32 stats)."""
        return int(self.bloom_bytes) + 16

    @property
    def hippocampus_budget_bytes(self) -> int:
        """Hard upper bound (<= 10% of budget_bytes) for Hippocampus + SpillBoundary combined."""
        return int(self.budget_bytes * self.hippocampus_max_fraction)

    @property
    def neocortex_budget_bytes(self) -> int:
        """Budget allocated to Neocortex fast weights (>= 90% of budget_bytes, minus container headroom)."""
        return max(0, int(self.budget_bytes) - self.hippocampus_budget_bytes)
