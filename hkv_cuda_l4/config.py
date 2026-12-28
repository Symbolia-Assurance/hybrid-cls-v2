# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions derived from / inspired by HorizonKV (HKV) NVMe L4 block storage
# architecture:
#   Copyright (c) 2026 Ash Hart
#   Licensed under the MIT License:
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

"""Configuration and 4 KiB-aligned NVMe L4 layout math for HKV-CUDA-L4."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DIRECT_IO_ALIGNMENT: int = 4096
DEFAULT_HMAC_DEV_SECRET: bytes = b"symbolia-hkv-cuda-l4-dev-secret-override-in-prod"
MIN_HMAC_SECRET_BYTES: int = 16
_PROCESS_EPHEMERAL_HMAC_SECRET: bytes = os.urandom(32)
QWEN4_35B_FULL_ATTN_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
DFLASH2_DEFAULT_MODEL_ID: str = "RedHatAI/Qwen4-35B-A3B-speculator.dflash2"
DFLASH2_QWEN4_TARGET_LAYERS: Tuple[int, ...] = (19, 23, 27, 31, 35)


def _default_hmac_secret() -> bytes:
    """Return ``HKV_HMAC_SECRET`` from env when set, else a per-process 256-bit CSPRNG secret.

    Never defaults to the published ``DEFAULT_HMAC_DEV_SECRET`` constant (fixes Issue #13).
    """
    env_val = os.environ.get("HKV_HMAC_SECRET", "").strip()
    if env_val:
        if env_val.startswith("hex:"):
            return bytes.fromhex(env_val[4:].strip())
        return env_val.encode("utf-8")
    return _PROCESS_EPHEMERAL_HMAC_SECRET


def ceil_align(n: int, align: int = DIRECT_IO_ALIGNMENT) -> int:
    """Round a non-negative byte size up to an exact multiple of ``align``."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if align <= 0:
        raise ValueError(f"align must be > 0, got {align}")
    if n == 0:
        return 0
    return ((n + align - 1) // align) * align


def ceil_4096(n: int) -> int:
    """Round ``n`` up to an exact multiple of 4,096 bytes (Linux O_DIRECT block)."""
    return ceil_align(n, DIRECT_IO_ALIGNMENT)


def _next_pow2_ge(n: int, minimum: int = 64) -> int:
    val = max(int(n), int(minimum))
    if val >= DIRECT_IO_ALIGNMENT:
        return ceil_4096(val)
    p = 1
    while p < val:
        p <<= 1
    return p


def compute_staggered_refresh_phases(
    num_full_attn_layers: int,
    refresh_interval: int,
) -> Tuple[int, ...]:
    """Compute HorizonKV v0.3.0 forward-staggered per-layer decode refresh phases.

    Distributes ``num_full_attn_layers`` evenly across ``[0, refresh_interval)``
    using ``phase_j = (j * ri) // n_layers`` so every layer remains fresh for at
    least ``ri`` decode steps and from step ``ri`` onward at most
    ``ceil(num_full_attn_layers / refresh_interval)`` layers refresh per step.
    """
    if isinstance(num_full_attn_layers, bool) or not isinstance(num_full_attn_layers, int) or num_full_attn_layers < 0:
        raise ValueError(f"num_full_attn_layers must be an int >= 0, got {num_full_attn_layers!r}")
    if isinstance(refresh_interval, bool) or not isinstance(refresh_interval, int) or refresh_interval <= 0:
        raise ValueError(f"refresh_interval must be an int >= 1, got {refresh_interval!r}")
    if num_full_attn_layers == 0:
        return ()
    return tuple((j * refresh_interval) // num_full_attn_layers for j in range(num_full_attn_layers))


def plan_exact_cold_block_tiles(
    row_block_lists: Sequence[Sequence[int]],
    max_blocks_per_tile: int = 2048,
) -> List[Tuple[int, int, List[int]]]:
    """Partition query rows ``0..S-1`` into contiguous exact tiles with bounded O(1) block residency.

    Unlike frequency truncation (which silently drops valid top-K winners when a chunk's union
    exceeds ``max_blocks_per_tile``), this packs whole contiguous row ranges ``[q0, q1)`` until
    admitting the next row would exceed ``max_blocks_per_tile`` unique blocks.

    Guarantees:
    - Every row ``i`` appears in exactly one tile ``(q0, q1, tile_blocks)``.
    - Every selected block in ``row_block_lists[i]`` is present in ``tile_blocks`` (0 dropped winners).
    - Every tile satisfies ``len(tile_blocks) <= max(max_blocks_per_tile, len(row_i))``.
    - Fast-path: when the whole chunk fits in ``<= max_blocks_per_tile``, returns a single tile.
    """
    if isinstance(max_blocks_per_tile, bool) or not isinstance(max_blocks_per_tile, int) or max_blocks_per_tile <= 0:
        raise ValueError(f"max_blocks_per_tile must be a positive int, got {max_blocks_per_tile!r}")
    s_len = len(row_block_lists)
    if s_len == 0:
        return []

    tiles: List[Tuple[int, int, List[int]]] = []
    cur_start = 0
    cur_union: Set[int] = set()

    for row_idx, row_blks in enumerate(row_block_lists):
        row_set = {int(b) for b in row_blks}
        if not row_set:
            continue
        if cur_union and len(cur_union | row_set) > max_blocks_per_tile:
            tiles.append((cur_start, row_idx, sorted(cur_union)))
            cur_start = row_idx
            cur_union = set(row_set)
        else:
            cur_union |= row_set

    tiles.append((cur_start, s_len, sorted(cur_union)))
    return tiles


def count_merged_spans(spans: Sequence[Tuple[int, int, int]]) -> int:
    """Count contiguous merged ``(seg_idx, global_start, count)`` runs."""
    if not spans:
        return 0
    ordered = sorted(spans, key=lambda x: (x[0], x[1]))
    merged_end: Optional[Tuple[int, int]] = None
    runs = 0
    for seg_idx, g_start, count in ordered:
        if count <= 0:
            continue
        if merged_end is not None and merged_end[0] == seg_idx and merged_end[1] >= g_start:
            merged_end = (seg_idx, max(merged_end[1], g_start + count))
        else:
            runs += 1
            merged_end = (seg_idx, g_start + count)
    return runs


@dataclass
class HKVCudaL4Config:
    """Configuration for the Linux O_DIRECT NVMe L4 block store and Qwen4 engine.

    Defaults match ``gr0010/Qwen4-35B-A3B-TableFree`` (40 layers total: 30 linear
    Gated DeltaNet layers + 10 full-attention layers at interval 4, G=2, D=256,
    4-token QSAIndexer blocks, 128-dim compressed index keys).
    """

    num_full_attn_layers: int = 10
    full_attn_layer_indices: Optional[Tuple[int, ...]] = None
    num_kv_heads: int = 2
    head_dim: int = 256
    block_size: int = 4
    indexer_head_dim: int = 128
    indexer_n_heads: int = 4
    indexer_topk_blocks: int = 512
    hot_pinned_max_blocks: int = 64
    decode_refresh_interval: int = 16
    use_direct_io: bool = True
    idx_host_lru_bytes: int = 0
    io_workers: int = 16
    idx_stream_chunk_blocks: int = 32768
    compaction_tombstone_threshold: float = 0.25
    hmac_secret: bytes = field(default_factory=_default_hmac_secret, repr=False)
    allow_insecure_dev_hmac_secret: bool = False
    nvme_root: str = "/var/tmp/hkv_nvme"
    pin_bounce_memory: bool = True
    dir_mode: int = 0o700
    file_mode: int = 0o600
    # v1.1.0: Level-2 DC-Box Super-Box pruning + sequential hot_state.bin fast cold open
    # v1.3.0: Raise default activation to 4096 superboxes (~1M tokens) + fragmentation &
    # exact-certificate guards so 133K-512K repos stay on contiguous full scan (avoids 2.17x
    # fragmented-read regression and eliminates uncertified box cuts).
    sbox_group_size: int = 64
    sbox_activation_min_sboxes: int = 4096
    sbox_top_k: int = 256
    sbox_max_merged_runs: int = 32
    sbox_require_exact_certificate: bool = True
    enable_hot_state_bundle: bool = True
    # v1.3.0 pure-O(1) storage & build optimizations (0 B permanent serving VRAM):
    # - max_extent_blocks: coalesce contiguous O_DIRECT KV reads up to 64 blocks (256 KiB scratch)
    # - writer_index_cache_max_bytes: ephemeral build-only index cache (<= 64 MiB), freed on seal()
    max_extent_blocks: int = 64
    writer_index_cache_max_bytes: int = 64 * 1024 * 1024
    # v1.2.0: MFlashKV-inspired 3-layer-ahead async NVMe prefetch + shared GPU page cache (opt-in)
    enable_async_prefetch: bool = False
    prefetch_lookahead_layers: int = 3
    prefetch_candidate_multiplier: float = 1.5
    shared_page_cache_mb: int = 0
    strict_reselect_sync_fallback: bool = True
    lookahead_patch_sha256: str = ""
    # v1.2.0: Zero-retraining adaptive tail-mass top-K widening ladder (e.g. (64, 128, 256, 512))
    adaptive_topk_ladder: Tuple[int, ...] = ()
    adaptive_tail_mass_threshold: float = 0.0
    # v1.3.0 (HorizonKV v0.3.0 MIT): Opt-in AES-256-GCM L4 AEAD + staggered per-layer decode refresh
    encrypt_l4: bool = False
    stagger_decode_refresh: bool = False
    # v1.4.0 (DFlash 2 Apache-2.0): Opt-in parallel block-diffusion speculative decoding
    enable_dflash2_speculative: bool = False
    dflash2_block_size: int = 8
    dflash2_target_layer_ids: Tuple[int, ...] = DFLASH2_QWEN4_TARGET_LAYERS
    dflash2_model_id: str = DFLASH2_DEFAULT_MODEL_ID

    def __post_init__(self) -> None:
        if self.num_full_attn_layers <= 0:
            raise ValueError(f"num_full_attn_layers must be > 0, got {self.num_full_attn_layers}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be > 0, got {self.num_kv_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {self.head_dim}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        if self.indexer_head_dim <= 0:
            raise ValueError(f"indexer_head_dim must be > 0, got {self.indexer_head_dim}")
        if self.indexer_n_heads <= 0:
            raise ValueError(f"indexer_n_heads must be > 0, got {self.indexer_n_heads}")
        if self.indexer_topk_blocks <= 0:
            raise ValueError(f"indexer_topk_blocks must be > 0, got {self.indexer_topk_blocks}")
        if self.hot_pinned_max_blocks < 0:
            raise ValueError(f"hot_pinned_max_blocks must be >= 0, got {self.hot_pinned_max_blocks}")
        if self.decode_refresh_interval <= 0:
            raise ValueError(f"decode_refresh_interval must be >= 1, got {self.decode_refresh_interval}")
        if self.idx_host_lru_bytes < 0:
            raise ValueError(f"idx_host_lru_bytes must be >= 0, got {self.idx_host_lru_bytes}")
        if self.io_workers <= 0:
            raise ValueError(f"io_workers must be >= 1, got {self.io_workers}")
        if self.idx_stream_chunk_blocks <= 0:
            raise ValueError(f"idx_stream_chunk_blocks must be >= 1, got {self.idx_stream_chunk_blocks}")
        if not (0.0 <= self.compaction_tombstone_threshold <= 1.0):
            raise ValueError(
                f"compaction_tombstone_threshold must be in [0.0, 1.0], got {self.compaction_tombstone_threshold}"
            )
        if not isinstance(self.hmac_secret, (bytes, bytearray)) or len(self.hmac_secret) == 0:
            raise ValueError("hmac_secret must be non-empty bytes")
        self.hmac_secret = bytes(self.hmac_secret)
        self.allow_insecure_dev_hmac_secret = bool(self.allow_insecure_dev_hmac_secret)
        if not self.allow_insecure_dev_hmac_secret:
            if self.hmac_secret == DEFAULT_HMAC_DEV_SECRET:
                raise ValueError(
                    "Refusing public hardcoded DEFAULT_HMAC_DEV_SECRET; supply a private >=16-byte "
                    "hmac_secret (or set HKV_HMAC_SECRET env, or allow_insecure_dev_hmac_secret=True "
                    "for offline dev fixtures only)."
                )
            if len(self.hmac_secret) < MIN_HMAC_SECRET_BYTES:
                raise ValueError(
                    f"hmac_secret must be >= {MIN_HMAC_SECRET_BYTES} bytes, got {len(self.hmac_secret)} "
                    "(or set allow_insecure_dev_hmac_secret=True for offline dev fixtures only)."
                )
        if self.sbox_group_size <= 0:
            raise ValueError(f"sbox_group_size must be > 0, got {self.sbox_group_size}")
        if self.sbox_activation_min_sboxes < 0:
            raise ValueError(
                f"sbox_activation_min_sboxes must be >= 0, got {self.sbox_activation_min_sboxes}"
            )
        if self.sbox_top_k <= 0:
            raise ValueError(f"sbox_top_k must be > 0, got {self.sbox_top_k}")
        if isinstance(self.sbox_max_merged_runs, bool) or self.sbox_max_merged_runs <= 0:
            raise ValueError(f"sbox_max_merged_runs must be > 0, got {self.sbox_max_merged_runs!r}")
        self.sbox_require_exact_certificate = bool(self.sbox_require_exact_certificate)
        if isinstance(self.max_extent_blocks, bool) or self.max_extent_blocks <= 0:
            raise ValueError(f"max_extent_blocks must be > 0, got {self.max_extent_blocks!r}")
        if isinstance(self.writer_index_cache_max_bytes, bool) or self.writer_index_cache_max_bytes < 0:
            raise ValueError(
                f"writer_index_cache_max_bytes must be >= 0, got {self.writer_index_cache_max_bytes!r}"
            )
        if isinstance(self.prefetch_lookahead_layers, bool) or self.prefetch_lookahead_layers < 0:
            raise ValueError(
                f"prefetch_lookahead_layers must be >= 0, got {self.prefetch_lookahead_layers}"
            )
        self.prefetch_candidate_multiplier = float(self.prefetch_candidate_multiplier)
        if (
            not math.isfinite(self.prefetch_candidate_multiplier)
            or self.prefetch_candidate_multiplier < 1.0
        ):
            raise ValueError(
                f"prefetch_candidate_multiplier must be finite and >= 1.0, got {self.prefetch_candidate_multiplier}"
            )
        if isinstance(self.shared_page_cache_mb, bool) or self.shared_page_cache_mb < 0:
            raise ValueError(
                f"shared_page_cache_mb must be >= 0, got {self.shared_page_cache_mb}"
            )
        self.enable_async_prefetch = bool(self.enable_async_prefetch)
        self.strict_reselect_sync_fallback = bool(self.strict_reselect_sync_fallback)
        self.lookahead_patch_sha256 = str(self.lookahead_patch_sha256 or "").strip().lower()
        self.adaptive_tail_mass_threshold = float(self.adaptive_tail_mass_threshold)
        if (
            not math.isfinite(self.adaptive_tail_mass_threshold)
            or not (0.0 <= self.adaptive_tail_mass_threshold <= 1.0)
        ):
            raise ValueError(
                f"adaptive_tail_mass_threshold must be in [0.0, 1.0], got {self.adaptive_tail_mass_threshold}"
            )
        raw_ladder = tuple(self.adaptive_topk_ladder) if self.adaptive_topk_ladder else ()
        validated_ladder = []
        for k_val in raw_ladder:
            if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val <= 0:
                raise ValueError(f"adaptive_topk_ladder entries must be positive ints, got {k_val!r}")
            if validated_ladder and k_val <= validated_ladder[-1]:
                raise ValueError(
                    f"adaptive_topk_ladder must be strictly ascending, got {raw_ladder!r}"
                )
            validated_ladder.append(int(k_val))
        self.adaptive_topk_ladder = tuple(validated_ladder)
        self.encrypt_l4 = bool(self.encrypt_l4)
        self.stagger_decode_refresh = bool(self.stagger_decode_refresh)
        self.enable_dflash2_speculative = bool(self.enable_dflash2_speculative)
        if (
            isinstance(self.dflash2_block_size, bool)
            or not isinstance(self.dflash2_block_size, int)
            or self.dflash2_block_size < 2
        ):
            raise ValueError(
                f"dflash2_block_size must be an int >= 2, got {self.dflash2_block_size!r}"
            )
        raw_df_layers = tuple(self.dflash2_target_layer_ids)
        if not raw_df_layers:
            raise ValueError("dflash2_target_layer_ids must be non-empty")
        validated_df_layers = []
        seen_df_layers = set()
        for lid in raw_df_layers:
            if isinstance(lid, bool) or not isinstance(lid, int) or lid < 0:
                raise ValueError(
                    f"dflash2_target_layer_ids entries must be non-negative ints, got {lid!r}"
                )
            if lid in seen_df_layers:
                raise ValueError(f"dflash2_target_layer_ids contains duplicate layer {lid}")
            seen_df_layers.add(lid)
            validated_df_layers.append(int(lid))
        self.dflash2_target_layer_ids = tuple(validated_df_layers)
        if not isinstance(self.dflash2_model_id, str) or not self.dflash2_model_id.strip():
            raise ValueError(f"dflash2_model_id must be a non-empty str, got {self.dflash2_model_id!r}")
        self.dflash2_model_id = self.dflash2_model_id.strip()

        if self.full_attn_layer_indices is not None:
            indices = tuple(int(i) for i in self.full_attn_layer_indices)
            if len(indices) != self.num_full_attn_layers:
                raise ValueError(
                    f"len(full_attn_layer_indices)={len(indices)} != num_full_attn_layers={self.num_full_attn_layers}"
                )
            if len(set(indices)) != len(indices):
                raise ValueError(f"full_attn_layer_indices contains duplicates: {indices}")
            self.full_attn_layer_indices = indices

    @property
    def resolved_full_attn_layer_indices(self) -> Tuple[int, ...]:
        """Concrete model layer indices for full-attention layers."""
        if self.full_attn_layer_indices is not None:
            return self.full_attn_layer_indices
        if self.num_full_attn_layers == len(QWEN4_35B_FULL_ATTN_LAYERS):
            return QWEN4_35B_FULL_ATTN_LAYERS
        return tuple(range(self.num_full_attn_layers))

    @property
    def kv_half_raw_bytes(self) -> int:
        """Unpadded byte length of one K (or one V) int8 block: G * B * D."""
        return self.num_kv_heads * self.block_size * self.head_dim

    @property
    def kv_raw_block_bytes(self) -> int:
        """Unpadded byte length of one K+V int8 block: 2 * G * B * D."""
        return 2 * self.kv_half_raw_bytes

    @property
    def kv_block_bytes(self) -> int:
        """Exact 4 KiB-aligned on-disk stride per block in ``L{li}.kv``.

        For Qwen4-35B-A3B (G=2, B=4, D=256): ``2 * 2 * 4 * 256 = 4,096 B``.
        For smaller toy models: zero-padded up to ``4,096 B`` so O_DIRECT
        alignment invariants are tested identically.
        """
        return ceil_4096(self.kv_raw_block_bytes)

    @property
    def idx_block_bytes(self) -> int:
        """Byte stride per block in ``L{li}.idx`` (int8 compressed QSAIndexer key)."""
        return self.indexer_head_dim

    @property
    def scl_kv_half_bytes(self) -> int:
        """Byte length of fp16 ``k_scales[G, B]`` (or ``v_scales[G, B]``) in ``.scl``."""
        return self.num_kv_heads * self.block_size * 2

    @property
    def scl_idx_scale_offset(self) -> int:
        """Byte offset of fp16 ``idx_scale`` inside a ``.scl`` block record."""
        return 2 * self.scl_kv_half_bytes

    @property
    def scl_salience_offset(self) -> int:
        """Byte offset of fp16 ``salience_score`` inside a ``.scl`` block record."""
        return self.scl_idx_scale_offset + 2

    @property
    def scl_flags_offset(self) -> int:
        """Byte offset of uint32 ``flags`` inside a ``.scl`` block record."""
        return self.scl_salience_offset + 2

    @property
    def scl_raw_block_bytes(self) -> int:
        """Unpadded byte size of one ``.scl`` record before power-of-2 padding."""
        return self.scl_flags_offset + 4

    @property
    def scl_block_bytes(self) -> int:
        """Fixed byte stride per block in ``L{li}.scl``.

        For Qwen4-35B-A3B (G=2, B=4): 16 (ks) + 16 (vs) + 2 (idx_scale) +
        2 (salience) + 4 (flags) + 24 (pad) = 64 B.
        Generalized via next power of two >= 64 (or ceil_4096 if >= 4096) so
        scale records never straddle 4 KiB O_DIRECT page boundaries.
        """
        return _next_pow2_ge(self.scl_raw_block_bytes, minimum=64)

    @property
    def bytes_per_block_per_layer(self) -> int:
        """Total logical NVMe bytes per 4-token block per full-attention layer.

        For Qwen4-35B-A3B: 4,096 (.kv) + 128 (.idx) + 64 (.scl) = 4,288 B.
        """
        return self.kv_block_bytes + self.idx_block_bytes + self.scl_block_bytes

    @property
    def shared_page_cache_bytes(self) -> int:
        """Exact byte budget for the optional multi-tenant ``SharedGPUPageCache``."""
        return int(self.shared_page_cache_mb) * 1024 * 1024

    def layout_signature(self) -> Dict[str, int]:
        """Exact binary layout metadata persisted inside HMAC-signed manifests."""
        return {
            "num_full_attn_layers": self.num_full_attn_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "block_size": self.block_size,
            "indexer_head_dim": self.indexer_head_dim,
            "kv_block_bytes": self.kv_block_bytes,
            "idx_block_bytes": self.idx_block_bytes,
            "scl_block_bytes": self.scl_block_bytes,
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize configuration for telemetry/logging (NEVER includes hmac_secret)."""
        return {
            "num_full_attn_layers": self.num_full_attn_layers,
            "full_attn_layer_indices": list(self.resolved_full_attn_layer_indices),
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "block_size": self.block_size,
            "indexer_head_dim": self.indexer_head_dim,
            "indexer_n_heads": self.indexer_n_heads,
            "indexer_topk_blocks": self.indexer_topk_blocks,
            "hot_pinned_max_blocks": self.hot_pinned_max_blocks,
            "decode_refresh_interval": self.decode_refresh_interval,
            "use_direct_io": self.use_direct_io,
            "idx_host_lru_bytes": self.idx_host_lru_bytes,
            "io_workers": self.io_workers,
            "idx_stream_chunk_blocks": self.idx_stream_chunk_blocks,
            "compaction_tombstone_threshold": self.compaction_tombstone_threshold,
            "nvme_root": self.nvme_root,
            "pin_bounce_memory": self.pin_bounce_memory,
            "kv_block_bytes": self.kv_block_bytes,
            "idx_block_bytes": self.idx_block_bytes,
            "scl_block_bytes": self.scl_block_bytes,
            "bytes_per_block_per_layer": self.bytes_per_block_per_layer,
            "enable_async_prefetch": self.enable_async_prefetch,
            "prefetch_lookahead_layers": self.prefetch_lookahead_layers,
            "prefetch_candidate_multiplier": self.prefetch_candidate_multiplier,
            "shared_page_cache_mb": self.shared_page_cache_mb,
            "strict_reselect_sync_fallback": self.strict_reselect_sync_fallback,
            "lookahead_patch_sha256": self.lookahead_patch_sha256,
            "adaptive_topk_ladder": list(self.adaptive_topk_ladder),
            "adaptive_tail_mass_threshold": self.adaptive_tail_mass_threshold,
            "encrypt_l4": self.encrypt_l4,
            "stagger_decode_refresh": self.stagger_decode_refresh,
            "enable_dflash2_speculative": self.enable_dflash2_speculative,
            "dflash2_block_size": self.dflash2_block_size,
            "dflash2_target_layer_ids": list(self.dflash2_target_layer_ids),
            "dflash2_model_id": self.dflash2_model_id,
        }

    @classmethod
    def for_qwen4_35b(cls, **overrides: Any) -> "HKVCudaL4Config":
        """Canonical preset for ``gr0010/Qwen4-35B-A3B-TableFree``."""
        params: Dict[str, Any] = {
            "num_full_attn_layers": 10,
            "full_attn_layer_indices": QWEN4_35B_FULL_ATTN_LAYERS,
            "num_kv_heads": 2,
            "head_dim": 256,
            "block_size": 4,
            "indexer_head_dim": 128,
            "indexer_n_heads": 4,
            "indexer_topk_blocks": 512,
            "hot_pinned_max_blocks": 64,
            "decode_refresh_interval": 16,
            "use_direct_io": True,
            "idx_host_lru_bytes": 0,
            "io_workers": 16,
            "compaction_tombstone_threshold": 0.25,
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def for_toy(cls, **overrides: Any) -> "HKVCudaL4Config":
        """Compact preset for CPU/GPU toy hybrid-model verification (still 4 KiB-aligned)."""
        params: Dict[str, Any] = {
            "num_full_attn_layers": 2,
            "full_attn_layer_indices": (1, 3),
            "num_kv_heads": 2,
            "head_dim": 32,
            "block_size": 4,
            "indexer_head_dim": 32,
            "indexer_n_heads": 2,
            "indexer_topk_blocks": 16,
            "hot_pinned_max_blocks": 4,
            "decode_refresh_interval": 4,
            "use_direct_io": True,
            "idx_host_lru_bytes": 0,
            "io_workers": 4,
            "idx_stream_chunk_blocks": 64,
            "compaction_tombstone_threshold": 0.25,
            "pin_bounce_memory": False,
        }
        params.update(overrides)
        return cls(**params)
