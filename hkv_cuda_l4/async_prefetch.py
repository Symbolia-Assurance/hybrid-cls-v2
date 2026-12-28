# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# 3-layer-ahead async NVMe prefetch, shared GPU page cache coordination, and
# local GPU page reselection inspired by MFlashKV (Apache-2.0):
#   saladday1/Qwen4-35B-A3B-MFlashKV
#   Licensed under the Apache License, Version 2.0.
#
# Portions aligned with HorizonKV (HKV) NVMe L4 block storage architecture:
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

"""3-layer-ahead async NVMe prefetch + local GPU page reselection for HKV-CUDA-L4.

Architecture overview:
  1. ``build_lookahead_schedule`` maps every full-attention layer ``L`` to its
     trigger layer ``L_trigger`` (e.g. Qwen4-35B-A3B ``(3,7,...,39)`` ->
     ``(0,3), (4,7), ..., (36,39)``; ToyQwen4 ``(1,3)`` -> ``(0,1), (2,3)``).
  2. At ``L_trigger``, ``AsyncLookaheadPrefetcher.schedule_prefetch`` scores
     candidate blocks (either via a trained Apache-2.0 MFlashKV / ``hkv_bw_recipe``
     lookahead projection bound by ``lookahead_patch_sha256``, or zero-retraining
     fallback reusing layer ``L``'s frozen ``QSAIndexer`` query projection with
     oversampled ``K_prefetch = ceil(top_k * prefetch_candidate_multiplier)``).
  3. Before ANY ``O_DIRECT`` NVMe read is queued on the background
     ``ThreadPoolExecutor`` (plus optional CUDA H2D stream):
       - ``tombstoned_blocks`` are strictly masked to ``-inf`` and stripped
         (0 tombstoned blocks are EVER prefetched or inserted into cache).
       - ``SharedGPUPageCache`` hits are atomically pinned and skipped from I/O.
  4. At target layer ``L``, ``reselect_local`` waits on the in-flight future,
     applies exact ``q_idx(L)`` scoring with ``-inf`` tombstone masking AGAIN,
     picks the exact ``top_k`` locally with 0 extra NVMe reads on hit, and FAILS
     CLOSED with a synchronous ``O_DIRECT`` fallback for any rare unprefetched
     must-have block when ``strict_reselect_sync_fallback=True``
     (``tombstone_leaks == 0``, exact top-K parity).

Pure-stdlib importable: zero top-level ``torch`` / ``numpy`` / ``vllm`` imports.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .diff_manifest import PartitionTamperError
from .shared_page_cache import SharedGPUPageCache


def _validate_nonneg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_partition_id(partition_id: Any) -> str:
    if not isinstance(partition_id, str) or not partition_id.strip():
        raise ValueError("partition_id must be a non-empty HMAC-isolated string")
    return partition_id


def compute_lookahead_patch_sha256(
    metadata: Mapping[str, Any],
    tensor_bytes_map: Mapping[str, Union[bytes, bytearray, memoryview]],
) -> str:
    """Compute canonical deterministic SHA-256 over lookahead patch metadata + tensors.

    Matches ``hkv_bw_recipe.lookahead_trainer.compute_lookahead_patch_sha256``
    bit-for-bit without requiring PyTorch.
    """
    tensors: List[List[Any]] = []
    for k in sorted(tensor_bytes_map.keys(), key=str):
        raw = bytes(tensor_bytes_map[k])
        tensors.append([str(k), len(raw), hashlib.sha256(raw).hexdigest()])
    payload = json.dumps(
        {"metadata": dict(metadata), "tensors": tensors},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _iter_score_pairs(scores: Any) -> Tuple[List[Tuple[int, float]], int]:
    """Convert ``Mapping[int, float]``, ``Sequence[float]``, or 1D tensor to ``(bid, score)`` list."""
    if scores is None:
        return [], 0
    if isinstance(scores, Mapping):
        out: List[Tuple[int, float]] = []
        for k, v in scores.items():
            bid = int(k)
            if bid >= 0:
                out.append((bid, float(v)))
        return out, len(out)

    # Lazy support for 1D torch.Tensor / array-like without top-level torch import.
    tolist_fn = getattr(scores, "tolist", None)
    if callable(tolist_fn) and not isinstance(scores, (list, tuple, bytes, bytearray)):
        raw_vals = tolist_fn()
        if isinstance(raw_vals, list):
            return [(i, float(v)) for i, v in enumerate(raw_vals)], len(raw_vals)

    if isinstance(scores, Sequence) and not isinstance(scores, (str, bytes, bytearray)):
        return [(i, float(v)) for i, v in enumerate(scores)], len(scores)

    raise TypeError(
        f"Unsupported scores type {type(scores).__name__}; expected Mapping[int, float], Sequence[float], or 1D Tensor"
    )


def select_topk_with_tombstone_mask(
    scores: Any,
    k: int,
    tombstoned_blocks: Optional[Iterable[int]] = None,
) -> Tuple[List[int], int]:
    """Select top-K live block IDs after strictly masking tombstoned blocks to ``-inf``.

    Returns ``(selected_block_ids, masked_tombstone_count)``.
    Guarantees:
      - Every tombstoned block is assigned ``-math.inf`` BEFORE top-K selection.
      - Non-finite scores (``-inf``, ``+inf``, ``NaN``) are never selected.
      - Deterministic tie-breaking by ``(-score, block_id)``.
      - 0 tombstoned blocks ever leave this function.
    """
    k_int = int(k)
    if k_int <= 0 or scores is None:
        return [], 0

    tomb_set: Set[int] = {int(b) for b in tombstoned_blocks} if tombstoned_blocks else set()
    pairs, _ = _iter_score_pairs(scores)
    if not pairs:
        return [], 0

    masked_count = 0
    scored_live: List[Tuple[float, int]] = []
    for bid, raw_val in pairs:
        if bid < 0:
            continue
        if bid in tomb_set:
            val = -math.inf
            masked_count += 1
        else:
            val = raw_val
        if math.isfinite(val):
            scored_live.append((val, bid))

    if not scored_live:
        return [], masked_count

    scored_live.sort(key=lambda item: (-item[0], item[1]))
    top_ids = [bid for _, bid in scored_live[:k_int]]
    # Final fail-closed check: zero tombstoned blocks ever escape.
    clean_ids = [b for b in top_ids if b not in tomb_set]
    return clean_ids, masked_count


def select_adaptive_topk_with_tombstone_mask(
    scores: Any,
    ladder: Sequence[int] = (64, 128, 256, 512),
    mass_threshold: float = 0.95,
    tombstoned_blocks: Optional[Iterable[int]] = None,
    *,
    temperature: float = 1.0,
) -> Tuple[List[int], int, float, int]:
    """Zero-retraining adaptive tail-mass widening over a ``top_k`` ladder (e.g. ``64->128->256->512``).

    Invariants:
      - Masks every tombstoned block to ``-math.inf`` BEFORE softmax probability mass
        computation so tombstoned blocks neither escape nor distort captured mass.
      - Picks the smallest rung ``k`` in ``ladder`` whose cumulative softmax mass over all
        live finite blocks reaches ``mass_threshold`` (or widens smoothly to ``max(ladder)``
        when attention is diffuse).
      - Returns ``(selected_block_ids, chosen_k, captured_mass, masked_tombstone_count)``.
    """
    tau = float(mass_threshold)
    if not math.isfinite(tau) or not (0.0 < tau <= 1.0):
        raise ValueError(f"mass_threshold must be in (0.0, 1.0], got {mass_threshold!r}")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature!r}")

    clean_ladder: List[int] = []
    for raw_k in ladder:
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k <= 0:
            raise ValueError(f"ladder entries must be positive ints, got {raw_k!r}")
        if clean_ladder and raw_k <= clean_ladder[-1]:
            raise ValueError(f"ladder must be strictly ascending, got {list(ladder)!r}")
        clean_ladder.append(int(raw_k))
    if not clean_ladder:
        raise ValueError("ladder must be non-empty")
    if scores is None:
        return [], 0, 0.0, 0

    tomb_set: Set[int] = {int(b) for b in tombstoned_blocks} if tombstoned_blocks else set()
    pairs, _ = _iter_score_pairs(scores)
    if not pairs:
        return [], 0, 0.0, 0

    masked_count = 0
    scored_live: List[Tuple[float, int]] = []
    for bid, raw_val in pairs:
        if bid < 0:
            continue
        if bid in tomb_set:
            masked_count += 1
            continue
        if math.isfinite(raw_val):
            scored_live.append((raw_val, bid))

    if not scored_live:
        return [], 0, 0.0, masked_count

    scored_live.sort(key=lambda item: (-item[0], item[1]))
    max_score = scored_live[0][0]
    weights = [math.exp((val - max_score) / temp) for val, _ in scored_live]
    total_mass = sum(weights)
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        cap_k = min(clean_ladder[-1], len(scored_live))
        selected = [bid for _, bid in scored_live[:cap_k] if bid not in tomb_set]
        return selected, len(selected), 1.0, masked_count

    prefix_mass: List[float] = []
    running = 0.0
    for w in weights:
        running += w
        prefix_mass.append(running / total_mass)

    n_live = len(scored_live)
    chosen_k = min(clean_ladder[-1], n_live)
    captured_mass = prefix_mass[chosen_k - 1]
    for rung in clean_ladder:
        eff_k = min(rung, n_live)
        mass_at_k = prefix_mass[eff_k - 1]
        if mass_at_k >= tau or eff_k == n_live:
            chosen_k = eff_k
            captured_mass = mass_at_k
            break

    # Final fail-closed check: zero tombstoned blocks ever escape.
    clean_ids = [bid for _, bid in scored_live[:chosen_k] if bid not in tomb_set]
    return clean_ids, len(clean_ids), float(captured_mass), masked_count


@dataclass(frozen=True)
class LookaheadSchedule:
    """Immutable schedule mapping full-attention target layers to lookahead trigger layers."""

    full_attn_layer_indices: Tuple[int, ...]
    lookahead_layers: int
    pairs: Tuple[Tuple[int, int], ...]
    target_to_trigger: Mapping[int, int]
    trigger_to_targets: Mapping[int, Tuple[int, ...]]
    model_to_dense: Mapping[int, int]
    dense_to_model: Mapping[int, int]

    @property
    def num_full_attn_layers(self) -> int:
        return len(self.full_attn_layer_indices)

    def targets_for_trigger(self, trigger_model_layer: int) -> Tuple[int, ...]:
        """Return target full-attention model layers scheduled at ``trigger_model_layer``."""
        return self.trigger_to_targets.get(int(trigger_model_layer), ())

    def dense_targets_for_trigger(self, trigger_model_layer: int) -> Tuple[int, ...]:
        """Return dense full-attention indices ``[0..N-1]`` triggered at ``trigger_model_layer``."""
        return tuple(self.model_to_dense[m] for m in self.targets_for_trigger(trigger_model_layer))

    def trigger_for_target(self, target_model_layer: int) -> int:
        """Return trigger model layer for ``target_model_layer``."""
        t = int(target_model_layer)
        if t not in self.target_to_trigger:
            raise KeyError(f"target_model_layer={t} not in LookaheadSchedule {self.full_attn_layer_indices}")
        return self.target_to_trigger[t]

    def trigger_for_dense(self, dense_layer_idx: int) -> int:
        """Return trigger model layer for ``dense_layer_idx``."""
        d = int(dense_layer_idx)
        if d not in self.dense_to_model:
            raise KeyError(f"dense_layer_idx={d} not in LookaheadSchedule [0..{self.num_full_attn_layers})")
        return self.target_to_trigger[self.dense_to_model[d]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "full_attn_layer_indices": list(self.full_attn_layer_indices),
            "lookahead_layers": int(self.lookahead_layers),
            "pairs": [[int(tr), int(tg)] for tr, tg in self.pairs],
            "target_to_trigger": {str(k): int(v) for k, v in sorted(self.target_to_trigger.items())},
            "trigger_to_targets": {
                str(k): [int(x) for x in v] for k, v in sorted(self.trigger_to_targets.items())
            },
        }


def build_lookahead_schedule(
    full_attn_layer_indices: Sequence[int],
    lookahead_layers: int = 3,
    *,
    clamp_after_prev_full: bool = True,
) -> LookaheadSchedule:
    """Build exact ``L_trigger -> L_target`` lookahead schedule for hybrid models.

    Examples:
      - Qwen4-35B-A3B ``(3, 7, 11, 15, 19, 23, 27, 31, 35, 39)``, ``lookahead_layers=3`` ->
        ``((0, 3), (4, 7), (8, 11), (12, 15), (16, 19), (20, 23), (24, 27), (28, 31), (32, 35), (36, 39))``.
      - ToyQwen4 ``(1, 3)``, ``lookahead_layers=3`` (``clamp_after_prev_full=True``) ->
        ``((0, 1), (2, 3))`` (never triggers layer 3 before full-attn layer 1 runs).
      - With ``clamp_after_prev_full=False``, uses raw ``max(0, L - lookahead_layers)``.
    """
    la = _validate_nonneg_int("lookahead_layers", lookahead_layers)
    indices: List[int] = []
    seen: Set[int] = set()
    for raw_i in full_attn_layer_indices:
        li = _validate_nonneg_int("full_attn_layer_index", raw_i)
        if li in seen:
            raise ValueError(f"Duplicate full_attn_layer_index: {li}")
        if indices and li <= indices[-1]:
            raise ValueError(
                f"full_attn_layer_indices must be strictly ascending, got {list(full_attn_layer_indices)}"
            )
        seen.add(li)
        indices.append(li)

    pairs: List[Tuple[int, int]] = []
    target_to_trigger: Dict[int, int] = {}
    trigger_buckets: Dict[int, List[int]] = {}
    model_to_dense: Dict[int, int] = {}
    dense_to_model: Dict[int, int] = {}

    prev_full: Optional[int] = None
    for dense_idx, target_layer in enumerate(indices):
        raw_trigger = max(0, target_layer - la)
        if clamp_after_prev_full and prev_full is not None:
            trigger_layer = min(target_layer, max(prev_full + 1, raw_trigger))
        else:
            trigger_layer = raw_trigger
        pairs.append((trigger_layer, target_layer))
        target_to_trigger[target_layer] = trigger_layer
        trigger_buckets.setdefault(trigger_layer, []).append(target_layer)
        model_to_dense[target_layer] = dense_idx
        dense_to_model[dense_idx] = target_layer
        prev_full = target_layer

    trigger_to_targets: Dict[int, Tuple[int, ...]] = {
        tr: tuple(tgts) for tr, tgts in trigger_buckets.items()
    }
    return LookaheadSchedule(
        full_attn_layer_indices=tuple(indices),
        lookahead_layers=la,
        pairs=tuple(pairs),
        target_to_trigger=target_to_trigger,
        trigger_to_targets=trigger_to_targets,
        model_to_dense=model_to_dense,
        dense_to_model=dense_to_model,
    )


@dataclass(frozen=True)
class PrefetchPlan:
    """Descriptor for one scheduled background NVMe prefetch operation."""

    partition_id: str
    dense_layer_idx: int
    target_model_layer: int
    trigger_model_layer: int
    top_k: int
    k_prefetch: int
    candidate_block_ids: Tuple[int, ...]
    cache_hit_block_ids: Tuple[int, ...]
    nvme_fetch_block_ids: Tuple[int, ...]
    masked_tombstone_count: int
    used_trained_lookahead: bool
    lookahead_patch_sha256: str = ""
    scheduled_at_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dense_layer_idx": int(self.dense_layer_idx),
            "target_model_layer": int(self.target_model_layer),
            "trigger_model_layer": int(self.trigger_model_layer),
            "top_k": int(self.top_k),
            "k_prefetch": int(self.k_prefetch),
            "candidate_count": len(self.candidate_block_ids),
            "cache_hit_count": len(self.cache_hit_block_ids),
            "nvme_fetch_count": len(self.nvme_fetch_block_ids),
            "masked_tombstone_count": int(self.masked_tombstone_count),
            "used_trained_lookahead": bool(self.used_trained_lookahead),
            "lookahead_patch_sha256": self.lookahead_patch_sha256,
        }


@dataclass(frozen=True)
class ReselectionResult:
    """Result of local GPU page reselection (plus fail-closed sync fallback if needed)."""

    partition_id: str
    dense_layer_idx: int
    target_model_layer: int
    selected_block_ids: Tuple[int, ...]
    pages: Dict[int, Any]
    prefetched_hits: int
    cache_hits: int
    sync_fallback_block_ids: Tuple[int, ...]
    sync_fallback_blocks: int
    tombstone_leaks: int
    wait_ms: float
    reselect_ms: float
    sync_fallback_ms: float
    exact_topk_parity: bool
    adaptive_chosen_k: int = 0
    adaptive_captured_mass: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dense_layer_idx": int(self.dense_layer_idx),
            "target_model_layer": int(self.target_model_layer),
            "selected_count": len(self.selected_block_ids),
            "prefetched_hits": int(self.prefetched_hits),
            "cache_hits": int(self.cache_hits),
            "sync_fallback_blocks": int(self.sync_fallback_blocks),
            "tombstone_leaks": int(self.tombstone_leaks),
            "wait_ms": round(float(self.wait_ms), 4),
            "reselect_ms": round(float(self.reselect_ms), 4),
            "sync_fallback_ms": round(float(self.sync_fallback_ms), 4),
            "exact_topk_parity": bool(self.exact_topk_parity),
            "adaptive_chosen_k": int(self.adaptive_chosen_k),
            "adaptive_captured_mass": round(float(self.adaptive_captured_mass), 6),
        }


@dataclass(frozen=True)
class PrefetchTelemetry:
    """Strictly ZDR-clean cumulative telemetry for ``AsyncLookaheadPrefetcher``."""

    plans_scheduled: int
    plans_completed: int
    plans_cancelled: int
    candidates_proposed: int
    cache_hit_blocks: int
    nvme_prefetched_blocks: int
    local_reselect_hits: int
    sync_fallback_blocks: int
    tombstones_masked: int
    tombstone_leaks: int
    total_wait_ms: float
    total_prefetch_io_ms: float
    total_reselect_ms: float
    total_sync_fallback_ms: float
    lookahead_patch_sha256: str = ""
    shared_page_cache: Optional[Dict[str, Any]] = None

    @property
    def lookahead_hit_rate(self) -> float:
        denom = self.local_reselect_hits + self.sync_fallback_blocks
        if denom <= 0:
            return 0.0
        return float(self.local_reselect_hits) / float(denom)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "plans_scheduled": int(self.plans_scheduled),
            "plans_completed": int(self.plans_completed),
            "plans_cancelled": int(self.plans_cancelled),
            "candidates_proposed": int(self.candidates_proposed),
            "cache_hit_blocks": int(self.cache_hit_blocks),
            "nvme_prefetched_blocks": int(self.nvme_prefetched_blocks),
            "local_reselect_hits": int(self.local_reselect_hits),
            "sync_fallback_blocks": int(self.sync_fallback_blocks),
            "tombstones_masked": int(self.tombstones_masked),
            "tombstone_leaks": int(self.tombstone_leaks),
            "lookahead_hit_rate": round(self.lookahead_hit_rate, 6),
            "total_wait_ms": round(float(self.total_wait_ms), 4),
            "total_prefetch_io_ms": round(float(self.total_prefetch_io_ms), 4),
            "total_reselect_ms": round(float(self.total_reselect_ms), 4),
            "total_sync_fallback_ms": round(float(self.total_sync_fallback_ms), 4),
            "lookahead_patch_sha256": self.lookahead_patch_sha256,
        }
        if self.shared_page_cache is not None:
            out["shared_page_cache"] = dict(self.shared_page_cache)
        return out


@dataclass
class _InflightPrefetch:
    plan: PrefetchPlan
    future: Optional[Future]
    cache_hit_pages: Dict[int, Any]
    pinned_cache_hit_ids: List[int]
    tombstoned_blocks: Set[int]
    target_model_layer: int
    dense_layer_idx: int
    h2d_event: Optional[Any] = None
    h2d_device: Optional[Any] = None


def _extract_patch_sha256(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, Mapping):
        val = obj.get("lookahead_patch_sha256") or obj.get("patch_sha256") or ""
        return str(val).strip().lower()
    for attr in ("patch_sha256", "lookahead_patch_sha256"):
        val = getattr(obj, attr, None)
        if val:
            return str(val).strip().lower()
    return ""


def _create_cuda_h2d_stream(device: Any) -> Optional[Any]:
    """Lazily create a dedicated CUDA H2D stream when CUDA is available (0 top-level torch)."""
    if device is None:
        return None
    dev_str = str(device)
    if not dev_str.startswith("cuda"):
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.Stream(device=torch.device(device))
    except Exception:
        return None
    return None


def _record_cuda_event(stream: Any) -> Optional[Any]:
    if stream is None:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record(stream)
            return ev
    except Exception:
        return None
    return None


def _wait_cuda_event_and_record_pages(
    event: Any,
    device: Any,
    pages: Mapping[int, Any],
) -> None:
    """Sync current compute stream on ``event`` and record stream ownership on GPU tensors."""
    if event is None or device is None:
        return
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return
        cur_stream = torch.cuda.current_stream(dev)
        cur_stream.wait_event(event)

        def _rec(obj: Any) -> None:
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                obj.record_stream(cur_stream)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _rec(item)
            elif isinstance(obj, Mapping):
                for val in obj.values():
                    _rec(val)

        for page in pages.values():
            _rec(page)
    except Exception:
        return


class AsyncLookaheadPrefetcher:
    """3-layer-ahead async NVMe prefetcher with shared GPU page cache & local reselection."""

    def __init__(
        self,
        schedule: LookaheadSchedule,
        page_cache: Optional[SharedGPUPageCache] = None,
        *,
        top_k: int = 512,
        prefetch_candidate_multiplier: float = 1.5,
        strict_reselect_sync_fallback: bool = True,
        max_workers: int = 4,
        lookahead_q_proj: Optional[Any] = None,
        lookahead_patch_sha256: str = "",
        device: Optional[Any] = None,
    ) -> None:
        if not isinstance(schedule, LookaheadSchedule):
            raise TypeError(f"schedule must be a LookaheadSchedule, got {type(schedule).__name__}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive int, got {top_k!r}")
        mult = float(prefetch_candidate_multiplier)
        if not math.isfinite(mult) or mult < 1.0:
            raise ValueError(
                f"prefetch_candidate_multiplier must be finite and >= 1.0, got {prefetch_candidate_multiplier!r}"
            )
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers <= 0:
            raise ValueError(f"max_workers must be a positive int, got {max_workers!r}")

        self.schedule = schedule
        self.page_cache = page_cache
        self.top_k = int(top_k)
        self.prefetch_candidate_multiplier = mult
        self.strict_reselect_sync_fallback = bool(strict_reselect_sync_fallback)
        self.max_workers = int(max_workers)
        self.lookahead_q_proj = lookahead_q_proj
        self.device = device

        expected_sha = str(lookahead_patch_sha256 or "").strip().lower()
        actual_sha = _extract_patch_sha256(lookahead_q_proj)
        if expected_sha and lookahead_q_proj is not None:
            if not actual_sha or not hmac.compare_digest(expected_sha, actual_sha):
                raise PartitionTamperError(
                    f"lookahead_patch_sha256 mismatch: expected={expected_sha!r}, actual={actual_sha!r}"
                )
        self.lookahead_patch_sha256: str = expected_sha or actual_sha

        self._h2d_stream: Optional[Any] = _create_cuda_h2d_stream(device)
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="hkv-mflash-prefetch",
        )
        self._lock = threading.RLock()
        self._inflight: Dict[Tuple[str, int, str], _InflightPrefetch] = {}
        self._partition_epochs: Dict[str, int] = {}
        self._closed: bool = False

        # ZDR-clean cumulative telemetry
        self._plans_scheduled: int = 0
        self._plans_completed: int = 0
        self._plans_cancelled: int = 0
        self._candidates_proposed: int = 0
        self._cache_hit_blocks: int = 0
        self._nvme_prefetched_blocks: int = 0
        self._local_reselect_hits: int = 0
        self._sync_fallback_blocks: int = 0
        self._tombstones_masked: int = 0
        self._tombstone_leaks: int = 0
        self._total_wait_ms: float = 0.0
        self._total_prefetch_io_ms: float = 0.0
        self._total_reselect_ms: float = 0.0
        self._total_sync_fallback_ms: float = 0.0

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def has_trained_lookahead(self) -> bool:
        return self.lookahead_q_proj is not None

    def verify_patch_sha256(self, actual_sha256: str) -> None:
        """Fail-closed check against configured ``lookahead_patch_sha256``."""
        if not self.lookahead_patch_sha256:
            return
        actual_norm = str(actual_sha256 or "").strip().lower()
        if not actual_norm or not hmac.compare_digest(self.lookahead_patch_sha256, actual_norm):
            raise PartitionTamperError(
                f"lookahead_patch_sha256 mismatch: expected={self.lookahead_patch_sha256!r}, "
                f"actual={actual_norm!r}"
            )

    def compute_k_prefetch(self, top_k: Optional[int] = None) -> int:
        """Compute oversampled prefetch candidate count ``ceil(top_k * multiplier)``."""
        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            return 0
        return max(k, int(math.ceil(float(k) * self.prefetch_candidate_multiplier)))

    def _resolve_layer(self, layer_idx: int, *, is_dense: bool = False) -> Tuple[int, int, int]:
        li = _validate_nonneg_int("layer_idx", layer_idx)
        if is_dense:
            if li not in self.schedule.dense_to_model:
                raise ValueError(
                    f"dense_layer_idx={li} not in schedule [0..{self.schedule.num_full_attn_layers})"
                )
            target_ml = self.schedule.dense_to_model[li]
            dense_li = li
        else:
            if li not in self.schedule.model_to_dense:
                raise ValueError(
                    f"target_layer={li} not in schedule full_attn_layer_indices={self.schedule.full_attn_layer_indices}"
                )
            target_ml = li
            dense_li = self.schedule.model_to_dense[li]
        trigger_ml = self.schedule.target_to_trigger[target_ml]
        return dense_li, target_ml, trigger_ml

    def project_lookahead_query(
        self,
        target_layer: int,
        hidden_states: Any,
        *,
        fallback_q_proj: Optional[Any] = None,
        position_embeddings: Optional[Any] = None,
        q_rot: Optional[Any] = None,
        is_dense_layer: bool = False,
    ) -> Tuple[Any, bool]:
        """Project ``hidden_states`` at ``L_trigger`` to a lookahead query for ``target_layer``.

        Returns ``(q_lookahead, used_trained_lookahead)``:
          - Mode (a): Uses ``self.lookahead_q_proj`` (compatible with Apache-2.0
            MFlashKV or ``hkv_bw_recipe.lookahead_trainer.LookaheadQueryProjBank``).
          - Mode (b): Zero-retraining fallback reusing layer ``L``'s frozen
            ``QSAIndexer`` projection (``fallback_q_proj``).
        """
        dense_li, target_ml, _ = self._resolve_layer(target_layer, is_dense=is_dense_layer)
        proj = self.lookahead_q_proj
        if proj is not None:
            proj_fn = getattr(proj, "project_lookahead_q", None)
            if callable(proj_fn):
                return proj_fn(target_ml, hidden_states, position_embeddings=position_embeddings), True
            if isinstance(proj, Mapping):
                layer_fn = proj.get(target_ml)
                if layer_fn is None:
                    layer_fn = proj.get(str(target_ml))
                if layer_fn is None:
                    layer_fn = proj.get(dense_li)
                if callable(layer_fn):
                    return layer_fn(hidden_states), True
            elif callable(proj):
                return proj(target_ml, hidden_states), True

        if fallback_q_proj is not None:
            # Prefer native Qwen4 QSAIndexer `index_qk_proj` when hidden_states alone are available.
            native_qk = getattr(fallback_q_proj, "_try_native_qwen4_qsa_qk", None)
            if callable(native_qk):
                res = native_qk(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    need_q=True,
                    need_k_blocks=False,
                )
                if res is not None and res[0] is not None:
                    return res[0], False
            proj_q = getattr(fallback_q_proj, "project_q", None)
            if callable(proj_q):
                if q_rot is not None:
                    out = proj_q(hidden_states, q_rot, position_embeddings=position_embeddings)
                else:
                    try:
                        out = proj_q(hidden_states, position_embeddings=position_embeddings)
                    except TypeError:
                        out = proj_q(hidden_states)
                return (out[0] if isinstance(out, tuple) else out), False
            if callable(fallback_q_proj):
                return fallback_q_proj(hidden_states), False

        raise RuntimeError(
            f"No lookahead_q_proj or fallback_q_proj available for target_layer={target_ml}"
        )

    def _fetch_blocks(
        self,
        dense_layer_idx: int,
        target_model_layer: int,
        block_ids: Sequence[int],
        *,
        reader: Optional[Any],
        fetch_fn: Optional[Callable[[int, Sequence[int]], Mapping[int, Any]]],
        use_torch_tensors: bool,
        device: Optional[Any],
        h2d_stream: Optional[Any],
    ) -> Tuple[Dict[int, Any], Optional[Any]]:
        """Execute O_DIRECT NVMe read (or custom ``fetch_fn``) for strictly live blocks."""
        if not block_ids:
            return {}, None

        if fetch_fn is not None:
            raw_map = fetch_fn(target_model_layer, list(block_ids))
            if not isinstance(raw_map, Mapping):
                raise TypeError(
                    f"fetch_fn must return Mapping[int, Any], got {type(raw_map).__name__}"
                )
            return {int(k): v for k, v in raw_map.items()}, None

        if reader is None:
            return {}, None

        if use_torch_tensors:
            k_i8, v_i8, k_scales, v_scales = reader.gather_blocks(
                dense_layer_idx,
                block_ids,
                device=device,
                h2d_stream=h2d_stream,
            )
            pages: Dict[int, Any] = {}
            if h2d_stream is not None:
                import torch  # Lazy import (only reachable when use_torch_tensors=True + CUDA stream)

                with torch.cuda.stream(h2d_stream):
                    for idx, bid in enumerate(block_ids):
                        # Clone per-block views on h2d_stream so each cached page owns independent storage.
                        pages[int(bid)] = (
                            k_i8[idx : idx + 1].clone(),
                            v_i8[idx : idx + 1].clone(),
                            k_scales[idx : idx + 1].clone(),
                            v_scales[idx : idx + 1].clone(),
                        )
            else:
                for idx, bid in enumerate(block_ids):
                    pages[int(bid)] = (
                        k_i8[idx : idx + 1].clone(),
                        v_i8[idx : idx + 1].clone(),
                        k_scales[idx : idx + 1].clone(),
                        v_scales[idx : idx + 1].clone(),
                    )
            ev = _record_cuda_event(h2d_stream)
            return pages, ev

        kv_raw, scl_raw = reader.gather_blocks_raw(dense_layer_idx, block_ids)
        kv_stride = int(reader.config.kv_block_bytes)
        scl_stride = int(reader.config.scl_block_bytes)
        pages_raw: Dict[int, Any] = {}
        for idx, bid in enumerate(block_ids):
            pages_raw[int(bid)] = (
                kv_raw[idx * kv_stride : (idx + 1) * kv_stride],
                scl_raw[idx * scl_stride : (idx + 1) * scl_stride],
            )
        return pages_raw, None

    def _collect_tombstones(
        self,
        tombstoned_blocks: Optional[Iterable[int]],
        reader: Optional[Any],
    ) -> Set[int]:
        tomb: Set[int] = {int(b) for b in tombstoned_blocks} if tombstoned_blocks else set()
        if reader is not None:
            manifest = getattr(reader, "manifest", None)
            if manifest is not None and getattr(manifest, "tombstoned_blocks", None):
                tomb.update(int(b) for b in manifest.tombstoned_blocks)
        return tomb

    def _unpin_inflight_locked(self, inflight: _InflightPrefetch) -> None:
        if inflight.pinned_cache_hit_ids and self.page_cache is not None:
            self.page_cache.unpin_blocks(
                inflight.plan.partition_id,
                inflight.target_model_layer,
                inflight.pinned_cache_hit_ids,
            )
            inflight.pinned_cache_hit_ids.clear()

    def schedule_prefetch(
        self,
        partition_id: str,
        target_layer: int,
        *,
        lookahead_scores: Optional[Any] = None,
        candidate_block_ids: Optional[Sequence[int]] = None,
        score_fn: Optional[Callable[[], Any]] = None,
        reader: Optional[Any] = None,
        fetch_fn: Optional[Callable[[int, Sequence[int]], Mapping[int, Any]]] = None,
        tombstoned_blocks: Optional[Iterable[int]] = None,
        resident_block_ids: Optional[Iterable[int]] = None,
        top_k: Optional[int] = None,
        k_prefetch: Optional[int] = None,
        request_id: str = "",
        used_trained_lookahead: Optional[bool] = None,
        use_torch_tensors: bool = False,
        device: Optional[Any] = None,
        h2d_stream: Optional[Any] = None,
        is_dense_layer: bool = False,
    ) -> PrefetchPlan:
        """Schedule a non-blocking background NVMe prefetch for ``target_layer``.

        Strictly masks ``tombstoned_blocks`` to ``-inf`` and strips
        ``SharedGPUPageCache`` hits BEFORE scheduling any ``O_DIRECT`` NVMe read.
        """
        pid = _validate_partition_id(partition_id)
        dense_li, target_ml, trigger_ml = self._resolve_layer(target_layer, is_dense=is_dense_layer)
        req_key = str(request_id)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncLookaheadPrefetcher is closed")
            schedule_epoch = self._partition_epochs.get(pid, 0)

        tomb_set = self._collect_tombstones(tombstoned_blocks, reader)
        resident_set: Set[int] = {int(b) for b in resident_block_ids} if resident_block_ids else set()

        eff_top_k = self.top_k if top_k is None else max(1, int(top_k))
        eff_k_prefetch = (
            self.compute_k_prefetch(eff_top_k)
            if k_prefetch is None
            else max(eff_top_k, int(k_prefetch))
        )

        if lookahead_scores is None and score_fn is not None:
            lookahead_scores = score_fn()

        masked_tombstones = 0
        candidates: List[int] = []
        if lookahead_scores is not None:
            candidates, masked_tombstones = select_topk_with_tombstone_mask(
                lookahead_scores, eff_k_prefetch, tomb_set
            )
        elif candidate_block_ids is not None:
            seen_c: Set[int] = set()
            for raw_b in candidate_block_ids:
                b = int(raw_b)
                if b < 0 or b in seen_c:
                    continue
                seen_c.add(b)
                if b in tomb_set:
                    masked_tombstones += 1
                    continue
                candidates.append(b)
                if len(candidates) >= eff_k_prefetch:
                    break

        # Defense-in-depth: 0 tombstoned blocks may proceed to cache lookup or NVMe I/O.
        candidates = [b for b in candidates if b not in tomb_set]

        # Strip already-resident GPU hot/tail blocks, then check SharedGPUPageCache.
        non_resident = [b for b in candidates if b not in resident_set]
        cache_hit_pages: Dict[int, Any] = {}
        pinned_cache_ids: List[int] = []
        nvme_fetch_ids: List[int] = []

        if self.page_cache is not None and self.page_cache.max_bytes > 0 and non_resident:
            cache_hit_pages, misses = self.page_cache.get_batch(
                pid, target_ml, non_resident, pin=True
            )
            pinned_cache_ids = list(cache_hit_pages.keys())
            nvme_fetch_ids = [b for b in misses if b not in tomb_set]
        else:
            nvme_fetch_ids = [b for b in non_resident if b not in tomb_set]

        eff_trained = (
            bool(used_trained_lookahead)
            if used_trained_lookahead is not None
            else self.has_trained_lookahead
        )
        plan = PrefetchPlan(
            partition_id=pid,
            dense_layer_idx=dense_li,
            target_model_layer=target_ml,
            trigger_model_layer=trigger_ml,
            top_k=eff_top_k,
            k_prefetch=eff_k_prefetch,
            candidate_block_ids=tuple(candidates),
            cache_hit_block_ids=tuple(pinned_cache_ids),
            nvme_fetch_block_ids=tuple(nvme_fetch_ids),
            masked_tombstone_count=masked_tombstones,
            used_trained_lookahead=eff_trained,
            lookahead_patch_sha256=self.lookahead_patch_sha256,
            scheduled_at_s=time.perf_counter(),
        )

        eff_device = device if device is not None else self.device
        eff_stream = h2d_stream if h2d_stream is not None else self._h2d_stream
        allowed_fetch_set = frozenset(nvme_fetch_ids)
        frozen_tomb = frozenset(tomb_set)

        def _bg_worker() -> Tuple[Dict[int, Any], float, Optional[Any]]:
            # Re-verify zero tombstoned blocks right before NVMe read.
            safe_ids = [b for b in nvme_fetch_ids if b not in frozen_tomb]
            if not safe_ids:
                return {}, 0.0, None
            t0 = time.perf_counter()
            fetched, h2d_ev = self._fetch_blocks(
                dense_layer_idx=dense_li,
                target_model_layer=target_ml,
                block_ids=safe_ids,
                reader=reader,
                fetch_fn=fetch_fn,
                use_torch_tensors=use_torch_tensors,
                device=eff_device,
                h2d_stream=eff_stream,
            )
            io_ms = (time.perf_counter() - t0) * 1000.0
            clean_fetched = {
                b: page
                for b, page in fetched.items()
                if b in allowed_fetch_set and b not in frozen_tomb
            }
            # Guard cache admission under self._lock against racing invalidate_partition() or close().
            with self._lock:
                if not self._closed and self._partition_epochs.get(pid, 0) == schedule_epoch:
                    if self.page_cache is not None and self.page_cache.max_bytes > 0 and clean_fetched:
                        # Non-pinned admission: safely respects pinned entries & max_bytes without raising.
                        self.page_cache.put_batch(pid, target_ml, clean_fetched, pin=False)
                else:
                    clean_fetched = {}
            return clean_fetched, io_ms, h2d_ev

        fut: Optional[Future] = None
        if nvme_fetch_ids and (fetch_fn is not None or reader is not None):
            with self._lock:
                if self._closed:
                    if pinned_cache_ids and self.page_cache is not None:
                        self.page_cache.unpin_blocks(pid, target_ml, pinned_cache_ids)
                    raise RuntimeError("AsyncLookaheadPrefetcher is closed")
                fut = self._executor.submit(_bg_worker)

        inflight = _InflightPrefetch(
            plan=plan,
            future=fut,
            cache_hit_pages=cache_hit_pages,
            pinned_cache_hit_ids=pinned_cache_ids,
            tombstoned_blocks=set(tomb_set),
            target_model_layer=target_ml,
            dense_layer_idx=dense_li,
            h2d_device=eff_device,
        )

        key = (pid, target_ml, req_key)
        with self._lock:
            if self._closed:
                self._unpin_inflight_locked(inflight)
                if fut is not None:
                    fut.cancel()
                raise RuntimeError("AsyncLookaheadPrefetcher is closed")
            old = self._inflight.pop(key, None)
            if old is not None:
                if old.future is not None and not old.future.done():
                    old.future.cancel()
                self._unpin_inflight_locked(old)
                self._plans_cancelled += 1
            self._inflight[key] = inflight
            self._plans_scheduled += 1
            self._candidates_proposed += len(candidates)
            self._cache_hit_blocks += len(pinned_cache_ids)
            self._tombstones_masked += masked_tombstones

        return plan

    def reselect_local(
        self,
        partition_id: str,
        target_layer: int,
        exact_scores: Any,
        *,
        top_k: Optional[int] = None,
        adaptive_topk_ladder: Optional[Sequence[int]] = None,
        adaptive_tail_mass_threshold: float = 0.0,
        reader: Optional[Any] = None,
        fetch_fn: Optional[Callable[[int, Sequence[int]], Mapping[int, Any]]] = None,
        tombstoned_blocks: Optional[Iterable[int]] = None,
        resident_pages: Optional[Mapping[int, Any]] = None,
        request_id: str = "",
        use_torch_tensors: bool = False,
        device: Optional[Any] = None,
        h2d_stream: Optional[Any] = None,
        is_dense_layer: bool = False,
    ) -> ReselectionResult:
        """Wait for prefetched candidates, reselect exact ``top_k`` locally, and fail-closed on miss.

        Invariants:
          - Applies ``-inf`` tombstone masking AGAIN on ``exact_scores`` before selection.
          - On full lookahead hit: selects exact ``top_k`` locally with 0 extra NVMe reads.
          - On rare miss when ``strict_reselect_sync_fallback=True``: synchronously fetches
            missed must-have blocks via ``O_DIRECT`` so exact top-K parity is 100% preserved.
          - Guarantees ``tombstone_leaks == 0``.
        """
        pid = _validate_partition_id(partition_id)
        dense_li, target_ml, _ = self._resolve_layer(target_layer, is_dense=is_dense_layer)
        req_key = str(request_id)
        eff_top_k = self.top_k if top_k is None else max(1, int(top_k))

        with self._lock:
            inflight = self._inflight.pop((pid, target_ml, req_key), None)

        wait_ms = 0.0
        bg_io_ms = 0.0
        prefetched_pages: Dict[int, Any] = {}
        h2d_ev: Optional[Any] = None
        h2d_dev = device if device is not None else (inflight.h2d_device if inflight is not None else self.device)

        try:
            if inflight is not None and inflight.future is not None:
                t_w0 = time.perf_counter()
                prefetched_pages, bg_io_ms, h2d_ev = inflight.future.result()
                wait_ms = (time.perf_counter() - t_w0) * 1000.0
                if h2d_ev is not None and prefetched_pages:
                    _wait_cuda_event_and_record_pages(h2d_ev, h2d_dev, prefetched_pages)

            tomb_set = self._collect_tombstones(tombstoned_blocks, reader)
            if inflight is not None and inflight.tombstoned_blocks:
                tomb_set.update(inflight.tombstoned_blocks)

            t_res0 = time.perf_counter()
            adaptive_chosen_k = 0
            adaptive_captured_mass = 1.0
            if adaptive_topk_ladder and float(adaptive_tail_mass_threshold) > 0.0:
                exact_topk, adaptive_chosen_k, adaptive_captured_mass, exact_masked = (
                    select_adaptive_topk_with_tombstone_mask(
                        exact_scores,
                        ladder=adaptive_topk_ladder,
                        mass_threshold=float(adaptive_tail_mass_threshold),
                        tombstoned_blocks=tomb_set,
                    )
                )
            else:
                exact_topk, exact_masked = select_topk_with_tombstone_mask(
                    exact_scores, eff_top_k, tomb_set
                )

            # Build local candidate pool strictly excluding tombstoned blocks.
            local_pool: Dict[int, Any] = {}
            from_cache: Set[int] = set()
            from_prefetch: Set[int] = set()

            if resident_pages:
                for raw_b, page in resident_pages.items():
                    b = int(raw_b)
                    if b >= 0 and b not in tomb_set:
                        local_pool[b] = page

            if inflight is not None and inflight.cache_hit_pages:
                for b, page in inflight.cache_hit_pages.items():
                    if b not in tomb_set:
                        local_pool[b] = page
                        from_cache.add(b)

            if prefetched_pages:
                for b, page in prefetched_pages.items():
                    if b not in tomb_set:
                        local_pool[b] = page
                        from_prefetch.add(b)

            # Check SharedGPUPageCache for any exact_topk block not yet in local_pool (0 NVMe I/O).
            still_missing = [b for b in exact_topk if b not in local_pool and b not in tomb_set]
            if still_missing and self.page_cache is not None and self.page_cache.max_bytes > 0:
                late_hits, still_missing = self.page_cache.get_batch(
                    pid, target_ml, still_missing, pin=False
                )
                for b, page in late_hits.items():
                    if b not in tomb_set:
                        local_pool[b] = page
                        from_cache.add(b)

            missing_must_have = [b for b in exact_topk if b not in local_pool and b not in tomb_set]
            sync_fallback_ids: List[int] = []
            sync_fallback_ms = 0.0

            if not missing_must_have:
                selected_ids = list(exact_topk)
                exact_parity = True
            elif self.strict_reselect_sync_fallback:
                if fetch_fn is None and reader is None:
                    raise RuntimeError(
                        f"strict_reselect_sync_fallback=True requires reader or fetch_fn to fetch "
                        f"{len(missing_must_have)} unprefetched blocks for layer {target_ml}"
                    )
                t_fb0 = time.perf_counter()
                eff_stream = h2d_stream if h2d_stream is not None else self._h2d_stream
                fb_pages, fb_ev = self._fetch_blocks(
                    dense_layer_idx=dense_li,
                    target_model_layer=target_ml,
                    block_ids=missing_must_have,
                    reader=reader,
                    fetch_fn=fetch_fn,
                    use_torch_tensors=use_torch_tensors,
                    device=h2d_dev,
                    h2d_stream=eff_stream,
                )
                if fb_ev is not None and fb_pages:
                    _wait_cuda_event_and_record_pages(fb_ev, h2d_dev, fb_pages)
                sync_fallback_ms = (time.perf_counter() - t_fb0) * 1000.0

                clean_fb = {
                    b: fb_pages[b]
                    for b in missing_must_have
                    if b in fb_pages and b not in tomb_set
                }
                if len(clean_fb) != len(missing_must_have):
                    dropped = [b for b in missing_must_have if b not in clean_fb]
                    raise RuntimeError(
                        f"Fail-closed sync fallback missing required blocks {dropped[:8]} on layer {target_ml}"
                    )
                if self.page_cache is not None and self.page_cache.max_bytes > 0 and clean_fb:
                    self.page_cache.put_batch(pid, target_ml, clean_fb, pin=False)
                local_pool.update(clean_fb)
                sync_fallback_ids = list(missing_must_have)
                selected_ids = list(exact_topk)
                exact_parity = True
            else:
                # Best-effort local-only reselection over available non-tombstoned pages.
                pairs, _ = _iter_score_pairs(exact_scores)
                local_scores = {
                    b: sc for b, sc in pairs if b in local_pool and b not in tomb_set
                }
                selected_ids, _ = select_topk_with_tombstone_mask(
                    local_scores, eff_top_k, tomb_set
                )
                exact_parity = set(selected_ids) == set(exact_topk)

            # Final fail-closed zero-tombstone enforcement.
            tombstone_leaks = sum(1 for b in selected_ids if b in tomb_set)
            selected_ids = [b for b in selected_ids if b not in tomb_set and b in local_pool]
            selected_pages = {b: local_pool[b] for b in selected_ids}

            sync_fb_set = set(sync_fallback_ids)
            prefetched_hits = sum(1 for b in selected_ids if b not in sync_fb_set)
            cache_hits = sum(1 for b in selected_ids if b in from_cache)

            total_res_elapsed = (time.perf_counter() - t_res0) * 1000.0
            reselect_ms = max(0.0, total_res_elapsed - sync_fallback_ms)

            with self._lock:
                if inflight is not None:
                    self._plans_completed += 1
                self._nvme_prefetched_blocks += len(prefetched_pages)
                self._local_reselect_hits += prefetched_hits
                self._sync_fallback_blocks += len(sync_fallback_ids)
                self._tombstones_masked += exact_masked
                self._tombstone_leaks += tombstone_leaks
                self._total_wait_ms += wait_ms
                self._total_prefetch_io_ms += bg_io_ms
                self._total_reselect_ms += reselect_ms
                self._total_sync_fallback_ms += sync_fallback_ms

            return ReselectionResult(
                partition_id=pid,
                dense_layer_idx=dense_li,
                target_model_layer=target_ml,
                selected_block_ids=tuple(selected_ids),
                pages=selected_pages,
                prefetched_hits=prefetched_hits,
                cache_hits=cache_hits,
                sync_fallback_block_ids=tuple(sync_fallback_ids),
                sync_fallback_blocks=len(sync_fallback_ids),
                tombstone_leaks=tombstone_leaks,
                wait_ms=wait_ms,
                reselect_ms=reselect_ms,
                sync_fallback_ms=sync_fallback_ms,
                exact_topk_parity=exact_parity,
                adaptive_chosen_k=adaptive_chosen_k,
                adaptive_captured_mass=adaptive_captured_mass,
            )
        finally:
            if inflight is not None:
                with self._lock:
                    self._unpin_inflight_locked(inflight)

    def cancel_inflight(
        self,
        partition_id: Optional[str] = None,
        request_id: Optional[str] = None,
        target_layer: Optional[int] = None,
    ) -> int:
        """Cancel matching in-flight prefetch jobs and release temporary cache pins."""
        cancelled = 0
        with self._lock:
            keys = [
                k
                for k in self._inflight
                if (partition_id is None or k[0] == partition_id)
                and (target_layer is None or k[1] == int(target_layer))
                and (request_id is None or k[2] == request_id)
            ]
            for k in keys:
                inf = self._inflight.pop(k)
                if inf.future is not None and not inf.future.done():
                    inf.future.cancel()
                self._unpin_inflight_locked(inf)
                cancelled += 1
                self._plans_cancelled += 1
        return cancelled

    def invalidate_partition(self, partition_id: str) -> int:
        """Atomically bump partition epoch, cancel in-flight prefetches, and evict cached pages.

        Holding ``self._lock`` across the epoch bump and ``page_cache.invalidate_partition``
        guarantees that an already-running ``_bg_worker`` cannot resurrect stale pages
        into ``SharedGPUPageCache`` after invalidation completes.
        """
        pid = _validate_partition_id(partition_id)
        with self._lock:
            self._partition_epochs[pid] = self._partition_epochs.get(pid, 0) + 1
            self.cancel_inflight(partition_id=pid)
            if self.page_cache is not None:
                return self.page_cache.invalidate_partition(pid)
            return 0

    def telemetry(self) -> PrefetchTelemetry:
        """Return a ZDR-clean snapshot of prefetch, reselection, and cache counters."""
        with self._lock:
            cache_dict = self.page_cache.stats().to_dict() if self.page_cache is not None else None
            return PrefetchTelemetry(
                plans_scheduled=self._plans_scheduled,
                plans_completed=self._plans_completed,
                plans_cancelled=self._plans_cancelled,
                candidates_proposed=self._candidates_proposed,
                cache_hit_blocks=self._cache_hit_blocks,
                nvme_prefetched_blocks=self._nvme_prefetched_blocks,
                local_reselect_hits=self._local_reselect_hits,
                sync_fallback_blocks=self._sync_fallback_blocks,
                tombstones_masked=self._tombstones_masked,
                tombstone_leaks=self._tombstone_leaks,
                total_wait_ms=self._total_wait_ms,
                total_prefetch_io_ms=self._total_prefetch_io_ms,
                total_reselect_ms=self._total_reselect_ms,
                total_sync_fallback_ms=self._total_sync_fallback_ms,
                lookahead_patch_sha256=self.lookahead_patch_sha256,
                shared_page_cache=cache_dict,
            )

    def reset_telemetry(self) -> None:
        with self._lock:
            self._plans_scheduled = 0
            self._plans_completed = 0
            self._plans_cancelled = 0
            self._candidates_proposed = 0
            self._cache_hit_blocks = 0
            self._nvme_prefetched_blocks = 0
            self._local_reselect_hits = 0
            self._sync_fallback_blocks = 0
            self._tombstones_masked = 0
            self._tombstone_leaks = 0
            self._total_wait_ms = 0.0
            self._total_prefetch_io_ms = 0.0
            self._total_reselect_ms = 0.0
            self._total_sync_fallback_ms = 0.0

    def close(self, cancel_pending: bool = True) -> None:
        """Shut down background prefetch thread pool cleanly with zero leaked threads."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._inflight.values())
            self._inflight.clear()
            for inf in pending:
                if inf.future is not None and not inf.future.done():
                    inf.future.cancel()
                self._unpin_inflight_locked(inf)
                self._plans_cancelled += 1
        self._executor.shutdown(wait=True, cancel_futures=cancel_pending)

    def __enter__(self) -> "AsyncLookaheadPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "AsyncLookaheadPrefetcher",
    "LookaheadSchedule",
    "PrefetchPlan",
    "PrefetchTelemetry",
    "ReselectionResult",
    "build_lookahead_schedule",
    "compute_lookahead_patch_sha256",
    "select_adaptive_topk_with_tombstone_mask",
    "select_topk_with_tombstone_mask",
]
