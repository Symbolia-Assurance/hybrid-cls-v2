# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Shared GPU page cache design inspired by MFlashKV (Apache-2.0):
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

"""Thread-safe HMAC-partition-isolated bounded LRU page cache for HKV-CUDA-L4.

Architectural invariants:
  1. Strict multi-tenant isolation: every entry is keyed strictly by
     ``CachedPageKey(partition_id, layer_idx, block_id)`` where ``partition_id``
     is the HMAC-SHA256 tenant/repo/commit identifier — NEVER bare
     ``(layer_idx, block_id)`` — guaranteeing 0 cross-tenant bleeds across
     concurrent requests.
  2. Exact byte-budget enforcement: ``pinned_bytes <= current_bytes <= max_bytes``
     holds at all times, supporting both pure-stdlib ``bytes``/``bytearray``
     pages and lazy PyTorch ``torch.Tensor`` pages without top-level ``torch``
     imports.
  3. Mid-attention pin protection: ``pin_blocks`` / ``unpin_blocks`` maintain
     per-entry reference counts so pinned pages are NEVER evicted while in use.
     Admissions that cannot fit alongside pinned pages refuse cleanly (or raise
     ``PageCacheBudgetError`` when ``pin=True`` / ``raise_on_budget_exceeded=True``).
  4. ZDR-clean telemetry: ``SharedPageCacheStats`` exposes strictly aggregate
     counters with zero tenant IDs, partition IDs, or payload contents.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union


class PageCacheBudgetError(RuntimeError):
    """Raised when a pinned/strict page admission cannot fit within ``max_bytes``."""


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


def estimate_page_bytes(page: Any, _seen_ids: Optional[Set[int]] = None) -> int:
    """Estimate exact physical byte footprint of a cached page without importing torch.

    Supports ``bytes``, ``bytearray``, ``memoryview``, lazy ``torch.Tensor``
    (via ``numel() * element_size()``), objects exposing ``nbytes`` or
    ``size_bytes()``, and nested tuples/lists/dicts of such payloads.
    """
    if page is None:
        return 0
    if isinstance(page, (bytes, bytearray)):
        return len(page)
    if isinstance(page, memoryview):
        return int(page.nbytes)

    seen = _seen_ids if _seen_ids is not None else set()

    # Lazy duck-typed check for torch.Tensor (zero top-level torch import).
    numel_fn = getattr(page, "numel", None)
    elem_sz_fn = getattr(page, "element_size", None)
    if callable(numel_fn) and callable(elem_sz_fn):
        data_ptr_fn = getattr(page, "data_ptr", None)
        obj_id = int(data_ptr_fn()) if callable(data_ptr_fn) else id(page)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        return max(0, int(numel_fn()) * int(elem_sz_fn()))

    size_fn = getattr(page, "size_bytes", None)
    if callable(size_fn):
        return max(0, int(size_fn()))

    nbytes_attr = getattr(page, "nbytes", None)
    if isinstance(nbytes_attr, int) and not isinstance(nbytes_attr, bool):
        return max(0, int(nbytes_attr))

    if isinstance(page, (tuple, list)):
        return sum(estimate_page_bytes(item, seen) for item in page)
    if isinstance(page, Mapping):
        return sum(estimate_page_bytes(val, seen) for val in page.values())

    raise TypeError(
        f"Unsupported cached page payload type {type(page).__name__}; "
        "expected bytes, bytearray, memoryview, torch.Tensor, or tuple/list/dict thereof"
    )


@dataclass(frozen=True)
class CachedPageKey:
    """Strict HMAC-partition-scoped cache key ``(partition_id, layer_idx, block_id)``."""

    partition_id: str
    layer_idx: int
    block_id: int

    def __post_init__(self) -> None:
        _validate_partition_id(self.partition_id)
        _validate_nonneg_int("layer_idx", self.layer_idx)
        _validate_nonneg_int("block_id", self.block_id)


@dataclass(frozen=True)
class SharedPageCacheStats:
    """Strictly ZDR-clean snapshot of ``SharedGPUPageCache`` occupancy and counters."""

    max_bytes: int
    current_bytes: int
    pinned_bytes: int
    entry_count: int
    pinned_count: int
    partition_count: int
    hits: int
    misses: int
    puts: int
    evictions: int
    rejected_over_budget: int
    invalidations: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        if total <= 0:
            return 0.0
        return float(self.hits) / float(total)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_bytes": int(self.max_bytes),
            "current_bytes": int(self.current_bytes),
            "pinned_bytes": int(self.pinned_bytes),
            "entry_count": int(self.entry_count),
            "pinned_count": int(self.pinned_count),
            "partition_count": int(self.partition_count),
            "hits": int(self.hits),
            "misses": int(self.misses),
            "puts": int(self.puts),
            "evictions": int(self.evictions),
            "rejected_over_budget": int(self.rejected_over_budget),
            "invalidations": int(self.invalidations),
            "hit_rate": round(self.hit_rate, 6),
        }


@dataclass
class _CacheEntry:
    page: Any
    nbytes: int
    pin_count: int = 0


class SharedGPUPageCache:
    """Thread-safe bounded LRU KV page cache isolated by HMAC ``partition_id``.

    All lookups and writes require ``(partition_id, layer_idx, block_id)``.
    Pinned entries (``pin_count > 0``) are never evicted during LRU reclamation.
    """

    def __init__(
        self,
        max_bytes: int,
        max_entries: Optional[int] = None,
    ) -> None:
        self.max_bytes = _validate_nonneg_int("max_bytes", max_bytes)
        if max_entries is not None:
            self.max_entries: Optional[int] = _validate_nonneg_int("max_entries", max_entries)
        else:
            self.max_entries = None

        self._lock = threading.RLock()
        self._entries: "OrderedDict[CachedPageKey, _CacheEntry]" = OrderedDict()
        self._partition_keys: Dict[str, Set[CachedPageKey]] = {}
        self._current_bytes: int = 0
        self._pinned_bytes: int = 0
        self._pinned_count: int = 0

        # ZDR-clean aggregate counters
        self._hits: int = 0
        self._misses: int = 0
        self._puts: int = 0
        self._evictions: int = 0
        self._rejected_over_budget: int = 0
        self._invalidations: int = 0

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    @property
    def pinned_bytes(self) -> int:
        with self._lock:
            return self._pinned_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def _remove_entry_locked(self, key: CachedPageKey) -> _CacheEntry:
        entry = self._entries.pop(key)
        self._current_bytes -= entry.nbytes
        if entry.pin_count > 0:
            self._pinned_bytes -= entry.nbytes
            self._pinned_count -= 1
        pkeys = self._partition_keys.get(key.partition_id)
        if pkeys is not None:
            pkeys.discard(key)
            if not pkeys:
                self._partition_keys.pop(key.partition_id, None)
        return entry

    def _evict_unpinned_for_locked(
        self,
        needed_bytes: int,
        needed_slots: int,
        protected_keys: Optional[Set[CachedPageKey]] = None,
    ) -> bool:
        """Evict oldest unpinned entries until budget & slot limits can accommodate admission.

        Performs an atomic pre-check first so an impossible admission (e.g. due to
        pinned pages consuming the budget) NEVER thrashes healthy unpinned pages.
        """
        protected = protected_keys or set()
        if self.max_bytes <= 0:
            return False

        # Compute reclaimable bytes & slots before mutating anything.
        reclaimable_bytes = 0
        reclaimable_slots = 0
        for k, entry in self._entries.items():
            if entry.pin_count == 0 and k not in protected:
                reclaimable_bytes += entry.nbytes
                reclaimable_slots += 1

        if (self._current_bytes - reclaimable_bytes) + needed_bytes > self.max_bytes:
            return False
        if self.max_entries is not None:
            if (len(self._entries) - reclaimable_slots) + needed_slots > self.max_entries:
                return False

        # Reclaim strictly in LRU (oldest-first) order, skipping pinned/protected keys.
        evict_list: List[CachedPageKey] = []
        proj_bytes = self._current_bytes
        proj_slots = len(self._entries)
        for k, entry in self._entries.items():
            bytes_ok = (proj_bytes + needed_bytes) <= self.max_bytes
            slots_ok = (self.max_entries is None) or ((proj_slots + needed_slots) <= self.max_entries)
            if bytes_ok and slots_ok:
                break
            if entry.pin_count == 0 and k not in protected:
                evict_list.append(k)
                proj_bytes -= entry.nbytes
                proj_slots -= 1

        if (proj_bytes + needed_bytes) > self.max_bytes:
            return False
        if self.max_entries is not None and (proj_slots + needed_slots) > self.max_entries:
            return False

        for k in evict_list:
            self._remove_entry_locked(k)
            self._evictions += 1
        return True

    def contains(self, partition_id: str, layer_idx: int, block_id: int) -> bool:
        key = CachedPageKey(partition_id, layer_idx, block_id)
        with self._lock:
            return key in self._entries

    def is_pinned(self, partition_id: str, layer_idx: int, block_id: int) -> bool:
        key = CachedPageKey(partition_id, layer_idx, block_id)
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and entry.pin_count > 0

    def get(
        self,
        partition_id: str,
        layer_idx: int,
        block_id: int,
        *,
        pin: bool = False,
    ) -> Optional[Any]:
        """Fetch one cached page; optionally pin atomically under the cache lock."""
        key = CachedPageKey(partition_id, layer_idx, block_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            if pin:
                if entry.pin_count == 0:
                    self._pinned_bytes += entry.nbytes
                    self._pinned_count += 1
                entry.pin_count += 1
            return entry.page

    def get_batch(
        self,
        partition_id: str,
        layer_idx: int,
        block_ids: Sequence[int],
        *,
        pin: bool = False,
    ) -> Tuple[Dict[int, Any], List[int]]:
        """Batch lookup returning ``(hits_by_block_id, missed_block_ids)``.

        Preserves deduplicated request order. When ``pin=True``, every hit is
        atomically pinned under the same lock so no concurrent eviction can drop
        a page before attention consumes it.
        """
        pid = _validate_partition_id(partition_id)
        li = _validate_nonneg_int("layer_idx", layer_idx)
        hits: Dict[int, Any] = {}
        misses: List[int] = []
        seen: Set[int] = set()

        with self._lock:
            for bid_raw in block_ids:
                bid = _validate_nonneg_int("block_id", bid_raw)
                if bid in seen:
                    continue
                seen.add(bid)
                key = CachedPageKey(pid, li, bid)
                entry = self._entries.get(key)
                if entry is None:
                    self._misses += 1
                    misses.append(bid)
                else:
                    self._entries.move_to_end(key)
                    self._hits += 1
                    if pin:
                        if entry.pin_count == 0:
                            self._pinned_bytes += entry.nbytes
                            self._pinned_count += 1
                        entry.pin_count += 1
                    hits[bid] = entry.page
        return hits, misses

    def put(
        self,
        partition_id: str,
        layer_idx: int,
        block_id: int,
        page: Any,
        *,
        pin: bool = False,
        nbytes: Optional[int] = None,
        raise_on_budget_exceeded: bool = False,
    ) -> bool:
        """Insert or update one page in the LRU cache.

        Never evicts pinned entries. If the entry cannot fit within ``max_bytes``
        alongside currently pinned entries, refuses admission (returning ``False``)
        or raises ``PageCacheBudgetError`` when ``pin=True`` or
        ``raise_on_budget_exceeded=True``.
        """
        key = CachedPageKey(partition_id, layer_idx, block_id)
        size = estimate_page_bytes(page) if nbytes is None else _validate_nonneg_int("nbytes", nbytes)

        with self._lock:
            if self.max_bytes <= 0 or size > self.max_bytes:
                self._rejected_over_budget += 1
                if pin or raise_on_budget_exceeded:
                    raise PageCacheBudgetError(
                        f"Page size {size} B exceeds SharedGPUPageCache max_bytes={self.max_bytes} B"
                    )
                return False

            existing = self._entries.get(key)
            if existing is not None:
                delta_bytes = size - existing.nbytes
                if delta_bytes > 0 and (self._current_bytes + delta_bytes) > self.max_bytes:
                    ok = self._evict_unpinned_for_locked(
                        needed_bytes=delta_bytes,
                        needed_slots=0,
                        protected_keys={key},
                    )
                    if not ok:
                        self._rejected_over_budget += 1
                        if pin or raise_on_budget_exceeded:
                            raise PageCacheBudgetError(
                                f"Insufficient unpinned cache budget for update of {size} B "
                                f"(pinned_bytes={self._pinned_bytes}, max_bytes={self.max_bytes})"
                            )
                        return False
                old_pinned = existing.pin_count > 0
                existing.page = page
                existing.nbytes = size
                self._current_bytes += delta_bytes
                if old_pinned:
                    self._pinned_bytes += delta_bytes
                if pin:
                    if existing.pin_count == 0:
                        self._pinned_bytes += size
                        self._pinned_count += 1
                    existing.pin_count += 1
                self._entries.move_to_end(key)
                self._puts += 1
                return True

            if (self._current_bytes + size) > self.max_bytes or (
                self.max_entries is not None and (len(self._entries) + 1) > self.max_entries
            ):
                ok = self._evict_unpinned_for_locked(needed_bytes=size, needed_slots=1)
                if not ok:
                    self._rejected_over_budget += 1
                    if pin or raise_on_budget_exceeded:
                        raise PageCacheBudgetError(
                            f"Cannot admit {size} B page without evicting pinned entries "
                            f"(pinned_bytes={self._pinned_bytes}, max_bytes={self.max_bytes})"
                        )
                    return False

            entry = _CacheEntry(page=page, nbytes=size, pin_count=1 if pin else 0)
            self._entries[key] = entry
            self._partition_keys.setdefault(key.partition_id, set()).add(key)
            self._current_bytes += size
            if pin:
                self._pinned_bytes += size
                self._pinned_count += 1
            self._puts += 1
            return True

    def put_batch(
        self,
        partition_id: str,
        layer_idx: int,
        pages: Union[Mapping[int, Any], Iterable[Tuple[int, Any]]],
        *,
        pin: bool = False,
        raise_on_budget_exceeded: bool = False,
    ) -> int:
        """Batch-insert pages for ``(partition_id, layer_idx)``.

        When ``pin=True``, validates aggregate batch budget atomically under the
        lock before mutating state so a budget overflow raises
        ``PageCacheBudgetError`` with zero leaked pins.
        """
        pid = _validate_partition_id(partition_id)
        li = _validate_nonneg_int("layer_idx", layer_idx)
        items: List[Tuple[int, Any]] = (
            list(pages.items()) if isinstance(pages, Mapping) else list(pages)
        )
        if not items:
            return 0

        # Deduplicate keeping last value per block_id while validating keys & sizes.
        dedup: "OrderedDict[CachedPageKey, Tuple[Any, int]]" = OrderedDict()
        for bid_raw, page in items:
            bid = _validate_nonneg_int("block_id", bid_raw)
            key = CachedPageKey(pid, li, bid)
            size = estimate_page_bytes(page)
            dedup[key] = (page, size)
            dedup.move_to_end(key)

        with self._lock:
            if pin or raise_on_budget_exceeded:
                # Atomic pre-check across the entire batch before admitting/pinning any page.
                extra_pinned_bytes = 0
                extra_pinned_slots = 0
                for key, (_, size) in dedup.items():
                    if size > self.max_bytes or self.max_bytes <= 0:
                        self._rejected_over_budget += 1
                        raise PageCacheBudgetError(
                            f"Batch page size {size} B exceeds max_bytes={self.max_bytes} B"
                        )
                    existing = self._entries.get(key)
                    if existing is None:
                        extra_pinned_bytes += size
                        extra_pinned_slots += 1
                    elif existing.pin_count > 0:
                        extra_pinned_bytes += size - existing.nbytes
                    else:
                        extra_pinned_bytes += size
                        extra_pinned_slots += 1
                if pin:
                    if (self._pinned_bytes + extra_pinned_bytes) > self.max_bytes:
                        self._rejected_over_budget += 1
                        raise PageCacheBudgetError(
                            f"Pinned batch requires {self._pinned_bytes + extra_pinned_bytes} B "
                            f"> max_bytes={self.max_bytes} B"
                        )
                    if (
                        self.max_entries is not None
                        and (self._pinned_count + extra_pinned_slots) > self.max_entries
                    ):
                        self._rejected_over_budget += 1
                        raise PageCacheBudgetError(
                            f"Pinned batch requires {self._pinned_count + extra_pinned_slots} entries "
                            f"> max_entries={self.max_entries}"
                        )
                else:
                    # Non-pinned strict batch: ensure every entry can individually fit alongside pinned pages.
                    for key, (_, size) in dedup.items():
                        existing = self._entries.get(key)
                        need_b = (
                            (size - existing.nbytes)
                            if (existing is not None and existing.pin_count > 0)
                            else size
                        )
                        if (self._pinned_bytes + need_b) > self.max_bytes:
                            self._rejected_over_budget += 1
                            raise PageCacheBudgetError(
                                f"Strict batch entry ({size} B) cannot fit alongside "
                                f"pinned_bytes={self._pinned_bytes} within max_bytes={self.max_bytes}"
                            )
                        if (
                            self.max_entries is not None
                            and (existing is None or existing.pin_count == 0)
                            and (self._pinned_count + 1) > self.max_entries
                        ):
                            self._rejected_over_budget += 1
                            raise PageCacheBudgetError(
                                f"Strict batch entry cannot fit within max_entries={self.max_entries} "
                                f"(pinned_count={self._pinned_count})"
                            )

            stored = 0
            for key, (page, size) in dedup.items():
                if self.put(
                    key.partition_id,
                    key.layer_idx,
                    key.block_id,
                    page,
                    pin=pin,
                    nbytes=size,
                    raise_on_budget_exceeded=raise_on_budget_exceeded,
                ):
                    stored += 1
            return stored

    def pin_blocks(
        self,
        partition_id: str,
        layer_idx: int,
        block_ids: Sequence[int],
        *,
        strict: bool = False,
    ) -> List[int]:
        """Increment pin reference count on resident blocks (preventing LRU eviction).

        Returns the deduplicated list of block IDs that were resident and pinned.
        If ``strict=True`` and any requested block is not cached, raises ``KeyError``
        without partially pinning earlier blocks.
        """
        pid = _validate_partition_id(partition_id)
        li = _validate_nonneg_int("layer_idx", layer_idx)
        uniq_bids: List[int] = []
        seen: Set[int] = set()
        for bid_raw in block_ids:
            bid = _validate_nonneg_int("block_id", bid_raw)
            if bid not in seen:
                seen.add(bid)
                uniq_bids.append(bid)

        with self._lock:
            if strict:
                missing = [b for b in uniq_bids if CachedPageKey(pid, li, b) not in self._entries]
                if missing:
                    raise KeyError(
                        f"Cannot strictly pin uncached blocks {missing[:8]} for layer {li}"
                    )
            pinned: List[int] = []
            for bid in uniq_bids:
                key = CachedPageKey(pid, li, bid)
                entry = self._entries.get(key)
                if entry is None:
                    continue
                if entry.pin_count == 0:
                    self._pinned_bytes += entry.nbytes
                    self._pinned_count += 1
                entry.pin_count += 1
                self._entries.move_to_end(key)
                pinned.append(bid)
            return pinned

    def unpin_blocks(
        self,
        partition_id: str,
        layer_idx: int,
        block_ids: Sequence[int],
    ) -> int:
        """Decrement pin reference count on resident blocks (idempotent at 0)."""
        pid = _validate_partition_id(partition_id)
        li = _validate_nonneg_int("layer_idx", layer_idx)
        seen: Set[int] = set()
        unpinned = 0

        with self._lock:
            for bid_raw in block_ids:
                bid = _validate_nonneg_int("block_id", bid_raw)
                if bid in seen:
                    continue
                seen.add(bid)
                key = CachedPageKey(pid, li, bid)
                entry = self._entries.get(key)
                if entry is None or entry.pin_count <= 0:
                    continue
                entry.pin_count -= 1
                if entry.pin_count == 0:
                    self._pinned_bytes -= entry.nbytes
                    self._pinned_count -= 1
                unpinned += 1
            return unpinned

    @contextmanager
    def pinned_scope(
        self,
        partition_id: str,
        layer_idx: int,
        block_ids: Sequence[int],
        *,
        strict: bool = False,
    ) -> Iterator[List[int]]:
        """Context manager pinning resident blocks for the duration of attention."""
        pinned = self.pin_blocks(partition_id, layer_idx, block_ids, strict=strict)
        try:
            yield pinned
        finally:
            if pinned:
                self.unpin_blocks(partition_id, layer_idx, pinned)

    def invalidate_partition(self, partition_id: str) -> int:
        """Remove all cached pages belonging strictly to ``partition_id``."""
        pid = _validate_partition_id(partition_id)
        with self._lock:
            keys = list(self._partition_keys.get(pid, ()))
            for key in keys:
                self._remove_entry_locked(key)
            if keys:
                self._invalidations += len(keys)
            return len(keys)

    def invalidate_layer(self, partition_id: str, layer_idx: int) -> int:
        """Remove all cached pages for one ``(partition_id, layer_idx)``."""
        pid = _validate_partition_id(partition_id)
        li = _validate_nonneg_int("layer_idx", layer_idx)
        with self._lock:
            keys = [k for k in self._partition_keys.get(pid, ()) if k.layer_idx == li]
            for key in keys:
                self._remove_entry_locked(key)
            if keys:
                self._invalidations += len(keys)
            return len(keys)

    def clear(self) -> None:
        """Evict all cached entries and reset byte occupancy to 0."""
        with self._lock:
            self._entries.clear()
            self._partition_keys.clear()
            self._current_bytes = 0
            self._pinned_bytes = 0
            self._pinned_count = 0

    def reset_stats(self) -> None:
        """Reset cumulative hit/miss/eviction counters without clearing cached pages."""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._puts = 0
            self._evictions = 0
            self._rejected_over_budget = 0
            self._invalidations = 0

    def stats(self) -> SharedPageCacheStats:
        """Return a ZDR-clean snapshot of occupancy and hit/miss/eviction counters."""
        with self._lock:
            return SharedPageCacheStats(
                max_bytes=self.max_bytes,
                current_bytes=self._current_bytes,
                pinned_bytes=self._pinned_bytes,
                entry_count=len(self._entries),
                pinned_count=self._pinned_count,
                partition_count=len(self._partition_keys),
                hits=self._hits,
                misses=self._misses,
                puts=self._puts,
                evictions=self._evictions,
                rejected_over_budget=self._rejected_over_budget,
                invalidations=self._invalidations,
            )


__all__ = [
    "CachedPageKey",
    "PageCacheBudgetError",
    "SharedGPUPageCache",
    "SharedPageCacheStats",
    "estimate_page_bytes",
]
