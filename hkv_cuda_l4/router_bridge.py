# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions derived from / inspired by HorizonKV (HKV) NVMe L4 sparse KV serving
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
"""Drop-in Assure serving router bridge for HKV-CUDA-L4 (`HybridServingRouter` contract).

Provides:
  - `HKVAssureBridge`: thread-safe repo lifecycle adapter exposing
    `prefill_repo`, `update_repo_diff`, `query_repo`, `invalidate_tenant`,
    `invalidate_repo`, `memory_breakdown`, and `decide_route`.
  - Strict fail-closed tamper/corruption rail (`FALSE_HOLDS == 0`):
    any HMAC verification failure, missing/truncated segment, corrupt SSM
    checkpoint, or non-finite logit immediately evicts the partition handle,
    records a tamper incident, and either escalates to an exact `fallback_fn`,
    raises `PartitionTamperError` (default), or returns `verdict="NOT_ESTABLISHED"`
    (NEVER emitting `"HOLDS"` on compromised or degraded state).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import HKVCudaL4Config
from .diff_manifest import PartitionTamperError
from .nvme_store import NVMeL4BlockStore, PartitionHandle
from .qwen4_hkv_cuda import (
    HKVGenerationResult,
    HKVMemoryBreakdown,
    QueryDeltaCache,
    Qwen4HKVCudaEngine,
)

VALID_ROUTER_MODES = frozenset({"auto", "hkv_nvme_l4", "cls_v2", "standard_kv"})


def _tensor_has_non_finite(t: Optional[torch.Tensor]) -> bool:
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return False
    if t.is_floating_point() or t.is_complex():
        return not bool(torch.isfinite(t).all().item())
    return False


@dataclass(frozen=True)
class HKVRouterConfig:
    """Routing & fail-closed policy for `HKVAssureBridge`."""

    min_hkv_tokens: int = 8192
    min_reuse_queries: int = 2
    max_cached_handles: int = 256
    force_mode: str = "auto"  # "auto" | "hkv_nvme_l4" | "cls_v2" | "standard_kv"
    raise_on_tamper: bool = True

    def __post_init__(self) -> None:
        if self.force_mode not in VALID_ROUTER_MODES:
            raise ValueError(
                f"force_mode must be one of {sorted(VALID_ROUTER_MODES)}, got {self.force_mode!r}"
            )
        if self.min_hkv_tokens < 1:
            raise ValueError(f"min_hkv_tokens must be >= 1, got {self.min_hkv_tokens}")
        if self.min_reuse_queries < 1:
            raise ValueError(f"min_reuse_queries must be >= 1, got {self.min_reuse_queries}")
        if self.max_cached_handles < 1:
            raise ValueError(f"max_cached_handles must be >= 1, got {self.max_cached_handles}")


@dataclass(frozen=True)
class HKVRouteDecision:
    """Explicit O(1) routing decision matching `HybridServingRouter.decide_route()`."""

    backend: str  # "hkv_nvme_l4" | "cls_v2" | "standard_kv"
    reason: str
    cache_hit: bool
    context_tokens: int
    expected_queries: int


@dataclass
class HKVRouterQueryResult:
    """Unified output from `HKVAssureBridge.query_repo()` with fail-closed rail telemetry."""

    logits: Optional[torch.Tensor]
    generated_ids: List[int]
    backend_used: str  # "hkv_nvme_l4" | "standard_kv_fallback" | "fail_closed_refusal"
    verdict: Optional[str] = None  # "NOT_ESTABLISHED" on fail-closed refusal; never "HOLDS" on tamper!
    tamper_detected: bool = False
    escalated_to_exact: bool = False
    error_reason: Optional[str] = None
    generation: Optional[HKVGenerationResult] = None
    memory: Optional[HKVMemoryBreakdown] = None
    fallback_output: Any = None


class HKVAssureBridge:
    """Drop-in Assure serving router bridge over `Qwen4HKVCudaEngine` + `NVMeL4BlockStore`."""

    def __init__(
        self,
        config: Optional[HKVCudaL4Config] = None,
        router_config: Optional[HKVRouterConfig] = None,
        engine: Optional[Qwen4HKVCudaEngine] = None,
        store: Optional[NVMeL4BlockStore] = None,
    ) -> None:
        self.router_config = router_config or HKVRouterConfig()
        if engine is not None:
            self.engine = engine
            self.config = engine.config
            self.store = engine.store
            self._owns_engine = False
        else:
            self.config = config or HKVCudaL4Config.for_qwen4_35b()
            self.store = store if store is not None else NVMeL4BlockStore(self.config)
            self.engine = Qwen4HKVCudaEngine(self.config, store=self.store)
            self._owns_engine = store is None

        self._lock = threading.RLock()
        self._handles: "OrderedDict[Tuple[str, str, str], PartitionHandle]" = OrderedDict()
        self._last_memory: Dict[Tuple[str, str, str], HKVMemoryBreakdown] = {}
        self._latest_memory: Optional[HKVMemoryBreakdown] = None
        self.tamper_incidents: int = 0

    def _put_handle(self, handle: PartitionHandle) -> None:
        key = (handle.tenant_id, handle.repo_id, handle.commit_sha)
        with self._lock:
            self._handles[key] = handle
            self._handles.move_to_end(key)
            while len(self._handles) > self.router_config.max_cached_handles:
                old_key, _ = self._handles.popitem(last=False)
                self._last_memory.pop(old_key, None)

    def _get_cached_handle(
        self, tenant_id: str, repo_id: str, commit_sha: str
    ) -> Optional[PartitionHandle]:
        key = (tenant_id, repo_id, commit_sha)
        with self._lock:
            h = self._handles.get(key)
            if h is not None:
                self._handles.move_to_end(key)
            return h

    def _evict_cached_handle(self, tenant_id: str, repo_id: str, commit_sha: str) -> None:
        key = (tenant_id, repo_id, commit_sha)
        with self._lock:
            self._handles.pop(key, None)
            self._last_memory.pop(key, None)

    def has_warm_partition(self, tenant_id: str, repo_id: str, commit_sha: str) -> bool:
        if self._get_cached_handle(tenant_id, repo_id, commit_sha) is not None:
            return True
        return self.store.partition_exists(tenant_id, repo_id, commit_sha)

    def decide_route(
        self,
        context_tokens: int,
        expected_queries: int = 1,
        tenant_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        commit_sha: Optional[str] = None,
        force_mode: Optional[str] = None,
    ) -> HKVRouteDecision:
        """Pure O(1) routing decision compatible with `HybridServingRouter.decide_route()`."""
        mode = self.router_config.force_mode if force_mode is None else str(force_mode)
        if mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unsupported routing mode {mode!r}")

        cache_hit = bool(
            tenant_id
            and repo_id
            and commit_sha
            and self.has_warm_partition(tenant_id, repo_id, commit_sha)
        )

        if mode != "auto":
            return HKVRouteDecision(
                backend=mode,
                reason=f"forced_{mode}",
                cache_hit=(cache_hit if mode == "hkv_nvme_l4" else False),
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if cache_hit:
            return HKVRouteDecision(
                backend="hkv_nvme_l4",
                reason="warm_nvme_partition_hit",
                cache_hit=True,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if int(context_tokens) >= self.router_config.min_hkv_tokens:
            return HKVRouteDecision(
                backend="hkv_nvme_l4",
                reason="long_context_nvme_l4_threshold",
                cache_hit=False,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if int(expected_queries) >= self.router_config.min_reuse_queries:
            return HKVRouteDecision(
                backend="hkv_nvme_l4",
                reason="multi_query_nvme_amortization",
                cache_hit=False,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        return HKVRouteDecision(
            backend="standard_kv",
            reason="short_single_shot_zero_offload_overhead",
            cache_hit=False,
            context_tokens=int(context_tokens),
            expected_queries=int(expected_queries),
        )

    def prefill_repo(
        self,
        model: nn.Module,
        tokenizer: Any,
        files: Sequence[Tuple[str, str]],
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        salience_pin_blocks: Optional[Sequence[int]] = None,
        chunk_size: Optional[int] = None,
    ) -> PartitionHandle:
        """Prefill a multi-file repo into an HMAC-sealed NVMe L4 partition."""
        handle = self.engine.prefill_files(
            model=model,
            tokenizer=tokenizer,
            files=files,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            salience_pin_blocks=salience_pin_blocks,
            chunk_size=chunk_size,
        )
        self._put_handle(handle)
        return handle

    def update_repo_diff(
        self,
        model: nn.Module,
        tokenizer: Any,
        tenant_id: str,
        repo_id: str,
        parent_commit_sha: str,
        modified_files: Sequence[Tuple[str, str]],
        deleted_files: Sequence[str],
        new_commit_sha: str,
        parent_handle: Optional[PartitionHandle] = None,
        salience_pin_blocks: Optional[Sequence[int]] = None,
        chunk_size: Optional[int] = None,
    ) -> PartitionHandle:
        """Apply an O(|diff|) commit update with zero parent mutation or stale-code ghosting."""
        parent = parent_handle or self._get_cached_handle(tenant_id, repo_id, parent_commit_sha)
        if parent is None:
            # Re-hydrate parent handle strictly via fail-closed HMAC manifest verification.
            with self.store.open_reader(tenant_id, repo_id, parent_commit_sha) as reader:
                parent = PartitionHandle(
                    partition_id=reader.partition_id,
                    tenant_id=reader.tenant_id,
                    repo_id=reader.repo_id,
                    commit_sha=reader.commit_sha,
                    partition_dir=reader.partition_dir,
                    manifest=reader.manifest,
                    direct_io_active=reader.direct_io_active,
                )

        child = self.engine.update_diff(
            model=model,
            tokenizer=tokenizer,
            parent_handle=parent,
            modified_files=modified_files,
            deleted_files=deleted_files,
            new_commit_sha=new_commit_sha,
            salience_pin_blocks=salience_pin_blocks,
            chunk_size=chunk_size,
        )
        self._put_handle(child)
        return child

    def query_repo(
        self,
        model: nn.Module,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        query_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
        decode_refresh_interval: Optional[int] = None,
        handle: Optional[PartitionHandle] = None,
        device: Optional[torch.device] = None,
        load_hot_pins: bool = True,
        fallback_fn: Optional[Callable[[], Any]] = None,
    ) -> HKVRouterQueryResult:
        """Query a sealed NVMe L4 repo partition with fail-closed tamper/NaN protection.

        Guarantees `FALSE_HOLDS == 0`: any HMAC verification error, truncated/missing
        segment, corrupt SSM checkpoint, or non-finite logit triggers immediate cache
        eviction and fail-closed refusal or exact fallback escalation.
        """
        key = (tenant_id, repo_id, commit_sha)
        try:
            # Always verify HMAC & open strictly O_RDONLY | O_DIRECT via NVMeL4BlockStore.
            with self.store.open_reader(tenant_id, repo_id, commit_sha) as reader:
                if handle is not None and reader.partition_id != handle.partition_id:
                    raise PartitionTamperError(
                        f"Handle partition_id mismatch: handle={handle.partition_id} vs store={reader.partition_id}"
                    )
                gen = self.engine.generate(
                    model=model,
                    handle_or_reader=reader,
                    query_ids=query_ids,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    decode_refresh_interval=decode_refresh_interval,
                    device=device,
                    load_hot_pins=load_hot_pins,
                )
            if _tensor_has_non_finite(gen.first_step_logits):
                raise PartitionTamperError("Non-finite (NaN/Inf) logits detected from HKV-NVMe-L4")

            with self._lock:
                self._last_memory[key] = gen.memory
                self._latest_memory = gen.memory

            return HKVRouterQueryResult(
                logits=gen.first_step_logits,
                generated_ids=list(gen.generated_ids),
                backend_used="hkv_nvme_l4",
                verdict=None,
                tamper_detected=False,
                escalated_to_exact=False,
                error_reason=None,
                generation=gen,
                memory=gen.memory,
            )
        except PartitionTamperError as exc:
            self._evict_cached_handle(tenant_id, repo_id, commit_sha)
            with self._lock:
                self.tamper_incidents += 1
            if fallback_fn is not None:
                fb_out = fallback_fn()
                return HKVRouterQueryResult(
                    logits=None,
                    generated_ids=[],
                    backend_used="standard_kv_fallback",
                    verdict=None,
                    tamper_detected=True,
                    escalated_to_exact=True,
                    error_reason=str(exc),
                    generation=None,
                    memory=None,
                    fallback_output=fb_out,
                )
            if self.router_config.raise_on_tamper:
                raise
            # Fail-closed refusal: NEVER emit HOLDS on tampered or corrupted partition!
            return HKVRouterQueryResult(
                logits=None,
                generated_ids=[],
                backend_used="fail_closed_refusal",
                verdict="NOT_ESTABLISHED",
                tamper_detected=True,
                escalated_to_exact=False,
                error_reason=str(exc),
                generation=None,
                memory=None,
            )

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Evict all cached handles and delete every NVMe partition for `tenant_id`."""
        with self._lock:
            drop_keys = [k for k in self._handles if k[0] == tenant_id]
            for k in drop_keys:
                self._handles.pop(k, None)
                self._last_memory.pop(k, None)
        return self.store.invalidate_tenant(tenant_id)

    def invalidate_repo(
        self,
        tenant_id: str,
        repo_id: str,
        commit_sha: Optional[str] = None,
    ) -> int:
        """Invalidate one `(tenant_id, repo_id, commit_sha)` or all cached commits of a repo."""
        removed = 0
        if commit_sha is not None:
            self._evict_cached_handle(tenant_id, repo_id, commit_sha)
            if self.store.invalidate_partition(tenant_id, repo_id, commit_sha):
                removed += 1
            return removed

        with self._lock:
            target_keys = [
                k for k in list(self._handles.keys()) if k[0] == tenant_id and k[1] == repo_id
            ]
            for k in target_keys:
                self._handles.pop(k, None)
                self._last_memory.pop(k, None)
        for t_id, r_id, c_sha in target_keys:
            if self.store.invalidate_partition(t_id, r_id, c_sha):
                removed += 1
        return removed

    def memory_breakdown(
        self,
        tenant_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        commit_sha: Optional[str] = None,
        query_cache: Optional[QueryDeltaCache] = None,
    ) -> HKVMemoryBreakdown:
        """Return honest complete GPU/Host-RAM/NVMe memory breakdown."""
        if query_cache is not None:
            return query_cache.memory_breakdown()

        with self._lock:
            if tenant_id and repo_id and commit_sha:
                cached = self._last_memory.get((tenant_id, repo_id, commit_sha))
                if cached is not None:
                    return cached
            if self._latest_memory is not None and not (tenant_id and repo_id and commit_sha):
                return self._latest_memory

        # Idle partition breakdown (0 active GPU state, exact NVMe disk & host RAM LRU bytes).
        if tenant_id and repo_id and commit_sha:
            with self.store.open_reader(tenant_id, repo_id, commit_sha) as reader:
                tel = reader.telemetry_snapshot()
                return HKVMemoryBreakdown(
                    hot_pinned_kv_bytes=0,
                    rolling_tail_kv_bytes=0,
                    dec_working_kv_bytes=0,
                    linear_ssm_bytes=0,
                    total_active_gpu_state_bytes=0,
                    host_ram_index_bytes=tel.host_ram_index_bytes,
                    nvme_disk_bytes=tel.nvme_disk_bytes,
                    direct_io_active=tel.direct_io_active,
                    nvme_reads_count=tel.nvme_reads_count,
                    nvme_read_ms=tel.nvme_read_ms,
                    nvme_bytes_read=tel.nvme_bytes_read,
                    tombstoned_blocks=len(reader.manifest.tombstoned_blocks),
                    total_blocks=reader.total_blocks,
                    tombstone_ratio=reader.tombstone_ratio,
                    needs_compaction=reader.needs_compaction,
                )

        return HKVMemoryBreakdown(
            hot_pinned_kv_bytes=0,
            rolling_tail_kv_bytes=0,
            dec_working_kv_bytes=0,
            linear_ssm_bytes=0,
            total_active_gpu_state_bytes=0,
            host_ram_index_bytes=self.store.host_ram_index_bytes,
            nvme_disk_bytes=0,
            direct_io_active=bool(self.config.use_direct_io),
            nvme_reads_count=0,
            nvme_read_ms=0.0,
            nvme_bytes_read=0,
        )

    def close(self) -> None:
        with self._lock:
            self._handles.clear()
            self._last_memory.clear()
            self._latest_memory = None
        if self._owns_engine:
            self.engine.close()

    def __enter__(self) -> "HKVAssureBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "VALID_ROUTER_MODES",
    "HKVRouterConfig",
    "HKVRouteDecision",
    "HKVRouterQueryResult",
    "HKVAssureBridge",
]
