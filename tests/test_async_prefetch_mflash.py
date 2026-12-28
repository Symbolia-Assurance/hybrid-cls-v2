#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Blind adversarial verification suite for MFlashKV-inspired 3-layer-ahead
# async NVMe prefetch, HMAC-isolated shared GPU page cache, and local GPU page
# reselection in `hkv_cuda_l4`.
#
# Attributes:
#   - MFlashKV (Apache-2.0): saladday1/Qwen4-35B-A3B-MFlashKV
#   - HorizonKV (MIT): Copyright (c) 2026 Ash Hart
"""Adversarial verification suite for `shared_page_cache.py` and `async_prefetch.py`.

Covers all verification invariants (pure-stdlib on macOS/Linux + optional
PyTorch tests guarded by `@unittest.skipUnless(TORCH_AVAILABLE)`):
  1. Pure-stdlib import purity in fresh `python3 -IB` subprocess with
     `torch`/`numpy`/`vllm` blocked via `MetaPathFinder`.
  2. `SharedGPUPageCache` adversarial checks:
     - Strict HMAC `(partition_id, layer_idx, block_id)` tenant isolation (0 cross-tenant hits).
     - Bounded `max_bytes` & `max_entries` LRU eviction + `pin_blocks` protection,
       and atomic `put_batch(..., pin=True)` budget refusal with 0 leaked pins.
     - `invalidate_partition(p1)` leaves `p2` completely untouched.
     - Thread safety under concurrent multi-tenant reads/writes/pins/evictions.
  3. `AsyncLookaheadPrefetcher` adversarial checks:
     - Exact `L - 3 -> L` schedule for Qwen4-35B-A3B (`0->3, ..., 36->39`) and toy layouts.
     - Real wall-clock async overlap proof (`elapsed < 0.75 * (compute + io)`).
     - Local GPU reselection (0 extra NVMe reads on hit) + fail-closed sync
       `O_DIRECT` fallback on deliberate lookahead miss (`sync_fallback_blocks > 0`,
       100% exact top-K parity, 0 silent drops).
     - `update_diff()` tombstone zero-leak proof (never prefetched from NVMe,
       never cached in `SharedGPUPageCache`, never selected in reselection;
       `tombstone_leaks == 0`, `FALSE_HOLDS == 0`).
     - In-flight `invalidate_partition()` stale-page resurrection race prevention.
     - Fail-closed `lookahead_patch_sha256` verification + canonical SHA-256 parity.
     - Clean `close()` / context manager teardown (0 leaked threads) +
       `HKVCudaL4Config` backwards compatibility (`enable_async_prefetch=False`).
  4. Static + optional live PyTorch integration audit of `qwen4_hkv_cuda.py`
     (4D `[B, H_idx, S, D_idx]` -> 3D `[H_idx, S, D_idx]` lookahead query squeeze,
     end-to-end `ToyQwen4HybridLM` decode with `enable_async_prefetch=True`).
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import inspect
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    QWEN4_35B_FULL_ATTN_LAYERS,
    AsyncLookaheadPrefetcher,
    CachedPageKey,
    HKVCudaL4Config,
    LookaheadSchedule,
    NVMeL4BlockStore,
    PageCacheBudgetError,
    PartitionTamperError,
    PrefetchPlan,
    PrefetchTelemetry,
    ReselectionResult,
    SharedGPUPageCache,
    SharedPageCacheStats,
    build_lookahead_schedule,
    compute_lookahead_patch_sha256,
    compute_partition_id,
    select_topk_with_tombstone_mask,
)

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - pure-stdlib host
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _make_temp_dir(prefix: str) -> str:
    base = os.environ.get("HKV_TEST_NVME_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
        return tempfile.mkdtemp(prefix=prefix, dir=base)
    return tempfile.mkdtemp(prefix=prefix)


def _make_raw_blocks(
    cfg: HKVCudaL4Config,
    *,
    num_blocks: int,
    seed_byte: int,
) -> Tuple[bytes, bytes, bytes]:
    kv = bytearray()
    idx = bytearray()
    scl = bytearray()
    n_half = cfg.scl_kv_half_bytes // 2
    for b in range(num_blocks):
        val = (seed_byte + b) & 0x7F
        blk = bytes([val]) * cfg.kv_raw_block_bytes
        kv.extend(blk + b"\x00" * (cfg.kv_block_bytes - cfg.kv_raw_block_bytes))
        idx.extend(bytes([(val + 3) & 0x7F]) * cfg.idx_block_bytes)
        rec = bytearray(cfg.scl_block_bytes)
        for j in range(n_half):
            struct.pack_into("<H", rec, j * 2, 0x3C00)
            struct.pack_into("<H", rec, cfg.scl_kv_half_bytes + j * 2, 0x3C00)
        struct.pack_into("<H", rec, cfg.scl_idx_scale_offset, 0x3C00)
        struct.pack_into("<H", rec, cfg.scl_salience_offset, 0x3C00)
        scl.extend(rec)
    return bytes(kv), bytes(idx), bytes(scl)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Import Purity & Backwards-Compatible Config
# ---------------------------------------------------------------------------


class TestImportPurityAndConfigCompatibility(unittest.TestCase):
    def test_fresh_subprocess_import_purity_blocking_torch_numpy_vllm(self) -> None:
        """Importing `hkv_cuda_l4`, `shared_page_cache`, `async_prefetch` NEVER touches torch/numpy/vllm."""
        probe = """
import importlib.abc
import sys

BLOCKED = ("torch", "numpy", "vllm")

class BlockHeavyDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"{fullname} blocked by pure-stdlib purity audit")
        return None

sys.meta_path.insert(0, BlockHeavyDeps())
sys.path.insert(0, sys.argv[1])

import hkv_cuda_l4
from hkv_cuda_l4 import (
    SharedGPUPageCache,
    SharedPageCacheStats,
    CachedPageKey,
    PageCacheBudgetError,
    AsyncLookaheadPrefetcher,
    LookaheadSchedule,
    PrefetchPlan,
    ReselectionResult,
    PrefetchTelemetry,
    build_lookahead_schedule,
    compute_lookahead_patch_sha256,
    select_topk_with_tombstone_mask,
    HKVCudaL4Config,
)
import hkv_cuda_l4.shared_page_cache as spc
import hkv_cuda_l4.async_prefetch as ap

leaked = [m for m in BLOCKED if m in sys.modules]
assert not leaked, f"Leaked forbidden modules: {leaked}"
cfg = HKVCudaL4Config.for_qwen4_35b()
assert cfg.enable_async_prefetch is False
assert cfg.prefetch_lookahead_layers == 3
assert cfg.prefetch_candidate_multiplier == 1.5
assert cfg.shared_page_cache_mb == 0
assert cfg.strict_reselect_sync_fallback is True
assert cfg.lookahead_patch_sha256 == ""
print("HKV_CUDA_MFLASH_PURITY_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-IB", "-c", probe, str(_PROJECT_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Pure-stdlib purity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("HKV_CUDA_MFLASH_PURITY_OK", proc.stdout)

    def test_hkv_config_backwards_compatibility_and_validation(self) -> None:
        secret = b"do-not-leak-async-secret-98765"
        qwen_cfg = HKVCudaL4Config.for_qwen4_35b(hmac_secret=secret)
        self.assertFalse(qwen_cfg.enable_async_prefetch)
        self.assertEqual(qwen_cfg.prefetch_lookahead_layers, 3)
        self.assertAlmostEqual(qwen_cfg.prefetch_candidate_multiplier, 1.5, places=6)
        self.assertEqual(qwen_cfg.shared_page_cache_mb, 0)
        self.assertEqual(qwen_cfg.shared_page_cache_bytes, 0)
        self.assertTrue(qwen_cfg.strict_reselect_sync_fallback)
        self.assertEqual(qwen_cfg.lookahead_patch_sha256, "")

        pub = qwen_cfg.to_public_dict()
        self.assertIn("enable_async_prefetch", pub)
        self.assertIn("prefetch_lookahead_layers", pub)
        self.assertIn("prefetch_candidate_multiplier", pub)
        self.assertIn("shared_page_cache_mb", pub)
        self.assertIn("strict_reselect_sync_fallback", pub)
        self.assertIn("lookahead_patch_sha256", pub)
        self.assertNotIn("hmac_secret", pub)
        self.assertNotIn(secret.decode("ascii"), json.dumps(pub))

        opt_in = HKVCudaL4Config.for_toy(
            enable_async_prefetch=True,
            prefetch_lookahead_layers=3,
            prefetch_candidate_multiplier=2.0,
            shared_page_cache_mb=8,
            strict_reselect_sync_fallback=True,
            lookahead_patch_sha256="ABCDEF01",
        )
        self.assertTrue(opt_in.enable_async_prefetch)
        self.assertEqual(opt_in.shared_page_cache_bytes, 8 * 1024 * 1024)
        self.assertEqual(opt_in.lookahead_patch_sha256, "abcdef01")

        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(prefetch_lookahead_layers=-1)
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(prefetch_candidate_multiplier=0.9)
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(shared_page_cache_mb=-4)


# ---------------------------------------------------------------------------
# 2. SharedGPUPageCache Adversarial Checks
# ---------------------------------------------------------------------------


class TestSharedGPUPageCacheAdversarial(unittest.TestCase):
    def setUp(self) -> None:
        self.secret = b"shared-page-cache-hmac-secret-2026"
        self.p1 = compute_partition_id(self.secret, "tenant-alpha", "repo-1", "sha-1")
        self.p2 = compute_partition_id(self.secret, "tenant-beta", "repo-1", "sha-1")
        self.assertNotEqual(self.p1, self.p2)

    def test_strict_hmac_partition_isolation_zero_cross_tenant_hits(self) -> None:
        """Identical `(layer_idx, block_id)` across two tenants -> 0 cross-tenant hits."""
        cache = SharedGPUPageCache(max_bytes=64 * 1024)
        # Reject empty/whitespace partition_ids and negative/bool indices.
        for bad_pid in ("", "   "):
            with self.assertRaises(ValueError):
                CachedPageKey(bad_pid, 3, 0)
            with self.assertRaises(ValueError):
                cache.put(bad_pid, 3, 0, b"x" * 16)
        with self.assertRaises(TypeError):
            CachedPageKey(self.p1, True, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CachedPageKey(self.p1, -1, 0)

        # Populate tenant 1 on (layer=3, blocks 0..7)
        for bid in range(8):
            ok = cache.put(self.p1, 3, bid, f"T1-L3-B{bid}".encode("ascii").ljust(64, b"\x00"))
            self.assertTrue(ok)

        # Tenant 2 querying the EXACT same (layer=3, blocks 0..7) MUST get 0 hits!
        hits_t2, misses_t2 = cache.get_batch(self.p2, 3, list(range(8)))
        self.assertEqual(hits_t2, {})
        self.assertEqual(misses_t2, list(range(8)))

        # Populate tenant 2 with distinct payloads on the EXACT same (layer=3, blocks 0..7)
        for bid in range(8):
            ok = cache.put(self.p2, 3, bid, f"T2-L3-B{bid}".encode("ascii").ljust(64, b"\x00"))
            self.assertTrue(ok)

        # Both tenants read strictly their own pages with 0 bleed.
        hits_t1, misses_t1 = cache.get_batch(self.p1, 3, list(range(8)))
        hits_t2_after, misses_t2_after = cache.get_batch(self.p2, 3, list(range(8)))
        self.assertEqual(misses_t1, [])
        self.assertEqual(misses_t2_after, [])
        for bid in range(8):
            self.assertTrue(hits_t1[bid].startswith(f"T1-L3-B{bid}".encode("ascii")))
            self.assertTrue(hits_t2_after[bid].startswith(f"T2-L3-B{bid}".encode("ascii")))
            self.assertNotEqual(hits_t1[bid], hits_t2_after[bid])

        # ZDR cleanliness: stats never leak partition IDs.
        st_json = json.dumps(cache.stats().to_dict())
        self.assertNotIn(self.p1, st_json)
        self.assertNotIn(self.p2, st_json)

    def test_bounded_max_bytes_lru_eviction_and_pin_protection(self) -> None:
        """Pinned blocks survive LRU eviction; unpinned evict cleanly; over-budget pinned refuses/raises."""
        page_sz = 1024
        cache = SharedGPUPageCache(max_bytes=3 * page_sz)

        self.assertTrue(cache.put(self.p1, 3, 0, b"0" * page_sz))
        self.assertTrue(cache.put(self.p1, 3, 1, b"1" * page_sz))
        self.assertTrue(cache.put(self.p1, 3, 2, b"2" * page_sz))
        self.assertEqual(cache.current_bytes, 3 * page_sz)

        # Pin block 0 (the oldest LRU entry!) and touch block 1 so block 2 is oldest unpinned?
        # Order: 0 (oldest), 1, 2 (newest). Pinning 0 moves 0 to end; then order is 1 (oldest), 2, 0 (pinned).
        pinned = cache.pin_blocks(self.p1, 3, [0], strict=True)
        self.assertEqual(pinned, [0])
        self.assertTrue(cache.is_pinned(self.p1, 3, 0))
        self.assertEqual(cache.pinned_bytes, page_sz)

        # Admitting block 3 MUST evict oldest unpinned block (1) and preserve pinned block 0!
        self.assertTrue(cache.put(self.p1, 3, 3, b"3" * page_sz))
        self.assertTrue(cache.contains(self.p1, 3, 0))
        self.assertFalse(cache.contains(self.p1, 3, 1))
        self.assertTrue(cache.contains(self.p1, 3, 2))
        self.assertTrue(cache.contains(self.p1, 3, 3))
        self.assertLessEqual(cache.current_bytes, cache.max_bytes)

        # Now pin blocks 2 and 3 so 100% of max_bytes is pinned!
        cache.pin_blocks(self.p1, 3, [2, 3], strict=True)
        self.assertEqual(cache.pinned_bytes, 3 * page_sz)

        # Non-pinned put refuses gracefully (returns False) without evicting any pinned page!
        self.assertFalse(cache.put(self.p1, 3, 4, b"4" * page_sz, pin=False))
        self.assertTrue(cache.contains(self.p1, 3, 0))
        self.assertTrue(cache.contains(self.p1, 3, 2))
        self.assertTrue(cache.contains(self.p1, 3, 3))
        self.assertFalse(cache.contains(self.p1, 3, 4))

        # Pinned put or strict put MUST raise PageCacheBudgetError!
        with self.assertRaises(PageCacheBudgetError):
            cache.put(self.p1, 3, 4, b"4" * page_sz, pin=True)
        with self.assertRaises(PageCacheBudgetError):
            cache.put(self.p1, 3, 4, b"4" * page_sz, raise_on_budget_exceeded=True)

        # Unpin block 2 -> now block 4 fits and evicts block 2 cleanly!
        self.assertEqual(cache.unpin_blocks(self.p1, 3, [2]), 1)
        self.assertTrue(cache.put(self.p1, 3, 4, b"4" * page_sz))
        self.assertFalse(cache.contains(self.p1, 3, 2))
        self.assertTrue(cache.contains(self.p1, 3, 4))
        self.assertTrue(cache.contains(self.p1, 3, 0))
        self.assertTrue(cache.contains(self.p1, 3, 3))

        # Reference-counted pins: double pin requires double unpin.
        with cache.pinned_scope(self.p1, 3, [0], strict=True):
            self.assertTrue(cache.is_pinned(self.p1, 3, 0))
        # Still pinned once from earlier pin_blocks!
        self.assertTrue(cache.is_pinned(self.p1, 3, 0))
        cache.unpin_blocks(self.p1, 3, [0, 3])
        self.assertEqual(cache.pinned_bytes, 0)

    def test_put_batch_pinned_max_entries_atomic_no_leaked_pins(self) -> None:
        """Adversarial regression: `put_batch(..., pin=True)` exceeding `max_entries` with an
        existing unpinned key MUST raise `PageCacheBudgetError` atomically with 0 leaked pins
        and 0 evictions."""
        cache = SharedGPUPageCache(max_bytes=4096, max_entries=2)
        self.assertTrue(cache.put(self.p1, 3, 0, b"a" * 32, pin=False))
        self.assertTrue(cache.put(self.p1, 3, 1, b"b" * 32, pin=False))
        self.assertEqual(cache.stats().pinned_count, 0)

        # Batch wants to pin {0 (already cached unpinned), 2 (new), 3 (new)} = 3 pinned > max_entries=2!
        with self.assertRaises(PageCacheBudgetError):
            cache.put_batch(
                self.p1,
                3,
                {0: b"a2" * 16, 2: b"c" * 32, 3: b"d" * 32},
                pin=True,
            )

        # Atomicity invariant: 0 leaked pins, block 1 NOT evicted, original block 0 intact!
        st = cache.stats()
        self.assertEqual(st.pinned_count, 0, "put_batch leaked pins after PageCacheBudgetError!")
        self.assertEqual(st.pinned_bytes, 0)
        self.assertTrue(cache.contains(self.p1, 3, 0))
        self.assertTrue(cache.contains(self.p1, 3, 1), "put_batch evicted healthy page before failing!")
        self.assertFalse(cache.contains(self.p1, 3, 2))
        self.assertFalse(cache.contains(self.p1, 3, 3))

    def test_invalidate_partition_removes_only_target_tenant(self) -> None:
        cache = SharedGPUPageCache(max_bytes=64 * 1024)
        for li in (3, 7, 11):
            for bid in range(4):
                cache.put(self.p1, li, bid, b"p1" * 32)
                cache.put(self.p2, li, bid, b"p2" * 32)
        cache.pin_blocks(self.p1, 3, [0, 1])
        cache.pin_blocks(self.p2, 3, [0, 1])

        removed = cache.invalidate_partition(self.p1)
        self.assertEqual(removed, 12)
        for li in (3, 7, 11):
            for bid in range(4):
                self.assertFalse(cache.contains(self.p1, li, bid))
                self.assertTrue(cache.contains(self.p2, li, bid))
        self.assertTrue(cache.is_pinned(self.p2, 3, 0))
        self.assertTrue(cache.is_pinned(self.p2, 3, 1))
        self.assertEqual(cache.stats().partition_count, 1)
        self.assertEqual(cache.stats().entry_count, 12)

    def test_concurrent_multitenant_thread_safety(self) -> None:
        """Stress concurrent multi-tenant reads, writes, pins, unpins, and LRU evictions."""
        cache = SharedGPUPageCache(max_bytes=16 * 1024)
        partitions = [
            compute_partition_id(self.secret, f"tenant-{t}", f"repo-{t}", "c0")
            for t in range(4)
        ]
        errors: List[Exception] = []

        def _worker(tid: int) -> None:
            pid = partitions[tid]
            tag = f"TAG{tid:02d}:".encode("ascii")
            try:
                for step in range(80):
                    layer = 3 + (step % 3) * 4
                    bid = (step * 7 + tid) % 24
                    payload = (tag + f"{layer}:{bid}".encode("ascii")).ljust(256, b".")
                    cache.put(pid, layer, bid, payload, pin=False)
                    hits, _ = cache.get_batch(pid, layer, [bid, (bid + 1) % 24], pin=True)
                    try:
                        for h_bid, val in hits.items():
                            # Zero cross-tenant bleed check!
                            if not val.startswith(tag):
                                raise AssertionError(f"Cross-tenant bleed: tenant {tid} saw {val[:16]!r}")
                    finally:
                        if hits:
                            cache.unpin_blocks(pid, layer, list(hits.keys()))
            except Exception as exc:
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker, i % 4) for i in range(8)]
            for f in futs:
                f.result()

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")
        st = cache.stats()
        self.assertEqual(st.pinned_count, 0)
        self.assertEqual(st.pinned_bytes, 0)
        self.assertLessEqual(st.current_bytes, cache.max_bytes)
        self.assertGreaterEqual(st.current_bytes, 0)


# ---------------------------------------------------------------------------
# 3. AsyncLookaheadPrefetcher Adversarial Checks
# ---------------------------------------------------------------------------


class TestAsyncLookaheadPrefetcherAdversarial(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_mflash_prefetch_")
        self.secret = b"async-prefetch-hmac-secret-2026"
        self.pid_a = compute_partition_id(self.secret, "tenant-a", "repo-a", "c0")
        self.pid_b = compute_partition_id(self.secret, "tenant-b", "repo-b", "c0")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_exact_lookahead_schedules_qwen4_and_toy(self) -> None:
        """Exact `L - 3 -> L` schedule for Qwen4-35B-A3B (`0->3, 4->7, ..., 36->39`) and ToyQwen4."""
        qwen_sched = build_lookahead_schedule(QWEN4_35B_FULL_ATTN_LAYERS, lookahead_layers=3)
        expected_qwen = tuple((L - 3, L) for L in QWEN4_35B_FULL_ATTN_LAYERS)
        self.assertEqual(
            expected_qwen,
            (
                (0, 3),
                (4, 7),
                (8, 11),
                (12, 15),
                (16, 19),
                (20, 23),
                (24, 27),
                (28, 31),
                (32, 35),
                (36, 39),
            ),
        )
        self.assertEqual(qwen_sched.pairs, expected_qwen)
        self.assertEqual(qwen_sched.targets_for_trigger(0), (3,))
        self.assertEqual(qwen_sched.targets_for_trigger(36), (39,))
        self.assertEqual(qwen_sched.targets_for_trigger(1), ())
        self.assertEqual(qwen_sched.trigger_for_target(39), 36)
        self.assertEqual(qwen_sched.trigger_for_dense(9), 36)

        toy_sched = build_lookahead_schedule((1, 3), lookahead_layers=3, clamp_after_prev_full=True)
        self.assertEqual(toy_sched.pairs, ((0, 1), (2, 3)))

        toy_raw = build_lookahead_schedule((1, 3), lookahead_layers=3, clamp_after_prev_full=False)
        self.assertEqual(toy_raw.pairs, ((0, 1), (0, 3)))

    def test_real_wall_clock_async_overlap_proof(self) -> None:
        """Prove real background overlap: ~25 ms NVMe I/O behind ~30 ms 3-layer compute
        finishes strictly faster than sequential (`elapsed < 0.75 * (compute + io)`)."""
        sched = build_lookahead_schedule(QWEN4_35B_FULL_ATTN_LAYERS, lookahead_layers=3)
        cache = SharedGPUPageCache(max_bytes=1024 * 1024)
        io_delay_s = 0.030
        compute_delay_s = 0.035
        fetch_calls: List[Tuple[int, List[int]]] = []
        fetch_lock = threading.Lock()

        def _simulated_nvme_fetch(layer: int, block_ids: Sequence[int]) -> Dict[int, bytes]:
            time.sleep(io_delay_s)
            with fetch_lock:
                fetch_calls.append((layer, list(block_ids)))
            return {int(b): f"L{layer}:B{b}".encode("ascii").ljust(128, b"x") for b in block_ids}

        scores = {b: float(100 - b) for b in range(16)}

        with AsyncLookaheadPrefetcher(
            sched,
            page_cache=cache,
            top_k=4,
            prefetch_candidate_multiplier=1.5,
            strict_reselect_sync_fallback=True,
            max_workers=2,
        ) as prefetcher:
            # Warm thread pool once so pool thread creation doesn't skew wall-clock measurement.
            prefetcher.schedule_prefetch(
                self.pid_a,
                3,
                lookahead_scores=scores,
                fetch_fn=lambda l, ids: {b: b"w" * 16 for b in ids},
                request_id="warmup",
            )
            prefetcher.reselect_local(
                self.pid_a, 3, exact_scores=scores, top_k=4, request_id="warmup"
            )
            cache.clear()
            fetch_calls.clear()

            # Measure overlapped run across 3 rounds to smooth OS scheduler jitter.
            best_elapsed = float("inf")
            for r in range(3):
                cache.invalidate_partition(self.pid_a)
                t0 = time.perf_counter()
                # Trigger at layer L - 3 = 0 for target layer L = 3
                plan = prefetcher.schedule_prefetch(
                    self.pid_a,
                    3,
                    lookahead_scores=scores,
                    fetch_fn=_simulated_nvme_fetch,
                    request_id=f"overlap-{r}",
                )
                self.assertEqual(plan.trigger_model_layer, 0)
                self.assertEqual(plan.target_model_layer, 3)
                self.assertEqual(plan.k_prefetch, 6)  # ceil(4 * 1.5) = 6

                # Simulate 3 linear DeltaNet layers executing on GPU while NVMe reads in background!
                time.sleep(compute_delay_s)

                res = prefetcher.reselect_local(
                    self.pid_a,
                    3,
                    exact_scores=scores,
                    top_k=4,
                    fetch_fn=_simulated_nvme_fetch,
                    request_id=f"overlap-{r}",
                )
                elapsed = time.perf_counter() - t0
                best_elapsed = min(best_elapsed, elapsed)
                self.assertEqual(res.selected_block_ids, (0, 1, 2, 3))
                self.assertEqual(res.sync_fallback_blocks, 0)
                self.assertTrue(res.exact_topk_parity)

            seq_budget = io_delay_s + compute_delay_s
            self.assertLess(
                best_elapsed,
                0.75 * seq_budget,
                f"Expected real async overlap < {0.75 * seq_budget * 1000:.1f} ms, "
                f"got {best_elapsed * 1000:.1f} ms (seq={seq_budget * 1000:.1f} ms)",
            )
            # Exactly 1 NVMe fetch per round (0 extra sync reads on reselect!).
            self.assertEqual(len(fetch_calls), 3)

    def test_local_reselection_and_fail_closed_sync_fallback_on_real_nvme_store(self) -> None:
        """On hit: 0 extra NVMe reads. On deliberate miss with `strict_reselect_sync_fallback=True`:
        real `NVMeL4BlockStore` sync fallback catches missed must-have block with 100% exact parity."""
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            use_direct_io=False,
        )
        store = NVMeL4BlockStore(cfg)
        try:
            ws = store.begin_write("tenant-a", "repo-a", "c0")
            kv_b, idx_b, scl_b = _make_raw_blocks(cfg, num_blocks=12, seed_byte=20)
            for li in range(cfg.num_full_attn_layers):
                ws.append_blocks_raw(li, 12, kv_b, idx_b, scl_b)
            ws.register_file_range("main.py", 0, 12)
            Path(ws.ssm_checkpoint_path).write_bytes(b"MOCK_SSM")
            handle = ws.seal()

            reader = store.open_reader_from_handle(handle)
            try:
                sched = build_lookahead_schedule(cfg.resolved_full_attn_layer_indices, lookahead_layers=3)
                cache = SharedGPUPageCache(max_bytes=4 * 1024 * 1024)
                with AsyncLookaheadPrefetcher(
                    sched,
                    page_cache=cache,
                    top_k=4,
                    prefetch_candidate_multiplier=1.5,
                    strict_reselect_sync_fallback=True,
                ) as prefetcher:
                    # 1. Lookahead HIT case: lookahead prefetches {0..5}, exact selects {1, 2, 4, 5}
                    la_scores = {b: float(20 - b) for b in range(12)}
                    exact_hit_scores = {1: 10.0, 2: 9.0, 4: 8.0, 5: 7.0, 0: 1.0, 3: 0.5}

                    prefetcher.schedule_prefetch(
                        handle.partition_id,
                        1,
                        lookahead_scores=la_scores,
                        reader=reader,
                        request_id="hit-req",
                    )
                    # Wait briefly so background read completes, then snapshot NVMe reads BEFORE reselect
                    res_hit = prefetcher.reselect_local(
                        handle.partition_id,
                        1,
                        exact_scores=exact_hit_scores,
                        top_k=4,
                        reader=reader,
                        request_id="hit-req",
                    )
                    self.assertEqual(res_hit.selected_block_ids, (1, 2, 4, 5))
                    self.assertEqual(res_hit.sync_fallback_blocks, 0)
                    self.assertTrue(res_hit.exact_topk_parity)
                    self.assertEqual(res_hit.tombstone_leaks, 0)
                    # Verify exact byte payload of block 5 from NVMe store (seed 20 + 5 = 25)
                    kv_page_5, _ = res_hit.pages[5]
                    self.assertEqual(kv_page_5[0], 25)

                    # Re-running the same layer now hits SharedGPUPageCache with ZERO additional NVMe reads!
                    reads_before_cache_hit = reader.telemetry_snapshot().nvme_reads_count
                    plan_cached = prefetcher.schedule_prefetch(
                        handle.partition_id,
                        1,
                        lookahead_scores=la_scores,
                        reader=reader,
                        request_id="cache-hit-req",
                    )
                    self.assertEqual(plan_cached.nvme_fetch_block_ids, ())
                    self.assertEqual(len(plan_cached.cache_hit_block_ids), 6)
                    res_cached = prefetcher.reselect_local(
                        handle.partition_id,
                        1,
                        exact_scores=exact_hit_scores,
                        top_k=4,
                        reader=reader,
                        request_id="cache-hit-req",
                    )
                    self.assertEqual(
                        reader.telemetry_snapshot().nvme_reads_count,
                        reads_before_cache_hit,
                        "Expected 0 NVMe reads on full SharedGPUPageCache hit!",
                    )
                    self.assertEqual(res_cached.selected_block_ids, (1, 2, 4, 5))
                    self.assertEqual(res_cached.cache_hits, 4)

                    # 2. Deliberate lookahead MISS: lookahead predicts {0..5}, but exact needs must-have
                    #    needle blocks {10, 11} alongside {0, 1}!
                    exact_miss_scores = {11: 99.0, 10: 98.0, 0: 50.0, 1: 49.0, 2: 1.0}
                    prefetcher.schedule_prefetch(
                        handle.partition_id,
                        3,
                        lookahead_scores=la_scores,
                        reader=reader,
                        request_id="miss-req",
                    )
                    res_miss = prefetcher.reselect_local(
                        handle.partition_id,
                        3,
                        exact_scores=exact_miss_scores,
                        top_k=4,
                        reader=reader,
                        request_id="miss-req",
                    )
                    self.assertEqual(res_miss.selected_block_ids, (11, 10, 0, 1))
                    self.assertEqual(res_miss.sync_fallback_blocks, 2)
                    self.assertEqual(res_miss.sync_fallback_block_ids, (11, 10))
                    self.assertTrue(res_miss.exact_topk_parity)
                    self.assertEqual(res_miss.tombstone_leaks, 0)
                    # Verify real NVMe bytes for caught fallback blocks (seed 20 + 11 = 31)
                    self.assertEqual(res_miss.pages[11][0][0], 31)
                    self.assertEqual(res_miss.pages[10][0][0], 30)

                    tel = prefetcher.telemetry()
                    self.assertEqual(tel.tombstone_leaks, 0)
                    self.assertEqual(tel.sync_fallback_blocks, 2)
                    self.assertGreater(tel.local_reselect_hits, 0)
            finally:
                reader.close()
        finally:
            store.close()

    def test_update_diff_tombstone_zero_leak_nvme_cache_and_reselection(self) -> None:
        """Tombstoned blocks from `update_diff()` are NEVER prefetched from NVMe, NEVER cached
        in `SharedGPUPageCache`, and NEVER selected in local reselection (`tombstone_leaks == 0`)."""
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            use_direct_io=False,
        )
        store = NVMeL4BlockStore(cfg)
        try:
            ws = store.begin_write("tenant-diff", "repo-diff", "v0")
            kv_0, idx_0, scl_0 = _make_raw_blocks(cfg, num_blocks=8, seed_byte=10)
            for li in range(cfg.num_full_attn_layers):
                ws.append_blocks_raw(li, 8, kv_0, idx_0, scl_0)
            ws.register_file_range("auth.py", 0, 4)
            ws.register_file_range("utils.py", 4, 8)
            Path(ws.ssm_checkpoint_path).write_bytes(b"SSM0")
            parent_h = ws.seal()

            diff_ws, _ = store.begin_diff_write(parent_h, ["auth.py"], [], "v1")
            kv_1, idx_1, scl_1 = _make_raw_blocks(cfg, num_blocks=4, seed_byte=80)
            for li in range(cfg.num_full_attn_layers):
                diff_ws.append_blocks_raw(li, 4, kv_1, idx_1, scl_1)
            diff_ws.register_file_range("auth.py", 8, 12)
            Path(diff_ws.ssm_checkpoint_path).write_bytes(b"SSM1")
            child_h = diff_ws.seal()
            tombstones = child_h.manifest.tombstoned_blocks
            self.assertEqual(tombstones, {0, 1, 2, 3})

            reader = store.open_reader_from_handle(child_h)
            try:
                nvme_requested: Set[int] = set()
                orig_gather = reader.gather_blocks_raw

                def _spy_gather(dense_li: int, block_ids: Sequence[int]) -> Tuple[bytes, bytes]:
                    nvme_requested.update(int(b) for b in block_ids)
                    return orig_gather(dense_li, block_ids)

                reader.gather_blocks_raw = _spy_gather  # type: ignore[method-assign]

                sched = build_lookahead_schedule(cfg.resolved_full_attn_layer_indices, lookahead_layers=3)
                cache = SharedGPUPageCache(max_bytes=4 * 1024 * 1024)

                # Adversarially give tombstoned blocks {0, 1, 2, 3} MASSIVE scores (+1e6)!
                hostile_scores = {
                    0: 1_000_000.0,
                    1: 999_999.0,
                    2: 999_998.0,
                    3: 999_997.0,
                    8: 50.0,
                    9: 49.0,
                    10: 48.0,
                    4: 47.0,
                    5: 10.0,
                }
                with AsyncLookaheadPrefetcher(
                    sched,
                    page_cache=cache,
                    top_k=4,
                    prefetch_candidate_multiplier=1.5,
                    strict_reselect_sync_fallback=True,
                ) as prefetcher:
                    plan = prefetcher.schedule_prefetch(
                        child_h.partition_id,
                        1,
                        lookahead_scores=hostile_scores,
                        reader=reader,
                        request_id="diff-req",
                    )
                    self.assertEqual(set(plan.candidate_block_ids) & tombstones, set())
                    self.assertEqual(set(plan.nvme_fetch_block_ids) & tombstones, set())
                    self.assertEqual(plan.masked_tombstone_count, 4)

                    res = prefetcher.reselect_local(
                        child_h.partition_id,
                        1,
                        exact_scores=hostile_scores,
                        top_k=4,
                        reader=reader,
                        request_id="diff-req",
                    )
                    self.assertEqual(res.tombstone_leaks, 0)
                    self.assertEqual(set(res.selected_block_ids) & tombstones, set())
                    self.assertEqual(res.selected_block_ids, (8, 9, 10, 4))
                    # 0 tombstoned blocks ever touched NVMe!
                    self.assertEqual(nvme_requested & tombstones, set())
                    # 0 tombstoned blocks ever entered SharedGPUPageCache!
                    for tb in tombstones:
                        self.assertFalse(cache.contains(child_h.partition_id, 1, tb))
            finally:
                reader.close()
        finally:
            store.close()

    def test_invalidate_partition_racing_inflight_bg_worker_never_resurrects_stale_pages(self) -> None:
        """Adversarial race test: calling `invalidate_partition(pid)` while a background
        prefetch worker is mid-read MUST NOT allow stale pages to resurrect in `SharedGPUPageCache`."""
        sched = build_lookahead_schedule((3, 7), lookahead_layers=3)
        cache = SharedGPUPageCache(max_bytes=1024 * 1024)
        entered_fetch = threading.Event()
        release_fetch = threading.Event()

        def _blocking_fetch(layer: int, block_ids: Sequence[int]) -> Dict[int, bytes]:
            entered_fetch.set()
            release_fetch.wait(timeout=2.0)
            return {int(b): b"STALE_PRE_INVALIDATION_PAGE" * 4 for b in block_ids}

        with AsyncLookaheadPrefetcher(sched, page_cache=cache, top_k=2, max_workers=2) as prefetcher:
            prefetcher.schedule_prefetch(
                self.pid_a,
                3,
                candidate_block_ids=[0, 1],
                fetch_fn=_blocking_fetch,
                request_id="race-req",
            )
            self.assertTrue(entered_fetch.wait(timeout=2.0), "Background worker did not start")

            # Partition is invalidated (e.g. tenant eviction or update_diff) WHILE fetch is running!
            prefetcher.invalidate_partition(self.pid_a)
            release_fetch.set()
            # Give background thread ample time to finish its post-fetch cache write attempt.
            time.sleep(0.05)

            # Stale pages MUST NOT have been resurrected into SharedGPUPageCache!
            self.assertFalse(
                cache.contains(self.pid_a, 3, 0),
                "RACE BUG: stale pre-invalidation page 0 resurrected into SharedGPUPageCache!",
            )
            self.assertFalse(
                cache.contains(self.pid_a, 3, 1),
                "RACE BUG: stale pre-invalidation page 1 resurrected into SharedGPUPageCache!",
            )

    def test_lookahead_patch_sha256_fail_closed_and_clean_thread_teardown(self) -> None:
        """Fail-closed SHA-256 verification + zero leaked worker threads after `close()`."""
        meta = {"format_version": "hkv_bw_lookahead_v1", "lookahead_layers": 3}
        tmap = {"layers.3.q_proj.weight": b"\x01\x02\x03\x04", "layers.7.q_proj.weight": b"\x05\x06\x07\x08"}
        digest = compute_lookahead_patch_sha256(meta, tmap)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, compute_lookahead_patch_sha256(meta, dict(reversed(list(tmap.items())))))

        class _FakeProj:
            def __init__(self, sha: str) -> None:
                self.patch_sha256 = sha

            def project_lookahead_q(self, target_layer: int, hs: Any, position_embeddings: Any = None) -> Any:
                return ("q", target_layer, hs)

        sched = build_lookahead_schedule((3, 7), lookahead_layers=3)
        # Mismatched SHA-256 MUST fail closed with PartitionTamperError!
        with self.assertRaises(PartitionTamperError):
            AsyncLookaheadPrefetcher(
                sched,
                top_k=4,
                lookahead_q_proj=_FakeProj("0" * 64),
                lookahead_patch_sha256=digest,
            )

        # Matching SHA-256 succeeds and spawns + tears down worker threads cleanly!
        before_threads = {
            t.ident for t in threading.enumerate() if t.name.startswith("hkv-mflash-prefetch")
        }
        with AsyncLookaheadPrefetcher(
            sched,
            top_k=4,
            max_workers=2,
            lookahead_q_proj=_FakeProj(digest),
            lookahead_patch_sha256=digest,
        ) as prefetcher:
            q_out, used_trained = prefetcher.project_lookahead_query(3, "hidden")
            self.assertTrue(used_trained)
            self.assertEqual(q_out, ("q", 3, "hidden"))
            prefetcher.schedule_prefetch(
                self.pid_a,
                3,
                candidate_block_ids=[0, 1],
                fetch_fn=lambda l, ids: {b: b"ok" * 8 for b in ids},
                request_id="teardown-req",
            )
            prefetcher.reselect_local(
                self.pid_a, 3, exact_scores={0: 2.0, 1: 1.0}, top_k=2, request_id="teardown-req"
            )
        self.assertTrue(prefetcher.closed)
        with self.assertRaises(RuntimeError):
            prefetcher.schedule_prefetch(self.pid_a, 3, candidate_block_ids=[0])

        # Verify 0 leaked `hkv-mflash-prefetch` threads after context exit!
        after_threads = {
            t.ident for t in threading.enumerate() if t.name.startswith("hkv-mflash-prefetch")
        }
        self.assertEqual(after_threads - before_threads, set(), "Leaked background prefetch threads!")

    def test_qwen4_engine_trigger_hook_handles_4d_lookahead_query_static_audit(self) -> None:
        """Static audit: `qwen4_hkv_cuda.py` MUST squeeze 4D `[B, H_idx, S, D_idx]` output
        from `LookaheadQueryProjBank.project_lookahead_q` to 3D `[H_idx, S, D_idx]` before
        passing `q_idx` into `_score_and_select_blocks` (otherwise bare `except Exception`
        would silently swallow a 4D einsum crash on L40S!)."""
        src = (_PROJECT_ROOT / "hkv_cuda_l4" / "qwen4_hkv_cuda.py").read_text(encoding="utf-8")
        idx_call = src.find("q_la, used_trained = prefetcher.project_lookahead_query(")
        self.assertGreater(idx_call, 0, "Could not locate project_lookahead_query call in qwen4_hkv_cuda.py")
        idx_score = src.find("cand_ids = engine._score_and_select_blocks(", idx_call)
        self.assertGreater(idx_score, idx_call, "Could not locate _score_and_select_blocks call")
        between = src[idx_call:idx_score]
        has_4d_squeeze = (
            ("ndim == 4" in between)
            or ("dim() == 4" in between)
            or ("squeeze_batch=True" in between)
        )
        self.assertTrue(
            has_4d_squeeze,
            "SILENT L40S BUG in qwen4_hkv_cuda.py: `project_lookahead_query` returns 4D "
            "`[B, H_idx, S, D_idx]` from LookaheadQueryProjBank, which crashes "
            "`_score_and_select_blocks` (expects 3D `[H_idx, S, D_idx]`) and is swallowed "
            "by `except Exception: continue`!\nSnippet:\n" + between,
        )

    def test_hygiene_attribution_zero_secrets_zero_disallowed_vendors(self) -> None:
        vendor_rx = re.compile(
            r"\b(" + "|".join(["anth" + "ropic", "clau" + "de", "son" + "net", "op" + "us", "hai" + "ku"]) + r")\b",
            re.IGNORECASE,
        )
        secret_rx = re.compile(
            r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY)"
        )
        for rel in ("hkv_cuda_l4/shared_page_cache.py", "hkv_cuda_l4/async_prefetch.py"):
            txt = (_PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("saladday1/Qwen4-35B-A3B-MFlashKV", txt, f"Missing MFlashKV attribution in {rel}")
            self.assertIn("Apache-2.0", txt, f"Missing Apache-2.0 attribution in {rel}")
            self.assertIn("MIT", txt, f"Missing MIT license header in {rel}")
            self.assertIsNone(vendor_rx.search(txt), f"Disallowed vendor mention in {rel}")
            self.assertIsNone(secret_rx.search(txt), f"Secret-like token in {rel}")


# ---------------------------------------------------------------------------
# 4. Optional Live PyTorch / Engine Integration Tests (Auto-Run on L40S)
# ---------------------------------------------------------------------------


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for live Qwen4HKVCudaEngine async prefetch tests")
class TestTorchEngineAsyncPrefetchIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_mflash_torch_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_toy_engine_decode_parity_with_async_prefetch_and_4d_lookahead_proj(self) -> None:
        """Live PyTorch test: `enable_async_prefetch=True` with a 4D lookahead projection
        achieves 100% bit-exact decode parity with baseline `enable_async_prefetch=False`
        and genuinely triggers lookahead prefetches (`plans_scheduled > 0`, `tombstone_leaks == 0`)."""
        from hkv_cuda_l4 import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        torch.manual_seed(2026)
        model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
        tok = ToyByteTokenizer()
        secret = b"toy-torch-async-parity-secret"
        files = [
            ("src/auth.py", "MIN_TRUST_SCORE = 95\nif score >= 95: return 'ALLOW'\n" * 16),
            ("Cargo.lock", "name = 'ml-kem-768'\nversion = '0.2.1'\n" * 16),
        ]
        q_ids = torch.tensor([tok.encode("Verify MIN_TRUST_SCORE and Cargo.lock.")], dtype=torch.long)

        # Baseline (async prefetch OFF)
        cfg_base = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=secret,
            use_direct_io=False,
            enable_async_prefetch=False,
            indexer_topk_blocks=8,
            hot_pinned_max_blocks=2,
            decode_refresh_interval=1,
        )
        eng_base = Qwen4HKVCudaEngine(cfg_base, prefill_chunk_size=64)
        try:
            handle = eng_base.prefill_files(model, tok, files, "t-torch", "r-torch", "c0")
            res_base = eng_base.generate(model, handle, q_ids, max_new_tokens=4, decode_refresh_interval=1)
        finally:
            eng_base.detach_hooks(model)
            eng_base.close()

        # 4D lookahead projection matching `LookaheadQueryProjBank.project_lookahead_q` shape [B, H_idx, S, D_idx]
        class _Dummy4DLookaheadProj:
            def __init__(self) -> None:
                self.patch_sha256 = "a" * 64

            def project_lookahead_q(self, target_layer: int, hidden_states: Any, position_embeddings: Any = None) -> Any:
                bsz, seq_len, _ = hidden_states.shape
                return torch.ones(
                    (bsz, cfg_base.indexer_n_heads, seq_len, cfg_base.indexer_head_dim),
                    device=hidden_states.device,
                    dtype=torch.float32,
                ) * 0.1

        cfg_async = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=secret,
            use_direct_io=False,
            enable_async_prefetch=True,
            prefetch_lookahead_layers=3,
            prefetch_candidate_multiplier=1.5,
            shared_page_cache_mb=8,
            strict_reselect_sync_fallback=True,
            lookahead_patch_sha256="a" * 64,
            indexer_topk_blocks=8,
            hot_pinned_max_blocks=2,
            decode_refresh_interval=1,
        )
        eng_async = Qwen4HKVCudaEngine(
            cfg_async,
            prefill_chunk_size=64,
            lookahead_q_proj=_Dummy4DLookaheadProj(),
        )
        try:
            res_async = eng_async.generate(model, handle, q_ids, max_new_tokens=4, decode_refresh_interval=1)
            self.assertEqual(res_async.generated_ids, res_base.generated_ids)
            tel = eng_async.prefetch_telemetry()
            self.assertIsNotNone(tel)
            assert tel is not None
            self.assertGreater(tel.plans_scheduled, 0, "4D LookaheadQueryProjBank failed to schedule prefetches!")
            self.assertEqual(tel.tombstone_leaks, 0)
        finally:
            eng_async.detach_hooks(model)
            eng_async.close()


class TestAdaptiveTailMassWidening(unittest.TestCase):
    """Zero-retraining adaptive tail-mass top-K widening (64 -> 128 -> 256 -> 512)."""

    def test_sparse_stops_early_and_diffuse_widens_cleanly(self) -> None:
        from hkv_cuda_l4 import select_adaptive_topk_with_tombstone_mask

        ladder = (64, 128, 256, 512)
        # 1. Sparse query: 12 sharp needle blocks dominate >99% softmax mass -> stops at k=64.
        sparse_scores = [0.0] * 600
        for b in range(12):
            sparse_scores[b] = 10.0
        ids_s, chosen_s, mass_s, masked_s = select_adaptive_topk_with_tombstone_mask(
            sparse_scores, ladder=ladder, mass_threshold=0.95
        )
        self.assertEqual(chosen_s, 64)
        self.assertEqual(len(ids_s), 64)
        self.assertGreaterEqual(mass_s, 0.95)
        self.assertEqual(masked_s, 0)

        # 2. Diffuse uniform query across 600 blocks -> widens all the way to k=512.
        diffuse_scores = [1.0] * 600
        ids_d, chosen_d, mass_d, _ = select_adaptive_topk_with_tombstone_mask(
            diffuse_scores, ladder=ladder, mass_threshold=0.95
        )
        self.assertEqual(chosen_d, 512)
        self.assertEqual(len(ids_d), 512)
        self.assertAlmostEqual(mass_d, 512.0 / 600.0, places=5)

    def test_tombstones_masked_before_softmax_mass_and_reselect_integration(self) -> None:
        from hkv_cuda_l4 import (
            AsyncLookaheadPrefetcher,
            HKVCudaL4Config,
            build_lookahead_schedule,
            select_adaptive_topk_with_tombstone_mask,
        )

        # Hostile tombstoned blocks have +1000.0 raw score; MUST be masked to -inf BEFORE softmax
        # so they neither leak nor falsely trick captured_mass into stopping at rung 4!
        scores = [1.0] * 32
        tombstones = {0, 1, 2, 3}
        for tb in tombstones:
            scores[tb] = 1000.0
        ids, chosen_k, mass, masked = select_adaptive_topk_with_tombstone_mask(
            scores, ladder=(4, 8, 16, 28), mass_threshold=0.90, tombstoned_blocks=tombstones
        )
        self.assertEqual(masked, 4)
        self.assertEqual(set(ids) & tombstones, set())
        self.assertEqual(chosen_k, 28)
        self.assertGreaterEqual(mass, 0.99)

        # Config defaults off (100% backwards-compatible) and validates opt-in values.
        cfg_default = HKVCudaL4Config.for_qwen4_35b()
        self.assertEqual(cfg_default.adaptive_topk_ladder, ())
        self.assertEqual(cfg_default.adaptive_tail_mass_threshold, 0.0)
        cfg_opt = HKVCudaL4Config.for_qwen4_35b(
            adaptive_topk_ladder=(64, 128, 256, 512),
            adaptive_tail_mass_threshold=0.95,
        )
        self.assertEqual(cfg_opt.to_public_dict()["adaptive_topk_ladder"], [64, 128, 256, 512])
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_qwen4_35b(adaptive_topk_ladder=(128, 64))
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_qwen4_35b(adaptive_tail_mass_threshold=1.5)

        # End-to-end reselect_local with adaptive widening + fail-closed sync fallback.
        sched = build_lookahead_schedule((3, 7), lookahead_layers=3)
        fetched_calls: List[List[int]] = []

        def _fetch(layer: int, block_ids: Sequence[int]) -> Dict[int, bytes]:
            fetched_calls.append(list(block_ids))
            return {int(b): f"page-{layer}-{b}".encode("utf-8") for b in block_ids}

        with AsyncLookaheadPrefetcher(sched, top_k=4, strict_reselect_sync_fallback=True) as pf:
            pf.schedule_prefetch("p-adapt", 3, candidate_block_ids=[4, 5, 6, 7], fetch_fn=_fetch)
            res = pf.reselect_local(
                "p-adapt",
                3,
                exact_scores=scores,
                adaptive_topk_ladder=(4, 8, 16, 28),
                adaptive_tail_mass_threshold=0.90,
                tombstoned_blocks=tombstones,
                fetch_fn=_fetch,
            )
            self.assertEqual(res.adaptive_chosen_k, 28)
            self.assertEqual(len(res.selected_block_ids), 28)
            self.assertEqual(res.tombstone_leaks, 0)
            self.assertTrue(res.exact_topk_parity)
            self.assertEqual(res.sync_fallback_blocks, 24)


if __name__ == "__main__":
    unittest.main()
