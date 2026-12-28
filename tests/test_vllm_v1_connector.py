#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Blind adversarial verification suite for `hkv_cuda_l4.vllm_v1_connector`
# (vLLM v1 KVConnectorBase_V1 adapter over HMAC-isolated NVMe L4 partitions).
# Portions testing vLLM v1 KVConnectorBase_V1 lifecycle contracts derive from
# HorizonKV (HKV): Copyright (c) 2026 Ash Hart (MIT License).
"""Adversarial verification suite for `hkv_cuda_l4/vllm_v1_connector.py`.

Covers all 7 verification invariants (pure-stdlib on macOS/Linux + optional
PyTorch tensor tests guarded by `@unittest.skipUnless(TORCH_AVAILABLE)`):
  1. Pure-stdlib import purity (zero `torch`, `vllm`, or `numpy` on import)
  2. Full vLLM v1 Scheduler + Worker lifecycle, atomic `registry.json`
     persistence, and reader-pin eviction & TTL safety
  3. 16-way concurrent multi-tenant continuous batching (`sparse_demand`) with
     1-read `hot_state.bin` (`nvme_reads_count == 1`), zero cross-tenant bleed,
     exact block isolation, and `max_batch_concurrency == 16`
  4. Incremental `update_diff()` tombstone safety inside a mixed parent+child
     batch (`invalid_block_mask`, `-inf` bias, `tombstone_leaks == 0`, parent
     bitwise immutable and readable concurrently)
  5. Fail-closed `indexer_patch_sha256` version isolation (scheduler match,
     worker load, and diff lineage) + 1-byte `hot_state.bin` tamper containment
     (1 compromised request fails closed while 15 healthy siblings succeed)
  6. `paged_restore` prefix-immutability contract (`[0, num_computed_tokens)`
     bitwise untouched across aligned & unaligned block boundaries, only
     `[num_computed_tokens, num_computed_tokens + num_external_tokens)` written)
  7. ZDR-safe telemetry cleanliness (zero secrets, tenant IDs, or paths)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    BatchRequestStatus,
    HKVConnectorMetadata,
    HKVCudaL4Config,
    HKVLayerLoadResult,
    HKVRequestLoadSpec,
    HKVSessionKey,
    HKVSessionRegistry,
    HKVvLLMConnector,
    HKVvLLMConnectorConfig,
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    NVMeL4BlockStore,
    PagedKVBuffer,
    PartitionTamperError,
    compute_session_key,
    pack_hot_state_bundle,
    sign_kv_transfer_params,
)

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - pure-stdlib macOS host
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _make_temp_dir(prefix: str) -> str:
    base = os.environ.get("HKV_TEST_NVME_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
        return tempfile.mkdtemp(prefix=prefix, dir=base)
    return tempfile.mkdtemp(prefix=prefix)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _make_deterministic_blocks(
    cfg: HKVCudaL4Config,
    *,
    tag: int,
    layer_idx: int,
    num_blocks: int,
    block_offset: int = 0,
) -> Tuple[bytes, bytes, bytes]:
    """Build deterministic raw `(kv_bytes, idx_bytes, scl_bytes)` with unique per-block bytes."""
    kv_parts: List[bytes] = []
    idx_parts: List[bytes] = []
    scl_parts: List[bytes] = []

    half_kv = cfg.kv_half_raw_bytes
    kv_pad = cfg.kv_block_bytes - cfg.kv_raw_block_bytes
    g, b_sz, d = cfg.num_kv_heads, cfg.block_size, cfg.head_dim

    for local_b in range(num_blocks):
        gb = block_offset + local_b
        # Distinct per-(tag, layer, global_block, head, tok) payload for exact isolation checks.
        k_buf = bytearray(half_kv)
        v_buf = bytearray(half_kv)
        for hi in range(g):
            for t in range(b_sz):
                k_val = (tag * 31 + layer_idx * 17 + gb * 7 + hi * 5 + t * 3 + 1) % 251 + 1
                v_val = (tag * 43 + layer_idx * 19 + gb * 11 + hi * 13 + t * 2 + 2) % 251 + 1
                row_off = (hi * b_sz + t) * d
                k_buf[row_off : row_off + d] = bytes([k_val]) * d
                v_buf[row_off : row_off + d] = bytes([v_val]) * d
        kv_parts.append(bytes(k_buf) + bytes(v_buf) + (b"\x00" * kv_pad))

        idx_val = (tag * 29 + layer_idx * 13 + gb * 3 + 5) % 127
        idx_parts.append(bytes([idx_val]) * cfg.idx_block_bytes)

        scl_buf = bytearray(cfg.scl_block_bytes)
        for hi in range(g):
            for t in range(b_sz):
                off = (hi * b_sz + t) * 2
                ks = 0.25 + 0.01 * ((tag + gb + hi + t) % 16)
                vs = 0.50 + 0.01 * ((tag + gb + hi + t) % 16)
                struct.pack_into("<e", scl_buf, off, ks)
                struct.pack_into("<e", scl_buf, cfg.scl_kv_half_bytes + off, vs)
        struct.pack_into("<e", scl_buf, cfg.scl_idx_scale_offset, 0.125)
        struct.pack_into("<e", scl_buf, cfg.scl_salience_offset, 1.0)
        struct.pack_into("<I", scl_buf, cfg.scl_flags_offset, 0)
        scl_parts.append(bytes(scl_buf))

    return b"".join(kv_parts), b"".join(idx_parts), b"".join(scl_parts)


def _seed_partition_with_hot_state(
    store: NVMeL4BlockStore,
    cfg: HKVCudaL4Config,
    *,
    tenant_id: str,
    repo_id: str,
    commit_sha: str,
    tag: int,
    num_blocks: int = 8,
    pinned_block_ids: Sequence[int] = (0, 1),
    file_block_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    indexer_patch_sha256: str = "base",
) -> Tuple[object, Dict[int, Tuple[bytes, bytes, bytes]]]:
    """Create and seal a real NVMe L4 partition with `hot_state.bin` packed."""
    writer = store.begin_write(tenant_id, repo_id, commit_sha)
    per_layer_raw: Dict[int, Tuple[bytes, bytes, bytes]] = {}
    layer_hot_payloads: Dict[int, Tuple[bytes, bytes, bytes, bytes]] = {}

    hot_ids = [int(b) for b in pinned_block_ids if 0 <= int(b) < num_blocks]
    tail_ids = [b for b in range(max(0, num_blocks - 2), num_blocks) if b not in hot_ids]

    for li in range(cfg.num_full_attn_layers):
        kv_b, idx_b, scl_b = _make_deterministic_blocks(
            cfg, tag=tag, layer_idx=li, num_blocks=num_blocks
        )
        per_layer_raw[li] = (kv_b, idx_b, scl_b)
        writer.append_blocks_raw(li, num_blocks, kv_b, idx_b, scl_b)

        h_kv = b"".join(
            kv_b[b * cfg.kv_block_bytes : (b + 1) * cfg.kv_block_bytes] for b in hot_ids
        )
        h_scl = b"".join(
            scl_b[b * cfg.scl_block_bytes : (b + 1) * cfg.scl_block_bytes] for b in hot_ids
        )
        t_kv = b"".join(
            kv_b[b * cfg.kv_block_bytes : (b + 1) * cfg.kv_block_bytes] for b in tail_ids
        )
        t_scl = b"".join(
            scl_b[b * cfg.scl_block_bytes : (b + 1) * cfg.scl_block_bytes] for b in tail_ids
        )
        layer_hot_payloads[li] = (h_kv, h_scl, t_kv, t_scl)

    blob, sha256_hex = pack_hot_state_bundle(
        num_layers=cfg.num_full_attn_layers,
        hot_block_ids=hot_ids,
        tail_block_ids=tail_ids,
        kv_block_bytes=cfg.kv_block_bytes,
        scl_block_bytes=cfg.scl_block_bytes,
        layer_payloads=layer_hot_payloads,
    )
    writer.write_hot_state_bundle(blob, sha256_hex)

    handle = writer.seal(
        file_block_ranges=file_block_ranges or {"main.py": (0, num_blocks)},
        pinned_block_ids=list(hot_ids),
        file_metadata={
            "__hkv_vllm__": {
                "indexer_patch_sha256": indexer_patch_sha256,
                "logical_commit_sha": commit_sha,
            }
        },
    )
    return handle, per_layer_raw


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Import Purity & vLLM v1 Protocol Surface
# ---------------------------------------------------------------------------


class TestImportPurityAndVLLMProtocol(unittest.TestCase):
    def test_fresh_subprocess_import_purity(self) -> None:
        """Importing `hkv_cuda_l4` + `HKVvLLMConnector` + `HKVSessionRegistry` NEVER loads torch/vllm."""
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(_PROJECT_ROOT)!r})\n"
            "import hkv_cuda_l4\n"
            "from hkv_cuda_l4 import (\n"
            "    HKVvLLMConnector,\n"
            "    HKVSessionRegistry,\n"
            "    HKVvLLMConnectorConfig,\n"
            "    HKVConnectorMetadata,\n"
            "    BatchRequestStatus,\n"
            "    PagedKVBuffer,\n"
            "    KVConnectorBase_V1,\n"
            "    KVConnectorRole,\n"
            "    compute_session_key,\n"
            ")\n"
            "forbidden = [m for m in ('torch', 'vllm', 'numpy') if m in sys.modules]\n"
            "assert not forbidden, f'Forbidden eager imports: {forbidden}'\n"
            "assert issubclass(HKVvLLMConnector, KVConnectorBase_V1)\n"
            "print('IMPORT_PURITY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-IB", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Import purity subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("IMPORT_PURITY_OK", proc.stdout)

    def test_vllm_config_extraction_and_secret_redaction(self) -> None:
        tmp_dir = _make_temp_dir("hkv_vllm_cfg_")
        secret = b"super-secret-hmac-key-never-log-me"
        try:
            mock_vllm_cfg = SimpleNamespace(
                model_config=SimpleNamespace(
                    model="gr0010/Qwen4-35B-A3B-TableFree",
                    dtype="bf16",
                    hf_config=SimpleNamespace(num_key_value_heads=2, head_dim=64),
                ),
                cache_config=SimpleNamespace(block_size=16),
                parallel_config=SimpleNamespace(tensor_parallel_rank=1, pipeline_parallel_rank=0),
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={
                        "nvme_root": tmp_dir,
                        "hmac_secret": secret.decode("utf-8"),
                        "num_full_attn_layers": 2,
                        "indexer_patch_sha256": "sha_qsa_v1",
                        "mode": "sparse_demand",
                        "use_direct_io": False,
                    }
                ),
            )
            conn = HKVvLLMConnector(mock_vllm_cfg, role=KVConnectorRole.SCHEDULER)
            try:
                self.assertIsInstance(conn, KVConnectorBase_V1)
                self.assertEqual(conn.role, KVConnectorRole.SCHEDULER)
                self.assertEqual(conn.config.model_id, "gr0010/Qwen4-35B-A3B-TableFree")
                self.assertEqual(conn.config.dtype, "bfloat16")
                self.assertEqual(conn.config.tp_rank, 1)
                self.assertEqual(conn.config.pp_rank, 0)
                self.assertEqual(conn.config.vllm_block_size, 16)
                self.assertEqual(conn.config.indexer_patch_sha256, "sha_qsa_v1")
                self.assertNotIn(secret.decode("utf-8"), repr(conn.config))
                self.assertNotIn(secret.decode("utf-8"), repr(conn.registry))
            finally:
                conn.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. Full Scheduler + Worker Lifecycle, Atomic Persistence & Pin Eviction
# ---------------------------------------------------------------------------


class TestLifecycleRegistryAndPinEviction(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_vllm_life_")
        self.secret = b"lifecycle-hmac-secret-0123456789abcdef"
        self.hkv_cfg = HKVCudaL4Config.for_toy(
            hmac_secret=self.secret,
            nvme_root=self.tmp_dir,
            num_full_attn_layers=2,
            use_direct_io=False,
        )
        self.conn_cfg = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="sparse_demand",
            indexer_patch_sha256="sha_v1",
            model_id="toy-qwen4",
            dtype="bfloat16",
            tp_rank=0,
            pp_rank=0,
            vllm_block_size=8,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_full_save_persist_match_load_finish_lifecycle(self) -> None:
        sched = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.SCHEDULER)
        worker = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            # --- Save phase via scheduler -> worker ---
            sched.schedule_save(
                "req-save-1",
                tenant_id="tenant-alpha",
                repo_id="repo-core",
                commit_sha="commit-001",
                num_tokens=24,
                file_block_ranges={"a.py": (0, 3), "b.py": (3, 6)},
                pinned_block_ids=[0, 3],
            )
            save_meta = sched.build_connector_meta(None)
            self.assertIsInstance(save_meta, KVConnectorMetadata)
            self.assertIn("req-save-1", save_meta.requests_to_save)

            worker.bind_connector_metadata(save_meta)
            expected_raw: Dict[int, Tuple[bytes, bytes, bytes]] = {}
            for li in range(self.hkv_cfg.num_full_attn_layers):
                kv_b, idx_b, scl_b = _make_deterministic_blocks(
                    self.hkv_cfg, tag=7, layer_idx=li, num_blocks=6
                )
                expected_raw[li] = (kv_b, idx_b, scl_b)
                worker.save_kv_layer(
                    f"model.layers.{li}.self_attn",
                    {
                        "kv_bytes": kv_b,
                        "idx_bytes": idx_b,
                        "scl_bytes": scl_b,
                        "num_blocks": 6,
                    },
                    request_id="req-save-1",
                )
            save_summary = worker.wait_for_save()
            worker.clear_connector_metadata()

            self.assertEqual(save_summary["sessions_saved"], 1)
            self.assertTrue(save_summary["sessions"]["req-save-1"]["has_hot_state"])
            self.assertEqual(worker.telemetry_snapshot().sessions_saved, 1)

            # Verify atomic registry.json persisted cleanly on disk & survives fresh reload.
            reg_path = Path(self.tmp_dir) / "registry.json"
            self.assertTrue(reg_path.is_file())
            reg_json = json.loads(reg_path.read_text(encoding="utf-8"))
            self.assertEqual(reg_json["format_version"], 1)
            self.assertEqual(len(reg_json["sessions"]), 1)

            fresh_reg = HKVSessionRegistry(self.tmp_dir, self.secret)
            reloaded = fresh_reg.lookup(
                tenant_id="tenant-alpha",
                repo_id="repo-core",
                commit_sha="commit-001",
                indexer_patch_sha256="sha_v1",
                model_id="toy-qwen4",
                dtype="bfloat16",
                tp_rank=0,
                pp_rank=0,
            )
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(reloaded.total_blocks, 6)
            self.assertTrue(reloaded.has_hot_state)

            # --- Load phase via scheduler -> worker ---
            req = SimpleNamespace(
                request_id="req-load-1",
                num_prompt_tokens=32,
                kv_transfer_params=sign_kv_transfer_params(
                    sched.hkv_config.hmac_secret,
                    tenant_id="tenant-alpha",
                    repo_id="repo-core",
                    commit_sha="commit-001",
                    indexer_patch_sha256="sha_v1",
                ),
            )
            matched, load_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=4)
            self.assertFalse(load_async)
            self.assertEqual(matched, 20)  # 24 cached - 4 computed

            sched.update_state_after_alloc(req, blocks=[0, 1, 2], num_external_tokens=matched)
            load_meta = sched.build_connector_meta(None)
            self.assertEqual(load_meta.batch_size, 1)
            self.assertIn("req-load-1", load_meta.requests_to_load)

            worker.bind_connector_metadata(load_meta)
            load_summary = worker.start_load_kv(None)
            self.assertEqual(load_summary["batch_size"], 1)
            self.assertEqual(load_summary["requests_ok"], 1)
            self.assertEqual(load_summary["requests_refused"], 0)

            for li in range(self.hkv_cfg.num_full_attn_layers):
                res = worker.wait_for_layer_load(f"model.layers.{li}.self_attn", request_id="req-load-1")
                self.assertIsInstance(res, HKVLayerLoadResult)
                self.assertTrue(res.is_ok)
                self.assertEqual(res.status, BatchRequestStatus.OK)
                self.assertIsNotNone(res.hot_state)
                if li == 0:
                    self.assertEqual(res.stats["nvme_reads_count"], 1)
                got_kv, got_scl = res.gather_live_blocks_raw([0, 2, 5], strict=True)
                exp_kv, _, exp_scl = expected_raw[li]
                for idx, bid in enumerate((0, 2, 5)):
                    self.assertEqual(
                        got_kv[idx * self.hkv_cfg.kv_block_bytes : (idx + 1) * self.hkv_cfg.kv_block_bytes],
                        exp_kv[bid * self.hkv_cfg.kv_block_bytes : (bid + 1) * self.hkv_cfg.kv_block_bytes],
                    )
                    self.assertEqual(
                        got_scl[idx * self.hkv_cfg.scl_block_bytes : (idx + 1) * self.hkv_cfg.scl_block_bytes],
                        exp_scl[bid * self.hkv_cfg.scl_block_bytes : (bid + 1) * self.hkv_cfg.scl_block_bytes],
                    )

            self.assertEqual(worker.telemetry_snapshot().active_readers, 1)
            self.assertEqual(worker.telemetry_snapshot().active_pinned_sessions, 1)

            # Finish request -> unpins & closes reader FDs cleanly
            delay_free, params = worker.request_finished(req, block_ids=[0, 1, 2])
            self.assertFalse(delay_free)
            self.assertIsNone(params)
            self.assertEqual(worker.telemetry_snapshot().active_readers, 0)
            self.assertEqual(worker.telemetry_snapshot().active_pinned_sessions, 0)
            self.assertFalse(worker.registry.is_pinned(reloaded.session_key))
        finally:
            sched.close()
            worker.close()

    def test_reader_pin_eviction_and_ttl_protection(self) -> None:
        cfg_ttl = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="sparse_demand",
            indexer_patch_sha256="sha_v1",
            model_id="toy-qwen4",
            dtype="bfloat16",
            session_ttl_s=0.05,
        )
        conn = HKVvLLMConnector(cfg_ttl, role=KVConnectorRole.WORKER)
        try:
            handle, _ = _seed_partition_with_hot_state(
                conn.store,
                self.hkv_cfg,
                tenant_id="tenant-pin",
                repo_id="repo-pin",
                commit_sha="c-pin",
                tag=3,
                num_blocks=4,
                indexer_patch_sha256="sha_v1",
            )
            entry = conn.register_partition(handle, ttl_s=0.05)
            pdir = Path(entry.partition_dir)
            self.assertTrue(pdir.is_dir())

            req = SimpleNamespace(
                request_id="req-pin-1",
                num_prompt_tokens=32,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="tenant-pin",
                    repo_id="repo-pin",
                    commit_sha="c-pin",
                    indexer_patch_sha256="sha_v1",
                ),
            )
            matched, _ = conn.get_num_new_matched_tokens(req, 0)
            self.assertEqual(matched, 16)
            conn.update_state_after_alloc(req, blocks=[0, 1], num_external_tokens=matched)
            meta = conn.build_connector_meta(None)
            conn.bind_connector_metadata(meta)
            conn.start_load_kv(None)

            # While pinned in-flight: neither manual eviction nor TTL eviction may delete it!
            self.assertTrue(conn.registry.is_pinned(entry.session_key))
            self.assertEqual(conn.registry.pin_count(entry.session_key), 1)
            self.assertFalse(conn.registry.evict_session(entry.session_key))
            self.assertTrue(pdir.is_dir())

            time.sleep(0.08)  # past 50ms TTL
            evicted_while_pinned = conn.registry.evict_expired()
            self.assertEqual(evicted_while_pinned, [])
            self.assertTrue(pdir.is_dir())
            self.assertTrue((pdir / "manifest.json").is_file())

            # Deferred eviction unlists registry entry while preserving disk files until unpin!
            self.assertTrue(conn.registry.evict_session(entry.session_key, defer_if_pinned=True))
            self.assertTrue(pdir.is_dir(), "Pinned partition dir MUST survive until request finishes")

            # Reader can still read cleanly while pinned!
            res = conn.wait_for_layer_load("L0", request_id="req-pin-1")
            self.assertTrue(res.is_ok)
            kv_raw, _ = res.gather_live_blocks_raw([0, 1])
            self.assertEqual(len(kv_raw), 2 * self.hkv_cfg.kv_block_bytes)

            # Releasing the in-flight request triggers unpin -> deferred directory reap!
            conn.request_finished(req, block_ids=[0, 1])
            self.assertEqual(conn.registry.pin_count(str(pdir)), 0)
            self.assertFalse(pdir.exists(), "Deferred partition dir should be reaped on final unpin")

            # Now test clean unpinned eviction directly (non-deferred).
            handle2, _ = _seed_partition_with_hot_state(
                conn.store,
                self.hkv_cfg,
                tenant_id="tenant-pin",
                repo_id="repo-pin",
                commit_sha="c-unpinned",
                tag=4,
                num_blocks=4,
                indexer_patch_sha256="sha_v1",
            )
            entry2 = conn.register_partition(handle2, ttl_s=60.0)
            pdir2 = Path(entry2.partition_dir)
            self.assertFalse(conn.registry.is_pinned(entry2.session_key))
            self.assertTrue(conn.registry.evict_session(entry2.session_key))
            self.assertFalse(pdir2.exists())
            self.assertIsNone(conn.registry.lookup_by_key(entry2.session_key))
        finally:
            conn.close()

    def test_reloaded_request_not_dropped_from_wait_for_layer_load(self) -> None:
        """Reloading an already-loaded request in a multi-request step must NOT drop it."""
        conn = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            for cid, tag in (("c-a", 11), ("c-b", 12)):
                h, _ = _seed_partition_with_hot_state(
                    conn.store,
                    self.hkv_cfg,
                    tenant_id="t-reload",
                    repo_id="r-reload",
                    commit_sha=cid,
                    tag=tag,
                    num_blocks=4,
                    indexer_patch_sha256="sha_v1",
                )
                conn.register_partition(h)

            req_a = SimpleNamespace(
                request_id="req-a",
                num_prompt_tokens=32,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="t-reload",
                    repo_id="r-reload",
                    commit_sha="c-a",
                    indexer_patch_sha256="sha_v1",
                ),
            )
            req_b = SimpleNamespace(
                request_id="req-b",
                num_prompt_tokens=32,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="t-reload",
                    repo_id="r-reload",
                    commit_sha="c-b",
                    indexer_patch_sha256="sha_v1",
                ),
            )

            # Step 1: load req-a
            m_a, _ = conn.get_num_new_matched_tokens(req_a, 0)
            conn.update_state_after_alloc(req_a, [0, 1], m_a)
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            conn.start_load_kv(None)

            # Step 2: reload req-a alongside req-b (without calling request_finished on req-a first)
            m_a2, _ = conn.get_num_new_matched_tokens(req_a, 0)
            m_b, _ = conn.get_num_new_matched_tokens(req_b, 0)
            conn.update_state_after_alloc(req_a, [0, 1], m_a2)
            conn.update_state_after_alloc(req_b, [2, 3], m_b)
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            summary = conn.start_load_kv(None)
            self.assertEqual(summary["batch_size"], 2)
            self.assertEqual(summary["requests_ok"], 2)

            layer_results = conn.wait_for_layer_load("L0")
            self.assertIsInstance(layer_results, dict)
            self.assertEqual(
                set(layer_results.keys()),
                {"req-a", "req-b"},
                msg="Reloaded request req-a was silently dropped from wait_for_layer_load()",
            )
            conn.request_finished(req_a, [0, 1])
            conn.request_finished(req_b, [2, 3])
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 3. 16-Way Concurrent Multi-Tenant Continuous Batching (`sparse_demand`)
# ---------------------------------------------------------------------------


class TestConcurrent16WayMultiTenantBatching(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_vllm_16way_")
        self.secret = b"16way-multitenant-hmac-secret-9876543210"
        self.hkv_cfg = HKVCudaL4Config.for_toy(
            hmac_secret=self.secret,
            nvme_root=self.tmp_dir,
            num_full_attn_layers=2,
            use_direct_io=False,
        )
        self.conn_cfg = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="sparse_demand",
            indexer_patch_sha256="sha_prod_v1",
            model_id="gr0010/Qwen4-35B-A3B-TableFree",
            dtype="bfloat16",
            max_batch_io_workers=16,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_16way_4tenant_sparse_demand_continuous_batch(self) -> None:
        conn = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            tenant_raw: Dict[str, Dict[int, Tuple[bytes, bytes, bytes]]] = {}
            tenants = [f"tenant-{t}" for t in range(4)]

            for t_idx, tid in enumerate(tenants):
                handle, raw_map = _seed_partition_with_hot_state(
                    conn.store,
                    self.hkv_cfg,
                    tenant_id=tid,
                    repo_id=f"repo-{t_idx}",
                    commit_sha=f"commit-{t_idx}",
                    tag=100 + t_idx * 17,
                    num_blocks=8,
                    pinned_block_ids=(0, 3),
                    indexer_patch_sha256="sha_prod_v1",
                )
                tenant_raw[tid] = raw_map
                conn.register_partition(handle)

            # Schedule 16 concurrent requests (4 per tenant) in a single vLLM step
            requests = []
            req_to_tenant: Dict[str, str] = {}
            for i in range(16):
                t_idx = i % 4
                tid = tenants[t_idx]
                rid = f"batch16-req-{i:02d}"
                req = SimpleNamespace(
                    request_id=rid,
                    num_prompt_tokens=64,
                    kv_transfer_params=sign_kv_transfer_params(
                        conn.hkv_config.hmac_secret,
                        tenant_id=tid,
                        repo_id=f"repo-{t_idx}",
                        commit_sha=f"commit-{t_idx}",
                        indexer_patch_sha256="sha_prod_v1",
                    ),
                )
                requests.append(req)
                req_to_tenant[rid] = tid
                matched, load_async = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
                self.assertFalse(load_async)
                self.assertEqual(matched, 32)  # 8 blocks * 4 tokens
                conn.update_state_after_alloc(req, blocks=[i * 2, i * 2 + 1], num_external_tokens=matched)

            meta = conn.build_connector_meta(None)
            self.assertEqual(meta.batch_size, 16)
            conn.bind_connector_metadata(meta)

            load_summary = conn.start_load_kv(None)
            self.assertEqual(load_summary["batch_size"], 16)
            self.assertEqual(load_summary["requests_ok"], 16)
            self.assertEqual(load_summary["requests_refused"], 0)

            tel = conn.telemetry_snapshot()
            self.assertEqual(tel.max_batch_concurrency, 16)
            self.assertEqual(tel.batch_requests_total, 16)
            self.assertEqual(tel.hot_state_1read_hits, 16)
            self.assertEqual(tel.tombstone_leaks, 0)
            self.assertEqual(tel.tamper_refusals, 0)
            self.assertEqual(tel.cache_hits, 16)
            self.assertEqual(tel.cache_misses, 0)
            self.assertEqual(tel.active_readers, 16)
            self.assertEqual(tel.active_pinned_sessions, 16)
            self.assertGreater(tel.nvme_bytes_read, 0)

            # Verify ZDR-safe telemetry contains zero tenant IDs, secrets, or paths.
            tel_json = json.dumps(tel.to_dict())
            for tid in tenants:
                self.assertNotIn(tid, tel_json)
            self.assertNotIn(self.secret.decode("utf-8"), tel_json)
            self.assertNotIn(self.tmp_dir, tel_json)

            # Verify 1-read hot_state.bin cold open & 0 cross-tenant bleeds across all layers!
            for li in range(self.hkv_cfg.num_full_attn_layers):
                batch_layer = conn.wait_for_layer_load(f"L{li}")
                self.assertIsInstance(batch_layer, dict)
                self.assertEqual(len(batch_layer), 16)
                for rid, res in batch_layer.items():
                    tid = req_to_tenant[rid]
                    self.assertTrue(res.is_ok)
                    self.assertEqual(res.tenant_id, tid)
                    self.assertIsNotNone(res.hot_state)
                    self.assertIsNotNone(res.layer_hot_payload)
                    # Before any demand gather, cold open must be strictly 1 NVMe read (hot_state.bin)!
                    if li == 0:
                        self.assertEqual(res.stats["nvme_reads_count"], 1)
                        assert res.reader is not None
                        self.assertEqual(res.reader.telemetry_snapshot().nvme_reads_count, 1)

            # Demand-gather blocks across all 16 requests and assert exact per-tenant isolation.
            for li in range(self.hkv_cfg.num_full_attn_layers):
                batch_layer = conn.wait_for_layer_load(f"L{li}")
                for rid, res in batch_layer.items():
                    tid = req_to_tenant[rid]
                    got_kv, got_scl = res.gather_live_blocks_raw([0, 3, 7], strict=True)
                    exp_kv, _, exp_scl = tenant_raw[tid][li]
                    expected_slice_kv = b"".join(
                        exp_kv[b * self.hkv_cfg.kv_block_bytes : (b + 1) * self.hkv_cfg.kv_block_bytes]
                        for b in (0, 3, 7)
                    )
                    expected_slice_scl = b"".join(
                        exp_scl[b * self.hkv_cfg.scl_block_bytes : (b + 1) * self.hkv_cfg.scl_block_bytes]
                        for b in (0, 3, 7)
                    )
                    self.assertEqual(got_kv, expected_slice_kv)
                    self.assertEqual(got_scl, expected_slice_scl)
                    # Confirm strictly disjoint from every other tenant!
                    for other_tid in tenants:
                        if other_tid == tid:
                            continue
                        other_kv = tenant_raw[other_tid][li][0][: self.hkv_cfg.kv_block_bytes]
                        self.assertNotEqual(got_kv[: self.hkv_cfg.kv_block_bytes], other_kv)

            # Cleanly finish all 16 requests.
            for req in requests:
                conn.request_finished(req, block_ids=[])
            tel_end = conn.telemetry_snapshot()
            self.assertEqual(tel_end.active_readers, 0)
            self.assertEqual(tel_end.active_pinned_sessions, 0)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 4. Incremental `update_diff()` Tombstone Safety Inside a Batch
# ---------------------------------------------------------------------------


class TestIncrementalUpdateDiffTombstoneSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_vllm_diff_")
        self.secret = b"diff-tombstone-hmac-secret-abcdef012345"
        self.hkv_cfg = HKVCudaL4Config.for_toy(
            hmac_secret=self.secret,
            nvme_root=self.tmp_dir,
            num_full_attn_layers=2,
            use_direct_io=False,
        )
        self.conn_cfg = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="sparse_demand",
            indexer_patch_sha256="sha_diff_v1",
            model_id="toy-qwen4",
            dtype="bfloat16",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_parent_and_child_diff_concurrent_in_same_batch(self) -> None:
        conn = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            # 1. Save root commit c0 (8 blocks across 4 files; pinned=[0, 2, 5]).
            conn.schedule_save(
                "save-c0",
                tenant_id="tenant-diff",
                repo_id="repo-diff",
                commit_sha="c0",
                file_block_ranges={
                    "a.py": (0, 2),
                    "b.py": (2, 4),
                    "c.py": (4, 6),
                    "d.py": (6, 8),
                },
                pinned_block_ids=[0, 2, 5],
            )
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            c0_raw: Dict[int, Tuple[bytes, bytes, bytes]] = {}
            for li in range(self.hkv_cfg.num_full_attn_layers):
                kv_b, idx_b, scl_b = _make_deterministic_blocks(
                    self.hkv_cfg, tag=21, layer_idx=li, num_blocks=8
                )
                c0_raw[li] = (kv_b, idx_b, scl_b)
                conn.save_kv_layer(
                    f"L{li}",
                    {"kv_bytes": kv_b, "idx_bytes": idx_b, "scl_bytes": scl_b, "num_blocks": 8},
                    request_id="save-c0",
                )
            c0_save = conn.wait_for_save()
            conn.clear_connector_metadata()

            c0_dir = Path(c0_save["sessions"]["save-c0"]["partition_dir"])
            c0_manifest_sha_before = _sha256_file(c0_dir / "manifest.json")
            c0_l0_kv_sha_before = _sha256_file(c0_dir / "L0.kv")

            # 2. Save child diff commit c1 modifying b.py (tombstones {2, 3}, appends delta blocks 8, 9).
            conn.schedule_save(
                "save-c1",
                tenant_id="tenant-diff",
                repo_id="repo-diff",
                commit_sha="c1",
                parent_commit_sha="c0",
                modified_files=["b.py"],
                file_block_ranges={"b.py": (8, 10)},
                pinned_block_ids=[8],
            )
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            c1_delta_raw: Dict[int, Tuple[bytes, bytes, bytes]] = {}
            for li in range(self.hkv_cfg.num_full_attn_layers):
                kv_b, idx_b, scl_b = _make_deterministic_blocks(
                    self.hkv_cfg, tag=99, layer_idx=li, num_blocks=2, block_offset=8
                )
                c1_delta_raw[li] = (kv_b, idx_b, scl_b)
                conn.save_kv_layer(
                    f"L{li}",
                    {"kv_bytes": kv_b, "idx_bytes": idx_b, "scl_bytes": scl_b, "num_blocks": 2},
                    request_id="save-c1",
                )
            c1_save = conn.wait_for_save()
            conn.clear_connector_metadata()
            self.assertEqual(c1_save["sessions"]["save-c1"]["tombstoned_blocks"], [2, 3])

            # Parent c0 files MUST be bitwise unchanged after diff write!
            self.assertEqual(_sha256_file(c0_dir / "manifest.json"), c0_manifest_sha_before)
            self.assertEqual(_sha256_file(c0_dir / "L0.kv"), c0_l0_kv_sha_before)

            # 3. Schedule parent c0 AND child c1 concurrently in the SAME batch!
            req_parent = SimpleNamespace(
                request_id="req-parent-c0",
                num_prompt_tokens=64,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="tenant-diff",
                    repo_id="repo-diff",
                    commit_sha="c0",
                    indexer_patch_sha256="sha_diff_v1",
                ),
            )
            req_child = SimpleNamespace(
                request_id="req-child-c1",
                num_prompt_tokens=64,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="tenant-diff",
                    repo_id="repo-diff",
                    commit_sha="c1",
                    indexer_patch_sha256="sha_diff_v1",
                ),
            )
            m_p, _ = conn.get_num_new_matched_tokens(req_parent, 0)
            m_c, _ = conn.get_num_new_matched_tokens(req_child, 0)
            self.assertEqual(m_p, 32)  # 8 blocks * 4 tokens
            self.assertEqual(m_c, 40)  # 10 total blocks * 4 tokens
            conn.update_state_after_alloc(req_parent, [0, 1], m_p)
            conn.update_state_after_alloc(req_child, [2, 3, 4], m_c)

            meta = conn.build_connector_meta(None)
            self.assertEqual(meta.requests_to_load["req-child-c1"].parent_commit_sha, "c0")
            self.assertEqual(meta.requests_to_load["req-child-c1"].tombstoned_blocks, (2, 3))

            conn.bind_connector_metadata(meta)
            load_sum = conn.start_load_kv(None)
            self.assertEqual(load_sum["requests_ok"], 2)
            self.assertEqual(load_sum["requests_refused"], 0)

            layer0 = conn.wait_for_layer_load("L0")
            res_p = layer0["req-parent-c0"]
            res_c = layer0["req-child-c1"]

            # Child c1 invariants: exact invalid_block_mask, -inf bias, 0 tombstone leaks!
            self.assertEqual(
                res_c.invalid_block_mask,
                [False, False, True, True, False, False, False, False, False, False],
            )
            self.assertEqual(res_c.tombstoned_blocks, frozenset({2, 3}))
            for idx, bias in enumerate(res_c.invalid_block_bias):
                if idx in (2, 3):
                    self.assertEqual(bias, float("-inf"))
                else:
                    self.assertEqual(bias, 0.0)
            self.assertNotIn(2, res_c.pinned_block_ids)
            self.assertNotIn(3, res_c.pinned_block_ids)
            self.assertIn(0, res_c.pinned_block_ids)
            self.assertIn(5, res_c.pinned_block_ids)
            self.assertIn(8, res_c.pinned_block_ids)
            assert res_c.hot_state is not None
            self.assertTrue(
                (set(res_c.hot_state.hot_block_ids) | set(res_c.hot_state.tail_block_ids)).isdisjoint({2, 3})
            )
            self.assertEqual(res_c.filter_live_block_ids([0, 1, 2, 3, 4, 8, 9]), [0, 1, 4, 8, 9])
            with self.assertRaises(PartitionTamperError):
                res_c.gather_live_blocks_raw([0, 2], strict=True)

            # Child gathers untouched parent block 0 + new delta block 8 accurately!
            got_c_kv, _ = res_c.gather_live_blocks_raw([0, 2, 3, 8], strict=False)
            self.assertEqual(len(got_c_kv), 2 * self.hkv_cfg.kv_block_bytes)
            self.assertEqual(
                got_c_kv[: self.hkv_cfg.kv_block_bytes],
                c0_raw[0][0][: self.hkv_cfg.kv_block_bytes],
            )
            self.assertEqual(
                got_c_kv[self.hkv_cfg.kv_block_bytes :],
                c1_delta_raw[0][0][: self.hkv_cfg.kv_block_bytes],
            )

            # Parent c0 concurrently readable with zero tombstones and original block 2 intact!
            self.assertEqual(res_p.invalid_block_mask, [False] * 8)
            self.assertEqual(res_p.tombstoned_blocks, frozenset())
            got_p_kv, _ = res_p.gather_live_blocks_raw([2, 3], strict=True)
            self.assertEqual(
                got_p_kv,
                c0_raw[0][0][2 * self.hkv_cfg.kv_block_bytes : 4 * self.hkv_cfg.kv_block_bytes],
            )
            self.assertEqual(conn.telemetry_snapshot().tombstone_leaks, 0)

            # Finish parent first; ancestor c0 dir MUST stay pinned while child c1 is still active!
            conn.request_finished(req_parent, [0, 1])
            self.assertTrue(conn.registry.is_pinned(c0_dir))
            c0_key = c0_save["sessions"]["save-c0"]["session_key"]
            self.assertFalse(conn.registry.evict_session(c0_key))
            self.assertTrue(c0_dir.is_dir())

            conn.request_finished(req_child, [2, 3, 4])
            self.assertFalse(conn.registry.is_pinned(c0_dir))
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 5. Fail-Closed `indexer_patch_sha256` Isolation & Tamper Containment
# ---------------------------------------------------------------------------


class TestFailClosedIndexerVersionAndTamperContainment(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_vllm_sec_")
        self.secret = b"security-rail-hmac-secret-0123456789"
        self.wrong_secret = b"WRONG-hmac-secret-999999999999999999"
        self.hkv_cfg = HKVCudaL4Config.for_toy(
            hmac_secret=self.secret,
            nvme_root=self.tmp_dir,
            num_full_attn_layers=2,
            use_direct_io=False,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_indexer_patch_sha256_version_isolation_across_match_load_and_diff(self) -> None:
        cfg_base = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            indexer_patch_sha256="base",
            model_id="toy-qwen4",
            dtype="bfloat16",
        )
        cfg_v2 = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            indexer_patch_sha256="sha_v2",
            model_id="toy-qwen4",
            dtype="bfloat16",
        )
        conn_base = HKVvLLMConnector(cfg_base, role=KVConnectorRole.WORKER)
        conn_v2 = HKVvLLMConnector(cfg_v2, role=KVConnectorRole.WORKER)
        try:
            # 1. Persist partition under indexer_patch_sha256="base"
            conn_base.schedule_save(
                "save-base",
                tenant_id="tenant-sec",
                repo_id="repo-sec",
                commit_sha="c0",
                file_block_ranges={"a.py": (0, 2), "b.py": (2, 4)},
            )
            conn_base.bind_connector_metadata(conn_base.build_connector_meta(None))
            for li in range(self.hkv_cfg.num_full_attn_layers):
                kv_b, idx_b, scl_b = _make_deterministic_blocks(
                    self.hkv_cfg, tag=55, layer_idx=li, num_blocks=4
                )
                conn_base.save_kv_layer(
                    f"L{li}",
                    {"kv_bytes": kv_b, "idx_bytes": idx_b, "scl_bytes": scl_b, "num_blocks": 4},
                    request_id="save-base",
                )
            base_save = conn_base.wait_for_save()
            conn_base.clear_connector_metadata()
            base_info = base_save["sessions"]["save-base"]

            # 2. Querying with sharpened indexer_patch_sha256="sha_v2" MUST NOT match "base"!
            req_v2 = SimpleNamespace(
                request_id="req-v2",
                num_prompt_tokens=32,
                kv_transfer_params=sign_kv_transfer_params(
                    conn_v2.hkv_config.hmac_secret,
                    tenant_id="tenant-sec",
                    repo_id="repo-sec",
                    commit_sha="c0",
                    indexer_patch_sha256="sha_v2",
                ),
            )
            matched_v2, _ = conn_v2.get_num_new_matched_tokens(req_v2, 0)
            self.assertEqual(matched_v2, 0)
            self.assertEqual(conn_v2.telemetry_snapshot().indexer_version_mismatches, 1)
            self.assertEqual(conn_v2.telemetry_snapshot().cache_misses, 1)

            # Requesting "sha_v2" on the "base" connector ALSO fails closed!
            matched_cross, _ = conn_base.get_num_new_matched_tokens(req_v2, 0)
            self.assertEqual(matched_cross, 0)
            self.assertEqual(conn_base.telemetry_snapshot().indexer_version_mismatches, 1)

            # 3. Forged HKVRequestLoadSpec trying to load "base" partition into "sha_v2" worker MUST refuse!
            forged_spec = HKVRequestLoadSpec(
                request_id="req-forged",
                session_key=base_info["session_key"],
                tenant_id="tenant-sec",
                repo_id="repo-sec",
                commit_sha="c0",
                store_commit_sha=base_info["store_commit_sha"],
                partition_id=base_info["partition_id"],
                partition_dir=base_info["partition_dir"],
                indexer_patch_sha256="sha_v2",  # spoofed header claiming sha_v2!
                model_id="toy-qwen4",
                dtype="bfloat16",
                num_computed_tokens=0,
                num_external_tokens=16,
            )
            conn_v2.bind_connector_metadata(
                HKVConnectorMetadata(requests_to_load={"req-forged": forged_spec}, batch_size=1)
            )
            summary = conn_v2.start_load_kv(None)
            self.assertEqual(summary["requests_ok"], 0)
            self.assertEqual(summary["requests_refused"], 1)
            res = conn_v2.wait_for_layer_load("L0", request_id="req-forged")
            self.assertEqual(res.status, BatchRequestStatus.FAIL_CLOSED_REFUSAL)
            self.assertTrue(res.tamper_detected)
            self.assertIsNone(res.reader)
            self.assertGreaterEqual(conn_v2.telemetry_snapshot().tamper_refusals, 1)
            self.assertGreaterEqual(conn_v2.telemetry_snapshot().indexer_version_mismatches, 2)

            # 4. Creating an update_diff() child under "sha_v2" referencing "base" parent MUST fail closed!
            conn_v2.schedule_save(
                "save-cross-version-diff",
                tenant_id="tenant-sec",
                repo_id="repo-sec",
                commit_sha="c1",
                parent_commit_sha="c0",
                modified_files=["b.py"],
                file_block_ranges={"b.py": (4, 6)},
            )
            conn_v2.bind_connector_metadata(conn_v2.build_connector_meta(None))
            kv_d, idx_d, scl_d = _make_deterministic_blocks(
                self.hkv_cfg, tag=88, layer_idx=0, num_blocks=2, block_offset=4
            )
            with self.assertRaises(PartitionTamperError):
                conn_v2.save_kv_layer(
                    "L0",
                    {"kv_bytes": kv_d, "idx_bytes": idx_d, "scl_bytes": scl_d, "num_blocks": 2},
                    request_id="save-cross-version-diff",
                )
        finally:
            conn_base.close()
            conn_v2.close()

    def test_1byte_hot_state_tamper_contained_in_16way_batch(self) -> None:
        """Flipping 1 byte in Tenant-3's hot_state.bin fails closed while 15 healthy siblings finish cleanly."""
        conn_cfg = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="sparse_demand",
            indexer_patch_sha256="sha_sec_v1",
            model_id="toy-qwen4",
            dtype="bfloat16",
            max_batch_io_workers=16,
            raise_on_tamper=False,
        )
        conn = HKVvLLMConnector(conn_cfg, role=KVConnectorRole.WORKER)
        try:
            # Seed 4 healthy base partitions (Tenants 0..3) + 1 dedicated Tenant-3 commit to tamper.
            tenant_raw: Dict[Tuple[str, str], Dict[int, Tuple[bytes, bytes, bytes]]] = {}
            entries = {}
            specs_meta = [
                ("tenant-0", "repo-0", "c-ok-0", 10),
                ("tenant-1", "repo-1", "c-ok-1", 20),
                ("tenant-2", "repo-2", "c-ok-2", 30),
                ("tenant-3", "repo-3", "c-ok-3", 40),
                ("tenant-3", "repo-3", "c-tampered-3", 50),
            ]
            for tid, rid, cid, tag in specs_meta:
                h, raw_map = _seed_partition_with_hot_state(
                    conn.store,
                    self.hkv_cfg,
                    tenant_id=tid,
                    repo_id=rid,
                    commit_sha=cid,
                    tag=tag,
                    num_blocks=6,
                    indexer_patch_sha256="sha_sec_v1",
                )
                tenant_raw[(tid, cid)] = raw_map
                entries[(tid, cid)] = conn.register_partition(h)

            # Flip 1 single byte in Tenant-3's hot_state.bin on disk!
            tampered_dir = Path(entries[("tenant-3", "c-tampered-3")].partition_dir)
            hot_path = tampered_dir / "hot_state.bin"
            self.assertTrue(hot_path.is_file())
            raw_hot = bytearray(hot_path.read_bytes())
            raw_hot[len(raw_hot) // 2] ^= 0x01
            hot_path.write_bytes(bytes(raw_hot))

            # Build 16-way batch: 15 healthy requests + 1 request hitting tampered Tenant-3 partition!
            batch_reqs = []
            for i in range(16):
                if i == 15:
                    tid, repo_id, cid = "tenant-3", "repo-3", "c-tampered-3"
                else:
                    t_idx = i % 4
                    tid, repo_id, cid = f"tenant-{t_idx}", f"repo-{t_idx}", f"c-ok-{t_idx}"
                req = SimpleNamespace(
                    request_id=f"req-t-{i:02d}",
                    num_prompt_tokens=64,
                    kv_transfer_params=sign_kv_transfer_params(
                        conn.hkv_config.hmac_secret,
                        tenant_id=tid,
                        repo_id=repo_id,
                        commit_sha=cid,
                        indexer_patch_sha256="sha_sec_v1",
                    ),
                )
                batch_reqs.append((req, tid, cid))
                matched, _ = conn.get_num_new_matched_tokens(req, 0)
                self.assertEqual(matched, 24)
                conn.update_state_after_alloc(req, [i * 2, i * 2 + 1], matched)

            meta = conn.build_connector_meta(None)
            conn.bind_connector_metadata(meta)

            # Non-raising batch mode: 15 healthy OK, 1 tampered FAIL_CLOSED_REFUSAL!
            summary = conn.start_load_kv(None, raise_on_tamper=False)
            self.assertEqual(summary["batch_size"], 16)
            self.assertEqual(summary["requests_ok"], 15)
            self.assertEqual(summary["requests_refused"], 1)
            self.assertEqual(summary["requests"]["req-t-15"]["status"], BatchRequestStatus.FAIL_CLOSED_REFUSAL.value)
            self.assertTrue(summary["requests"]["req-t-15"]["tamper_detected"])

            tel = conn.telemetry_snapshot()
            self.assertGreaterEqual(tel.tamper_refusals, 1)
            self.assertEqual(tel.max_batch_concurrency, 16)
            self.assertEqual(tel.hot_state_1read_hits, 15)

            layer0 = conn.wait_for_layer_load("L0")
            self.assertEqual(len(layer0), 16)

            # Compromised request MUST fail closed and refuse any gather!
            bad_res = layer0["req-t-15"]
            self.assertEqual(bad_res.status, BatchRequestStatus.FAIL_CLOSED_REFUSAL)
            self.assertFalse(bad_res.is_ok)
            self.assertTrue(bad_res.tamper_detected)
            self.assertEqual(bad_res.verdict, "NOT_ESTABLISHED")
            self.assertIsNone(bad_res.reader)
            with self.assertRaises(PartitionTamperError):
                bad_res.gather_live_blocks_raw([0])

            # All 15 healthy sibling requests complete with exact isolated bytes!
            for req, tid, cid in batch_reqs[:15]:
                ok_res = layer0[req.request_id]
                self.assertTrue(ok_res.is_ok)
                self.assertEqual(ok_res.status, BatchRequestStatus.OK)
                got_kv, _ = ok_res.gather_live_blocks_raw([0, 5], strict=True)
                exp_kv = tenant_raw[(tid, cid)][0][0]
                self.assertEqual(
                    got_kv[: self.hkv_cfg.kv_block_bytes],
                    exp_kv[: self.hkv_cfg.kv_block_bytes],
                )
                self.assertEqual(
                    got_kv[self.hkv_cfg.kv_block_bytes :],
                    exp_kv[5 * self.hkv_cfg.kv_block_bytes : 6 * self.hkv_cfg.kv_block_bytes],
                )

            # Also verify raise_on_tamper=True raises PartitionTamperError directly!
            req_strict = SimpleNamespace(
                request_id="req-strict-tamper",
                num_prompt_tokens=64,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="tenant-3",
                    repo_id="repo-3",
                    commit_sha="c-tampered-3",
                    indexer_patch_sha256="sha_sec_v1",
                ),
            )
            m_s, _ = conn.get_num_new_matched_tokens(req_strict, 0)
            conn.update_state_after_alloc(req_strict, [0, 1], m_s)
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            with self.assertRaises(PartitionTamperError):
                conn.start_load_kv(None, raise_on_tamper=True)

            # Wrong HMAC secret connector MUST fail closed on the same nvme_root!
            wrong_hkv = HKVCudaL4Config.for_toy(
                hmac_secret=self.wrong_secret,
                nvme_root=self.tmp_dir,
                num_full_attn_layers=2,
                use_direct_io=False,
            )
            wrong_conn = HKVvLLMConnector(
                HKVvLLMConnectorConfig(
                    hkv_config=wrong_hkv,
                    indexer_patch_sha256="sha_sec_v1",
                    model_id="toy-qwen4",
                    dtype="bfloat16",
                    raise_on_tamper=True,
                ),
                role=KVConnectorRole.WORKER,
            )
            try:
                # Registry lookup with wrong secret produces a distinct HMAC key -> miss!
                m_w, _ = wrong_conn.get_num_new_matched_tokens(batch_reqs[0][0], 0)
                self.assertEqual(m_w, 0)
                # Direct load spec with wrong secret fails HMAC manifest verification!
                ok_entry = entries[("tenant-0", "c-ok-0")]
                direct_spec = HKVRequestLoadSpec(
                    request_id="req-wrong-key",
                    session_key=ok_entry.session_key,
                    tenant_id="tenant-0",
                    repo_id="repo-0",
                    commit_sha="c-ok-0",
                    store_commit_sha=ok_entry.store_commit_sha,
                    partition_id=ok_entry.partition_id,
                    partition_dir=ok_entry.partition_dir,
                    indexer_patch_sha256="sha_sec_v1",
                )
                wrong_conn.bind_connector_metadata(
                    HKVConnectorMetadata(requests_to_load={"req-wrong-key": direct_spec}, batch_size=1)
                )
                with self.assertRaises(PartitionTamperError):
                    wrong_conn.start_load_kv(None, raise_on_tamper=True)
            finally:
                wrong_conn.close()

            for req, _, _ in batch_reqs:
                conn.request_finished(req, [])
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 6. `paged_restore` Prefix-Immutability Contract (Stdlib + Optional PyTorch)
# ---------------------------------------------------------------------------


class TestPagedRestorePrefixImmutability(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_dir("hkv_vllm_paged_")
        self.secret = b"paged-restore-hmac-secret-0123456789"
        self.hkv_cfg = HKVCudaL4Config.for_toy(
            hmac_secret=self.secret,
            nvme_root=self.tmp_dir,
            num_full_attn_layers=2,
            use_direct_io=False,
        )
        self.conn_cfg = HKVvLLMConnectorConfig(
            hkv_config=self.hkv_cfg,
            mode="paged_restore",
            indexer_patch_sha256="sha_paged_v1",
            model_id="toy-qwen4",
            dtype="bfloat16",
            vllm_block_size=8,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_paged_restore_stdlib_prefix_immutability_aligned_and_unaligned(self) -> None:
        """Scattering [num_computed, num_computed+num_external) leaves [0, num_computed) bitwise untouched."""
        conn = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            # 8 HKV blocks * 4 tokens/block = 32 cached tokens.
            handle, raw_map = _seed_partition_with_hot_state(
                conn.store,
                self.hkv_cfg,
                tenant_id="tenant-paged",
                repo_id="repo-paged",
                commit_sha="c-paged",
                tag=61,
                num_blocks=8,
                indexer_patch_sha256="sha_paged_v1",
            )
            conn.register_partition(handle)

            g, b_sz, d = self.hkv_cfg.num_kv_heads, self.hkv_cfg.block_size, self.hkv_cfg.head_dim
            v_bs = 8
            phys_table = [5, 1, 4, 2]  # Non-contiguous physical block table (32 token capacity)

            # Test BOTH aligned (8, 16) and unaligned mid-HKV/mid-vLLM (6, 14) boundaries!
            for case_idx, (num_computed, num_external) in enumerate(((8, 16), (6, 14))):
                end_tok = num_computed + num_external
                buf_l0 = PagedKVBuffer(
                    num_blocks=8,
                    block_size=v_bs,
                    num_kv_heads=g,
                    head_dim=d,
                    fill_byte=0x5A,
                )
                buf_l1 = PagedKVBuffer(
                    num_blocks=8,
                    block_size=v_bs,
                    num_kv_heads=g,
                    head_dim=d,
                    fill_byte=0x5A,
                )
                # Populate unique sentinel pattern across prefix [0, num_computed)
                for pos in range(num_computed):
                    pb = phys_table[pos // v_bs]
                    sl = pos % v_bs
                    k_sent = bytes([(0xA0 + pos) & 0xFF]) * (g * d)
                    v_sent = bytes([(0xC0 + pos) & 0xFF]) * (g * d)
                    buf_l0.write_slot(pb, sl, k_sent, v_sent)
                    buf_l1.write_slot(pb, sl, k_sent, v_sent)

                prefix_snap_l0 = buf_l0.snapshot_prefix_bytes(phys_table, num_computed)
                prefix_snap_l1 = buf_l1.snapshot_prefix_bytes(phys_table, num_computed)

                req = SimpleNamespace(
                    request_id=f"req-paged-{case_idx}",
                    num_prompt_tokens=64,
                    kv_transfer_params=sign_kv_transfer_params(
                        conn.hkv_config.hmac_secret,
                        tenant_id="tenant-paged",
                        repo_id="repo-paged",
                        commit_sha="c-paged",
                        indexer_patch_sha256="sha_paged_v1",
                    ),
                )
                matched, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=num_computed)
                self.assertEqual(matched, 32 - num_computed)
                conn.update_state_after_alloc(req, blocks=phys_table, num_external_tokens=num_external)
                meta = conn.build_connector_meta(None)
                conn.bind_connector_metadata(meta)

                load_sum = conn.start_load_kv({"L0": buf_l0, "L1": buf_l1})
                self.assertEqual(load_sum["requests_ok"], 1)

                for li, buf, prefix_snap in ((0, buf_l0, prefix_snap_l0), (1, buf_l1, prefix_snap_l1)):
                    res = conn.wait_for_layer_load(f"L{li}", request_id=req.request_id)
                    self.assertTrue(res.is_ok)
                    self.assertEqual(res.mode, "paged_restore")
                    self.assertEqual(res.tokens_restored, num_external)
                    self.assertEqual(res.restored_token_range, (num_computed, end_tok))

                    # 1. [0, num_computed) MUST be 100% bitwise untouched!
                    self.assertEqual(
                        buf.snapshot_prefix_bytes(phys_table, num_computed),
                        prefix_snap,
                    )

                    # 2. [num_computed, end_tok) MUST match exact K/V bytes from NVMe!
                    exp_kv_raw = raw_map[li][0]
                    for pos in range(num_computed, end_tok):
                        pb = phys_table[pos // v_bs]
                        sl = pos % v_bs
                        got_k, got_v = buf.read_slot(pb, sl)
                        hkv_bid = pos // b_sz
                        t_in_blk = pos % b_sz
                        blk_off = hkv_bid * self.hkv_cfg.kv_block_bytes
                        k_blk = exp_kv_raw[blk_off : blk_off + self.hkv_cfg.kv_half_raw_bytes]
                        v_blk = exp_kv_raw[
                            blk_off + self.hkv_cfg.kv_half_raw_bytes : blk_off + 2 * self.hkv_cfg.kv_half_raw_bytes
                        ]
                        exp_k = b"".join(
                            k_blk[(hi * b_sz + t_in_blk) * d : (hi * b_sz + t_in_blk + 1) * d]
                            for hi in range(g)
                        )
                        exp_v = b"".join(
                            v_blk[(hi * b_sz + t_in_blk) * d : (hi * b_sz + t_in_blk + 1) * d]
                            for hi in range(g)
                        )
                        self.assertEqual(got_k, exp_k)
                        self.assertEqual(got_v, exp_v)

                    # 3. [end_tok, 32) tail MUST remain untouched fill_byte 0x5A!
                    untouched_slot = bytes([0x5A]) * (g * d)
                    for pos in range(end_tok, 32):
                        pb = phys_table[pos // v_bs]
                        sl = pos % v_bs
                        got_k, got_v = buf.read_slot(pb, sl)
                        self.assertEqual(got_k, untouched_slot)
                        self.assertEqual(got_v, untouched_slot)

                conn.request_finished(req, phys_table)
        finally:
            conn.close()

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
    def test_paged_restore_and_save_torch_tensors(self) -> None:  # pragma: no cover - GPU/Torch host
        assert torch is not None
        conn = HKVvLLMConnector(self.conn_cfg, role=KVConnectorRole.WORKER)
        try:
            g, d = self.hkv_cfg.num_kv_heads, self.hkv_cfg.head_dim
            v_bs = 8
            num_v_blocks = 6
            phys_table = [4, 1, 3, 0]

            # Build deterministic 5D vLLM paged KV cache (2, num_blocks, v_bs, G, D)
            torch.manual_seed(42)
            src_kv = torch.randn((2, num_v_blocks, v_bs, g, d), dtype=torch.float32) * 0.5
            conn.schedule_save(
                "torch-save-1",
                tenant_id="tenant-torch",
                repo_id="repo-torch",
                commit_sha="c-torch",
                block_ids=phys_table,
                num_tokens=24,
            )
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            for li in range(self.hkv_cfg.num_full_attn_layers):
                conn.save_kv_layer(f"L{li}", src_kv, request_id="torch-save-1")
            save_sum = conn.wait_for_save()
            conn.clear_connector_metadata()
            self.assertEqual(save_sum["sessions_saved"], 1)

            # Allocate destination paged KV cache with sentinel values in prefix [0, 6)
            dst_kv = torch.full((2, num_v_blocks, v_bs, g, d), -7.25, dtype=torch.float32)
            prefix_before = dst_kv.clone()

            req = SimpleNamespace(
                request_id="torch-load-1",
                num_prompt_tokens=64,
                kv_transfer_params=sign_kv_transfer_params(
                    conn.hkv_config.hmac_secret,
                    tenant_id="tenant-torch",
                    repo_id="repo-torch",
                    commit_sha="c-torch",
                    indexer_patch_sha256="sha_paged_v1",
                ),
            )
            matched, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=6)
            self.assertEqual(matched, 18)
            conn.update_state_after_alloc(req, blocks=phys_table, num_external_tokens=14)
            conn.bind_connector_metadata(conn.build_connector_meta(None))
            conn.start_load_kv({"L0": dst_kv})

            res0 = conn.wait_for_layer_load("L0", request_id="torch-load-1")
            self.assertTrue(res0.is_ok)
            self.assertEqual(res0.tokens_restored, 14)

            # Prefix [0, 6) bitwise untouched!
            for pos in range(6):
                pb, sl = phys_table[pos // v_bs], pos % v_bs
                self.assertTrue(torch.equal(dst_kv[:, pb, sl], prefix_before[:, pb, sl]))

            # External [6, 20) restored accurately within int8 quantization tolerance!
            for pos in range(6, 20):
                pb, sl = phys_table[pos // v_bs], pos % v_bs
                max_err = float((dst_kv[:, pb, sl] - src_kv[:, pb, sl]).abs().max().item())
                self.assertLess(max_err, 0.05)

            # Tail [20, 32) bitwise untouched!
            for pos in range(20, 32):
                pb, sl = phys_table[pos // v_bs], pos % v_bs
                self.assertTrue(torch.equal(dst_kv[:, pb, sl], prefix_before[:, pb, sl]))

            mask_t = res0.build_invalid_block_mask_tensor()
            self.assertEqual(tuple(mask_t.shape), (6,))
            self.assertFalse(bool(mask_t.any().item()))
            conn.request_finished(req, phys_table)
        finally:
            conn.close()

    def test_build_static_prefix_prime_payload_preserves_signed_kv_params_and_fails_closed(self) -> None:
        from hkv_cuda_l4 import build_static_prefix_prime_payload, sign_kv_transfer_params

        secret = b"v131-static-prefix-prime-test-key-32b"
        signed_kv = sign_kv_transfer_params(
            secret, tenant_id="t1", repo_id="r1", commit_sha="sha-1"
        )
        req_payload = {
            "model": "qwen/qwen4-35b-a3b",
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": {}}},
            "kv_transfer_params": signed_kv,
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "STATIC_REPO_CONTEXT\n", "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": "DYNAMIC_CLAUSE"},
                    ],
                },
            ],
        }
        primed = build_static_prefix_prime_payload(req_payload)
        self.assertEqual(primed["max_tokens"], 1)
        self.assertNotIn("response_format", primed)
        self.assertEqual(primed["kv_transfer_params"], signed_kv)
        self.assertEqual(len(primed["messages"][1]["content"]), 1)
        self.assertEqual(primed["messages"][1]["content"][0]["text"], "STATIC_REPO_CONTEXT\n")

        trimmed = build_static_prefix_prime_payload(req_payload, trim_tail_chars=8)
        self.assertEqual(trimmed["messages"][1]["content"][0]["text"], "STATIC_REPO_")

        with self.assertRaises(ValueError):
            build_static_prefix_prime_payload(
                {
                    "model": "qwen/qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "no-cache"}]}],
                }
            )

    def test_v132_supports_hma_all_groups_and_self_hosted_vllm_no_thinking_normalizer(self) -> None:
        from hkv_cuda_l4 import (
            HKVCudaL4Config,
            HKVvLLMConnector,
            SupportsHMA,
            build_static_prefix_prime_payload,
            normalize_self_hosted_vllm_chat_request,
        )

        # 1. SupportsHMA + request_finished_all_groups preserves all 4 hybrid KV groups
        self.assertTrue(issubclass(HKVvLLMConnector, SupportsHMA))
        with tempfile.TemporaryDirectory(prefix="hkv_v132_hma_") as td:
            cfg = HKVCudaL4Config.for_qwen4_35b(nvme_root=td, use_direct_io=False)
            conn = HKVvLLMConnector(cfg)
            try:
                groups = ([1, 2], [10, 11], [20, 21], [30, 31])
                delay, params = conn.request_finished_all_groups("req-hma-4", groups)
                self.assertFalse(delay)
                self.assertIsNone(params)
                self.assertEqual(
                    conn._last_finished_block_groups["req-hma-4"],
                    ((1, 2), (10, 11), (20, 21), (30, 31)),
                )
                with self.assertRaises(ValueError):
                    conn.request_finished_all_groups("req-hma-bad", "not-a-tuple")  # type: ignore[arg-type]
            finally:
                conn.close()

        # 2. Self-hosted vLLM 0.36.0rc1 zero-thinking normalizer & prime forwarding
        openrouter_payload = {
            "model": "qwen/qwen4-35b-a3b",
            "temperature": 0,
            "max_tokens": 64,
            "reasoning": {"effort": "none"},
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "REPO", "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": "CLAUSE"},
                    ],
                },
            ],
        }
        norm = normalize_self_hosted_vllm_chat_request(openrouter_payload)
        self.assertEqual(norm["reasoning_effort"], "none")
        self.assertIs(norm["chat_template_kwargs"]["enable_thinking"], False)
        self.assertNotIn("reasoning_effort", openrouter_payload)

        primed = build_static_prefix_prime_payload(norm)
        self.assertEqual(primed["reasoning_effort"], "none")
        self.assertIs(primed["chat_template_kwargs"]["enable_thinking"], False)

        for bad in (
            dict(openrouter_payload, reasoning={"effort": "high"}),
            dict(openrouter_payload, reasoning_effort="medium"),
            dict(openrouter_payload, chat_template_kwargs={"enable_thinking": True}),
        ):
            with self.assertRaises(ValueError):
                normalize_self_hosted_vllm_chat_request(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
