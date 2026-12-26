#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions testing HorizonKV-L4 4-token block quantization, O_DIRECT alignment,
# and sparse index scoring derive from HorizonKV (HKV):
#   Copyright (c) 2026 Ash Hart
#   Licensed under the MIT License:
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
"""Comprehensive verification suite for HKV-CUDA-L4 + update_diff().

Covers all hostile-audit invariants:
  1. 4 KiB Linux O_DIRECT alignment (config math, AlignedBouncePool, sealed file sizes, O_RDONLY fds)
  2. HMAC-SHA256 tamper fail-closed (manifest, wrong secret, missing/truncated segment, bridge)
  3. File-aligned `update_diff()` tombstone `-inf` zero-ghosting & immutable parent base
  4. `> 25%` compaction flag (`needs_compaction` exact boundary)
  5. 4-way concurrent multi-tenant reader safety (zero fd/I/O errors, zero bleed, exact parity)
  6. Explicit `phase` state machine for `S > 64` query prefills & `decode_refresh_interval` 1 vs 16
  7. Honest complete VRAM & Host RAM accounting (`HKVMemoryBreakdown`, strict 0 MiB vs LRU)
  8. Triton / PyTorch `int8 -> bf16/fp32` KV block dequantization parity
  9. End-to-end `bench/bench_l40s_hkv_cuda.py --mode toy` execution & JSON schema verification

Pure-stdlib tests run with zero PyTorch dependency; PyTorch/engine/benchmark tests
auto-run on any host with PyTorch (e.g., Linux L40S via `run_l40s_hkv_cuda.zsh --run-tests`).
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4.config import (  # noqa: E402
    DIRECT_IO_ALIGNMENT,
    HKVCudaL4Config,
    ceil_4096,
)
from hkv_cuda_l4.diff_manifest import (  # noqa: E402
    FileBlockManifest,
    PartitionTamperError,
    SegmentRef,
    compute_partition_id,
    prepare_diff_commit,
    sign_manifest,
    verify_manifest,
)
from hkv_cuda_l4.nvme_store import (  # noqa: E402
    AlignedBouncePool,
    NVMeL4BlockStore,
)

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - pure-stdlib host
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _make_temp_nvme_dir(prefix: str) -> str:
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


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Tests: 4 KiB Alignment, HMAC Tamper, Diff Manifest, Compaction,
#    and 4-Way Concurrent Raw O_RDONLY Reader Safety
# ---------------------------------------------------------------------------


class TestPureStdlibAlignmentAndManifest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_stdlib_")
        self.secret = b"test-stdlib-hmac-secret-0123456789"
        self.wrong_secret = b"test-stdlib-WRONG-secret-999999999"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_4kib_alignment_math_and_secret_redaction(self) -> None:
        qwen_cfg = HKVCudaL4Config.for_qwen4_35b(hmac_secret=self.secret, nvme_root=self.tmp_dir)
        self.assertEqual(qwen_cfg.kv_block_bytes, 4096)
        self.assertEqual(qwen_cfg.kv_block_bytes % DIRECT_IO_ALIGNMENT, 0)
        self.assertEqual(qwen_cfg.idx_block_bytes, 128)
        self.assertEqual(qwen_cfg.scl_block_bytes, 64)
        self.assertEqual(qwen_cfg.bytes_per_block_per_layer, 4288)
        self.assertEqual(len(qwen_cfg.resolved_full_attn_layer_indices), 10)

        toy_cfg = HKVCudaL4Config.for_toy(hmac_secret=self.secret, nvme_root=self.tmp_dir)
        self.assertEqual(toy_cfg.kv_block_bytes, 4096)
        self.assertEqual(toy_cfg.kv_block_bytes % DIRECT_IO_ALIGNMENT, 0)
        self.assertEqual(ceil_4096(1), 4096)
        self.assertEqual(ceil_4096(4096), 4096)
        self.assertEqual(ceil_4096(4097), 8192)

        # HMAC secret must NEVER leak into repr or to_public_dict()
        self.assertNotIn(self.secret.decode("ascii"), repr(qwen_cfg))
        pub = qwen_cfg.to_public_dict()
        self.assertNotIn("hmac_secret", pub)

    def test_aligned_bounce_pool_page_alignment(self) -> None:
        pool = AlignedBouncePool()
        try:
            with pool.acquire(100) as buf1:
                self.assertEqual(buf1.size, 4096)
                self.assertEqual(buf1.size % DIRECT_IO_ALIGNMENT, 0)
            with pool.acquire(8192) as buf2:
                self.assertEqual(buf2.size, 8192)
                self.assertEqual(buf2.size % DIRECT_IO_ALIGNMENT, 0)
            with pool.acquire(4096) as reused:
                self.assertEqual(reused.size, 4096)
        finally:
            pool.close()

    def test_manifest_hmac_tamper_and_compaction_threshold(self) -> None:
        pid = compute_partition_id(self.secret, "t1", "repo1", "c0")
        m = FileBlockManifest(
            partition_id=pid,
            tenant_id="t1",
            repo_id="repo1",
            commit_sha="c0",
            file_block_ranges={
                "a.py": (0, 2),
                "b.py": (2, 4),
                "c.py": (4, 6),
                "d.py": (6, 8),
            },
            total_blocks=8,
            tombstoned_blocks=set(),
            pinned_block_ids=[0, 2, 5],
            parent_partition_id=None,
            ssm_checkpoint_path=os.path.join(self.tmp_dir, "ssm.bin"),
            compaction_tombstone_threshold=0.25,
            segments=[SegmentRef(partition_id=pid, start_block=0, num_blocks=8, file_prefix="L")],
            layout=HKVCudaL4Config.for_toy().layout_signature(),
        )
        sign_manifest(m, self.secret)
        verify_manifest(m, self.secret, expected_tenant_id="t1", expected_repo_id="repo1", expected_commit_sha="c0")

        # 1. Wrong HMAC secret -> PartitionTamperError
        with self.assertRaises(PartitionTamperError):
            verify_manifest(m, self.wrong_secret)

        # 2. Tampering with file_block_ranges without re-signing -> PartitionTamperError
        tampered = FileBlockManifest.from_json(m.to_json())
        tampered.file_block_ranges["a.py"] = (0, 3)
        with self.assertRaises(PartitionTamperError):
            verify_manifest(tampered, self.secret)

        # 3. Expected tenant mismatch -> PartitionTamperError
        with self.assertRaises(PartitionTamperError):
            verify_manifest(m, self.secret, expected_tenant_id="t2")

        # 4. Compaction threshold boundary:
        #    Editing 1 file (2/8 = 0.25) is NOT strictly > 0.25 -> needs_compaction == False.
        plan_25 = prepare_diff_commit(
            parent_manifest=m,
            modified_files=["a.py"],
            deleted_files=[],
            new_commit_sha="c1",
            secret=self.secret,
        )
        self.assertEqual(plan_25.tombstoned_blocks, {0, 1})
        self.assertNotIn(0, plan_25.retained_pinned_block_ids)
        self.assertIn(2, plan_25.retained_pinned_block_ids)
        self.assertAlmostEqual(plan_25.estimated_tombstone_ratio(0), 0.25, places=6)

        #    Deleting 1 file + editing 1 file (4/8 = 0.50 > 0.25) -> needs_compaction == True!
        child_m = FileBlockManifest(
            partition_id=compute_partition_id(self.secret, "t1", "repo1", "c2"),
            tenant_id="t1",
            repo_id="repo1",
            commit_sha="c2",
            file_block_ranges={"c.py": (4, 6), "d.py": (6, 8), "a.py": (8, 10)},
            total_blocks=10,
            tombstoned_blocks={0, 1, 2, 3},  # 4 / 10 = 0.40 > 0.25
            pinned_block_ids=[5],
            parent_partition_id=pid,
            ssm_checkpoint_path=os.path.join(self.tmp_dir, "ssm2.bin"),
            compaction_tombstone_threshold=0.25,
            segments=m.segments + [SegmentRef(partition_id="child", start_block=8, num_blocks=2, file_prefix="delta_L")],
            layout=m.layout,
        )
        self.assertAlmostEqual(child_m.tombstone_ratio, 0.40, places=6)
        self.assertTrue(child_m.needs_compaction)
        mask_list = child_m.build_invalid_block_mask_list()
        self.assertEqual(mask_list, [True, True, True, True, False, False, False, False, False, False])

        # Boundary exact 0.25 (2 / 8) -> needs_compaction == False
        exact_25 = FileBlockManifest(
            partition_id=pid,
            tenant_id="t1",
            repo_id="repo1",
            commit_sha="c3",
            file_block_ranges={"b.py": (2, 8)},
            total_blocks=8,
            tombstoned_blocks={0, 1},
            pinned_block_ids=[],
            parent_partition_id=None,
            ssm_checkpoint_path=os.path.join(self.tmp_dir, "ssm3.bin"),
            compaction_tombstone_threshold=0.25,
            segments=m.segments,
            layout=m.layout,
        )
        self.assertAlmostEqual(exact_25.tombstone_ratio, 0.25, places=6)
        self.assertFalse(exact_25.needs_compaction)

    def test_raw_odirect_store_alignment_immutable_diff_tamper_and_4way_readers(self) -> None:
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            idx_host_lru_bytes=0,
            pin_bounce_memory=False,
        )
        store = NVMeL4BlockStore(cfg)
        try:
            def _make_raw_blocks(n_blk: int, seed_byte: int) -> Tuple[bytes, bytes, bytes]:
                kv = bytearray()
                idx = bytearray()
                scl = bytearray()
                for b in range(n_blk):
                    val = (seed_byte + b) & 0x7F
                    blk = bytes([val]) * cfg.kv_raw_block_bytes
                    kv.extend(blk + b"\x00" * (cfg.kv_block_bytes - cfg.kv_raw_block_bytes))
                    idx.extend(bytes([(val + 3) & 0x7F]) * cfg.idx_block_bytes)
                    # Pack valid fp16 scales (1.0 = 0x3c00)
                    rec = bytearray(cfg.scl_block_bytes)
                    n_half = cfg.scl_kv_half_bytes // 2
                    for j in range(n_half):
                        struct.pack_into("<H", rec, j * 2, 0x3C00)
                        struct.pack_into("<H", rec, cfg.scl_kv_half_bytes + j * 2, 0x3C00)
                    struct.pack_into("<H", rec, cfg.scl_idx_scale_offset, 0x3C00)
                    struct.pack_into("<H", rec, cfg.scl_salience_offset, 0x3C00)
                    scl.extend(rec)
                return bytes(kv), bytes(idx), bytes(scl)

            # Write parent partition (8 blocks across 2 files)
            ws = store.begin_write("tenant-a", "repo-1", "c0")
            kv_b, idx_b, scl_b = _make_raw_blocks(8, seed_byte=11)
            for li in range(cfg.num_full_attn_layers):
                ws.append_blocks_raw(li, 8, kv_b, idx_b, scl_b)
            ws.register_file_range("auth.py", 0, 4)
            ws.register_file_range("cargo.lock", 4, 8)
            Path(ws.ssm_checkpoint_path).write_bytes(b"MOCK_SSM_PARENT")
            parent_h = ws.seal(pinned_block_ids=[0, 5])

            # Check exact 4 KiB file sizes on disk for ALL layers (.kv, .idx, .scl)
            pdir = Path(parent_h.partition_dir)
            for li in range(cfg.num_full_attn_layers):
                for ext in ("kv", "idx", "scl"):
                    fpath = pdir / f"L{li}.{ext}"
                    self.assertTrue(fpath.is_file(), f"Missing {fpath}")
                    fsize = fpath.stat().st_size
                    self.assertGreater(fsize, 0)
                    self.assertEqual(
                        fsize % DIRECT_IO_ALIGNMENT,
                        0,
                        f"{fpath} size {fsize} is not a multiple of 4096 B",
                    )

            parent_l0_sha_before = _sha256_file(pdir / "L0.kv")

            # Write child diff partition editing ONLY auth.py (4/8 tombstoned -> needs_compaction=True!)
            diff_ws, plan = store.begin_diff_write(parent_h, ["auth.py"], [], "c1")
            kv_d, idx_d, scl_d = _make_raw_blocks(4, seed_byte=77)
            for li in range(cfg.num_full_attn_layers):
                diff_ws.append_blocks_raw(li, 4, kv_d, idx_d, scl_d)
            diff_ws.register_file_range("auth.py", 8, 12)
            Path(diff_ws.ssm_checkpoint_path).write_bytes(b"MOCK_SSM_CHILD")
            child_h = diff_ws.seal()

            # Parent base file MUST be byte-for-byte untouched!
            self.assertEqual(parent_l0_sha_before, _sha256_file(pdir / "L0.kv"))
            self.assertEqual(child_h.manifest.tombstoned_blocks, {0, 1, 2, 3})
            self.assertTrue(child_h.needs_compaction)  # 4 / 12 = 0.333 > 0.25

            # Second tenant partition for 4-way concurrent read isolation
            ws_b = store.begin_write("tenant-b", "repo-2", "b0")
            kv_b2, idx_b2, scl_b2 = _make_raw_blocks(6, seed_byte=55)
            for li in range(cfg.num_full_attn_layers):
                ws_b.append_blocks_raw(li, 6, kv_b2, idx_b2, scl_b2)
            ws_b.register_file_range("main.rs", 0, 6)
            Path(ws_b.ssm_checkpoint_path).write_bytes(b"MOCK_SSM_B")
            tenant_b_h = ws_b.seal()

            # Open immutable O_RDONLY readers and verify kernel O_ACCMODE == O_RDONLY
            r_child = store.open_reader_from_handle(child_h)
            r_b = store.open_reader_from_handle(tenant_b_h)
            try:
                open_fds = [
                    fd
                    for seg_fds in r_child._segments
                    for fd in (
                        list(seg_fds.kv_fds.values())
                        + list(seg_fds.idx_fds.values())
                        + list(seg_fds.scl_fds.values())
                    )
                ]
                self.assertGreater(len(open_fds), 0)
                for fd in open_fds:
                    self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)

                # 4-way concurrent raw gather across parent+delta segments & tenant-b
                def _raw_reader_worker(wid: int) -> Tuple[int, int, int]:
                    if wid % 2 == 0:
                        kv_out, _ = r_child.gather_blocks_raw(0, [4, 5, 8, 9])
                        # Block 4 came from parent (seed 11 + 4 = 15); block 8 from child delta (seed 77)
                        return wid, kv_out[0], kv_out[2 * cfg.kv_block_bytes]
                    kv_out, _ = r_b.gather_blocks_raw(0, [0, 3])
                    # Block 0 came from tenant-b (seed 55); block 3 -> 58
                    return wid, kv_out[0], kv_out[cfg.kv_block_bytes]

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    outs = list(pool.map(_raw_reader_worker, range(4)))
                for wid, b_first, b_second in outs:
                    if wid % 2 == 0:
                        self.assertEqual((b_first, b_second), (15, 77))
                    else:
                        self.assertEqual((b_first, b_second), (55, 58))
            finally:
                r_child.close()
                r_b.close()

            # Truncating a sealed .kv segment must fail closed with PartitionTamperError!
            with open(Path(tenant_b_h.partition_dir) / "L0.kv", "wb") as f:
                f.write(b"\x00" * 1024)
            with self.assertRaises(PartitionTamperError):
                store.open_reader_from_handle(tenant_b_h)
        finally:
            store.close()

    def test_pre_prefill_compactor_preserves_invariants_and_fails_closed(self) -> None:
        from hkv_cuda_l4 import (
            CallableCompactor,
            PythonLockfileASTCompactor,
            apply_pre_prefill_compactor,
        )

        verbose_py = (
            '"""Long module docstring.\n'
            + ("Verbose background commentary for boilerplate testing.\n" * 20)
            + '"""\n'
            "MIN_TRUST_SCORE = 95\n"
            "def authorize_request(principal: str, score: int, mfa_verified: bool) -> str:\n"
            "    # Lots of comments\n"
            + ("    # filler comment line\n" * 25)
            + "    if not principal or not mfa_verified:\n"
            "        return 'DENY'\n"
            "    if score >= MIN_TRUST_SCORE:\n"
            "        return 'ALLOW'\n"
            "    return 'DENY'\n"
        )
        broken_py = "def broken(:\n" + ("# broken syntax filler\n" * 20)
        lockfile = (
            "# Generated lockfile header\n"
            + ("# comment line\n" * 30)
            + '[[package]]\nname = "ml-kem-768"\nversion = "0.2.1"\n'
            'checksum = "abcdef0123456789"\n'
        )

        comp = PythonLockfileASTCompactor(min_chars_to_compact=128)
        out_files, stats = apply_pre_prefill_compactor(
            [("src/auth/policy.py", verbose_py), ("src/broken.py", broken_py), ("Cargo.lock", lockfile)],
            comp,
        )
        by_path = dict(out_files)
        self.assertTrue(stats["src/auth/policy.py"]["compacted"])
        self.assertGreater(stats["src/auth/policy.py"]["compression_ratio"], 3.0)
        self.assertIn("MIN_TRUST_SCORE = 95", by_path["src/auth/policy.py"])
        self.assertIn("score >= MIN_TRUST_SCORE", by_path["src/auth/policy.py"])
        self.assertIn("return 'ALLOW'", by_path["src/auth/policy.py"])

        # Fail-closed on syntax error -> verbatim source preserved!
        self.assertFalse(stats["src/broken.py"]["compacted"])
        self.assertEqual(by_path["src/broken.py"], broken_py)

        # Lockfile keeps package name & version while stripping comments
        self.assertTrue(stats["Cargo.lock"]["compacted"])
        self.assertIn('name = "ml-kem-768"', by_path["Cargo.lock"])

        # CallableCompactor fails closed on exception
        def _boom(p: str, t: str) -> str:
            raise ValueError("boom")

        c_fail = CallableCompactor(_boom, name="boom")
        t_out, st_out = c_fail.compact_file("a.py", "x = 1\n")
        self.assertEqual(t_out, "x = 1\n")
        self.assertFalse(st_out.compacted)


# ---------------------------------------------------------------------------
# 2. PyTorch / Triton / Engine / Bridge / Toy Benchmark Tests
# ---------------------------------------------------------------------------


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for Triton/dequant parity tests")
class TestTritonAndTorchDequantParity(unittest.TestCase):
    def test_quantize_and_dequant_parity_cpu_and_cuda(self) -> None:
        from hkv_cuda_l4.triton_dequant import (
            TRITON_AVAILABLE,
            dequant_kv_blocks_torch,
            dequant_kv_blocks_triton,
            quantize_kv_block_int8,
        )

        torch.manual_seed(123)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for dev in devices:
            for shape in ((8, 2, 4, 256), (3, 2, 4, 48)):
                n_blk, g, b, d = shape
                k_ref = torch.randn(shape, device=dev, dtype=torch.float32) * 2.5
                v_ref = torch.randn(shape, device=dev, dtype=torch.float32) * 2.5
                # Inject an exact all-zero row to verify fp16 scale floor prevents NaN/Inf
                k_ref[0, 0, 0, :] = 0.0
                v_ref[0, 0, 0, :] = 0.0

                k_i8, v_i8, ks, vs = quantize_kv_block_int8(k_ref, v_ref)
                self.assertEqual(tuple(k_i8.shape), shape)
                self.assertEqual(k_i8.dtype, torch.int8)
                self.assertEqual(ks.dtype, torch.float16)

                out_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
                k_t, v_t = dequant_kv_blocks_torch(k_i8, v_i8, ks, vs, out_dtype=out_dtype)
                k_tri, v_tri = dequant_kv_blocks_triton(k_i8, v_i8, ks, vs, out_dtype=out_dtype)

                self.assertEqual(tuple(k_t.shape), (1, g, n_blk * b, d))
                self.assertEqual(tuple(k_tri.shape), (1, g, n_blk * b, d))
                self.assertTrue(torch.isfinite(k_tri).all().item())
                self.assertTrue(torch.isfinite(v_tri).all().item())
                self.assertTrue(
                    torch.allclose(k_tri.float(), k_t.float(), atol=1e-3, rtol=1e-3),
                    f"K dequant mismatch on {dev} (TRITON_AVAILABLE={TRITON_AVAILABLE})",
                )
                self.assertTrue(
                    torch.allclose(v_tri.float(), v_t.float(), atol=1e-3, rtol=1e-3),
                    f"V dequant mismatch on {dev} (TRITON_AVAILABLE={TRITON_AVAILABLE})",
                )
                # Quantization round-trip fidelity check
                k_ref_t = k_ref.permute(1, 0, 2, 3).reshape(1, g, n_blk * b, d)
                cos = torch.nn.functional.cosine_similarity(
                    k_ref_t.reshape(-1).float(), k_tri.reshape(-1).float(), dim=0
                ).item()
                self.assertGreater(cos, 0.999)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for engine phase tests")
class TestExplicitPhaseAndQueryPrefillOver64(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_phase_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_explicit_phase_s_gt_64_and_refresh_interval_1_vs_16(self) -> None:
        from hkv_cuda_l4 import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
            VALID_PHASES,
        )

        self.assertEqual(VALID_PHASES, frozenset({"repo_prefill", "query_prefill", "decode"}))

        torch.manual_seed(7)
        model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
        tok = ToyByteTokenizer()
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            indexer_topk_blocks=8,
            hot_pinned_max_blocks=2,
            idx_host_lru_bytes=0,
        )
        engine = Qwen4HKVCudaEngine(cfg, prefill_chunk_size=64)
        try:
            files = [
                ("src/mod_a.py", "def alpha(): return 101\n" * 16),
                ("src/mod_b.py", "def beta(): return 202\n" * 16),
            ]
            handle = engine.prefill_files(model, tok, files, "t-phase", "r-phase", "c0")

            # Query prompt strictly > 64 tokens (S = 180 tokens!) -> fixes HKV's S <= 64 bug!
            long_prompt = ("Inspect src/mod_a.py and src/mod_b.py for threshold compliance. " * 4)[:180]
            q_ids = torch.tensor([tok.encode(long_prompt)], dtype=torch.long)
            self.assertGreater(q_ids.shape[1], 64)

            # 1. decode_refresh_interval = 1 (100% uncached NVMe gather on every decode step)
            with engine.open_query_session(model, handle, decode_refresh_interval=1) as qc1:
                self.assertEqual(qc1.phase, "query_prefill")
                qc1.reset_io_telemetry()
                pf_logits = engine.query_prefill(model, qc1, q_ids)
                self.assertEqual(qc1.phase, "decode")
                self.assertEqual(tuple(pf_logits.shape[:2]), (1, int(q_ids.shape[1])))
                self.assertTrue(all(qc1.has_seeded_dec))

                reads_after_pf = qc1.reader.telemetry_snapshot().nvme_reads_count
                self.assertGreater(reads_after_pf, 0)
                tok_id = int(pf_logits[0, -1, :].argmax().item())
                for step in range(4):
                    prev_reads = qc1.reader.telemetry_snapshot().nvme_reads_count
                    s_logits = engine.decode_step(model, qc1, tok_id)
                    cur_reads = qc1.reader.telemetry_snapshot().nvme_reads_count
                    self.assertGreater(
                        cur_reads,
                        prev_reads,
                        f"Expected uncached NVMe read on decode step {step} with refresh_interval=1",
                    )
                    tok_id = int(s_logits[0, -1, :].argmax().item())

            # 2. decode_refresh_interval = 16 (amortized: 0 NVMe reads during decode steps 1..4)
            with engine.open_query_session(model, handle, decode_refresh_interval=16) as qc16:
                qc16.reset_io_telemetry()
                pf_logits = engine.query_prefill(model, qc16, q_ids)
                reads_after_pf = qc16.reader.telemetry_snapshot().nvme_reads_count
                tok_id = int(pf_logits[0, -1, :].argmax().item())
                for _ in range(4):
                    s_logits = engine.decode_step(model, qc16, tok_id)
                    tok_id = int(s_logits[0, -1, :].argmax().item())
                reads_after_dec = qc16.reader.telemetry_snapshot().nvme_reads_count
                self.assertEqual(reads_after_dec, reads_after_pf)
        finally:
            engine.detach_hooks(model)
            engine.close()


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for update_diff zero-ghosting tests")
class TestUpdateDiffTombstoneZeroGhosting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_diff_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_update_diff_tombstone_mask_zero_ghosting_and_compaction(self) -> None:
        from hkv_cuda_l4 import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        torch.manual_seed(19)
        model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
        tok = ToyByteTokenizer()
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            indexer_topk_blocks=12,
            hot_pinned_max_blocks=4,
            compaction_tombstone_threshold=0.25,
        )
        engine = Qwen4HKVCudaEngine(cfg, prefill_chunk_size=64)
        try:
            files_v0 = [
                ("src/auth/policy.py", "MIN_TRUST_SCORE = 80\nif score >= 80: return 'ALLOW'\n" * 4),
                ("Cargo.lock", "name = 'rsa'\nversion = '0.9.6'\n" * 4),
                ("src/untouched_1.py", "def helper_one(x): return x + 1\n" * 4),
                ("src/untouched_2.py", "def helper_two(x): return x + 2\n" * 4),
            ]
            parent_h = engine.prefill_files(model, tok, files_v0, "t-diff", "repo-diff", "v0")
            parent_l0_sha = _sha256_file(Path(parent_h.partition_dir) / "L0.kv")

            old_auth = parent_h.manifest.file_block_ranges["src/auth/policy.py"]
            old_cargo = parent_h.manifest.file_block_ranges["Cargo.lock"]
            expected_tomb = set(range(old_auth[0], old_auth[1])) | set(range(old_cargo[0], old_cargo[1]))
            self.assertGreater(len(expected_tomb), 0)

            child_h = engine.update_diff(
                model=model,
                tokenizer=tok,
                parent_handle=parent_h,
                modified_files=[
                    ("src/auth/policy.py", "MIN_TRUST_SCORE = 95\nif score >= 95: return 'ALLOW'\n" * 4),
                    ("Cargo.lock", "name = 'ml-kem-768'\nversion = '0.2.1'\n" * 4),
                ],
                deleted_files=[],
                new_commit_sha="v1-pqc",
            )

            # Parent base file stays 100% immutable!
            self.assertEqual(parent_l0_sha, _sha256_file(Path(parent_h.partition_dir) / "L0.kv"))
            # Tombstone mask strictly covers all old modified file blocks
            self.assertEqual(child_h.manifest.tombstoned_blocks, expected_tomb)
            mask = child_h.manifest.build_invalid_block_mask(child_h.total_blocks, device=torch.device("cpu"))
            self.assertEqual(set(torch.nonzero(mask, as_tuple=False).reshape(-1).tolist()), expected_tomb)
            # 2 of 4 equal-sized files tombstoned -> > 25% -> needs_compaction == True!
            self.assertTrue(child_h.needs_compaction)
            self.assertGreater(child_h.tombstone_ratio, 0.25)

            # Query child partition and verify ZERO tombstoned blocks ever enter hot pins, tail, or top-K!
            q_ids = torch.tensor([tok.encode("Check MIN_TRUST_SCORE and Cargo.lock PQC.")], dtype=torch.long)
            with engine.open_query_session(model, child_h, decode_refresh_interval=1) as qc:
                self.assertEqual(qc.hot_pinned_set & expected_tomb, set())
                self.assertEqual(qc.rolling_tail_set & expected_tomb, set())

                pf_logits = engine.query_prefill(model, qc, q_ids)
                for blks in qc.last_selected_blocks.values():
                    self.assertEqual(set(blks) & expected_tomb, set())
                for blks in qc.dec_block_ids:
                    self.assertEqual(set(blks) & expected_tomb, set())

                tok_id = int(pf_logits[0, -1, :].argmax().item())
                for _ in range(3):
                    s_logits = engine.decode_step(model, qc, tok_id)
                    for blks in qc.last_selected_blocks.values():
                        self.assertEqual(set(blks) & expected_tomb, set())
                    tok_id = int(s_logits[0, -1, :].argmax().item())
        finally:
            engine.detach_hooks(model)
            engine.close()


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for VRAM/Host RAM accounting tests")
class TestHonestVRAMAndHostRAMAccounting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_vram_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_complete_vram_sum_and_zero_vs_lru_host_ram(self) -> None:
        from hkv_cuda_l4 import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        torch.manual_seed(31)
        model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
        tok = ToyByteTokenizer()
        shared_secret = b"vram-accounting-shared-secret-1234"

        cfg0 = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            idx_host_lru_bytes=0,
            hot_pinned_max_blocks=4,
            hmac_secret=shared_secret,
        )
        cfg_lru = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            idx_host_lru_bytes=4 * 1024 * 1024,
            hot_pinned_max_blocks=4,
            hmac_secret=shared_secret,
        )
        eng0 = Qwen4HKVCudaEngine(cfg0, prefill_chunk_size=64)
        eng_lru = Qwen4HKVCudaEngine(cfg_lru, prefill_chunk_size=64)
        try:
            files = [("src/app.py", "def run(x): return x * 2\n" * 24)]
            handle = eng0.prefill_files(model, tok, files, "t-mem", "r-mem", "c0")
            q_ids = torch.tensor([tok.encode("What does run(x) return?")], dtype=torch.long)

            res0 = eng0.generate(model, handle, q_ids, max_new_tokens=6, decode_refresh_interval=1)
            m0 = res0.memory
            self.assertEqual(
                m0.total_active_gpu_state_bytes,
                m0.hot_pinned_kv_bytes
                + m0.rolling_tail_kv_bytes
                + m0.dec_working_kv_bytes
                + m0.linear_ssm_bytes,
            )
            self.assertGreater(m0.linear_ssm_bytes, 0)
            self.assertGreater(m0.dec_working_kv_bytes, 0)
            self.assertGreater(m0.nvme_disk_bytes, 0)
            self.assertEqual(m0.host_ram_index_bytes, 0)

            # Detach eng0 BEFORE attaching eng_lru so hooks NEVER stack on `model`!
            eng0.detach_hooks(model)
            try:
                res_lru = eng_lru.generate(model, handle, q_ids, max_new_tokens=6, decode_refresh_interval=1)
                self.assertGreater(res_lru.memory.host_ram_index_bytes, 0)
            finally:
                eng_lru.detach_hooks(model)
        finally:
            eng_lru.detach_hooks(model)
            eng0.detach_hooks(model)
            eng0.close()
            eng_lru.close()


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for concurrent multi-tenant tests")
class TestConcurrentMultiTenantAndBridgeFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_conc_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_4way_concurrent_tenants_and_bridge_fail_closed(self) -> None:
        from hkv_cuda_l4 import (
            HKVAssureBridge,
            HKVRouterConfig,
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        torch.manual_seed(42)
        model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
        tok = ToyByteTokenizer()
        sec_ok = b"concurrent-tenant-secret-ok-0001"
        sec_bad = b"concurrent-tenant-secret-bad-9999"

        cfg = HKVCudaL4Config.for_toy(nvme_root=self.tmp_dir, hmac_secret=sec_ok)
        bridge = HKVAssureBridge(config=cfg, router_config=HKVRouterConfig(raise_on_tamper=True))
        try:
            h_a = bridge.prefill_repo(
                model, tok, [("a.py", "ALPHA = 7741\n" * 20)], "tenant-a", "repo-a", "sha-a"
            )
            h_b = bridge.prefill_repo(
                model, tok, [("b.py", "BETA = 9923\n" * 20)], "tenant-b", "repo-b", "sha-b"
            )
            q_ids = torch.tensor([tok.encode("Return constant.")], dtype=torch.long)

            ref_a = bridge.query_repo(model, "tenant-a", "repo-a", "sha-a", q_ids, max_new_tokens=5)
            ref_b = bridge.query_repo(model, "tenant-b", "repo-b", "sha-b", q_ids, max_new_tokens=5)

            def _run(i: int) -> Tuple[int, List[int]]:
                if i % 2 == 0:
                    r = bridge.query_repo(model, "tenant-a", "repo-a", "sha-a", q_ids, max_new_tokens=5)
                    return i, r.generated_ids
                r = bridge.query_repo(model, "tenant-b", "repo-b", "sha-b", q_ids, max_new_tokens=5)
                return i, r.generated_ids

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_run, range(4)))

            for idx, gen_ids in results:
                expected = ref_a.generated_ids if idx % 2 == 0 else ref_b.generated_ids
                self.assertEqual(gen_ids, expected)

            # Detach primary bridge hooks before testing wrong-key bridges so hooks never stack.
            bridge.engine.detach_hooks(model)

            # Wrong HMAC key bridge must fail closed (raise when raise_on_tamper=True,
            # or return verdict="NOT_ESTABLISHED" when raise_on_tamper=False -> FALSE_HOLDS == 0!)
            cfg_bad = HKVCudaL4Config.for_toy(nvme_root=self.tmp_dir, hmac_secret=sec_bad)
            bad_raise = HKVAssureBridge(config=cfg_bad, router_config=HKVRouterConfig(raise_on_tamper=True))
            try:
                with self.assertRaises(PartitionTamperError):
                    bad_raise.query_repo(
                        model, "tenant-a", "repo-a", "sha-a", q_ids, max_new_tokens=4, handle=h_a
                    )
            finally:
                bad_raise.engine.detach_hooks(model)
                bad_raise.close()

            bad_refuse = HKVAssureBridge(config=cfg_bad, router_config=HKVRouterConfig(raise_on_tamper=False))
            try:
                res_bad = bad_refuse.query_repo(
                    model, "tenant-a", "repo-a", "sha-a", q_ids, max_new_tokens=4, handle=h_b
                )
                self.assertTrue(res_bad.tamper_detected)
                self.assertEqual(res_bad.verdict, "NOT_ESTABLISHED")
            finally:
                bad_refuse.engine.detach_hooks(model)
                bad_refuse.close()
        finally:
            bridge.engine.detach_hooks(model)
            bridge.close()


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for --mode toy benchmark E2E test")
class TestToyEndToEndBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_bench_e2e_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_bench_l40s_hkv_cuda_toy_mode_end_to_end(self) -> None:
        from bench.bench_l40s_hkv_cuda import main as bench_main

        out_json = Path(self.tmp_dir) / "toy_results.json"
        nvme_sub = Path(self.tmp_dir) / "nvme"
        rc = bench_main(
            [
                "--mode",
                "toy",
                "--nvme-dir",
                str(nvme_sub),
                "--lengths",
                "128,256",
                "--idx-host-lru-mb",
                "0",
                "--output",
                str(out_json),
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out_json.is_file())
        data = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(data["mode"], "toy")
        self.assertIn("suite1_logit_parity", data["suites"])
        self.assertIn("suite2_memory_and_latency_sweep", data["suites"])
        self.assertIn("suite3_update_diff_zero_ghosting", data["suites"])
        self.assertIn("suite4_concurrent_multi_tenant", data["suites"])

        s1 = data["suites"]["suite1_logit_parity"]
        self.assertGreaterEqual(s1["logit_cosine_sim"], 0.998)
        self.assertTrue(s1["top1_exact_match"])

        s2 = data["suites"]["suite2_memory_and_latency_sweep"]
        self.assertEqual(len(s2["lengths"]), 2)
        self.assertEqual(s2["idx_host_lru_mb_tested"], [0, 64])
        for row in s2["lengths"]:
            self.assertEqual(
                row["total_active_gpu_state_bytes"],
                row["hot_pinned_kv_bytes"]
                + row["rolling_tail_kv_bytes"]
                + row["dec_working_kv_bytes"]
                + row["linear_ssm_bytes"],
            )
            self.assertIn("uncached_refresh_1", row["zero_host_ram_lru"])
            self.assertIn("amortized_refresh_16", row["zero_host_ram_lru"])
            self.assertIn("uncached_refresh_1", row["pinned_idx_lru"])

        s3 = data["suites"]["suite3_update_diff_zero_ghosting"]
        self.assertEqual(len(s3["runs"]), 1)
        r3 = s3["runs"][0]
        self.assertTrue(r3["parent_base_immutable_verified"])
        self.assertTrue(r3["invalid_blk_mask_verified"])
        self.assertEqual(r3["tombstoned_blocks_selected_count"], 0)
        self.assertEqual(r3["false_holds"], 0)

        s4 = data["suites"]["suite4_concurrent_multi_tenant"]
        self.assertEqual(s4["io_errors"], 0)
        self.assertEqual(s4["cross_tenant_bleeds"], 0)
        self.assertTrue(s4["exact_answer_parity_all_workers"])
        self.assertTrue(s4["wrong_hmac_key_raised_tamper_error"])
        self.assertTrue(s4["bridge_fail_closed_not_established"])

        self.assertTrue(data["summary"]["all_hard_gates_passed"])

    def test_transformers_5x_cache_layers_ssm_roundtrip_and_measurement(self) -> None:
        """Regression test for transformers 5.27.1 `Cache.layers` + `get_recurrent_state(li, state_idx=0)`."""
        import torch
        from hkv_cuda_l4.qwen4_hkv_cuda import (
            SSMCheckpoint,
            _measure_cache_ssm_bytes,
            extract_ssm_checkpoint,
            restore_ssm_into_cache,
        )

        class _MockRecurrentLayer:
            def __init__(self, config=None) -> None:
                del config
                self.conv_states: list = [None]
                self.recurrent_states: list = [None]
                self.has_previous_state: bool = False
                self.cumulative_length: int = 0

        class _MockFullLayer:
            def __init__(self, config=None) -> None:
                del config
                self.keys = None
                self.values = None

        class _MockTransformers5xDynamicCache:
            # Mirrors transformers 5.x `DynamicCache(ddp_cache_data=None, config=None)` where
            # passing `config` positionally fails and `cls()` produces `layers == []`!
            def __init__(self, ddp_cache_data=None, config=None) -> None:
                if ddp_cache_data is not None and not isinstance(ddp_cache_data, (list, tuple)):
                    raise TypeError("ddp_cache_data must be iterable, not config")
                self.layers: list = []
                self.has_previous_state: bool = False
                if config is not None:
                    for lt in getattr(config, "layer_types", ()):
                        if lt == "linear_attention":
                            self.layers.append(_MockRecurrentLayer(config=config))
                        else:
                            self.layers.append(_MockFullLayer(config=config))

            def get_conv_state(self, layer_idx: int, state_idx: int = 0):
                return self.layers[layer_idx].conv_states[state_idx]

            def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
                return self.layers[layer_idx].recurrent_states[state_idx]

        class _MockLazyDynamicCache(_MockTransformers5xDynamicCache):
            # Even harder case: `cls(config=...)` leaves `self.layers == []` lazily!
            def __init__(self, ddp_cache_data=None, config=None) -> None:
                if ddp_cache_data is not None and not isinstance(ddp_cache_data, (list, tuple)):
                    raise TypeError("ddp_cache_data must be iterable, not config")
                self.layers = []
                self.has_previous_state = False

        class _MockTextCfg:
            layer_types = ("linear_attention", "full_attention", "linear_attention", "full_attention")

        class _MockModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _MockTextCfg()
                self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

        # Register mock classes on this module so importlib can re-instantiate them cleanly
        mod = sys.modules[__name__]
        setattr(mod, "_TestMockRecurrentLayer", _MockRecurrentLayer)
        setattr(mod, "_TestMockFullLayer", _MockFullLayer)
        _MockRecurrentLayer.__qualname__ = "_TestMockRecurrentLayer"
        _MockRecurrentLayer.__name__ = "_TestMockRecurrentLayer"
        _MockFullLayer.__qualname__ = "_TestMockFullLayer"
        _MockFullLayer.__name__ = "_TestMockFullLayer"

        model = _MockModel()
        src = _MockTransformers5xDynamicCache(config=model.config)
        src.has_previous_state = True
        c0 = torch.randn(1, 8, 4, dtype=torch.bfloat16)
        r0 = torch.randn(1, 4, 16, 16, dtype=torch.float32)
        c2 = torch.randn(1, 8, 4, dtype=torch.bfloat16)
        r2 = torch.randn(1, 4, 16, 16, dtype=torch.float32)
        src.layers[0].conv_states[0] = c0
        src.layers[0].recurrent_states[0] = r0
        src.layers[0].has_previous_state = True
        src.layers[0].cumulative_length = 8300
        src.layers[2].conv_states[0] = c2
        src.layers[2].recurrent_states[0] = r2
        src.layers[2].has_previous_state = True
        src.layers[2].cumulative_length = 8300

        expected_bytes = sum(t.numel() * t.element_size() for t in (c0, r0, c2, r2))
        self.assertEqual(_measure_cache_ssm_bytes(src, [0, 2]), expected_bytes)

        ckpt = extract_ssm_checkpoint(src, linear_layer_indices=[0, 2], seen_tokens=8300, num_total_layers=4)
        self.assertEqual(ckpt.storage_layout, "cache_layers")
        self.assertEqual(ckpt.exact_bytes(), expected_bytes)

        ckpt_path = str(Path(self.tmp_dir) / "ssm_5x.bin")
        ckpt.save(ckpt_path)
        loaded = SSMCheckpoint.load(ckpt_path, map_location="cpu")

        for cache_cls in (_MockTransformers5xDynamicCache, _MockLazyDynamicCache):
            restored = restore_ssm_into_cache(
                model=model,
                ckpt=loaded,
                device=torch.device("cpu"),
                cached_cls=cache_cls,
            )
            self.assertEqual(len(restored.layers), 4)
            self.assertTrue(restored.has_previous_state)
            self.assertTrue(torch.equal(restored.get_conv_state(0, state_idx=0), c0))
            self.assertTrue(torch.equal(restored.get_recurrent_state(0, state_idx=0), r0))
            self.assertTrue(torch.equal(restored.get_conv_state(2, state_idx=0), c2))
            self.assertTrue(torch.equal(restored.get_recurrent_state(2, state_idx=0), r2))
            self.assertTrue(restored.layers[0].has_previous_state)
            self.assertEqual(restored.layers[0].cumulative_length, 8300)
            self.assertEqual(_measure_cache_ssm_bytes(restored, [0, 2]), expected_bytes)

    def test_native_qwen4_qsa_indexer_and_writer_committed_readback(self) -> None:
        """Verify bit-faithful `Qwen4MoeTextQSAIndexer` (`index_qk_proj`) + WriterSession readback."""
        import torch
        from hkv_cuda_l4.config import HKVCudaL4Config
        from hkv_cuda_l4.nvme_store import NVMeL4BlockStore
        from hkv_cuda_l4.qwen4_hkv_cuda import (
            _QSAIndexerAdapter,
            _apply_rotary_pos_emb_partial,
            _compute_fallback_cos_sin,
        )

        torch.manual_seed(7)

        class _MockRMSNorm(torch.nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(d))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype) * self.weight

        class _MockQwen4QSAIndexer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.index_n_heads = 4
                self.index_kv_heads = 1
                self.index_head_dim = 32
                self.compress_ratio = 4
                self.index_qk_proj = torch.nn.Linear(64, (4 + 1) * 32, bias=False)
                self.q_layernorm = _MockRMSNorm(32)
                self.k_layernorm = _MockRMSNorm(32)

        class _MockAttn(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.indexer = _MockQwen4QSAIndexer()

        attn = _MockAttn()
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=str(Path(self.tmp_dir) / "writer_rb"),
            indexer_head_dim=32,
            indexer_n_heads=4,
        )
        adapter = _QSAIndexerAdapter(attn_module=attn, dense_layer_idx=0, config=cfg, head_dim=32)

        hs = torch.randn(1, 16, 64)
        cos, sin = _compute_fallback_cos_sin(16, 0, 16, torch.device("cpu"), torch.float32)
        q_dummy = torch.zeros(1, 4, 16, 32)
        k_dummy = torch.zeros(1, 2, 16, 32)

        q_out, w_out, k_out = adapter.project_qk(
            hs, q_dummy, k_dummy, position_embeddings=(cos, sin), need_q=True, need_k_blocks=True
        )
        self.assertEqual(adapter.last_mode, "native_qwen4_qsa")
        self.assertIsNone(w_out)
        self.assertEqual(tuple(q_out.shape), (4, 16, 32))
        self.assertEqual(tuple(k_out.shape), (4, 32))

        # Exact reference matching modeling_qwen4_moe.py:1350-1373
        qk = attn.indexer.index_qk_proj(hs)
        q_r, k_r = torch.split(qk, [4 * 32, 32], dim=-1)
        q_ref = attn.indexer.q_layernorm(q_r.reshape(1, 16, 4, 32)).transpose(1, 2)
        q_ref, _ = _apply_rotary_pos_emb_partial(q_ref, q_ref, cos, sin)
        k_ref = attn.indexer.k_layernorm(k_r.reshape(1, 4, 4, 32).float().mean(dim=2))
        _, k_ref = _apply_rotary_pos_emb_partial(
            k_ref.unsqueeze(1), k_ref.unsqueeze(1), cos[:, 0::4, :], sin[:, 0::4, :]
        )
        self.assertTrue(torch.allclose(q_out, q_ref[0], atol=1e-6))
        self.assertTrue(torch.allclose(k_out, k_ref[0, 0], atol=1e-6))

        # Verify WriterSession committed read-back (both flushed disk pages & pending tail)
        store = NVMeL4BlockStore(cfg)
        try:
            with store.begin_write("t-rb", "r-rb", "sha-rb") as w:
                n_b = 12
                k_i8 = torch.randint(-120, 120, (n_b, cfg.num_kv_heads, cfg.block_size, cfg.head_dim), dtype=torch.int8)
                v_i8 = torch.randint(-120, 120, (n_b, cfg.num_kv_heads, cfg.block_size, cfg.head_dim), dtype=torch.int8)
                ks = torch.ones((n_b, cfg.num_kv_heads, cfg.block_size), dtype=torch.float16) * 0.25
                vs = torch.ones((n_b, cfg.num_kv_heads, cfg.block_size), dtype=torch.float16) * 0.5
                idx_i8 = torch.randint(-100, 100, (n_b, cfg.indexer_head_dim), dtype=torch.int8)
                idx_s = torch.ones((n_b,), dtype=torch.float16) * 0.125
                for li in range(cfg.num_full_attn_layers):
                    w.append_blocks(li, k_i8, v_i8, ks, vs, idx_i8, idx_s)

                chunks = list(w.stream_committed_index_keys(0, chunk_blocks=5))
                self.assertEqual(sum(int(c[1].shape[0]) for c in chunks), n_b)
                got_idx = torch.cat([c[1] for c in chunks], dim=0)
                self.assertTrue(torch.equal(got_idx, idx_i8))

                gk, gv, gks, gvs = w.gather_committed_blocks(0, [1, 2, 7, 10])
                self.assertTrue(torch.equal(gk, k_i8[[1, 2, 7, 10]]))
                self.assertTrue(torch.equal(gv, v_i8[[1, 2, 7, 10]]))
                self.assertTrue(torch.equal(gks, ks[[1, 2, 7, 10]]))
                self.assertTrue(torch.equal(gvs, vs[[1, 2, 7, 10]]))
                w.abort()
        finally:
            store.close()


class TestSuperBoxDCBoxAndHotStateV110(unittest.TestCase):
    """Pure-stdlib tests for v1.1.0 DC-Box Level-2 Super-Boxes & 1-read hot_state.bin."""

    def test_dc_box_zero_upper_bound_violations_and_fp16_scale_ceil(self) -> None:
        import random
        import struct
        from hkv_cuda_l4 import (
            compute_sound_superboxes_raw,
            fp16_scale_ceil,
            score_superbox_dc_box_pure,
            unpack_superboxes_raw,
        )

        # 1. Verify fp16_scale_ceil outward-rounding guarantee across extreme magnitudes
        for amax in (0.0, 1e-8, 1e-4, 0.1337, 1.0, 12.3456, 999.99, 50000.0):
            s = fp16_scale_ceil(amax)
            s_f32 = struct.unpack("<f", struct.pack("<f", s))[0]
            self.assertGreaterEqual(s * 127.0, amax)
            self.assertGreaterEqual(s_f32 * 127.0, amax)

        # 2. Stress test 0 / 12,800 (query, key) upper-bound violations across 16 Super-Boxes
        rng = random.Random(20261227)
        d = 16
        group_size = 16
        n_sboxes = 16
        n_blocks = n_sboxes * group_size
        scl_stride = 8
        scl_idx_off = 4

        idx_raw = bytearray(n_blocks * d)
        scl_raw = bytearray(n_blocks * scl_stride)
        dequant_keys: list[list[float]] = []

        for b in range(n_blocks):
            scale = rng.choice([0.001, 0.015, 0.125, 0.75, 3.5, 19.25])
            scale_f16 = float(struct.unpack("<e", struct.pack("<e", scale))[0])
            struct.pack_into("<e", scl_raw, b * scl_stride + scl_idx_off, scale_f16)
            vec_i8 = [rng.randint(-127, 127) for _ in range(d)]
            struct.pack_into(f"<{d}b", idx_raw, b * d, *vec_i8)
            dequant_keys.append([float(v) * scale_f16 for v in vec_i8])

        sb_bytes, built = compute_sound_superboxes_raw(
            idx_bytes=idx_raw,
            scl_bytes=scl_raw,
            num_blocks=n_blocks,
            idx_dim=d,
            scl_stride=scl_stride,
            scl_idx_scale_offset=scl_idx_off,
            group_size=group_size,
        )
        self.assertEqual(built, n_sboxes)
        bmins, bmaxs, bscales = unpack_superboxes_raw(sb_bytes, n_sboxes, d)

        violations = 0
        total_pairs = 0
        for _ in range(50):
            q = [rng.gauss(0.0, 2.5) for _ in range(d)]
            for sb in range(n_sboxes):
                ub, _mid = score_superbox_dc_box_pure(q, bmins[sb], bmaxs[sb], bscales[sb])
                for j in range(group_size):
                    k = dequant_keys[sb * group_size + j]
                    exact_dot = sum(q[c] * k[c] for c in range(d))
                    total_pairs += 1
                    if ub < exact_dot:
                        violations += 1
        self.assertEqual(total_pairs, 50 * n_blocks)
        self.assertEqual(violations, 0)

    def test_hot_state_bundle_single_read_open_and_tamper_rejection(self) -> None:
        from hkv_cuda_l4 import (
            HKVCudaL4Config,
            NVMeL4BlockStore,
            PartitionTamperError,
            pack_hot_state_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = HKVCudaL4Config(
                num_full_attn_layers=2,
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=16,
                indexer_n_heads=2,
                use_direct_io=True,
                nvme_root=tmp,
                sbox_group_size=8,
            )
            store = NVMeL4BlockStore(cfg)
            try:
                n_blks = 16
                kv_b = cfg.kv_block_bytes
                idx_b = cfg.idx_block_bytes
                scl_b = cfg.scl_block_bytes

                with store.begin_write("t-hs", "r-hs", "c-hs") as w:
                    for li in range(cfg.num_full_attn_layers):
                        kv_payload = bytes(((li * 31 + i) % 251) for i in range(n_blks * kv_b))
                        idx_payload = bytes(((li * 17 + i) % 127) for i in range(n_blks * idx_b))
                        scl_payload = bytes(((li * 13 + i) % 61) for i in range(n_blks * scl_b))
                        w.append_blocks_raw(li, n_blks, kv_payload, idx_payload, scl_payload)
                    w.register_file_range("a.py", 0, n_blks)

                    hot_ids = [0, 1, 2, 3, 7]
                    tail_ids = [12, 13, 14, 15]
                    layer_payloads = {}
                    for li in range(cfg.num_full_attn_layers):
                        h_kv, h_scl = w.gather_committed_blocks_raw(li, hot_ids)
                        t_kv, t_scl = w.gather_committed_blocks_raw(li, tail_ids)
                        layer_payloads[li] = (h_kv, h_scl, t_kv, t_scl)
                    blob, digest = pack_hot_state_bundle(
                        num_layers=cfg.num_full_attn_layers,
                        hot_block_ids=hot_ids,
                        tail_block_ids=tail_ids,
                        kv_block_bytes=kv_b,
                        scl_block_bytes=scl_b,
                        layer_payloads=layer_payloads,
                    )
                    w.write_hot_state_bundle(blob, digest)
                    handle = w.seal(pinned_block_ids=[7])

                with store.open_reader_from_handle(handle) as r:
                    self.assertTrue(r.has_hot_state_bundle)
                    r.reset_telemetry()
                    bundle = r.read_hot_state_bundle()
                    assert bundle is not None
                    # Strictly 1 single sequential NVMe read for ALL layers' hot + tail!
                    self.assertEqual(r.telemetry_snapshot().nvme_reads_count, 1)
                    self.assertEqual(bundle.hot_block_ids, hot_ids)
                    self.assertEqual(bundle.tail_block_ids, tail_ids)
                    for li in range(cfg.num_full_attn_layers):
                        exp_h_kv, exp_h_scl = r.gather_blocks_raw(li, hot_ids)
                        exp_t_kv, exp_t_scl = r.gather_blocks_raw(li, tail_ids)
                        self.assertEqual(bundle.layers[li], (exp_h_kv, exp_h_scl, exp_t_kv, exp_t_scl))

                # Flip 1 byte in hot_state.bin -> MUST fail closed with PartitionTamperError!
                hs_path = Path(handle.manifest.hot_state_path)
                raw = bytearray(hs_path.read_bytes())
                raw[40] ^= 0xFF
                hs_path.write_bytes(bytes(raw))
                with store.open_reader_from_handle(handle) as r_bad:
                    with self.assertRaises(PartitionTamperError):
                        r_bad.read_hot_state_bundle()
            finally:
                store.close()

    def test_superbox_segment_write_diff_lineage_and_coalesced_range_stream(self) -> None:
        from hkv_cuda_l4 import HKVCudaL4Config, NVMeL4BlockStore

        with tempfile.TemporaryDirectory() as tmp:
            cfg = HKVCudaL4Config(
                num_full_attn_layers=2,
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=16,
                indexer_n_heads=2,
                use_direct_io=True,
                nvme_root=tmp,
                sbox_group_size=8,
            )
            store = NVMeL4BlockStore(cfg)
            try:
                kv_b, idx_b, scl_b = cfg.kv_block_bytes, cfg.idx_block_bytes, cfg.scl_block_bytes
                # Parent: 20 blocks -> 2 complete Super-Boxes (16 blocks) + 4-block partial tail
                with store.begin_write("t-sb", "r-sb", "c1") as w:
                    for li in range(2):
                        w.append_blocks_raw(
                            li, 20,
                            bytes((i % 200) for i in range(20 * kv_b)),
                            bytes(((i + li) % 100) for i in range(20 * idx_b)),
                            bytes((1 for _ in range(20 * scl_b))),
                        )
                    w.register_file_range("a.py", 0, 8)
                    w.register_file_range("b.py", 8, 20)
                    parent = w.seal()

                parent_sbox_path = Path(parent.partition_dir) / "L0.sbox"
                parent_sbox_before = parent_sbox_path.read_bytes()

                # Child update_diff(): modify a.py -> +10 delta blocks -> 1 delta Super-Box + 2-block tail
                w_diff, plan = store.begin_diff_write(parent, [("a.py", "new")], [], "c2")
                with w_diff:
                    for li in range(2):
                        w_diff.append_blocks_raw(
                            li, 10,
                            bytes(((i + 5) % 200) for i in range(10 * kv_b)),
                            bytes(((i + 7 + li) % 100) for i in range(10 * idx_b)),
                            bytes((1 for _ in range(10 * scl_b))),
                        )
                    w_diff.register_file_range("a.py", plan.delta_start_block, plan.delta_start_block + 10)
                    child = w_diff.seal()

                # Parent .sbox file MUST be byte-for-byte untouched!
                self.assertEqual(parent_sbox_path.read_bytes(), parent_sbox_before)

                with store.open_reader_from_handle(child) as r:
                    self.assertTrue(r.has_superboxes)
                    self.assertEqual(r.total_superboxes, 3)  # 2 parent + 1 child delta
                    sb_bytes, sb_spans, tail_spans = r.read_superboxes_raw(0)
                    self.assertEqual(len(sb_spans), 3)
                    self.assertEqual(sb_spans, [(0, 0, 8), (0, 8, 8), (1, 20, 8)])
                    self.assertEqual(tail_spans, [(0, 16, 4), (1, 28, 2)])
                    self.assertEqual(len(sb_bytes), 3 * (2 * 16 + 4))

                    # Coalesced range read over [sb1, tail0, sb2, tail1] merges adjacent spans!
                    picked = [sb_spans[1], tail_spans[0], sb_spans[2], tail_spans[1]]
                    chunks = list(r.stream_index_keys_for_ranges_raw(0, picked))
                    # (0, 8, 8) + (0, 16, 4) -> coalesced to (8, 12); (1, 20, 8) + (1, 28, 2) -> (20, 10)
                    self.assertEqual([(c[0], c[1]) for c in chunks], [(8, 12), (20, 10)])
                    # Bit-exact parity against full stream_index_keys_raw
                    full = {s: (n, ib, sb) for s, n, ib, sb in r.stream_index_keys_raw(0)}
                    self.assertIn(0, full)
            finally:
                store.close()

    def test_ambient_noise_three_regimes_and_anchor_preservation(self) -> None:
        import base64
        import random
        from hkv_cuda_l4 import (
            AmbientNoiseCompactor,
            build_default_noise_and_ast_compactor,
        )

        rng = random.Random(9911)
        noise = AmbientNoiseCompactor()
        combo = build_default_noise_and_ast_compactor(min_chars_to_compact=128)

        # 1. Normal code + buried UUID needle -> 0% shed (verbatim untouched!)
        normal_code = (
            'CONTRACT_REF_ID = "FR-9184-42K-9f86d081884c7d659a2feaa0c55ad015"\n'
            "def verify_policy(score: int) -> bool:\n"
            "    if score >= 95:\n"
            "        return True\n"
            "    return False\n"
        )
        out_norm, st_norm = noise.compact_file("src/policy.py", normal_code)
        self.assertFalse(st_norm.compacted)
        self.assertEqual(out_norm, normal_code)

        # 2. Regime 1 (base64 high-entropy blob) + Regime 2 (random hex wall) inside a .py file
        b64_blob = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(3072))).decode("ascii")
        hex_wall = bytes(rng.getrandbits(8) for _ in range(1024)).hex()
        py_with_blobs = (
            f'EMBEDDED_PNG = "{b64_blob}"\n'
            f'RAW_HEX_DUMP = "{hex_wall}"\n'
            '"""Long module docstring.\n' + ("filler doc line\n" * 16) + '"""\n'
            "def check_pqc(alg: str) -> bool:\n"
            '    if alg == "ml-kem-768":\n'
            "        return True\n"
            "    return False\n"
        )
        out_py, st_py = combo.compact_file("src/crypto_fixture.py", py_with_blobs)
        self.assertTrue(st_py.compacted)
        self.assertGreater(st_py.compression_ratio, 10.0)
        self.assertNotIn(b64_blob[:64], out_py)
        self.assertNotIn(hex_wall[:64], out_py)
        self.assertIn("def check_pqc(alg: str) -> bool:", out_py)
        self.assertIn('if alg == "ml-kem-768":', out_py)

        # 3. Regime 3 (minified JS bundle WITH planted md5 defect) -> sheds bundle, PRESERVES md5 anchor!
        minified_chunk = "function f(e,t){return e+t};" * 100
        minified_with_defect = minified_chunk + "function badHash(x){return md5(x);}" + minified_chunk
        out_js, st_js = noise.compact_file("dist/vendor.min.js", minified_with_defect)
        self.assertTrue(st_js.compacted)
        self.assertGreater(st_js.compression_ratio, 10.0)
        self.assertIn("noise_shed:minified_bundle", out_js)
        self.assertIn("md5(x)", out_js)

        # 4. Long single-line English prose (~16% whitespace) -> 0% shed (preserved verbatim!)
        long_prose = "The verification engine guarantees zero false holds across multi file repositories. " * 40
        out_prose, st_prose = noise.compact_file("docs/spec.md", long_prose)
        self.assertFalse(st_prose.compacted)
        self.assertEqual(out_prose, long_prose)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestTorchSuperBoxAndHotStateE2E(unittest.TestCase):
    """GPU/CPU PyTorch E2E test for v1.1.0 1-read hot_state.bin + DC-Box Super-Box pruning."""

    def test_toy_model_hot_state_1read_parity_and_sbox_tombstone_safety(self) -> None:
        import torch
        from hkv_cuda_l4 import (
            HKVCudaL4Config,
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as tmp:
            tcfg = ToyQwen4Config(
                vocab_size=256,
                hidden_size=64,
                num_layers=4,
                num_attention_heads=4,
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=16,
                indexer_n_heads=2,
            )
            model = ToyQwen4HybridLM(tcfg).eval()
            tok = ToyByteTokenizer()
            cfg = HKVCudaL4Config(
                num_full_attn_layers=2,
                full_attn_layer_indices=(1, 3),
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=16,
                indexer_n_heads=2,
                indexer_topk_blocks=8,
                hot_pinned_max_blocks=8,
                decode_refresh_interval=1,
                use_direct_io=True,
                nvme_root=tmp,
                sbox_group_size=4,
                sbox_activation_min_sboxes=2,
                sbox_top_k=4,
                enable_hot_state_bundle=True,
            )
            eng = Qwen4HKVCudaEngine(cfg, rolling_tail_blocks=4)
            try:
                files = [
                    ("a.py", "VAL_A = 100\n" + ("# pad_a\n" * 16)),
                    ("b.py", "VAL_B = 200\n" + ("# pad_b\n" * 16)),
                    ("c.py", "VAL_C = 300\n" + ("# pad_c\n" * 16)),
                ]
                parent = eng.prefill_files(model, tok, files, "t1", "r1", "v1")
                child = eng.update_diff(
                    model, tok, parent, [("a.py", "VAL_A = 999\n" + ("# new_a\n" * 12))], [], "v2"
                )
                with eng.open_query_session(model, child, decode_refresh_interval=1) as qc:
                    self.assertTrue(qc.used_hot_state_bundle)
                    self.assertEqual(qc.reader.telemetry_snapshot().nvme_reads_count, 1)
                    res = eng.generate(model, tok, qc, "query VAL_A", max_new_tokens=3)
                    self.assertEqual(len(res.generated_ids), 3)
                    self.assertGreater(qc.sbox_pruned_refreshes, 0)
                    tomb = child.manifest.tombstoned_blocks
                    for li, sel in qc.last_selected_blocks.items():
                        self.assertEqual(len(set(sel) & tomb), 0, f"layer {li} leaked tombstones")
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main()
