# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Symbolia. All rights reserved.

"""Adversarial tests for the 4 pure-O(1) NVMe & tiling optimizations (v1.3.0):

1. Exact bounded row-tiling (`plan_exact_cold_block_tiles`) — 0 dropped winners at O(1) VRAM.
2. Super-Box default activation (~1M tokens), fragmentation guard, parallel span reads,
   and exact Higham DC-Box certificate (`return_max_omitted_ub=True`).
3. Extent-coalesced O_DIRECT KV reads (`max_extent_blocks=64` = 256 KiB scratch) — bit-exact
   across plaintext, AES-256-GCM encrypted, multi-segment diffs, duplicates, and shred refusal.
4. Ephemeral build-only writer index cache (`<= writer_index_cache_max_bytes`, 0 B after seal/abort)
   — exact spill parity, sbox parity, and fail-closed shred checks.
"""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path

from hkv_cuda_l4.config import (
    HKVCudaL4Config,
    count_merged_spans,
    plan_exact_cold_block_tiles,
)
from hkv_cuda_l4.crypto import L4SessionCipher, L4ShreddedError, generate_l4_key
from hkv_cuda_l4.nvme_store import NVMeL4BlockStore


class TestExactBoundedRowTiling(unittest.TestCase):
    def test_five_disjoint_512_rows_zero_dropped_winners(self) -> None:
        """Counterexample from audit: 5 disjoint 512-block rows (2,560 > 2,048) drop 0 winners."""
        rows = [list(range(i * 512, (i + 1) * 512)) for i in range(5)]
        tiles = plan_exact_cold_block_tiles(rows, max_blocks_per_tile=2048)
        self.assertEqual(len(tiles), 2)
        self.assertEqual((tiles[0][0], tiles[0][1]), (0, 4))
        self.assertEqual(len(tiles[0][2]), 2048)
        self.assertEqual((tiles[1][0], tiles[1][1]), (4, 5))
        self.assertEqual(len(tiles[1][2]), 512)

        covered = set()
        for q0, q1, tile_blks in tiles:
            tile_set = set(tile_blks)
            self.assertLessEqual(len(tile_set), 2048)
            for r_idx in range(q0, q1):
                self.assertNotIn(r_idx, covered)
                covered.add(r_idx)
                self.assertTrue(set(rows[r_idx]).issubset(tile_set))
        self.assertEqual(covered, set(range(5)))

    def test_fast_path_single_tile_and_empty_rows_and_needles(self) -> None:
        rows_fit = [[1, 2, 3], [], [3, 4, 5], [100, 101]]
        tiles = plan_exact_cold_block_tiles(rows_fit, max_blocks_per_tile=2048)
        self.assertEqual(len(tiles), 1)
        self.assertEqual(tiles[0], (0, 4, [1, 2, 3, 4, 5, 100, 101]))

        # Adversarial small cap with shared blocks + first & final needles
        rows_small = [
            [0, 1, 2],
            [2, 3],
            [],
            [10, 11, 12],
            [12, 999],
        ]
        tiles_s = plan_exact_cold_block_tiles(rows_small, max_blocks_per_tile=4)
        self.assertEqual(tiles_s[0][0], 0)
        self.assertEqual(tiles_s[-1][1], len(rows_small))
        self.assertIn(0, tiles_s[0][2])
        self.assertIn(999, tiles_s[-1][2])
        for q0, q1, tile_blks in tiles_s:
            tile_set = set(tile_blks)
            self.assertLessEqual(len(tile_set), 4)
            for r_idx in range(q0, q1):
                self.assertTrue(set(rows_small[r_idx]).issubset(tile_set))


class TestSuperBoxGuardsAndDefaults(unittest.TestCase):
    def test_v130_config_defaults_and_validation(self) -> None:
        cfg = HKVCudaL4Config.for_qwen4_35b()
        self.assertEqual(cfg.sbox_activation_min_sboxes, 4096)
        self.assertEqual(cfg.sbox_max_merged_runs, 32)
        self.assertTrue(cfg.sbox_require_exact_certificate)
        self.assertEqual(cfg.max_extent_blocks, 64)
        self.assertEqual(cfg.writer_index_cache_max_bytes, 64 * 1024 * 1024)

        with self.assertRaises(ValueError):
            HKVCudaL4Config(max_extent_blocks=0)
        with self.assertRaises(ValueError):
            HKVCudaL4Config(max_extent_blocks=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HKVCudaL4Config(writer_index_cache_max_bytes=-1)
        with self.assertRaises(ValueError):
            HKVCudaL4Config(sbox_max_merged_runs=0)

    def test_count_merged_spans(self) -> None:
        spans = [(0, 64, 64), (0, 0, 64), (0, 256, 64), (1, 320, 64), (1, 384, 32)]
        self.assertEqual(count_merged_spans(spans), 3)
        self.assertEqual(count_merged_spans([]), 0)

    def test_parallel_range_stream_matches_serial_plaintext_and_encrypted(self) -> None:
        for enc in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cipher = L4SessionCipher(master_key=generate_l4_key()) if enc else None
                cfg_par = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"test-secret-range-stream",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    io_workers=8,
                )
                cfg_ser = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"test-secret-range-stream",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    io_workers=1,
                )
                store_par = NVMeL4BlockStore(cfg_par, session_cipher=cipher)
                store_ser = NVMeL4BlockStore(cfg_ser, session_cipher=cipher)
                try:
                    n_blks = 320
                    rng = random.Random(42)
                    kv = rng.randbytes(n_blks * cfg_par.kv_block_bytes)
                    ix = rng.randbytes(n_blks * cfg_par.idx_block_bytes)
                    sc = rng.randbytes(n_blks * cfg_par.scl_block_bytes)
                    w = store_par.begin_write("t", "r", "c1")
                    w.append_blocks_raw(0, n_blks, kv, ix, sc)
                    w.register_file_range("f.py", 0, n_blks)
                    Path(w.ssm_checkpoint_path).write_bytes(b"ssm")
                    handle = w.seal()

                    spans = [(0, 0, 32), (0, 96, 32), (0, 160, 32), (0, 224, 32), (0, 288, 32)]
                    with store_par.open_reader_from_handle(handle) as rp, store_ser.open_reader_from_handle(handle) as rs:
                        out_p = list(rp.stream_index_keys_for_ranges_raw(0, spans))
                        out_s = list(rs.stream_index_keys_for_ranges_raw(0, spans))
                        self.assertEqual(out_p, out_s)
                finally:
                    store_par.close()
                    store_ser.close()
                    if cipher is not None and not cipher.is_shredded:
                        cipher.shred()


class TestExtentCoalescedReads(unittest.TestCase):
    def test_extent_coalescing_reduces_syscalls_and_preserves_exact_bytes_and_refusals(self) -> None:
        for enc in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cipher = L4SessionCipher(master_key=generate_l4_key()) if enc else None
                cfg_coal = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"extent-secret-v130-test-key-32b!",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    max_extent_blocks=64,
                )
                cfg_page = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"extent-secret-v130-test-key-32b!",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    max_extent_blocks=1,
                )
                store_coal = NVMeL4BlockStore(cfg_coal, session_cipher=cipher)
                store_page = NVMeL4BlockStore(cfg_page, session_cipher=cipher)
                try:
                    n_parent = 256
                    n_delta = 80
                    rng = random.Random(101 if enc else 100)
                    kv_p = rng.randbytes(n_parent * cfg_coal.kv_block_bytes)
                    ix_p = rng.randbytes(n_parent * cfg_coal.idx_block_bytes)
                    sc_p = rng.randbytes(n_parent * cfg_coal.scl_block_bytes)

                    w1 = store_coal.begin_write("t", "r", "base")
                    w1.append_blocks_raw(0, n_parent, kv_p, ix_p, sc_p)
                    w1.register_file_range("a.py", 0, 128)
                    w1.register_file_range("b.py", 128, n_parent)
                    Path(w1.ssm_checkpoint_path).write_bytes(b"ssm1")
                    h1 = w1.seal()

                    # Create child diff so we also test cross-segment extent boundaries!
                    kv_d = rng.randbytes(n_delta * cfg_coal.kv_block_bytes)
                    ix_d = rng.randbytes(n_delta * cfg_coal.idx_block_bytes)
                    sc_d = rng.randbytes(n_delta * cfg_coal.scl_block_bytes)
                    w2, _plan = store_coal.begin_diff_write(h1, ["a.py"], [], "child")
                    g0, g1 = w2.append_blocks_raw(0, n_delta, kv_d, ix_d, sc_d)
                    w2.register_file_range("a.py", g0, g1)
                    Path(w2.ssm_checkpoint_path).write_bytes(b"ssm2")
                    h2 = w2.seal()

                    with store_coal.open_reader_from_handle(h2) as rc, store_page.open_reader_from_handle(h2) as rp:
                        cases = {
                            "dense_256": list(range(256)),
                            "cross_segment": list(range(240, 276)),
                            "unaligned_dup": list(range(130, 195)) + list(range(140, 155)) + [130, 260, 261],
                            "scattered": [300, 145, 255, 199, 256, 128, 310],
                        }
                        for name, ids in cases.items():
                            rc.reset_telemetry()
                            rp.reset_telemetry()
                            got_c = rc.gather_blocks_raw(0, ids)
                            got_p = rp.gather_blocks_raw(0, ids)
                            self.assertEqual(got_c, got_p, f"mismatch on {name} enc={enc}")
                            if name == "dense_256":
                                # 256 blocks -> 4 KV extents instead of 256 KV reads!
                                self.assertLess(
                                    rc.telemetry_snapshot().nvme_reads_count,
                                    rp.telemetry_snapshot().nvme_reads_count // 10,
                                )

                        # Out-of-range refusal
                        with self.assertRaises(IndexError):
                            rc.gather_blocks_raw(0, [0, n_parent + n_delta])

                        if cipher is not None:
                            cipher.shred()
                            with self.assertRaises(L4ShreddedError):
                                rc.gather_blocks_raw(0, [128, 129, 130])
                finally:
                    store_coal.close()
                    store_page.close()
                    if cipher is not None and not cipher.is_shredded:
                        cipher.shred()


class TestEphemeralWriterIndexCache(unittest.TestCase):
    def test_zero_disk_rereads_exact_spill_sbox_parity_and_zero_bytes_after_seal_or_abort(self) -> None:
        for enc in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cipher = L4SessionCipher(master_key=generate_l4_key()) if enc else None
                n_blks = 192  # 3 superboxes of 64
                per_blk = 128 + 2
                # Test 3 regimes: disabled (0), partial spill (70 blocks), full fit (64 MiB)
                caps = {
                    "disabled": 0,
                    "partial_spill": 70 * per_blk,
                    "full_fit": 64 * 1024 * 1024,
                }
                rng = random.Random(777 if enc else 776)
                kv = rng.randbytes(n_blks * 4096)
                ix = rng.randbytes(n_blks * 128)
                sc = rng.randbytes(n_blks * 64)

                stream_outputs = {}
                sbox_outputs = {}
                for label, cap in caps.items():
                    sub = os.path.join(tmp, label)
                    cfg = HKVCudaL4Config.for_qwen4_35b(
                        nvme_root=sub,
                        hmac_secret=b"writer-cache-secret",
                        encrypt_l4=enc,
                        use_direct_io=False,
                        num_full_attn_layers=1,
                        full_attn_layer_indices=(3,),
                        writer_index_cache_max_bytes=cap,
                    )
                    store = NVMeL4BlockStore(cfg, session_cipher=cipher)
                    try:
                        w = store.begin_write("t", "r", f"c_{label}")
                        # Append in 3 chunks of 64 blocks
                        for c in range(3):
                            s0, s1 = c * 64, (c + 1) * 64
                            w.append_blocks_raw(
                                0,
                                64,
                                kv[s0 * 4096 : s1 * 4096],
                                ix[s0 * 128 : s1 * 128],
                                sc[s0 * 64 : s1 * 64],
                            )
                        if label == "disabled":
                            self.assertEqual(w.ephemeral_index_cache_bytes, 0)
                        elif label == "partial_spill":
                            self.assertLessEqual(w.ephemeral_index_cache_bytes, cap)
                            self.assertEqual(w.ephemeral_index_cache_bytes, 70 * per_blk)
                        else:
                            self.assertEqual(w.ephemeral_index_cache_bytes, n_blks * per_blk)

                        # Stream with chunk_blocks=50 so partial_spill (70) straddles a chunk boundary!
                        chunks = list(w.stream_committed_index_keys_raw(0, chunk_blocks=50))
                        stream_outputs[label] = chunks
                        self.assertEqual(sum(n for _, n, _, _ in chunks), n_blks)

                        w.register_file_range("repo.py", 0, n_blks)
                        Path(w.ssm_checkpoint_path).write_bytes(b"ssm")
                        handle = w.seal()
                        # Guaranteed 0 B after seal!
                        self.assertEqual(w.ephemeral_index_cache_bytes, 0)
                        with store.open_reader_from_handle(handle) as rd:
                            sb_bytes, _, _ = rd.read_superboxes_raw(0)
                            sbox_outputs[label] = sb_bytes
                    finally:
                        store.close()

                self.assertEqual(stream_outputs["partial_spill"], stream_outputs["disabled"])
                self.assertEqual(stream_outputs["full_fit"], stream_outputs["disabled"])
                self.assertEqual(sbox_outputs["partial_spill"], sbox_outputs["disabled"])
                self.assertEqual(sbox_outputs["full_fit"], sbox_outputs["disabled"])

                # Also verify abort() releases ephemeral cache to 0 B & shred fails closed!
                sub_ab = os.path.join(tmp, "abort_check")
                cfg_ab = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=sub_ab,
                    hmac_secret=b"writer-cache-secret",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    writer_index_cache_max_bytes=64 * 1024 * 1024,
                )
                store_ab = NVMeL4BlockStore(cfg_ab, session_cipher=cipher)
                try:
                    w_ab = store_ab.begin_write("t", "r", "c_abort")
                    w_ab.append_blocks_raw(0, 64, kv[: 64 * 4096], ix[: 64 * 128], sc[: 64 * 64])
                    self.assertGreater(w_ab.ephemeral_index_cache_bytes, 0)
                    if cipher is not None:
                        cipher.shred()
                        with self.assertRaises(L4ShreddedError):
                            list(w_ab.stream_committed_index_keys_raw(0))
                    w_ab.abort()
                    self.assertEqual(w_ab.ephemeral_index_cache_bytes, 0)
                finally:
                    store_ab.close()
                    if cipher is not None and not cipher.is_shredded:
                        cipher.shred()


class TestTorchO1NVMeParity(unittest.TestCase):
    def test_torch_extent_gather_and_certified_sbox_fallback_exact_parity(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        from hkv_cuda_l4.qwen4_hkv_cuda import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        # 1. PyTorch gather_blocks extent parity (plaintext + encrypted)
        for enc in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cipher = L4SessionCipher(master_key=generate_l4_key()) if enc else None
                cfg_c = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"torch-extent-secret",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    max_extent_blocks=64,
                )
                cfg_p = HKVCudaL4Config.for_qwen4_35b(
                    nvme_root=tmp,
                    hmac_secret=b"torch-extent-secret",
                    encrypt_l4=enc,
                    use_direct_io=False,
                    num_full_attn_layers=1,
                    full_attn_layer_indices=(3,),
                    max_extent_blocks=1,
                )
                sc = NVMeL4BlockStore(cfg_c, session_cipher=cipher)
                sp = NVMeL4BlockStore(cfg_p, session_cipher=cipher)
                try:
                    n = 140
                    rng = random.Random(303 if enc else 302)
                    w = sc.begin_write("t", "r", "c1")
                    w.append_blocks_raw(
                        0,
                        n,
                        rng.randbytes(n * cfg_c.kv_block_bytes),
                        rng.randbytes(n * cfg_c.idx_block_bytes),
                        rng.randbytes(n * cfg_c.scl_block_bytes),
                    )
                    w.register_file_range("x.py", 0, n)
                    Path(w.ssm_checkpoint_path).write_bytes(b"ssm")
                    h = w.seal()
                    ids = list(range(128)) + [5, 130, 131, 132, 0]
                    with sc.open_reader_from_handle(h) as rc, sp.open_reader_from_handle(h) as rp:
                        tc = rc.gather_blocks(0, ids)
                        tp = rp.gather_blocks(0, ids)
                        for a, b in zip(tc, tp):
                            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
                finally:
                    sc.close()
                    sp.close()
                    if cipher is not None and not cipher.is_shredded:
                        cipher.shred()

        # 2. Certified DC-Box fallback preserves exact full-scan logits on ToyQwen4HybridLM
        torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as tmp:
            tcfg = ToyQwen4Config()
            model = ToyQwen4HybridLM(tcfg).eval()
            tok = ToyByteTokenizer()
            files = [
                ("a.py", "VAL_A = 100\n" + ("# pad_a\n" * 16)),
                ("b.py", "VAL_B = 200\n" + ("# pad_b\n" * 16)),
                ("c.py", "VAL_C = 300\n" + ("# pad_c\n" * 16)),
            ]
            cfg_cert = HKVCudaL4Config.for_toy(
                nvme_root=os.path.join(tmp, "cert"),
                indexer_topk_blocks=8,
                hot_pinned_max_blocks=4,
                decode_refresh_interval=1,
                sbox_group_size=4,
                sbox_activation_min_sboxes=2,
                sbox_top_k=4,
                sbox_require_exact_certificate=True,
            )
            cfg_full = HKVCudaL4Config.for_toy(
                nvme_root=os.path.join(tmp, "full"),
                indexer_topk_blocks=8,
                hot_pinned_max_blocks=4,
                decode_refresh_interval=1,
                sbox_group_size=4,
                sbox_activation_min_sboxes=999999,
            )
            e_cert = Qwen4HKVCudaEngine(cfg_cert, rolling_tail_blocks=4)
            e_full = Qwen4HKVCudaEngine(cfg_full, rolling_tail_blocks=4)
            try:
                h_cert = e_cert.prefill_files(model, tok, files, "t1", "r1", "v1")
                h_full = e_full.prefill_files(model, tok, files, "t1", "r1", "v1")
                q_ids = torch.tensor([tok.encode("query VAL_A")], dtype=torch.long)
                with (
                    e_cert.open_query_session(model, h_cert, decode_refresh_interval=1) as qc_c,
                    e_full.open_query_session(model, h_full, decode_refresh_interval=1) as qc_f,
                ):
                    lc = e_cert.query_prefill(model, qc_c, q_ids)
                    lf = e_full.query_prefill(model, qc_f, q_ids)
                    self.assertTrue(torch.allclose(lc, lf, atol=1e-5))
                    nt = int(lf[0, -1, :].argmax().item())
                    sc_out = e_cert.decode_step(model, qc_c, nt)
                    sf_out = e_full.decode_step(model, qc_f, nt)
                    self.assertTrue(torch.allclose(sc_out, sf_out, atol=1e-5))
                    self.assertGreater(qc_c.sbox_pruned_refreshes + qc_c.sbox_certificate_fallbacks, 0)
            finally:
                e_cert.close()
                e_full.close()

    def test_signed_head_weight_unweighted_tie_and_nonfinite_sbox_certificate_counterexamples(self) -> None:
        """Exact regression for Astra boot audit counterexamples:

        1. Signed negative head weight (w=-1) MUST recover unique best block (needle) identically
           to exhaustive full scan (0 missed winners, 0 wasted sbox candidate I/O).
        2. Unweighted equal-score tie at cutoff (max_omitted_ub == kth_score == 0) MUST trigger
           certificate fallback and match exhaustive full scan 100% identically.
        3. Non-finite q_weights / q_idx MUST fail closed with ValueError.
        """
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        from types import SimpleNamespace
        from hkv_cuda_l4.qwen4_hkv_cuda import Qwen4HKVCudaEngine
        from hkv_cuda_l4.superbox import compute_sound_superboxes_raw, select_superboxes_dc_box_torch

        cfg = HKVCudaL4Config()
        d = cfg.indexer_head_dim
        g = cfg.sbox_group_size
        n_sb = 64  # Scaled-down faithful mirror of 4096-box counterexample (fast in unit tests)
        k_top = 32
        cfg.sbox_activation_min_sboxes = n_sb
        cfg.sbox_top_k = 16
        needle = (n_sb // 2) * g
        total_blocks = n_sb * g

        idx = torch.zeros((total_blocks, d), dtype=torch.int8)
        idx[:, 0] = 40
        idx[: 16 * g, 0] = 2
        idx[:k_top, 0] = 1
        idx[needle, 0] = 0
        scales = torch.ones(total_blocks, dtype=torch.float16)

        def _pack(start: int) -> bytes:
            chunk = idx[start : start + g].numpy().tobytes()
            return compute_sound_superboxes_raw(chunk, b"\x00\x3c" * g, g, d, 2, 0, g)[0]

        boxes = b"".join(
            [_pack(0) * 1, _pack(k_top) * 15, _pack(16 * g) * (n_sb // 2 - 16), _pack(needle), _pack(16 * g) * (n_sb // 2 - 1)]
        )
        spans = [(0, i * g, g) for i in range(n_sb)]

        class _MemReader:
            def __init__(self) -> None:
                self.total_blocks = total_blocks
                self.total_superboxes = n_sb
                self.manifest = SimpleNamespace(tombstoned_blocks=set())
                self.has_superboxes = True
                self.boxes = boxes

            def read_superboxes_raw(self, li: int):
                return self.boxes, spans, []

            def stream_index_keys_for_ranges(self, li: int, ranges, device):
                for _, s0, cnt in ranges:
                    yield s0, idx[s0 : s0 + cnt], scales[s0 : s0 + cnt]

            def stream_index_keys(self, li: int, chunk_blocks: int, device):
                for s0 in range(0, total_blocks, chunk_blocks):
                    yield s0, idx[s0 : s0 + chunk_blocks], scales[s0 : s0 + chunk_blocks]

        reader = _MemReader()
        engine = object.__new__(Qwen4HKVCudaEngine)
        engine.config = cfg
        state = SimpleNamespace(
            reader=reader,
            invalid_blk_mask=torch.zeros(total_blocks, dtype=torch.bool),
            sbox_certificate_fallbacks=0,
            sbox_fragmentation_fallbacks=0,
            sbox_pruned_refreshes=0,
            sbox_blocks_scanned=0,
        )

        q = torch.zeros(cfg.indexer_n_heads, 1, d)
        q[0, 0, 0] = 1.0
        w = torch.zeros(cfg.indexer_n_heads, 1)
        w[0, 0] = -1.0

        # 1a. Even direct select_superboxes_dc_box_torch must never produce negative flipped UB for w < 0
        _, direct_ub = select_superboxes_dc_box_torch(
            q, w, reader.boxes, n_sb, d, top_sboxes=cfg.sbox_top_k, return_max_omitted_ub=True
        )
        self.assertGreaterEqual(direct_ub, 0.0)

        # 1b. _score_and_select_blocks recovers needle identically to exhaustive full scan
        reader.has_superboxes = True
        fast_signed = engine._score_and_select_blocks(0, q, w, state, k_override=k_top, record_selection=False)
        reader.has_superboxes = False
        full_signed = engine._score_and_select_blocks(0, q, w, state, k_override=k_top, record_selection=False)
        self.assertIn(needle, fast_signed)
        self.assertEqual(fast_signed, full_signed)
        self.assertEqual(state.sbox_pruned_refreshes, 0)

        # 2. Unweighted equal-score tie at cutoff (kth_score == max_omitted_ub == 0.0) -> exact fallback!
        idx[:, 0] = -40
        idx[16 * g : 20 * g : g, 0] = 1  # 4 positive keys (< k_top=32), rest score 0.0
        box0 = _pack(0)
        box_pos = _pack(16 * g)
        reader.boxes = box0 * 16 + box_pos * 4 + box0 * (n_sb - 20)
        reader.has_superboxes = True
        fast_tied = engine._score_and_select_blocks(0, q, None, state, k_override=k_top, record_selection=False)
        reader.has_superboxes = False
        full_tied = engine._score_and_select_blocks(0, q, None, state, k_override=k_top, record_selection=False)
        self.assertEqual(fast_tied, full_tied)
        self.assertGreater(state.sbox_certificate_fallbacks, 0)

        # 3. Non-finite inputs fail closed
        w_nan = w.clone()
        w_nan[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            engine._score_and_select_blocks(0, q, w_nan, state, k_override=k_top, record_selection=False)
        q_inf = q.clone()
        q_inf[0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            engine._score_and_select_blocks(0, q_inf, None, state, k_override=k_top, record_selection=False)

    def test_disjoint_k_block_online_softmax_matches_uncapped_sdpa_exact(self) -> None:
        """Prove Disjoint K-Block Online-Softmax Tiling matches uncapped SDPA (< 1e-5) with 0 NaNs."""
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        from hkv_cuda_l4.qwen4_hkv_cuda import Qwen4HKVCudaEngine

        torch.manual_seed(2026)
        bsz, n_heads, n_kv, seq_len, head_dim = 1, 8, 2, 130, 32
        t_total = 192  # Split into 3 disjoint K-tiles of 64 tokens each
        q = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float32)
        k = torch.randn(bsz, n_kv, t_total, head_dim, dtype=torch.float32)
        v = torch.randn(bsz, n_kv, t_total, head_dim, dtype=torch.float32)
        scaling = 1.0 / (head_dim ** 0.5)

        # Build adversarial mask:
        # - rows 0..31 attend ONLY to tile 0
        # - rows 32..63 attend ONLY to tile 2 (tile 0 and 1 all-masked!)
        # - rows 64..127 attend across all 3 tiles randomly
        # - rows 128..129 have zero valid keys (must stay finite zeros)
        full_mask = torch.zeros((seq_len, t_total), dtype=torch.bool)
        full_mask[0:32, 0:64] = torch.rand((32, 64)) > 0.5
        full_mask[0:32, 0] = True
        full_mask[32:64, 128:192] = torch.rand((32, 64)) > 0.5
        full_mask[32:64, 128] = True
        full_mask[64:128, :] = torch.rand((64, t_total)) > 0.6
        full_mask[64:128, 10] = True
        full_mask[64:128, 140] = True

        ref = Qwen4HKVCudaEngine._run_sparse_masked_gqa_sdpa(
            q=q,
            k=k,
            v=v,
            mask_builder=lambda q0, q1: full_mask[q0:q1],
            scaling=scaling,
            q_sub_chunk=64,
        )

        m_cur = torch.full((bsz, n_heads, seq_len, 1), -float("inf"), dtype=torch.float32)
        l_cur = torch.zeros((bsz, n_heads, seq_len, 1), dtype=torch.float32)
        acc = torch.zeros((bsz, n_heads, seq_len, head_dim), dtype=torch.float32)

        for k0 in range(0, t_total, 64):
            k1 = k0 + 64
            Qwen4HKVCudaEngine._accumulate_sparse_masked_gqa_k_tile(
                q=q,
                k_tile=k[:, :, k0:k1, :],
                v_tile=v[:, :, k0:k1, :],
                mask_builder=lambda q0, q1, _k0=k0, _k1=k1: full_mask[q0:q1, _k0:_k1],
                scaling=scaling,
                m_cur=m_cur,
                l_cur=l_cur,
                acc=acc,
                q_sub_chunk=32,
            )

        tiled = torch.where(l_cur > 0.0, acc / l_cur.clamp_min(1e-30), torch.zeros_like(acc))
        self.assertTrue(torch.isfinite(tiled).all().item())
        self.assertTrue(torch.allclose(tiled[:, :, :128, :], ref[:, :, :128, :], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(tiled[:, :, 128:, :], torch.zeros_like(tiled[:, :, 128:, :])))


if __name__ == "__main__":
    unittest.main()
