#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions testing HorizonKV v0.3.0 L4 AES-256-GCM AEAD, instant
# crypto-shredding, and staggered per-layer decode refresh derive from
# HorizonKV (HKV) v0.3.0:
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
"""Blind adversarial verification suite for HorizonKV v0.3.0 features in HKV-CUDA-L4:

  1. Pure-stdlib import purity (zero torch/numpy/vllm) & NIST SP 800-38D real AES-256-GCM AEAD
  2. All 6+ enterprise tamper vectors fail closed with L4IntegrityError(PartitionTamperError):
     - 1-bit flip in .kv / .idx / .scl / .sbox ciphertext on disk
     - 1-bit flip / truncation / deletion of companion .tag files
     - Cross-block swap (ciphertext + tag swapped between blocks)
     - Cross-layer swap (L0 + .tag copied over L1 + .tag)
     - Cross-partition swap (partition A copied over partition B under same session key)
     - Wrong 256-bit key, mismatched salt, or opening encrypted partition without cipher
     - 1-bit flip in encrypted hot_state.bin (magic, nonce, ciphertext, tag) & cross-partition swap
  3. Instant crypto-shredding (<1 us RAM zeroization) & retain/release refcounting across
     open ReaderHandle / WriterSession / NVMeL4BlockStore (including warm host LRU)
  4. Strict O_DIRECT 4 KiB alignment (0% .kv bloat, <1% .tag overhead), 20 B page-straddle safety,
     full encrypted update_diff() lineage + cold resume, and 100% plaintext backwards-compatibility
  5. Staggered per-layer decode refresh phase math, p99 smoothing invariant, static audit of
     qwen4_hkv_cuda.py forward-stagger hook, and live ToyQwen4 test when PyTorch is available.
"""

from __future__ import annotations

import ast
import base64
import concurrent.futures
import hashlib
import math
import os
import shutil
import struct
import subprocess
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
    compute_staggered_refresh_phases,
)
from hkv_cuda_l4.crypto import (  # noqa: E402
    CRYPTO_METADATA_KEY,
    L4_BLOB_MAGIC,
    L4_ENCRYPTION_SCHEME,
    L4_GCM_TAG_BYTES,
    L4_KEY_BYTES,
    L4_NONCE_BYTES,
    L4_SALT_BYTES,
    L4_TAG_RECORD_BYTES,
    L4CryptoUnavailableError,
    L4IntegrityError,
    L4SessionCipher,
    L4ShreddedError,
    _resolve_aead_backend,
    crypto_backend_name,
    generate_l4_key,
    key_from_env,
    normalize_l4_key,
)
from hkv_cuda_l4.diff_manifest import PartitionTamperError  # noqa: E402
from hkv_cuda_l4.nvme_store import NVMeL4BlockStore  # noqa: E402
from hkv_cuda_l4.superbox import pack_hot_state_bundle, sbox_record_bytes  # noqa: E402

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
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _flip_bit_in_file(path: Path, byte_offset: int, bit_mask: int = 0x01) -> None:
    data = bytearray(path.read_bytes())
    data[byte_offset] ^= bit_mask
    path.write_bytes(bytes(data))


def _make_raw_blocks(
    cfg: HKVCudaL4Config,
    n_blk: int,
    seed_byte: int,
    layer_offset: int = 0,
) -> Tuple[bytes, bytes, bytes]:
    """Deterministic non-trivial raw KV / IDX / SCL blocks with valid fp16 scales."""
    kv = bytearray()
    idx = bytearray()
    scl = bytearray()
    n_half = cfg.scl_kv_half_bytes // 2
    for b in range(n_blk):
        val = (seed_byte + b + layer_offset * 7) & 0x7F
        # Patterned block payload (easy to detect accidental plaintext leaks on disk)
        raw_kv = bytes([(val + (j % 29)) & 0x7F for j in range(cfg.kv_raw_block_bytes)])
        kv.extend(raw_kv + b"\x00" * (cfg.kv_block_bytes - cfg.kv_raw_block_bytes))
        idx.extend(bytes([(val + 3 + (j % 17)) & 0x7F for j in range(cfg.idx_block_bytes)]))

        rec = bytearray(cfg.scl_block_bytes)
        for j in range(n_half):
            struct.pack_into("<H", rec, j * 2, 0x3C00)
            struct.pack_into("<H", rec, cfg.scl_kv_half_bytes + j * 2, 0x3C00)
        struct.pack_into("<H", rec, cfg.scl_idx_scale_offset, 0x3C00)
        # Distinct salience per block for read_salience_scores checks
        struct.pack_into("<e", rec, cfg.scl_salience_offset, float(1.0 + (b % 16) * 0.25))
        struct.pack_into("<I", rec, cfg.scl_flags_offset, b & 0xFF)
        scl.extend(rec)
    return bytes(kv), bytes(idx), bytes(scl)


def _write_sample_hot_state(ws, cfg: HKVCudaL4Config, blocks_by_layer: List[Tuple[bytes, bytes]]) -> Tuple[bytes, str]:
    layer_payloads = {
        li: (kv[: cfg.kv_block_bytes], scl[: cfg.scl_block_bytes], b"", b"")
        for li, (kv, scl) in enumerate(blocks_by_layer)
    }
    blob, sha_hex = pack_hot_state_bundle(
        num_layers=cfg.num_full_attn_layers,
        hot_block_ids=[0],
        tail_block_ids=[],
        kv_block_bytes=cfg.kv_block_bytes,
        scl_block_bytes=cfg.scl_block_bytes,
        layer_payloads=layer_payloads,
    )
    ws.write_hot_state_bundle(blob, sha_hex)
    return blob, sha_hex


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Import Purity & Real Hardware AES-256-GCM Verification
# ---------------------------------------------------------------------------


class TestCryptoPurityAndHardwareAEAD(unittest.TestCase):
    def test_fresh_subprocess_import_purity_with_ml_packages_blocked(self) -> None:
        """Fresh python3 -IB with torch/numpy/vllm/triton blocked must import & run AEAD cleanly."""
        probe = f"""
import sys

sys.path.insert(0, {str(_PROJECT_ROOT)!r})

class _BlockML:
    BLOCKED = {{"torch", "numpy", "vllm", "triton"}}
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.BLOCKED:
            raise ImportError(f"Blocked forbidden ML package: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockML())
import hkv_cuda_l4
import hkv_cuda_l4.crypto as crypto

for forbidden in ("torch", "numpy", "vllm", "triton"):
    assert forbidden not in sys.modules, f"{{forbidden}} leaked into sys.modules!"

backend = crypto.crypto_backend_name()
assert backend in ("cryptography", "openssl-ctypes"), f"Unexpected backend: {{backend}}"
assert issubclass(crypto.L4IntegrityError, hkv_cuda_l4.PartitionTamperError)
assert hkv_cuda_l4.compute_staggered_refresh_phases(10, 16) == (0, 1, 3, 4, 6, 8, 9, 11, 12, 14)

c = hkv_cuda_l4.L4SessionCipher()
ct, tag = c.encrypt_record("p0", 0, "kv", 0, b"A" * 4096)
assert len(ct) == 4096 and len(tag) == 20 and ct != b"A" * 4096
assert c.decrypt_record("p0", 0, "kv", 0, ct, tag) == b"A" * 4096
c.shred()
assert c.is_shredded
print(f"PURITY_OK backend={{backend}}")
"""
        proc = subprocess.run(
            [sys.executable, "-IB", "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Import purity subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PURITY_OK", proc.stdout)

    def test_nist_sp800_38d_aes256_gcm_known_answer_vectors(self) -> None:
        """Verify active backend produces bit-exact NIST SP 800-38D AES-256-GCM test vectors."""
        aesgcm_cls, invalid_tag_cls, backend = _resolve_aead_backend()
        self.assertIn(backend, ("cryptography", "openssl-ctypes"))

        # NIST SP 800-38D Test Case 15 (AES-256-GCM, 96-bit IV, empty AAD)
        key15 = bytes.fromhex(
            "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308"
        )
        iv15 = bytes.fromhex("cafebabefacedbaddecaf888")
        pt15 = bytes.fromhex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255"
        )
        exp_ct15 = bytes.fromhex(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
            "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad"
        )
        exp_tag15 = bytes.fromhex("b094dac5d93471bdec1a502270e3cc6c")

        aead15 = aesgcm_cls(key15)
        out15 = aead15.encrypt(iv15, pt15, b"")
        self.assertEqual(out15[:-16], exp_ct15)
        self.assertEqual(out15[-16:], exp_tag15)
        self.assertEqual(aead15.decrypt(iv15, out15, b""), pt15)

        # NIST SP 800-38D Test Case 16 (AES-256-GCM, 96-bit IV, 20-byte AAD)
        pt16 = bytes.fromhex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"
        )
        aad16 = bytes.fromhex("feedfacedeadbeeffeedfacedeadbeefabaddad2")
        exp_ct16 = bytes.fromhex(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
            "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
        )
        exp_tag16 = bytes.fromhex("76fc6ece0f4e1768cddf8853bb2d551b")

        out16 = aead15.encrypt(iv15, pt16, aad16)
        self.assertEqual(out16[:-16], exp_ct16)
        self.assertEqual(out16[-16:], exp_tag16)
        self.assertEqual(aead15.decrypt(iv15, out16, aad16), pt16)

        # 1-bit flip in AAD or tag must fail closed
        bad_aad = bytearray(aad16)
        bad_aad[0] ^= 0x01
        with self.assertRaises(invalid_tag_cls):
            aead15.decrypt(iv15, out16, bytes(bad_aad))

        # Test tag with embedded NUL bytes works cleanly across ctypes boundary
        bad_tag = bytearray(out16)
        bad_tag[-8] ^= 0x80
        with self.assertRaises(invalid_tag_cls):
            aead15.decrypt(iv15, bytes(bad_tag), aad16)

    def test_key_normalization_and_env_loading(self) -> None:
        raw = generate_l4_key()
        self.assertIsInstance(raw, bytearray)
        self.assertEqual(len(raw), L4_KEY_BYTES)

        b_key = bytes(raw)
        hex_str = b_key.hex()
        b64_str = base64.b64encode(b_key).decode("ascii")
        b64_url = base64.urlsafe_b64encode(b_key).decode("ascii").rstrip("=")

        self.assertEqual(bytes(normalize_l4_key(b_key)), b_key)
        self.assertEqual(bytes(normalize_l4_key(bytearray(b_key))), b_key)
        self.assertEqual(bytes(normalize_l4_key(memoryview(b_key))), b_key)
        self.assertEqual(bytes(normalize_l4_key(hex_str)), b_key)
        self.assertEqual(bytes(normalize_l4_key(f"hex:{hex_str}")), b_key)
        self.assertEqual(bytes(normalize_l4_key(f"base64:{b64_str}")), b_key)
        self.assertEqual(bytes(normalize_l4_key(f"b64:{b64_url}")), b_key)
        self.assertEqual(bytes(normalize_l4_key(b64_str)), b_key)

        for bad in (b"short", b"x" * 33, "hex:abcd", "base64:!!!bad!!!", "not-a-valid-key"):
            with self.assertRaises(ValueError):
                normalize_l4_key(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_l4_key(12345)  # type: ignore[arg-type]

        env_var = "HKV_TEST_V030_L4_KEY"
        prev = os.environ.get(env_var)
        try:
            os.environ[env_var] = f"hex:{hex_str}"
            self.assertEqual(bytes(key_from_env(env_var)), b_key)
            del os.environ[env_var]
            with self.assertRaises(ValueError):
                key_from_env(env_var)
        finally:
            if prev is None:
                os.environ.pop(env_var, None)
            else:
                os.environ[env_var] = prev

    def test_record_and_blob_roundtrip_nonces_and_direct_tamper(self) -> None:
        key = generate_l4_key()
        cipher = L4SessionCipher(master_key=key)
        try:
            self.assertEqual(crypto_backend_name(), cipher.backend_name)
            pt = b"SYMBOLIA_KV_BLOCK_PAYLOAD_" * 16 + b"\x00" * 16

            # Deterministic unique nonces for records: different record_idx or write_epoch -> distinct ct
            ct0, tag0 = cipher.encrypt_record("pid-a", 0, "kv", 0, pt, write_epoch=0)
            ct1, tag1 = cipher.encrypt_record("pid-a", 0, "kv", 1, pt, write_epoch=0)
            ct0_ep1, tag0_ep1 = cipher.encrypt_record("pid-a", 0, "kv", 0, pt, write_epoch=1)

            self.assertEqual(len(ct0), len(pt))
            self.assertEqual(len(tag0), L4_TAG_RECORD_BYTES)
            self.assertNotEqual(ct0, pt)
            self.assertNotEqual(ct0, ct1)
            self.assertNotEqual(ct0, ct0_ep1)
            self.assertNotEqual(tag0, tag1)

            self.assertEqual(cipher.decrypt_record("pid-a", 0, "kv", 0, ct0, tag0), pt)
            self.assertEqual(cipher.decrypt_record("pid-a", 0, "kv", 1, ct1, tag1), pt)
            self.assertEqual(cipher.decrypt_record("pid-a", 0, "kv", 0, ct0_ep1, tag0_ep1), pt)

            # Direct tamper matrix: bit-flip ct, bit-flip epoch, bit-flip tag, cross-record,
            # cross-layer, cross-kind, cross-partition, expected_len mismatch, truncated tag
            ct_flip = bytearray(ct0)
            ct_flip[17] ^= 0x04
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 0, bytes(ct_flip), tag0)

            epoch_flip = bytearray(tag0)
            epoch_flip[3] ^= 0x01
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 0, ct0, bytes(epoch_flip))

            tag_flip = bytearray(tag0)
            tag_flip[-1] ^= 0x01
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 0, ct0, bytes(tag_flip))

            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 0, ct0, tag0[:19])
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 0, ct0, tag0, expected_len=len(pt) + 1)
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "kv", 1, ct0, tag0)  # cross-record
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 1, "kv", 0, ct0, tag0)  # cross-layer
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-a", 0, "idx", 0, ct0, tag0)  # cross-kind
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_record("pid-b", 0, "kv", 0, ct0, tag0)  # cross-partition

            # Random CSPRNG nonces for blobs: two encryptions of same plaintext MUST differ
            blob_pt = b"HOT_STATE_AND_SSM_SECRET_PAYLOAD_0123456789"
            b1 = cipher.encrypt_blob("pid-a", "hot_state", blob_pt)
            b2 = cipher.encrypt_blob("pid-a", "hot_state", blob_pt)
            self.assertTrue(b1.startswith(L4_BLOB_MAGIC))
            self.assertTrue(b2.startswith(L4_BLOB_MAGIC))
            self.assertNotEqual(b1, b2)
            self.assertNotEqual(
                b1[len(L4_BLOB_MAGIC) : len(L4_BLOB_MAGIC) + L4_NONCE_BYTES],
                b2[len(L4_BLOB_MAGIC) : len(L4_BLOB_MAGIC) + L4_NONCE_BYTES],
            )
            self.assertEqual(cipher.decrypt_blob("pid-a", "hot_state", b1), blob_pt)
            self.assertEqual(cipher.decrypt_blob("pid-a", "hot_state", b2), blob_pt)

            # Blob tamper: cross-partition, cross-kind, bit-flip, truncated, bad magic
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_blob("pid-b", "hot_state", b1)
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_blob("pid-a", "ssm_checkpoint", b1)
            for pos in (0, len(L4_BLOB_MAGIC), len(L4_BLOB_MAGIC) + L4_NONCE_BYTES, len(b1) - 1):
                mut = bytearray(b1)
                mut[pos] ^= 0x01
                with self.assertRaises(L4IntegrityError):
                    cipher.decrypt_blob("pid-a", "hot_state", bytes(mut))
            with self.assertRaises(L4IntegrityError):
                cipher.decrypt_blob("pid-a", "hot_state", b1[:-1])

            # Metadata cold-resume & wrong-key rejection
            meta = cipher.make_metadata()
            self.assertEqual(meta["encryption_scheme"], L4_ENCRYPTION_SCHEME)
            self.assertEqual(meta["tag_record_bytes"], L4_TAG_RECORD_BYTES)
            self.assertNotIn(bytes(key).hex(), str(meta))

            resumed = L4SessionCipher.from_metadata(meta, key)
            try:
                self.assertEqual(resumed.decrypt_record("pid-a", 0, "kv", 0, ct0, tag0), pt)
                self.assertEqual(resumed.decrypt_blob("pid-a", "hot_state", b1), blob_pt)
            finally:
                resumed.shred()

            wrong_key = generate_l4_key()
            with self.assertRaises(L4IntegrityError):
                L4SessionCipher.from_metadata(meta, wrong_key)
        finally:
            cipher.shred()


# ---------------------------------------------------------------------------
# 2. All 6+ Enterprise Disk Tamper Vectors Rejected Fail-Closed
# ---------------------------------------------------------------------------


class TestEnterpriseTamperVectorsFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_tamper_")
        self.secret = b"enterprise-tamper-hmac-secret-0123456789"
        self.key = generate_l4_key()
        self.cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            encrypt_l4=True,
            sbox_group_size=4,
            idx_host_lru_bytes=0,
            pin_bounce_memory=False,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _seed_encrypted_partition(
        self,
        store: NVMeL4BlockStore,
        tenant: str = "t-sec",
        repo: str = "repo-sec",
        commit: str = "c0",
        n_blocks: int = 16,
        seed_byte: int = 19,
    ):
        ws = store.begin_write(tenant, repo, commit)
        per_layer_raw: List[Tuple[bytes, bytes, bytes]] = []
        for li in range(self.cfg.num_full_attn_layers):
            kv_b, idx_b, scl_b = _make_raw_blocks(self.cfg, n_blocks, seed_byte=seed_byte, layer_offset=li)
            ws.append_blocks_raw(li, n_blocks, kv_b, idx_b, scl_b)
            per_layer_raw.append((kv_b, idx_b, scl_b))
        ws.register_file_range("src/main.py", 0, n_blocks)
        Path(ws.ssm_checkpoint_path).write_bytes(b"MOCK_ENC_SSM")
        _write_sample_hot_state(ws, self.cfg, [(kv, scl) for kv, _, scl in per_layer_raw])
        handle = ws.seal(pinned_block_ids=[0, 1])
        return handle, per_layer_raw

    def test_all_disk_tamper_vectors_reject_with_l4_integrity_error(self) -> None:
        cipher = L4SessionCipher(master_key=self.key)
        store = NVMeL4BlockStore(self.cfg, session_cipher=cipher)
        try:
            handle, raw_layers = self._seed_encrypted_partition(store, commit="c0", n_blocks=16)
            pdir = Path(handle.partition_dir)

            # Confirm ciphertext on disk does NOT contain plaintext bytes
            self.assertNotIn(raw_layers[0][0][:64], (pdir / "L0.kv").read_bytes())
            self.assertNotIn(raw_layers[0][1][:32], (pdir / "L0.idx").read_bytes())
            self.assertNotIn(raw_layers[0][2][:32], (pdir / "L0.scl").read_bytes())
            self.assertTrue((pdir / "L0.sbox").is_file() and (pdir / "L0.sbox.tag").is_file())
            self.assertTrue((pdir / "hot_state.bin").read_bytes().startswith(L4_BLOB_MAGIC))

            # Sanity baseline: clean encrypted read passes
            with store.open_reader_from_handle(handle) as r:
                kv_out, scl_out = r.gather_blocks_raw(0, [0, 1, 7, 15])
                self.assertEqual(kv_out[: self.cfg.kv_block_bytes], raw_layers[0][0][: self.cfg.kv_block_bytes])
                self.assertEqual(scl_out[: self.cfg.scl_block_bytes], raw_layers[0][2][: self.cfg.scl_block_bytes])
                sb_bytes, sb_spans, _ = r.read_superboxes_raw(0)
                self.assertEqual(len(sb_spans), 4)
                self.assertEqual(len(sb_bytes), 4 * sbox_record_bytes(self.cfg.indexer_head_dim))
                hot = r.read_hot_state_bundle()
                self.assertIsNotNone(hot)

            def _snapshot_and_restore(rel_paths: List[str]):
                saved = {rel: (pdir / rel).read_bytes() for rel in rel_paths}
                return saved

            def _restore(saved: dict) -> None:
                for rel, data in saved.items():
                    (pdir / rel).write_bytes(data)

            # (a) 1-bit flip in .kv, .idx, .scl, .sbox ciphertext on disk -> L4IntegrityError
            for rel, trigger in (
                ("L0.kv", lambda r: r.gather_blocks_raw(0, [0])),
                ("L0.idx", lambda r: list(r.stream_index_keys_raw(0))),
                ("L0.scl", lambda r: r.gather_blocks_raw(0, [0])),
                ("L0.sbox", lambda r: r.read_superboxes_raw(0)),
            ):
                snap = _snapshot_and_restore([rel])
                try:
                    _flip_bit_in_file(pdir / rel, 13, 0x01)
                    with store.open_reader_from_handle(handle) as r:
                        with self.assertRaises(L4IntegrityError, msg=f"1-bit flip in {rel} was not rejected!"):
                            trigger(r)
                finally:
                    _restore(snap)

            # (b) 1-bit flip in .tag (epoch byte 3 AND GCM tag byte 19) + truncated & missing .tag
            for rel, trigger in (
                ("L0.kv.tag", lambda r: r.gather_blocks_raw(0, [0])),
                ("L0.idx.tag", lambda r: list(r.stream_index_keys_raw(0))),
                ("L0.scl.tag", lambda r: r.gather_blocks_raw(0, [0])),
                ("L0.sbox.tag", lambda r: r.read_superboxes_raw(0)),
            ):
                snap = _snapshot_and_restore([rel])
                try:
                    for bit_off in (3, 19):  # byte 3 = write_epoch LSB, byte 19 = GCM tag LSB
                        _restore(snap)
                        _flip_bit_in_file(pdir / rel, bit_off, 0x01)
                        with store.open_reader_from_handle(handle) as r:
                            with self.assertRaises(
                                L4IntegrityError, msg=f"Tag bit-flip at {bit_off} in {rel} not rejected!"
                            ):
                                trigger(r)
                finally:
                    _restore(snap)

            # Truncated .kv.tag & deleted .kv.tag must fail closed at open_reader
            snap_kv_tag = _snapshot_and_restore(["L0.kv.tag"])
            try:
                (pdir / "L0.kv.tag").write_bytes(snap_kv_tag["L0.kv.tag"][:100])
                with self.assertRaises(L4IntegrityError):
                    store.open_reader_from_handle(handle)
                (pdir / "L0.kv.tag").unlink()
                with self.assertRaises(L4IntegrityError):
                    store.open_reader_from_handle(handle)
            finally:
                _restore(snap_kv_tag)

            # (c) Cross-block swap (block 0 <-> block 1 ciphertext AND tag bytes) -> L4IntegrityError
            snap_c = _snapshot_and_restore(["L0.kv", "L0.kv.tag"])
            try:
                kv_buf = bytearray(snap_c["L0.kv"])
                tag_buf = bytearray(snap_c["L0.kv.tag"])
                ks = self.cfg.kv_block_bytes
                ts = L4_TAG_RECORD_BYTES
                kv_buf[0:ks], kv_buf[ks : 2 * ks] = kv_buf[ks : 2 * ks], kv_buf[0:ks]
                tag_buf[0:ts], tag_buf[ts : 2 * ts] = tag_buf[ts : 2 * ts], tag_buf[0:ts]
                (pdir / "L0.kv").write_bytes(bytes(kv_buf))
                (pdir / "L0.kv.tag").write_bytes(bytes(tag_buf))
                with store.open_reader_from_handle(handle) as r:
                    with self.assertRaises(L4IntegrityError):
                        r.gather_blocks_raw(0, [0])
                    with self.assertRaises(L4IntegrityError):
                        r.gather_blocks_raw(0, [1])
            finally:
                _restore(snap_c)

            # (d) Cross-layer swap (copy L0.kv + L0.kv.tag over L1.kv + L1.kv.tag) -> L4IntegrityError
            snap_d = _snapshot_and_restore(["L1.kv", "L1.kv.tag"])
            try:
                (pdir / "L1.kv").write_bytes((pdir / "L0.kv").read_bytes())
                (pdir / "L1.kv.tag").write_bytes((pdir / "L0.kv.tag").read_bytes())
                with store.open_reader_from_handle(handle) as r:
                    # Layer 0 still healthy; Layer 1 MUST reject cross-layer swap
                    r.gather_blocks_raw(0, [0])
                    with self.assertRaises(L4IntegrityError):
                        r.gather_blocks_raw(1, [0])
            finally:
                _restore(snap_d)

            # (e) Cross-partition swap (same session_cipher, different partition_id) -> L4IntegrityError
            handle_b, _ = self._seed_encrypted_partition(store, commit="c-other", n_blocks=16, seed_byte=73)
            pdir_b = Path(handle_b.partition_dir)
            snap_e = {
                "L0.kv": (pdir_b / "L0.kv").read_bytes(),
                "L0.kv.tag": (pdir_b / "L0.kv.tag").read_bytes(),
                "hot_state.bin": (pdir_b / "hot_state.bin").read_bytes(),
            }
            try:
                (pdir_b / "L0.kv").write_bytes((pdir / "L0.kv").read_bytes())
                (pdir_b / "L0.kv.tag").write_bytes((pdir / "L0.kv.tag").read_bytes())
                (pdir_b / "hot_state.bin").write_bytes((pdir / "hot_state.bin").read_bytes())
                with store.open_reader_from_handle(handle_b) as rb:
                    with self.assertRaises(L4IntegrityError):
                        rb.gather_blocks_raw(0, [0])
                    with self.assertRaises(L4IntegrityError):
                        rb.read_hot_state_bundle()
            finally:
                for rel, data in snap_e.items():
                    (pdir_b / rel).write_bytes(data)

            # (f) 1-bit flip in encrypted hot_state.bin (magic, nonce, ciphertext, tag) -> L4IntegrityError
            snap_hot = _snapshot_and_restore(["hot_state.bin"])
            hot_logical = handle.manifest.hot_state_bytes
            try:
                for bit_off in (0, len(L4_BLOB_MAGIC) + 1, len(L4_BLOB_MAGIC) + L4_NONCE_BYTES + 4, hot_logical - 1):
                    _restore(snap_hot)
                    _flip_bit_in_file(pdir / "hot_state.bin", bit_off, 0x01)
                    with store.open_reader_from_handle(handle) as r:
                        with self.assertRaises(
                            L4IntegrityError, msg=f"hot_state.bin 1-bit flip at {bit_off} not rejected!"
                        ):
                            r.read_hot_state_bundle()
            finally:
                _restore(snap_hot)

            # (g) Wrong key (both fresh salt & SAME salt), OR session_cipher=None -> L4IntegrityError
            wrong_key_cipher = L4SessionCipher(master_key=generate_l4_key(), session_salt=cipher.session_salt)
            wrong_store = NVMeL4BlockStore(self.cfg, session_cipher=wrong_key_cipher)
            try:
                with self.assertRaises(L4IntegrityError):
                    wrong_store.open_reader_from_handle(handle)
            finally:
                wrong_store.close()
                wrong_key_cipher.shred()

            wrong_salt_cipher = L4SessionCipher(master_key=self.key)  # same key, different random salt
            wrong_salt_store = NVMeL4BlockStore(self.cfg, session_cipher=wrong_salt_cipher)
            try:
                with self.assertRaises(L4IntegrityError):
                    wrong_salt_store.open_reader_from_handle(handle)
            finally:
                wrong_salt_store.close()
                wrong_salt_cipher.shred()

            plain_cfg = HKVCudaL4Config.for_toy(
                nvme_root=self.tmp_dir, hmac_secret=self.secret, encrypt_l4=False
            )
            plain_store = NVMeL4BlockStore(plain_cfg, session_cipher=None)
            try:
                with self.assertRaises(L4IntegrityError):
                    plain_store.open_reader_from_handle(handle)
            finally:
                plain_store.close()

            # Misconfigured store constructors fail closed
            with self.assertRaises(ValueError):
                NVMeL4BlockStore(self.cfg, session_cipher=None)
            with self.assertRaises(ValueError):
                NVMeL4BlockStore(plain_cfg, session_cipher=cipher)
        finally:
            store.close()
            cipher.shred()


# ---------------------------------------------------------------------------
# 3. Instant Crypto-Shredding & Refcounting
# ---------------------------------------------------------------------------


class TestCryptoShreddingAndRefcounting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_shred_")
        self.secret = b"shred-test-hmac-secret-0123456789"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_shred_zeroes_ram_keys_and_blocks_all_open_readers_writers_and_lru(self) -> None:
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            encrypt_l4=True,
            sbox_group_size=4,
            idx_host_lru_bytes=4 * 1024 * 1024,  # Warm host LRU enabled!
            pin_bounce_memory=False,
        )
        cipher = L4SessionCipher()
        store = NVMeL4BlockStore(cfg, session_cipher=cipher)
        try:
            ws = store.begin_write("t-shred", "r-shred", "c0")
            per_layer = []
            for li in range(cfg.num_full_attn_layers):
                kv_b, idx_b, scl_b = _make_raw_blocks(cfg, 8, seed_byte=23, layer_offset=li)
                ws.append_blocks_raw(li, 8, kv_b, idx_b, scl_b)
                per_layer.append((kv_b, scl_b))
            ws.register_file_range("a.py", 0, 8)
            Path(ws.ssm_checkpoint_path).write_bytes(b"SSM")
            _write_sample_hot_state(ws, cfg, per_layer)
            handle = ws.seal(pinned_block_ids=[0])

            reader = store.open_reader_from_handle(handle)
            # Warm the host LRU + derive subkeys for kv/idx/scl/sbox/hot_state
            list(reader.stream_index_keys_raw(0))
            reader.gather_blocks_raw(0, [0, 1])
            reader.read_superboxes_raw(0)
            reader.read_hot_state_bundle()
            self.assertGreater(store.host_ram_index_bytes, 0)

            # Open an in-flight writer BEFORE shredding (all layers populated so seal() reaches cipher check)
            ws_open = store.begin_write("t-shred", "r-shred", "c-inflight")
            kv1, idx1, scl1 = _make_raw_blocks(cfg, 1, seed_byte=5)
            for li in range(cfg.num_full_attn_layers):
                ws_open.append_blocks_raw(li, 1, kv1, idx1, scl1)

            # Capture direct references to in-RAM key buffers to verify physical zeroization
            master_ref = cipher._master_key
            self.assertTrue(any(b != 0 for b in master_ref))
            self.assertGreater(len(cipher._subkeys), 0)
            sub_refs = [buf for buf, _ in cipher._subkeys.values()]
            aead_refs = [aead for _, aead in cipher._subkeys.values()]
            self.assertTrue(all(any(b != 0 for b in sb) for sb in sub_refs))

            # INSTANT CRYPTO-SHRED!
            cipher.shred()
            self.assertTrue(cipher.is_shredded)
            self.assertEqual(master_ref, bytearray(L4_KEY_BYTES))
            for sb in sub_refs:
                self.assertEqual(sb, bytearray(L4_KEY_BYTES))
            for aead in aead_refs:
                if hasattr(aead, "_key"):
                    self.assertEqual(aead._key, bytearray(L4_KEY_BYTES))
            self.assertEqual(len(cipher._subkeys), 0)
            # Idempotent repeated shred
            cipher.shred()

            # Direct cipher API fails closed
            with self.assertRaises(L4ShreddedError):
                cipher.encrypt_record("p", 0, "kv", 0, b"\x00" * 64)
            with self.assertRaises(L4ShreddedError):
                cipher.decrypt_record("p", 0, "kv", 0, b"\x00" * 64, b"\x00" * L4_TAG_RECORD_BYTES)
            with self.assertRaises(L4ShreddedError):
                cipher.encrypt_blob("p", "hot_state", b"abc")
            with self.assertRaises(L4ShreddedError):
                cipher.key_check_token()
            with self.assertRaises(L4ShreddedError):
                cipher.retain()
            with self.assertRaises(L4ShreddedError):
                cipher.spawn_fork()

            # ALL operations on already-open ReaderHandle (EVEN with warm LRU!) fail closed!
            with self.assertRaises(L4ShreddedError):
                reader.gather_blocks_raw(0, [0])
            with self.assertRaises(L4ShreddedError):
                list(reader.stream_index_keys_raw(0))
            with self.assertRaises(L4ShreddedError):
                list(reader.stream_index_keys_for_ranges_raw(0, [(0, 0, 4)]))
            with self.assertRaises(L4ShreddedError):
                reader.read_superboxes_raw(0)
            with self.assertRaises(L4ShreddedError):
                reader.read_hot_state_bundle()
            with self.assertRaises(L4ShreddedError):
                reader.read_salience_scores(0)
            reader.close()

            # ALL operations on already-open WriterSession fail closed!
            with self.assertRaises(L4ShreddedError):
                ws_open.append_blocks_raw(0, 1, kv1, idx1, scl1)
            with self.assertRaises(L4ShreddedError):
                ws_open.gather_committed_blocks_raw(0, [0])
            with self.assertRaises(L4ShreddedError):
                ws_open.write_hot_state_bundle(b"x", "0" * 64)
            with self.assertRaises(L4ShreddedError):
                ws_open.seal()
            ws_open.abort()

            # Store open/write/diff/init all fail closed with shredded cipher!
            with self.assertRaises(L4ShreddedError):
                store.open_reader_from_handle(handle)
            with self.assertRaises(L4ShreddedError):
                store.begin_write("t-shred", "r-shred", "c-new")
            with self.assertRaises(L4ShreddedError):
                store.begin_diff_write(handle, ["a.py"], [], "c-diff")
            with self.assertRaises(L4ShreddedError):
                NVMeL4BlockStore(cfg, session_cipher=cipher)
        finally:
            store.close()

    def test_retain_release_refcounting_and_fork_salt_isolation(self) -> None:
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir, hmac_secret=self.secret, encrypt_l4=True
        )
        cipher = L4SessionCipher(master_key=generate_l4_key())
        master_ref = cipher._master_key
        self.assertFalse(cipher.is_shredded)

        # Store retains (+1 -> refcount 2); caller releases (-1 -> refcount 1): still alive!
        store = NVMeL4BlockStore(cfg, session_cipher=cipher)
        cipher.release()
        self.assertFalse(cipher.is_shredded)

        # Independent fork gets fresh salt & stays alive after parent shreds
        fork_cipher = cipher.spawn_fork()
        self.assertNotEqual(fork_cipher.session_salt, cipher.session_salt)

        # Store still operational while holding the final ref
        ws = store.begin_write("t-rc", "r-rc", "c0")
        for li in range(cfg.num_full_attn_layers):
            kv_b, idx_b, scl_b = _make_raw_blocks(cfg, 2, seed_byte=9, layer_offset=li)
            ws.append_blocks_raw(li, 2, kv_b, idx_b, scl_b)
        ws.register_file_range("x.py", 0, 2)
        h = ws.seal()
        with store.open_reader_from_handle(h) as r:
            kv_out, _ = r.gather_blocks_raw(0, [0, 1])
            self.assertEqual(len(kv_out), 2 * cfg.kv_block_bytes)

        # Closing store drops final ref (1 -> 0) -> auto-shreds cipher in RAM!
        store.close()
        self.assertTrue(cipher.is_shredded)
        self.assertEqual(master_ref, bytearray(L4_KEY_BYTES))

        # Fork remains independently operational
        self.assertFalse(fork_cipher.is_shredded)
        ct, tg = fork_cipher.encrypt_record("p", 0, "kv", 0, b"Z" * 64)
        self.assertEqual(fork_cipher.decrypt_record("p", 0, "kv", 0, ct, tg), b"Z" * 64)
        fork_cipher.release()
        self.assertTrue(fork_cipher.is_shredded)


# ---------------------------------------------------------------------------
# 4. O_DIRECT 4 KiB Alignment, Page-Straddle Safety, Plaintext Compat &
#    Encrypted update_diff() Lineage
# ---------------------------------------------------------------------------


class TestAlignmentStraddleAndEncryptedDiffLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = _make_temp_nvme_dir("hkv_lineage_")
        self.secret = b"lineage-test-hmac-secret-0123456789"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_odirect_alignment_zero_kv_bloat_sub1pct_tag_overhead_and_page_straddle(self) -> None:
        """256 blocks (~1 MiB .kv): exact 0% .kv bloat, <1% .tag overhead, 20 B page straddle at block 204."""
        n_blocks = 256
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            encrypt_l4=True,
            sbox_group_size=64,
            idx_host_lru_bytes=0,
            pin_bounce_memory=False,
        )
        cipher = L4SessionCipher()
        store = NVMeL4BlockStore(cfg, session_cipher=cipher)
        try:
            ws = store.begin_write("t-straddle", "r-straddle", "c0")
            layer0_raw = _make_raw_blocks(cfg, n_blocks, seed_byte=31, layer_offset=0)
            ws.append_blocks_raw(0, n_blocks, *layer0_raw)
            for li in range(1, cfg.num_full_attn_layers):
                ws.append_blocks_raw(li, n_blocks, *_make_raw_blocks(cfg, n_blocks, seed_byte=31, layer_offset=li))
            ws.register_file_range("big.py", 0, n_blocks)
            handle = ws.seal()

            pdir = Path(handle.partition_dir)
            kv_size = (pdir / "L0.kv").stat().st_size
            tag_size = (pdir / "L0.kv.tag").stat().st_size
            # Exact 0% .kv bloat & strict 4 KiB O_DIRECT alignment on every file
            self.assertEqual(kv_size, n_blocks * DIRECT_IO_ALIGNMENT)
            self.assertEqual(kv_size % DIRECT_IO_ALIGNMENT, 0)
            self.assertEqual(tag_size, ceil_4096(n_blocks * L4_TAG_RECORD_BYTES))
            self.assertEqual(tag_size % DIRECT_IO_ALIGNMENT, 0)
            # Tag overhead: 20 B / 4096 B ≈ 0.488% (< 1%), even after 4 KiB padding = 8192 / 1048576 = 0.78% (< 1%)
            logical_overhead = L4_TAG_RECORD_BYTES / float(cfg.kv_block_bytes)
            disk_overhead = tag_size / float(kv_size)
            self.assertLess(logical_overhead, 0.005)
            self.assertLess(disk_overhead, 0.01)

            # Block 204 tag occupies bytes [4080, 4100), straddling the 4,096 B page boundary!
            straddle_ids = [0, 203, 204, 205, 255]
            with store.open_reader_from_handle(handle) as r:
                kv_out, scl_out = r.gather_blocks_raw(0, straddle_ids)
                for pos, bid in enumerate(straddle_ids):
                    exp_kv = layer0_raw[0][bid * cfg.kv_block_bytes : (bid + 1) * cfg.kv_block_bytes]
                    exp_scl = layer0_raw[2][bid * cfg.scl_block_bytes : (bid + 1) * cfg.scl_block_bytes]
                    self.assertEqual(kv_out[pos * cfg.kv_block_bytes : (pos + 1) * cfg.kv_block_bytes], exp_kv)
                    self.assertEqual(scl_out[pos * cfg.scl_block_bytes : (pos + 1) * cfg.scl_block_bytes], exp_scl)

            # Flip 1 bit in the straddling tag byte at offset 4098 (second page of block 204's tag!)
            _flip_bit_in_file(pdir / "L0.kv.tag", 4098, 0x01)
            with store.open_reader_from_handle(handle) as r:
                r.gather_blocks_raw(0, [203, 205])  # neighbors unaffected
                with self.assertRaises(L4IntegrityError):
                    r.gather_blocks_raw(0, [204])
        finally:
            store.close()
            cipher.shred()

    def test_4way_concurrent_encrypted_readers_thread_safety(self) -> None:
        """4-way concurrent threads decrypting .kv/.idx/.scl simultaneously via hardware AEAD."""
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            encrypt_l4=True,
            io_workers=4,
            idx_host_lru_bytes=0,
            pin_bounce_memory=False,
        )
        cipher_a = L4SessionCipher()
        cipher_b = L4SessionCipher()
        store_a = NVMeL4BlockStore(cfg, session_cipher=cipher_a)
        store_b = NVMeL4BlockStore(cfg, session_cipher=cipher_b)
        try:
            raw_a = [_make_raw_blocks(cfg, 16, seed_byte=13, layer_offset=li) for li in range(cfg.num_full_attn_layers)]
            raw_b = [_make_raw_blocks(cfg, 16, seed_byte=61, layer_offset=li) for li in range(cfg.num_full_attn_layers)]
            ws_a = store_a.begin_write("t-conc-a", "r-a", "c0")
            ws_b = store_b.begin_write("t-conc-b", "r-b", "c0")
            for li in range(cfg.num_full_attn_layers):
                ws_a.append_blocks_raw(li, 16, *raw_a[li])
                ws_b.append_blocks_raw(li, 16, *raw_b[li])
            ws_a.register_file_range("a.py", 0, 16)
            ws_b.register_file_range("b.py", 0, 16)
            ha = ws_a.seal()
            hb = ws_b.seal()

            with store_a.open_reader_from_handle(ha) as ra, store_b.open_reader_from_handle(hb) as rb:
                def _worker(wid: int) -> bool:
                    reader = ra if (wid % 2 == 0) else rb
                    exp_layers = raw_a if (wid % 2 == 0) else raw_b
                    for li in range(cfg.num_full_attn_layers):
                        kv_out, scl_out = reader.gather_blocks_raw(li, [0, 3, 7, 15])
                        ks = cfg.kv_block_bytes
                        ss = cfg.scl_block_bytes
                        for pos, bid in enumerate((0, 3, 7, 15)):
                            if kv_out[pos * ks : (pos + 1) * ks] != exp_layers[li][0][bid * ks : (bid + 1) * ks]:
                                return False
                            if scl_out[pos * ss : (pos + 1) * ss] != exp_layers[li][2][bid * ss : (bid + 1) * ss]:
                                return False
                        idx_stream = b"".join(c for _, _, c, _ in reader.stream_index_keys_raw(li))
                        if idx_stream != exp_layers[li][1]:
                            return False
                    return True

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(_worker, range(8)))
                self.assertEqual(results, [True] * 8)
        finally:
            store_a.close()
            store_b.close()
            cipher_a.shred()
            cipher_b.shred()

    def test_encrypted_update_diff_lineage_cold_resume_and_plaintext_compat(self) -> None:
        master_key = generate_l4_key()
        enc_cfg = HKVCudaL4Config.for_toy(
            nvme_root=self.tmp_dir,
            hmac_secret=self.secret,
            encrypt_l4=True,
            sbox_group_size=4,
            compaction_tombstone_threshold=0.25,
            idx_host_lru_bytes=0,
            pin_bounce_memory=False,
        )
        cipher = L4SessionCipher(master_key=master_key)
        store = NVMeL4BlockStore(enc_cfg, session_cipher=cipher)
        try:
            # Parent commit c0: auth.py [0, 4), cargo.lock [4, 8), util.py [8, 12)
            ws0 = store.begin_write("t-diff", "r-diff", "c0")
            p_raw = [_make_raw_blocks(enc_cfg, 12, seed_byte=11, layer_offset=li) for li in range(enc_cfg.num_full_attn_layers)]
            for li in range(enc_cfg.num_full_attn_layers):
                ws0.append_blocks_raw(li, 12, *p_raw[li])
            ws0.register_file_range("auth.py", 0, 4)
            ws0.register_file_range("cargo.lock", 4, 8)
            ws0.register_file_range("util.py", 8, 12)
            Path(ws0.ssm_checkpoint_path).write_bytes(b"SSM_PARENT")
            parent_h = ws0.seal(pinned_block_ids=[0, 5, 9])

            pdir = Path(parent_h.partition_dir)
            parent_kv_sha = _sha256_file(pdir / "L0.kv")
            parent_tag_sha = _sha256_file(pdir / "L0.kv.tag")

            # Child diff commit c1: modify auth.py (4 blocks tombstoned -> 4 new delta blocks [12, 16))
            ws1, plan1 = store.begin_diff_write(parent_h, ["auth.py"], [], "c1")
            c_raw = [_make_raw_blocks(enc_cfg, 4, seed_byte=77, layer_offset=li) for li in range(enc_cfg.num_full_attn_layers)]
            for li in range(enc_cfg.num_full_attn_layers):
                g0, g1 = ws1.append_blocks_raw(li, 4, *c_raw[li])
                self.assertEqual((g0, g1), (12, 16))
            ws1.register_file_range("auth.py", 12, 16)
            Path(ws1.ssm_checkpoint_path).write_bytes(b"SSM_CHILD")
            child_h = ws1.seal(pinned_block_ids=[12])

            # Immutable parent ciphertext + tag MUST be byte-for-byte untouched!
            self.assertEqual(parent_kv_sha, _sha256_file(pdir / "L0.kv"))
            self.assertEqual(parent_tag_sha, _sha256_file(pdir / "L0.kv.tag"))
            self.assertEqual(child_h.manifest.tombstoned_blocks, {0, 1, 2, 3})
            self.assertNotIn(0, child_h.pinned_block_ids)
            self.assertIn(5, child_h.pinned_block_ids)
            self.assertIn(12, child_h.pinned_block_ids)

            # Grandchild deletion-only diff c2 (delta_blocks == 0, deletes util.py [8, 12))
            ws2, _ = store.begin_diff_write(child_h, [], ["util.py"], "c2")
            Path(ws2.ssm_checkpoint_path).write_bytes(b"SSM_GRANDCHILD")
            grandchild_h = ws2.seal()
            self.assertEqual(grandchild_h.manifest.tombstoned_blocks, {0, 1, 2, 3, 8, 9, 10, 11})
            self.assertTrue(grandchild_h.needs_compaction)  # 8/16 = 0.50 > 0.25

            # Child reader reads surviving parent blocks (4, 5) + child delta blocks (12, 15) cleanly
            with store.open_reader_from_handle(child_h) as rc:
                kv_mix, scl_mix = rc.gather_blocks_raw(0, [4, 5, 12, 15])
                ks = enc_cfg.kv_block_bytes
                ss = enc_cfg.scl_block_bytes
                self.assertEqual(kv_mix[0:ks], p_raw[0][0][4 * ks : 5 * ks])
                self.assertEqual(kv_mix[ks : 2 * ks], p_raw[0][0][5 * ks : 6 * ks])
                self.assertEqual(kv_mix[2 * ks : 3 * ks], c_raw[0][0][0:ks])
                self.assertEqual(kv_mix[3 * ks : 4 * ks], c_raw[0][0][3 * ks : 4 * ks])
                self.assertEqual(scl_mix[2 * ss : 3 * ss], c_raw[0][2][0:ss])

                # Full index stream & superboxes across both encrypted segments
                streamed_idx = b"".join(idx_chunk for _, _, idx_chunk, _ in rc.stream_index_keys_raw(0))
                self.assertEqual(streamed_idx, p_raw[0][1] + c_raw[0][1])
                _, sb_spans, _ = rc.read_superboxes_raw(0)
                self.assertEqual(len(sb_spans), 4)  # 3 parent sboxes + 1 child delta sbox

            # Cold-resume encrypted child diff from persisted manifest metadata + master_key
            enc_meta = child_h.manifest.file_metadata[CRYPTO_METADATA_KEY]
            resumed_cipher = L4SessionCipher.from_metadata(enc_meta, master_key)
            resumed_store = NVMeL4BlockStore(enc_cfg, session_cipher=resumed_cipher)
            try:
                with resumed_store.open_reader("t-diff", "r-diff", "c2") as rg:
                    kv_g, _ = rg.gather_blocks_raw(0, [4, 12])
                    self.assertEqual(kv_g[: enc_cfg.kv_block_bytes], p_raw[0][0][4 * enc_cfg.kv_block_bytes : 5 * enc_cfg.kv_block_bytes])
                    self.assertEqual(kv_g[enc_cfg.kv_block_bytes :], c_raw[0][0][: enc_cfg.kv_block_bytes])
            finally:
                resumed_store.close()
                resumed_cipher.shred()

            # Wrong key fails closed on both begin_diff_write AND open_reader on child
            bad_cipher = L4SessionCipher(master_key=generate_l4_key(), session_salt=cipher.session_salt)
            bad_store = NVMeL4BlockStore(enc_cfg, session_cipher=bad_cipher)
            try:
                with self.assertRaises(L4IntegrityError):
                    bad_store.begin_diff_write(parent_h, ["util.py"], [], "c-bad")
                with self.assertRaises(L4IntegrityError):
                    bad_store.open_reader_from_handle(child_h)
            finally:
                bad_store.close()
                bad_cipher.shred()

            # Tampering child delta_L0.kv breaks child reader while parent reader stays healthy
            cdir = Path(child_h.partition_dir)
            _flip_bit_in_file(cdir / "delta_L0.kv", 25, 0x01)
            with store.open_reader_from_handle(child_h) as rc:
                with self.assertRaises(L4IntegrityError):
                    rc.gather_blocks_raw(0, [12])
            with store.open_reader_from_handle(parent_h) as rp:
                rp.gather_blocks_raw(0, [0, 4])
        finally:
            store.close()
            cipher.shred()

        # Plaintext (encrypt_l4=False) remains 100% backwards-compatible (zero .tag files, no crypto metadata)
        plain_dir = _make_temp_nvme_dir("hkv_plain_compat_")
        try:
            plain_cfg = HKVCudaL4Config.for_toy(nvme_root=plain_dir, hmac_secret=self.secret)
            self.assertFalse(plain_cfg.encrypt_l4)
            self.assertFalse(plain_cfg.stagger_decode_refresh)
            p_store = NVMeL4BlockStore(plain_cfg)
            try:
                ws = p_store.begin_write("t-plain", "r-plain", "c0")
                raw0 = _make_raw_blocks(plain_cfg, 4, seed_byte=41)
                for li in range(plain_cfg.num_full_attn_layers):
                    ws.append_blocks_raw(li, 4, *raw0)
                ws.register_file_range("plain.py", 0, 4)
                ph = ws.seal()
                self.assertNotIn(CRYPTO_METADATA_KEY, ph.manifest.file_metadata)
                self.assertFalse((Path(ph.partition_dir) / "L0.kv.tag").exists())
                with p_store.open_reader_from_handle(ph) as pr:
                    self.assertFalse(pr.is_encrypted)
                    kv_out, scl_out = pr.gather_blocks_raw(0, [0, 3])
                    self.assertEqual(kv_out[: plain_cfg.kv_block_bytes], raw0[0][: plain_cfg.kv_block_bytes])
                    self.assertEqual(scl_out[: plain_cfg.scl_block_bytes], raw0[2][: plain_cfg.scl_block_bytes])
                # Opening plaintext partition with encrypt_l4=True store must fail closed!
                enc_mismatch_cfg = HKVCudaL4Config.for_toy(
                    nvme_root=plain_dir, hmac_secret=self.secret, encrypt_l4=True
                )
                c_tmp = L4SessionCipher()
                enc_mismatch_store = NVMeL4BlockStore(enc_mismatch_cfg, session_cipher=c_tmp)
                try:
                    with self.assertRaises(L4IntegrityError):
                        enc_mismatch_store.open_reader_from_handle(ph)
                finally:
                    enc_mismatch_store.close()
                    c_tmp.shred()
            finally:
                p_store.close()
        finally:
            shutil.rmtree(plain_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. Staggered Per-Layer Decode Refresh Math, Distribution & Engine Audit
# ---------------------------------------------------------------------------


class TestStaggeredDecodeRefresh(unittest.TestCase):
    def test_config_defaults_and_public_dict_fields(self) -> None:
        cfg = HKVCudaL4Config.for_qwen4_35b(hmac_secret=b"super-secret-do-not-leak")
        self.assertFalse(cfg.encrypt_l4)
        self.assertFalse(cfg.stagger_decode_refresh)
        pub = cfg.to_public_dict()
        self.assertIn("encrypt_l4", pub)
        self.assertIn("stagger_decode_refresh", pub)
        self.assertFalse(pub["encrypt_l4"])
        self.assertFalse(pub["stagger_decode_refresh"])
        self.assertNotIn("hmac_secret", pub)

        cfg_on = HKVCudaL4Config.for_qwen4_35b(encrypt_l4=True, stagger_decode_refresh=True)
        self.assertTrue(cfg_on.encrypt_l4)
        self.assertTrue(cfg_on.stagger_decode_refresh)
        self.assertTrue(cfg_on.to_public_dict()["encrypt_l4"])
        self.assertTrue(cfg_on.to_public_dict()["stagger_decode_refresh"])

    def test_compute_staggered_refresh_phases_and_steady_state_distribution(self) -> None:
        # Canonical Qwen4-35B-A3B: 10 full-attention layers, ri=16
        phases = compute_staggered_refresh_phases(num_full_attn_layers=10, refresh_interval=16)
        self.assertEqual(len(phases), 10)
        self.assertEqual(phases, (0, 1, 3, 4, 6, 8, 9, 11, 12, 14))
        self.assertEqual(len(set(phases)), 10, "All 10 layers must map to distinct phases in [0..15]")
        self.assertTrue(all(0 <= p < 16 for p in phases))

        # Validation edge cases
        self.assertEqual(compute_staggered_refresh_phases(0, 16), ())
        self.assertEqual(compute_staggered_refresh_phases(10, 1), (0,) * 10)
        for bad_n, bad_ri in ((-1, 16), (True, 16), (10, 0), (10, -4), (10, False)):
            with self.assertRaises(ValueError):
                compute_staggered_refresh_phases(bad_n, bad_ri)  # type: ignore[arg-type]

        # Simulate exact forward-stagger state machine from QueryDeltaCache across multiple configs
        for num_layers, ri in ((10, 16), (10, 4), (32, 16), (2, 4), (10, 1)):
            ph = compute_staggered_refresh_phases(num_layers, ri)
            max_allowed = math.ceil(num_layers / float(ri))

            # Mode A: query_prefill seeds dec_age = -(phase % ri) + 1; decode_step starts at 1
            dec_age = [(-(p % ri) + 1) if (p > 0 and ri > 1) else 1 for p in ph]
            first_refresh_step = [None] * num_layers
            refreshes_per_step: List[int] = []
            layer_steps: List[List[int]] = [[] for _ in range(num_layers)]

            total_steps = ri * 5
            for step in range(1, total_steps + 1):
                step_cnt = 0
                for li in range(num_layers):
                    should = (dec_age[li] >= ri) if ri > 1 else True
                    if should:
                        step_cnt += 1
                        if first_refresh_step[li] is None:
                            first_refresh_step[li] = step
                        layer_steps[li].append(step)
                        dec_age[li] = 0
                    dec_age[li] += 1
                refreshes_per_step.append(step_cnt)

            # Every layer stays fresh for >= ri steps initially!
            for li in range(num_layers):
                self.assertIsNotNone(first_refresh_step[li])
                self.assertGreaterEqual(first_refresh_step[li], ri)
                self.assertEqual(first_refresh_step[li], ri + ph[li])
                # Subsequent refreshes for each layer occur at exact period ri
                for a, b in zip(layer_steps[li], layer_steps[li][1:]):
                    self.assertEqual(b - a, ri)

            # Before step ri: zero refreshes (initial working set still fresh)
            if ri > 1:
                self.assertEqual(sum(refreshes_per_step[: ri - 1]), 0)

            # From step ri onward: <= ceil(num_layers / ri) refreshes on EVERY step (zero pileups!)
            steady = refreshes_per_step[ri - 1 :]
            self.assertLessEqual(max(steady), max_allowed)
            if num_layers == 10 and ri == 16:
                self.assertEqual(max(steady), 1, "Qwen4 (10 layers, ri=16) must refresh <= 1 layer/step!")

            # Over every full ri-step steady window starting after all phases have fired, exact num_layers refreshes
            for start_idx in range(ri - 1, total_steps - ri, ri):
                window_sum = sum(refreshes_per_step[start_idx : start_idx + ri])
                if start_idx >= 2 * ri - 1:
                    self.assertEqual(window_sum, num_layers)

    def test_static_audit_of_qwen4_hkv_cuda_forward_stagger_and_encrypted_ssm(self) -> None:
        """Pure-stdlib AST/source audit verifying forward-stagger & crypto hooks in qwen4_hkv_cuda.py."""
        src_path = _PROJECT_ROOT / "hkv_cuda_l4" / "qwen4_hkv_cuda.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path))

        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertIn("QueryDeltaCache", classes)
        self.assertIn("SSMCheckpoint", classes)
        self.assertIn("Qwen4HKVCudaEngine", classes)

        qc_methods = {
            n.name for n in classes["QueryDeltaCache"].body if isinstance(n, ast.FunctionDef)
        }
        self.assertIn("should_refresh_layer", qc_methods)
        self.assertIn("reset_dec_age_after_refresh", qc_methods)

        # Verify forward-stagger formula and telemetry hooks exist in source
        self.assertIn("compute_staggered_refresh_phases", src)
        self.assertIn("-(phase % ri)", src)
        self.assertIn("qc.should_refresh_layer(dense_li)", src)
        self.assertIn("qc.reset_dec_age_after_refresh(dense_li", src)
        self.assertIn("decode_refreshes_per_step", src)
        self.assertIn("layer_refresh_counts", src)

        # Verify SSMCheckpoint encrypt/decrypt wiring + fail-closed check when cipher is absent
        self.assertIn('encrypt_blob(partition_id, "ssm_checkpoint"', src)
        self.assertIn('decrypt_blob(partition_id, "ssm_checkpoint"', src)
        self.assertIn("L4_BLOB_MAGIC", src)
        self.assertIn("L4IntegrityError", src)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for live ToyQwen4 staggered + encrypted test")
    def test_live_toy_qwen4_staggered_refresh_and_encrypted_shred(self) -> None:
        from hkv_cuda_l4 import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
        )

        tmp = _make_temp_nvme_dir("hkv_toy_v030_")
        try:
            torch.manual_seed(17)
            model = ToyQwen4HybridLM(ToyQwen4Config()).eval()
            tok = ToyByteTokenizer()
            cipher = L4SessionCipher()
            cfg = HKVCudaL4Config.for_toy(
                nvme_root=tmp,
                encrypt_l4=True,
                stagger_decode_refresh=True,
                decode_refresh_interval=4,
                indexer_topk_blocks=8,
                hot_pinned_max_blocks=2,
            )
            engine = Qwen4HKVCudaEngine(cfg, prefill_chunk_size=64, session_cipher=cipher)
            try:
                files = [
                    ("src/a.py", "def f(x): return x + 1\n" * 16),
                    ("src/b.py", "def g(x): return x * 2\n" * 16),
                ]
                handle = engine.prefill_files(model, tok, files, "t-live", "r-live", "c0")
                # Encrypted SSM checkpoint starts with L4_BLOB_MAGIC
                self.assertTrue(Path(handle.ssm_checkpoint_path).read_bytes().startswith(L4_BLOB_MAGIC))

                q_ids = torch.tensor([tok.encode("Check f(x) and g(x).")], dtype=torch.long)

                # Unstaggered baseline: both layers refresh together on step 4, 8, 12
                with engine.open_query_session(
                    model, handle, decode_refresh_interval=4, stagger_decode_refresh=False
                ) as qc_sync:
                    pf = engine.query_prefill(model, qc_sync, q_ids)
                    tid = int(pf[0, -1, :].argmax().item())
                    for _ in range(12):
                        lg = engine.decode_step(model, qc_sync, tid)
                        tid = int(lg[0, -1, :].argmax().item())
                    self.assertEqual(max(qc_sync.decode_refreshes_per_step), 2)

                # Staggered: num_layers=2, ri=4 -> phases=(0, 2) -> max refreshes/step <= 1!
                with engine.open_query_session(
                    model, handle, decode_refresh_interval=4, stagger_decode_refresh=True
                ) as qc_stag:
                    self.assertEqual(qc_stag.refresh_phases, (0, 2))
                    pf = engine.query_prefill(model, qc_stag, q_ids)
                    tid = int(pf[0, -1, :].argmax().item())
                    for _ in range(12):
                        lg = engine.decode_step(model, qc_stag, tid)
                        tid = int(lg[0, -1, :].argmax().item())
                    self.assertLessEqual(max(qc_stag.decode_refreshes_per_step), 1)
                    self.assertEqual(sum(qc_stag.decode_refreshes_per_step[:3]), 0)
                    self.assertGreater(qc_stag.layer_refresh_counts[0], 0)
                    self.assertGreater(qc_stag.layer_refresh_counts[1], 0)

                    # Shred mid-session -> next decode refresh MUST fail closed with L4ShreddedError!
                    cipher.shred()
                    with self.assertRaises(L4ShreddedError):
                        for _ in range(6):
                            engine.decode_step(model, qc_stag, tid)
            finally:
                engine.detach_hooks(model)
                engine.close()
                cipher.shred()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
