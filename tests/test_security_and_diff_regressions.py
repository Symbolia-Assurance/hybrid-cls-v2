# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.

"""Adversarial security & correctness regression suite for GitHub Issues #10, #11, #12, #13.

Reproduces each reported PoC directly:
  - Issue #11 (CVSS 9.6): Caller-controlled unsigned/forged `kv_transfer_params` MUST NOT
    read or overwrite another tenant's NVMe KV-cache partition in `HKVvLLMConnector`.
  - Issue #12 (CVSS 6.3): Rewriting an encrypted HKV partition (`encrypt_l4=True`) under the
    same `L4SessionCipher` (or a reopened store with the same salt) MUST strictly advance
    `write_epoch` and NEVER reuse an AES-256-GCM `(key, nonce)` pair (`ct1 ^ ct2 != pt1 ^ pt2`).
  - Issue #13 (CVSS 5.5): `HKVCudaL4Config` MUST NOT default to the public hardcoded
    `DEFAULT_HMAC_DEV_SECRET` and MUST reject `DEFAULT_HMAC_DEV_SECRET` / `< 16`-byte secrets
    unless `allow_insecure_dev_hmac_secret=True` is explicitly opted in.
  - Issue #10: `update_diff()` appending a new file atop an existing partition MUST seed
    full-attention `prefill_rolling_k/v` from live (non-tombstoned) parent blocks so the
    appended delta attends to unchanged parent files and matches fresh prefill parity.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    DEFAULT_HMAC_DEV_SECRET,
    HKVCudaL4Config,
    HKVvLLMConnector,
    HKVvLLMConnectorConfig,
    KVConnectorRole,
    L4SessionCipher,
    NVMeL4BlockStore,
    generate_l4_key,
    sign_kv_transfer_params,
    verify_kv_transfer_params_auth,
)

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _make_temp_dir(prefix: str) -> str:
    base = os.environ.get("HKV_TEST_NVME_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
        return tempfile.mkdtemp(prefix=prefix, dir=base)
    return tempfile.mkdtemp(prefix=prefix)


class TestIssue13HmacSecretHardening(unittest.TestCase):
    """Issue #13: Reject public hardcoded DEFAULT_HMAC_DEV_SECRET & weak keys by default."""

    def test_default_config_never_uses_public_dev_secret(self) -> None:
        old_env = os.environ.pop("HKV_HMAC_SECRET", None)
        try:
            cfg = HKVCudaL4Config()
            self.assertNotEqual(cfg.hmac_secret, DEFAULT_HMAC_DEV_SECRET)
            self.assertGreaterEqual(len(cfg.hmac_secret), 32)
            # Default configs within the same process interoperate cleanly
            cfg2 = HKVCudaL4Config.for_qwen4_35b()
            self.assertEqual(cfg.hmac_secret, cfg2.hmac_secret)
        finally:
            if old_env is not None:
                os.environ["HKV_HMAC_SECRET"] = old_env

    def test_explicit_public_dev_secret_and_short_secret_rejected_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            HKVCudaL4Config(hmac_secret=DEFAULT_HMAC_DEV_SECRET)
        with self.assertRaises(ValueError):
            HKVCudaL4Config(hmac_secret=b"too-short-12")
        # Explicit dev opt-in still works for deterministic offline fixtures
        ok_dev = HKVCudaL4Config(
            hmac_secret=DEFAULT_HMAC_DEV_SECRET,
            allow_insecure_dev_hmac_secret=True,
        )
        self.assertEqual(ok_dev.hmac_secret, DEFAULT_HMAC_DEV_SECRET)


class TestIssue12AesGcmNonceUniquenessOnRewrite(unittest.TestCase):
    """Issue #12: Rewriting an encrypted partition MUST advance write_epoch (zero GCM nonce reuse)."""

    def test_encrypted_partition_rewrite_never_reuses_gcm_nonce_same_or_reopened_store(self) -> None:
        tmp = _make_temp_dir("hkv_issue12_")
        try:
            cfg = HKVCudaL4Config(
                nvme_root=tmp,
                num_full_attn_layers=2,
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=8,
                use_direct_io=False,
                encrypt_l4=True,
                enable_hot_state_bundle=False,
            )
            master_key = bytes(generate_l4_key())
            cipher = L4SessionCipher(master_key=master_key, ephemeral=False)
            store = NVMeL4BlockStore(cfg, session_cipher=cipher)
            try:
                kv1 = bytes([0x11] * cfg.kv_block_bytes)
                idx1 = bytes([0x22] * cfg.idx_block_bytes)
                scl1 = bytes([0x33] * cfg.scl_block_bytes)
                with store.begin_write("t-crypto", "repo-a", "commit-1") as w1:
                    for li in range(cfg.num_full_attn_layers):
                        w1.append_blocks_raw(li, 1, kv1, idx1, scl1)
                    h1 = w1.seal(file_block_ranges={"a.py": (0, 1)})
                pdir = Path(h1.partition_dir)
                ct1 = (pdir / "L0.kv").read_bytes()[: cfg.kv_block_bytes]
                tag1 = (pdir / "L0.kv.tag").read_bytes()[:20]
                (ep1,) = struct.unpack_from(">I", tag1, 0)
                self.assertGreaterEqual(ep1, 1)

                # Rewrite the EXACT SAME (tenant, repo, commit) with different plaintext!
                kv2 = bytes([0x5A] * cfg.kv_block_bytes)
                idx2 = bytes([0x6B] * cfg.idx_block_bytes)
                scl2 = bytes([0x7C] * cfg.scl_block_bytes)
                with store.begin_write("t-crypto", "repo-a", "commit-1") as w2:
                    for li in range(cfg.num_full_attn_layers):
                        w2.append_blocks_raw(li, 1, kv2, idx2, scl2)
                    h2 = w2.seal(file_block_ranges={"a.py": (0, 1)})
                ct2 = (pdir / "L0.kv").read_bytes()[: cfg.kv_block_bytes]
                tag2 = (pdir / "L0.kv.tag").read_bytes()[:20]
                (ep2,) = struct.unpack_from(">I", tag2, 0)
                self.assertGreater(ep2, ep1, "write_epoch MUST strictly increase on rewrite!")

                # Classic GCM nonce-reuse check: ct1 ^ ct2 MUST NOT equal pt1 ^ pt2
                ct_xor = bytes(a ^ b for a, b in zip(ct1, ct2))
                pt_xor = bytes(a ^ b for a, b in zip(kv1, kv2))
                self.assertNotEqual(ct_xor, pt_xor, "AES-256-GCM nonce reuse detected on rewrite!")

                # Verify reader decrypts rewritten partition cleanly
                with store.open_reader("t-crypto", "repo-a", "commit-1") as rdr:
                    got_kv, _ = rdr.gather_blocks_raw(0, [0])
                    self.assertEqual(got_kv, kv2)

                # Now simulate a fresh process reopening with the SAME master_key & session_salt
                # and rewriting a 3rd time: disk epoch scan MUST advance ep3 > ep2!
                cipher_reopened = L4SessionCipher(
                    master_key=master_key, session_salt=cipher.session_salt, ephemeral=False
                )
                store2 = NVMeL4BlockStore(cfg, session_cipher=cipher_reopened)
                try:
                    kv3 = bytes([0x99] * cfg.kv_block_bytes)
                    with store2.begin_write("t-crypto", "repo-a", "commit-1") as w3:
                        for li in range(cfg.num_full_attn_layers):
                            w3.append_blocks_raw(li, 1, kv3, idx2, scl2)
                        w3.seal(file_block_ranges={"a.py": (0, 1)})
                    ct3 = (pdir / "L0.kv").read_bytes()[: cfg.kv_block_bytes]
                    tag3 = (pdir / "L0.kv.tag").read_bytes()[:20]
                    (ep3,) = struct.unpack_from(">I", tag3, 0)
                    self.assertGreater(ep3, ep2, "Reopened store MUST advance write_epoch past disk epoch!")
                    self.assertNotEqual(
                        bytes(a ^ b for a, b in zip(ct2, ct3)),
                        bytes(a ^ b for a, b in zip(kv2, kv3)),
                    )
                    with store2.open_reader("t-crypto", "repo-a", "commit-1") as rdr3:
                        got_kv3, _ = rdr3.gather_blocks_raw(0, [0])
                        self.assertEqual(got_kv3, kv3)
                finally:
                    store2.close()
                    cipher_reopened.shred()
            finally:
                store.close()
                cipher.shred()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestIssue11CrossTenantKVTransferParamsFailClosed(unittest.TestCase):
    """Issue #11 (CVSS 9.6): Unsigned/forged caller kv_transfer_params MUST fail closed."""

    def test_unsigned_and_forged_kv_transfer_params_blocked_on_read_and_write(self) -> None:
        tmp = _make_temp_dir("hkv_issue11_")
        try:
            secret = os.urandom(32)
            hkv_cfg = HKVCudaL4Config(
                nvme_root=tmp,
                num_full_attn_layers=2,
                num_kv_heads=2,
                head_dim=16,
                block_size=4,
                indexer_head_dim=8,
                use_direct_io=False,
                hmac_secret=secret,
                enable_hot_state_bundle=False,
            )
            conn_cfg = HKVvLLMConnectorConfig(
                hkv_config=hkv_cfg,
                indexer_patch_sha256="patch_v1",
                model_id="qwen4-test",
                dtype="bfloat16",
            )
            self.assertFalse(conn_cfg.allow_untrusted_kv_transfer_params)
            conn = HKVvLLMConnector(config=conn_cfg, role=KVConnectorRole.SCHEDULER)
            try:
                # Seed victim's private NVMe partition
                kv_victim = bytes([0x42] * (4 * hkv_cfg.kv_block_bytes))
                idx_victim = bytes([0x01] * (4 * hkv_cfg.idx_block_bytes))
                scl_victim = bytes([0x02] * (4 * hkv_cfg.scl_block_bytes))
                with conn.store.begin_write("tenant-victim", "secret-repo", "c-secret") as w:
                    for li in range(hkv_cfg.num_full_attn_layers):
                        w.append_blocks_raw(li, 4, kv_victim, idx_victim, scl_victim)
                    h_victim = w.seal(file_block_ranges={"secret.py": (0, 4)})
                conn.register_partition(h_victim)

                # 1. Attacker PoC (READ): supplies unsigned kv_transfer_params targeting victim
                attacker_read = SimpleNamespace(
                    request_id="req-attacker-read",
                    num_prompt_tokens=32,
                    kv_transfer_params={
                        "tenant_id": "tenant-victim",
                        "repo_id": "secret-repo",
                        "commit_sha": "c-secret",
                        "indexer_patch_sha256": "patch_v1",
                    },
                )
                matched, _ = conn.get_num_new_matched_tokens(attacker_read, num_computed_tokens=0)
                self.assertEqual(matched, 0, "Unsigned kv_transfer_params MUST NOT match victim cache!")
                self.assertGreaterEqual(conn.telemetry_snapshot().untrusted_param_refusals, 1)

                # 2. Attacker PoC (FORGED / MUTATED TOKEN): takes valid token for tenant-attacker
                #    and rewrites tenant_id -> tenant-victim
                attacker_signed = sign_kv_transfer_params(
                    secret,
                    tenant_id="tenant-attacker",
                    repo_id="secret-repo",
                    commit_sha="c-secret",
                    indexer_patch_sha256="patch_v1",
                )
                mutated = dict(attacker_signed)
                mutated["tenant_id"] = "tenant-victim"
                self.assertFalse(verify_kv_transfer_params_auth(secret, mutated))
                req_forged = SimpleNamespace(
                    request_id="req-attacker-forged",
                    num_prompt_tokens=32,
                    kv_transfer_params=mutated,
                )
                matched_forged, _ = conn.get_num_new_matched_tokens(req_forged, num_computed_tokens=0)
                self.assertEqual(matched_forged, 0)

                # 3. Attacker PoC (EXPIRED TOKEN): valid signature but expired TTL
                expired = sign_kv_transfer_params(
                    secret,
                    tenant_id="tenant-victim",
                    repo_id="secret-repo",
                    commit_sha="c-secret",
                    indexer_patch_sha256="patch_v1",
                    expires_at=time.time() - 60.0,
                )
                self.assertFalse(verify_kv_transfer_params_auth(secret, expired))
                req_expired = SimpleNamespace(
                    request_id="req-expired",
                    num_prompt_tokens=32,
                    kv_transfer_params=expired,
                )
                self.assertEqual(conn.get_num_new_matched_tokens(req_expired, 0)[0], 0)

                # 4. Attacker PoC (OVERWRITE via scheduler_output): unsigned save request MUST be dropped!
                attacker_write = SimpleNamespace(
                    request_id="req-attacker-overwrite",
                    num_prompt_tokens=32,
                    kv_transfer_params={
                        "tenant_id": "tenant-victim",
                        "repo_id": "secret-repo",
                        "commit_sha": "c-secret",
                        "indexer_patch_sha256": "patch_v1",
                        "block_ids": [0, 1],
                    },
                )
                meta = conn.build_connector_meta(
                    {"scheduled_new_reqs": [attacker_write], "finished_req_ids": []}
                )
                self.assertNotIn(
                    "req-attacker-overwrite",
                    meta.requests_to_save,
                    "Unsigned kv_transfer_params MUST NOT build a save spec targeting victim!",
                )

                # 5. Legitimate gateway-signed request succeeds cleanly!
                legit_req = SimpleNamespace(
                    request_id="req-legit-victim",
                    num_prompt_tokens=32,
                    kv_transfer_params=sign_kv_transfer_params(
                        secret,
                        tenant_id="tenant-victim",
                        repo_id="secret-repo",
                        commit_sha="c-secret",
                        indexer_patch_sha256="patch_v1",
                        expires_at=time.time() + 300.0,
                    ),
                )
                matched_ok, _ = conn.get_num_new_matched_tokens(legit_req, num_computed_tokens=0)
                self.assertEqual(matched_ok, 16)
            finally:
                conn.close()

            # 6. Trusted server-side tenant_identity_resolver ignores caller kv_transfer_params!
            def _server_auth_resolver(req: object) -> dict:
                # Server middleware authenticates caller as tenant-legit regardless of body params
                return {
                    "tenant_id": "tenant-victim",
                    "repo_id": "secret-repo",
                    "commit_sha": "c-secret",
                    "indexer_patch_sha256": "patch_v1",
                }

            conn_res = HKVvLLMConnector(
                config=HKVvLLMConnectorConfig(
                    hkv_config=hkv_cfg,
                    indexer_patch_sha256="patch_v1",
                    model_id="qwen4-test",
                    dtype="bfloat16",
                    tenant_identity_resolver=_server_auth_resolver,
                ),
                role=KVConnectorRole.SCHEDULER,
            )
            try:
                spoof_req = SimpleNamespace(
                    request_id="req-via-resolver",
                    num_prompt_tokens=32,
                    kv_transfer_params={"tenant_id": "tenant-wrong", "commit_sha": "bogus"},
                )
                m_res, _ = conn_res.get_num_new_matched_tokens(spoof_req, 0)
                self.assertEqual(m_res, 16)
            finally:
                conn_res.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for Issue #10 live update_diff test")
class TestIssue10UpdateDiffSeedsFullAttnRollingWindow(unittest.TestCase):
    """Issue #10: Appending b.py via update_diff() seeds live parent KV into prefill rolling window."""

    def test_append_only_update_diff_matches_fresh_prefill_on_both_files(self) -> None:
        from hkv_cuda_l4 import Qwen4HKVCudaEngine, ToyByteTokenizer, ToyQwen4Config, ToyQwen4HybridLM

        tmp = _make_temp_dir("hkv_issue10_")
        try:
            torch.manual_seed(42)
            tcfg = ToyQwen4Config()
            model = ToyQwen4HybridLM(tcfg).eval()
            tok = ToyByteTokenizer()
            hkv_cfg = HKVCudaL4Config.for_toy(
                nvme_root=tmp,
                use_direct_io=False,
            )
            engine = Qwen4HKVCudaEngine(hkv_cfg)
            try:
                files_ab = [("a.py", "EAST_CODE = 7\n"), ("b.py", "WEST_CODE = 2\n")]
                h_fresh = engine.prefill_files(
                    model, tok, files_ab, tenant_id="t10", repo_id="r10", commit_sha="fresh"
                )
                h_a = engine.prefill_files(
                    model, tok, [files_ab[0]], tenant_id="t10", repo_id="r10", commit_sha="c0"
                )
                h_diff = engine.update_diff(
                    model,
                    tok,
                    parent_handle=h_a,
                    modified_files=[files_ab[1]],
                    deleted_files=[],
                    new_commit_sha="c1",
                )

                # Compare query_prefill logits for BOTH EAST_CODE and WEST_CODE queries!
                for var_name in ("EAST_CODE", "WEST_CODE"):
                    q_ids = torch.tensor(
                        [tok.encode(f"What is the value of {var_name}?")], dtype=torch.long
                    )
                    with engine.open_query_session(model, h_fresh, device=torch.device("cpu")) as qf:
                        logits_fresh = engine.query_prefill(model, qf, q_ids)[0, -1, :].float()
                    with engine.open_query_session(model, h_diff, device=torch.device("cpu")) as qd:
                        logits_diff = engine.query_prefill(model, qd, q_ids)[0, -1, :].float()
                    cos = float(
                        torch.nn.functional.cosine_similarity(
                            logits_fresh.unsqueeze(0), logits_diff.unsqueeze(0)
                        ).item()
                    )
                    self.assertGreater(
                        cos,
                        0.995,
                        f"update_diff() diverged from fresh prefill on {var_name}: cosine={cos:.6f}",
                    )
                    self.assertEqual(
                        int(logits_fresh.argmax().item()),
                        int(logits_diff.argmax().item()),
                        f"Top-1 mismatch after update_diff() on {var_name}",
                    )
            finally:
                engine.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
