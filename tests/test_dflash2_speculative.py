#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Blind adversarial verification suite for DFlash 2 parallel block-8
# speculative decoding + exact Hybrid DeltaNet SSM / `QueryDeltaCache` rollback
# in `hkv_cuda_l4`.
#
# Attributes:
#   - DFlash 2 (Apache-2.0): RedHatAI/Qwen4-35B-A3B-speculator.dflash2 /
#     RadixArk/Qwen4-35B-A3B-Dflash2
#   - HorizonKV (MIT): Copyright (c) 2026 Ash Hart
"""Adversarial verification suite for `speculative_dflash.py` and DFlash 2 wiring.

Covers every correctness, rollback, vLLM v1 config, PyTorch/static audit, and
hygiene invariant:
  1. Pure-stdlib import purity in a fresh `python3 -IB` subprocess blocking
     `torch`, `numpy`, `vllm`, and `transformers`.
  2. Exhaustive bit-exact lossless greedy verification across ALL acceptance
     lengths `m in {0, 1, 2, 3, 4, 5, 6, 7}` + 64-token multi-step sequence
     parity against sequential 1-token decoding across adversarial, random,
     partial, and perfect drafters + early EOS handling.
  3. Adversarial non-linear, non-invertible, order-sensitive DeltaNet SSM +
     `QueryDeltaCache` rollback proof (zero ghost state from rejected draft
     tokens + negative control proving corruption without rollback).
  4. Structured JSON Proof Tree `SpeculativeStats` accuracy & NVMe refresh
     reduction + ZDR telemetry hygiene.
  5. vLLM v1 DFlash 2 config builder, `HKVvLLMConnector` rollback safety &
     `speculative_unverified=True` refusal, and `HKVCudaL4Config` backwards
     compatibility (`enable_dflash2_speculative=False`).
  6. `HiddenStateTapBank` pure-stdlib hook safety, AST/static audit of
     `Qwen4HKVCudaEngine` speculative rollback path & license/vendor hygiene,
     plus `@unittest.skipUnless(TORCH_AVAILABLE)` live `ToyQwen4HybridLM`
     bit-exact parity & rollback test ready for L40S.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    DFLASH2_ALT_MODEL_ID,
    DFLASH2_DEFAULT_BLOCK_SIZE,
    DFLASH2_DEFAULT_MODEL_ID,
    DFLASH2_QWEN4_TARGET_LAYERS,
    VALID_DRAFT_SAMPLE_METHODS,
    DFlash2Config,
    DFlash2DecodeResult,
    DFlash2DraftAdapter,
    DFlash2DrafterLoadError,
    DFlash2SpeculativeDecoder,
    ExactPrefixMockDrafter,
    HKVCudaL4Config,
    HKVvLLMConnector,
    HKVvLLMConnectorConfig,
    HiddenStateTapBank,
    KVConnectorRole,
    NVMeL4BlockStore,
    SimulatedHybridState,
    SpeculativeStats,
    SpeculativeVerifyResult,
    build_vllm_dflash2_speculative_config,
    load_dflash2_drafter,
    verify_speculative_block_greedy,
)
from hkv_cuda_l4.vllm_v1_connector import (  # noqa: E402
    build_vllm_dflash2_speculative_config as connector_build_vllm_dflash2_config,
)

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - pure-stdlib host
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Independent Adversarial Non-Linear Recurrent SSM + KV Delta Simulator
# ---------------------------------------------------------------------------


class _AdversarialNonLinearHybridSSM:
    """Independent cryptographically non-invertible, order-sensitive SSM + KV simulator.

    Every token irreversibly folds `(prev_ssm_digest, token, position)` through
    BLAKE2b-256 and shifts a 4-token conv buffer. Even a single ghost token from
    rejected speculative positions permanently mutates `ssm_digest` and diverges
    all subsequent greedy predictions unless exact snapshot+replay rollback occurs.
    """

    def __init__(self, vocab_size: int = 256, seed: bytes = b"dflash2-adversarial-ssm-v1") -> None:
        self.vocab_size = int(vocab_size)
        self.ssm_digest: bytes = hashlib.blake2b(seed, digest_size=32).digest()
        self.conv_window: Tuple[int, ...] = (0, 0, 0, 0)
        self.kv_delta: List[Tuple[int, int]] = []  # (pos, token)
        self.pos: int = 0
        self.nvme_fetches: int = 0

    def _step_one_no_fetch(self, tok: int) -> int:
        pos_before = self.pos
        self.kv_delta.append((pos_before, int(tok)))
        payload = self.ssm_digest + int(tok).to_bytes(4, "little") + pos_before.to_bytes(4, "little")
        self.ssm_digest = hashlib.blake2b(payload, digest_size=32).digest()
        self.conv_window = (self.conv_window + (int(tok),))[-4:]
        self.pos += 1
        mix = int.from_bytes(self.ssm_digest[:4], "little")
        conv_mix = sum((i + 1) * v for i, v in enumerate(self.conv_window))
        kv_tail = self.kv_delta[-1][1] * 13 + len(self.kv_delta) * 29
        return int((mix ^ conv_mix ^ kv_tail) % self.vocab_size)

    def step_token(self, tok: int) -> int:
        self.nvme_fetches += 1
        return self._step_one_no_fetch(tok)

    def step_block(self, block_tokens: Sequence[int]) -> Tuple[int, ...]:
        self.nvme_fetches += 1
        return tuple(self._step_one_no_fetch(t) for t in block_tokens)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "kv_len": len(self.kv_delta),
            "ssm_digest": self.ssm_digest,
            "conv_window": self.conv_window,
            "pos": self.pos,
        }

    def restore_and_replay(
        self,
        snap: Dict[str, Any],
        kept_input_tokens: Tuple[int, ...],
        _vres: SpeculativeVerifyResult,
    ) -> None:
        kv_len = int(snap["kv_len"])
        # 1. Slice full-attention delta KV cleanly back to accepted prefix
        self.kv_delta = self.kv_delta[: kv_len + len(kept_input_tokens)]
        # 2. Restore non-invertible SSM state and replay ONLY accepted input tokens
        self.ssm_digest = bytes(snap["ssm_digest"])
        self.conv_window = tuple(snap["conv_window"])
        self.pos = int(snap["pos"])
        for tok in kept_input_tokens:
            pos_before = self.pos
            payload = self.ssm_digest + int(tok).to_bytes(4, "little") + pos_before.to_bytes(4, "little")
            self.ssm_digest = hashlib.blake2b(payload, digest_size=32).digest()
            self.conv_window = (self.conv_window + (int(tok),))[-4:]
            self.pos += 1

    def signature(self) -> Tuple[Any, ...]:
        return (tuple(self.kv_delta), self.ssm_digest, self.conv_window, self.pos)


class _RandomAdversarialDrafter(DFlash2DraftAdapter):
    """Seeded random drafter that proposes arbitrary noisy tokens."""

    def __init__(self, seed: int = 1337, vocab_size: int = 256) -> None:
        self._seed = seed
        self._vocab_size = vocab_size
        self._rng = random.Random(seed)

    def reset(self) -> None:
        self._rng = random.Random(self._seed)

    def propose_block(
        self,
        anchor_token: int,
        num_speculative_tokens: int,
        *,
        aux_hidden_states: Optional[Any] = None,
        prefix_tokens: Optional[Sequence[int]] = None,
        step_index: int = 0,
    ) -> Tuple[int, ...]:
        del anchor_token, aux_hidden_states, prefix_tokens, step_index
        return tuple(self._rng.randrange(self._vocab_size) for _ in range(num_speculative_tokens))


class _PoisonTailDrafter(DFlash2DraftAdapter):
    """Matches exactly `m` oracle tokens, then injects extreme poison tokens on `m..k-1`."""

    def __init__(
        self,
        oracle_sequence: Sequence[int],
        match_schedule: Sequence[int],
        vocab_size: int = 256,
    ) -> None:
        self._oracle = tuple(oracle_sequence)
        self._schedule = tuple(match_schedule)
        self._vocab_size = vocab_size

    def propose_block(
        self,
        anchor_token: int,
        num_speculative_tokens: int,
        *,
        aux_hidden_states: Optional[Any] = None,
        prefix_tokens: Optional[Sequence[int]] = None,
        step_index: int = 0,
    ) -> Tuple[int, ...]:
        del anchor_token, aux_hidden_states
        start = len(prefix_tokens) if prefix_tokens is not None else 1
        m = min(num_speculative_tokens, self._schedule[step_index % len(self._schedule)])
        out: List[int] = []
        for off in range(num_speculative_tokens):
            pos = start + off
            truth = self._oracle[pos] if pos < len(self._oracle) else 0
            if off < m:
                out.append(truth)
            else:
                # Deliberate high-entropy poison token guaranteed != truth
                poison = (truth ^ 0xA5) % self._vocab_size
                if poison == truth:
                    poison = (truth + 17) % self._vocab_size
                out.append(poison)
        return tuple(out)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Import Purity & Offline Drafter Guard
# ---------------------------------------------------------------------------


class TestPureStdlibImportPurity(unittest.TestCase):
    def test_fresh_subprocess_import_purity_blocking_torch_numpy_vllm(self) -> None:
        """Fresh `python3 -IB` blocking torch/numpy/vllm/transformers imports everything cleanly."""
        probe = r"""
import importlib.abc
import sys

BLOCKED = ("torch", "numpy", "vllm", "transformers")

class BlockHeavyDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"{fullname} blocked by pure-stdlib audit")
        return None

sys.meta_path.insert(0, BlockHeavyDeps())
sys.path.insert(0, sys.argv[1])

import hkv_cuda_l4
import hkv_cuda_l4.speculative_dflash as sd
import hkv_cuda_l4.vllm_v1_connector as vc
try:
    import benchmarks.bench_dflash2_speculative as bd
except ImportError:
    import bench.bench_dflash2_speculative as bd

from hkv_cuda_l4 import (
    DFLASH2_DEFAULT_MODEL_ID,
    DFLASH2_ALT_MODEL_ID,
    DFLASH2_QWEN4_TARGET_LAYERS,
    DFLASH2_DEFAULT_BLOCK_SIZE,
    DFlash2Config,
    SpeculativeVerifyResult,
    SpeculativeStats,
    DFlash2DecodeResult,
    DFlash2DraftAdapter,
    ExactPrefixMockDrafter,
    HiddenStateTapBank,
    SimulatedHybridState,
    DFlash2DrafterLoadError,
    DFlash2HFBlockDrafter,
    DFlash2SpeculativeDecoder,
    verify_speculative_block_greedy,
    build_vllm_dflash2_speculative_config,
    load_dflash2_drafter,
    HKVCudaL4Config,
)

leaked = [m for m in BLOCKED if m in sys.modules]
assert not leaked, f"Leaked forbidden heavy modules: {leaked}"

report = bd.run_dry_run_benchmark(block_size=8, max_new_tokens=32)
assert report["all_passed"] is True, f"dry-run benchmark failed: {report}"
assert vc.build_vllm_dflash2_speculative_config is sd.build_vllm_dflash2_speculative_config
assert HKVCudaL4Config.for_qwen4_35b().enable_dflash2_speculative is False
print("DFLASH2_PURE_STDLIB_PURITY_OK")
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
            f"Pure-stdlib purity probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("DFLASH2_PURE_STDLIB_PURITY_OK", proc.stdout)

    def test_load_dflash2_drafter_offline_graceful_error(self) -> None:
        """Calling `load_dflash2_drafter` without torch or cached weights fails cleanly."""
        with self.assertRaises(ValueError):
            load_dflash2_drafter("   ")
        if not TORCH_AVAILABLE:
            with self.assertRaises(DFlash2DrafterLoadError) as ctx:
                load_dflash2_drafter(DFLASH2_DEFAULT_MODEL_ID, local_files_only=True)
            self.assertIn("PyTorch", str(ctx.exception))


# ---------------------------------------------------------------------------
# 2. Exhaustive Lossless Speculative Verification (m in 0..7) & 64-Token Parity
# ---------------------------------------------------------------------------


class TestLosslessSpeculativeVerification(unittest.TestCase):
    def test_exhaustive_all_acceptance_lengths_m_0_through_7(self) -> None:
        """Exhaustively verify m in {0, 1, 2, 3, 4, 5, 6, 7} for block_size=8."""
        anchor = 42
        base_targets = (10, 20, 30, 40, 50, 60, 70, 80)  # length 8 = 1 + 7

        for m in range(8):
            drafts: List[int] = []
            for i in range(7):
                if i < m:
                    drafts.append(base_targets[i])
                else:
                    # Mismatch at i == m; even if later drafts accidentally matched,
                    # verification MUST stop at the first mismatch m!
                    if i == m:
                        drafts.append(base_targets[i] + 99)
                    else:
                        # Deliberately match after mismatch to ensure no skipping!
                        drafts.append(base_targets[i])

            res = verify_speculative_block_greedy(anchor, drafts, base_targets)
            self.assertIsInstance(res, SpeculativeVerifyResult)
            self.assertEqual(res.anchor_token, anchor)
            self.assertEqual(res.block_size, 8)
            self.assertEqual(res.accepted_draft_count, m)
            self.assertEqual(res.rejected_draft_count, 7 - m)
            self.assertEqual(res.bonus_token, base_targets[m])
            expected_emitted = tuple(drafts[:m]) + (base_targets[m],)
            self.assertEqual(res.emitted_tokens, expected_emitted)
            self.assertEqual(len(res.emitted_tokens), m + 1)
            self.assertEqual(res.kept_kv_tokens, m + 1)
            self.assertEqual(res.needs_ssm_rollback, m < 7)
            self.assertEqual(res.rollback_delta_tokens, 7 - m)

            # ZDR check on SpeculativeVerifyResult.to_dict()
            d = res.to_dict()
            self.assertEqual(d["accepted_draft_count"], m)
            self.assertEqual(d["rejected_draft_count"], 7 - m)
            self.assertEqual(d["emitted_count"], m + 1)
            self.assertNotIn("anchor_token", d)
            self.assertNotIn("draft_tokens", d)
            self.assertNotIn("emitted_tokens", d)

    def test_verify_speculative_block_greedy_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(1, [], [2])
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(1, [2, 3], [2, 3])  # len 2 != 3
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(-1, [2], [2, 3])
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(True, [2], [2, 3])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(1, [2, -5], [2, 3, 4])
        with self.assertRaises(ValueError):
            verify_speculative_block_greedy(1, [2], [2, False])  # type: ignore[list-item]

    def test_64_token_multistep_bit_exact_parity_all_drafter_regimes(self) -> None:
        """64-token decode across m=0..7, random, and varying drafters == sequential 1-tok decode."""
        cfg = DFlash2Config.for_qwen4_35b()
        anchor0 = 73
        max_new = 64

        # Sequential 1-token reference
        ref_sim = _AdversarialNonLinearHybridSSM(vocab_size=256)
        baseline_ids: List[int] = [anchor0]
        for _ in range(max_new - 1):
            baseline_ids.append(ref_sim.step_token(baseline_ids[-1]))
        ref_sig = ref_sim.signature()

        regimes: List[Tuple[str, DFlash2DraftAdapter]] = [
            (f"const_m_{m}", ExactPrefixMockDrafter(oracle_sequence=baseline_ids, match_prefix_len=m))
            for m in range(8)
        ]
        regimes.append(
            (
                "varying_schedule",
                ExactPrefixMockDrafter(
                    oracle_sequence=baseline_ids,
                    match_prefix_len=(0, 7, 1, 6, 2, 5, 3, 4),
                ),
            )
        )
        regimes.append(("random_seed_1337", _RandomAdversarialDrafter(seed=1337)))
        regimes.append(("random_seed_9999", _RandomAdversarialDrafter(seed=9999)))

        for name, drafter in regimes:
            with self.subTest(regime=name):
                sim = _AdversarialNonLinearHybridSSM(vocab_size=256)
                decoder = DFlash2SpeculativeDecoder(config=cfg, drafter=drafter)
                res = decoder.decode_dry_run(
                    initial_anchor_token=anchor0,
                    max_new_tokens=max_new,
                    step_fn=sim.step_block,
                    snapshot_state_fn=sim.snapshot,
                    restore_state_fn=sim.restore_and_replay,
                    single_token_step_fn=sim.step_token,
                )
                self.assertEqual(res.generated_ids, baseline_ids, f"{name}: token sequence diverged!")
                self.assertEqual(sim.signature(), ref_sig, f"{name}: KV/SSM state diverged!")
                self.assertEqual(len(res.generated_ids), max_new)
                self.assertEqual(sim.nvme_fetches, res.stats.steps)

    def test_boundary_max_new_tokens_and_early_eos_exact_rollback(self) -> None:
        """Test edge lengths (0, 1, 2, 7, 8, 9, 16) and early EOS at draft/bonus positions."""
        cfg = DFlash2Config.for_qwen4_35b()
        anchor0 = 19

        # Boundary lengths
        for n_max in (0, 1, 2, 7, 8, 9, 15, 16, 17):
            ref = _AdversarialNonLinearHybridSSM()
            base_ids = [] if n_max == 0 else [anchor0]
            for _ in range(max(0, n_max - 1)):
                base_ids.append(ref.step_token(base_ids[-1]))

            sim = _AdversarialNonLinearHybridSSM()
            drafter = ExactPrefixMockDrafter(oracle_sequence=base_ids, match_prefix_len=(5, 0, 7, 2))
            dec = DFlash2SpeculativeDecoder(config=cfg, drafter=drafter)
            res = dec.decode_dry_run(
                initial_anchor_token=anchor0,
                max_new_tokens=n_max,
                step_fn=sim.step_block,
                snapshot_state_fn=sim.snapshot,
                restore_state_fn=sim.restore_and_replay,
                single_token_step_fn=sim.step_token,
            )
            self.assertEqual(res.generated_ids, base_ids, f"n_max={n_max}: tokens diverged")
            self.assertEqual(sim.signature(), ref.signature(), f"n_max={n_max}: state diverged")

        # Early EOS inside an accepted speculative block (positions 1, 3, 8, 12)
        full_ref = _AdversarialNonLinearHybridSSM()
        full_seq = [anchor0]
        for _ in range(25):
            full_seq.append(full_ref.step_token(full_seq[-1]))

        for eos_pos in (1, 3, 8, 12):
            eos_tok = full_seq[eos_pos]
            # Sequential reference stopping at first occurrence of eos_tok
            seq_ref = _AdversarialNonLinearHybridSSM()
            seq_out = [anchor0]
            if anchor0 != eos_tok:
                while len(seq_out) < 26:
                    nxt = seq_ref.step_token(seq_out[-1])
                    seq_out.append(nxt)
                    if nxt == eos_tok:
                        break

            sim = _AdversarialNonLinearHybridSSM()
            # Perfect drafter so EOS lands strictly inside an accepted draft block
            drafter = ExactPrefixMockDrafter(oracle_sequence=full_seq, match_prefix_len=7)
            dec = DFlash2SpeculativeDecoder(config=cfg, drafter=drafter)
            res = dec.decode_dry_run(
                initial_anchor_token=anchor0,
                max_new_tokens=26,
                step_fn=sim.step_block,
                snapshot_state_fn=sim.snapshot,
                restore_state_fn=sim.restore_and_replay,
                single_token_step_fn=sim.step_token,
                eos_token_id=eos_tok,
            )
            self.assertEqual(res.generated_ids, seq_out, f"eos_pos={eos_pos}: tokens diverged")
            self.assertEqual(
                sim.signature(),
                seq_ref.signature(),
                f"eos_pos={eos_pos}: ghost KV/SSM tokens committed past EOS!",
            )


# ---------------------------------------------------------------------------
# 3. Adversarial DeltaNet SSM + QueryDeltaCache Rollback Proof (Zero Ghost State)
# ---------------------------------------------------------------------------


class TestAdversarialSSMRollbackZeroGhostState(unittest.TestCase):
    def test_non_invertible_ssm_and_kv_rollback_zero_ghosting_plus_negative_control(self) -> None:
        """Prove rejected poison drafts leak 0 bits into SSM/KV, AND prove corruption without rollback."""
        anchor0 = 101
        max_new = 64

        ref = _AdversarialNonLinearHybridSSM(vocab_size=256)
        baseline_ids = [anchor0]
        for _ in range(max_new - 1):
            baseline_ids.append(ref.step_token(baseline_ids[-1]))
        ref_sig = ref.signature()

        # Schedule hitting EVERY partial acceptance length m in 0..6 (all trigger poison + rollback!)
        poison_schedule = (0, 1, 2, 3, 4, 5, 6, 0, 4, 2, 6, 1, 5, 3)

        # Positive proof: exact_ssm_rollback=True -> bit-exact tokens, KV delta, SSM digest, conv window
        sim_good = _AdversarialNonLinearHybridSSM(vocab_size=256)
        rollback_calls = 0

        def _counting_restore(snap: Dict[str, Any], kept: Tuple[int, ...], vres: SpeculativeVerifyResult) -> None:
            nonlocal rollback_calls
            rollback_calls += 1
            sim_good.restore_and_replay(snap, kept, vres)

        drafter_good = _PoisonTailDrafter(baseline_ids, poison_schedule, vocab_size=256)
        dec_good = DFlash2SpeculativeDecoder(
            config=DFlash2Config.for_qwen4_35b(exact_ssm_rollback=True),
            drafter=drafter_good,
        )
        res_good = dec_good.decode_dry_run(
            initial_anchor_token=anchor0,
            max_new_tokens=max_new,
            step_fn=sim_good.step_block,
            snapshot_state_fn=sim_good.snapshot,
            restore_state_fn=_counting_restore,
            single_token_step_fn=sim_good.step_token,
        )
        self.assertEqual(res_good.generated_ids, baseline_ids)
        self.assertEqual(len(sim_good.kv_delta), len(ref.kv_delta))
        self.assertEqual(sim_good.kv_delta, ref.kv_delta)
        self.assertEqual(sim_good.ssm_digest, ref.ssm_digest)
        self.assertEqual(sim_good.conv_window, ref.conv_window)
        self.assertEqual(sim_good.signature(), ref_sig)
        self.assertGreater(rollback_calls, 0)
        self.assertEqual(res_good.stats.ssm_rollbacks, rollback_calls)

        # Negative control: disable rollback -> ghost state MUST poison SSM & diverge tokens,
        # AND stats.ssm_rollbacks MUST honestly report 0 because zero rollbacks were executed!
        sim_bad = _AdversarialNonLinearHybridSSM(vocab_size=256)
        bad_rollback_calls = 0

        def _never_called_restore(
            snap: Dict[str, Any], kept: Tuple[int, ...], vres: SpeculativeVerifyResult
        ) -> None:
            nonlocal bad_rollback_calls
            bad_rollback_calls += 1
            sim_bad.restore_and_replay(snap, kept, vres)

        drafter_bad = _PoisonTailDrafter(baseline_ids, poison_schedule, vocab_size=256)
        dec_bad = DFlash2SpeculativeDecoder(
            config=DFlash2Config.for_qwen4_35b(exact_ssm_rollback=False),
            drafter=drafter_bad,
        )
        res_bad = dec_bad.decode_dry_run(
            initial_anchor_token=anchor0,
            max_new_tokens=max_new,
            step_fn=sim_bad.step_block,
            snapshot_state_fn=sim_bad.snapshot,
            restore_state_fn=_never_called_restore,
            single_token_step_fn=sim_bad.step_token,
        )
        self.assertEqual(bad_rollback_calls, 0)
        self.assertNotEqual(sim_bad.ssm_digest, ref.ssm_digest)
        self.assertNotEqual(res_bad.generated_ids, baseline_ids)
        self.assertEqual(
            res_bad.stats.ssm_rollbacks,
            0,
            "stats.ssm_rollbacks must be 0 when exact_ssm_rollback=False (no rollback executed)",
        )
        self.assertEqual(
            res_bad.stats.total_rollback_tokens,
            0,
            "stats.total_rollback_tokens must be 0 when exact_ssm_rollback=False",
        )

    def test_simulated_hybrid_state_preserves_tombstone_exclusion(self) -> None:
        """Speculative block verification NEVER selects tombstoned blocks."""
        tombstones = frozenset({1, 3, 7, 11})
        live_blocks = tuple(range(16))
        sim = SimulatedHybridState(tombstoned_blocks=tombstones, live_blocks=live_blocks)
        ref = SimulatedHybridState(tombstoned_blocks=tombstones, live_blocks=live_blocks)

        baseline = [55]
        for _ in range(31):
            baseline.append(ref.step_token(baseline[-1]))

        drafter = ExactPrefixMockDrafter(oracle_sequence=baseline, match_prefix_len=(0, 3, 7, 2))
        dec = DFlash2SpeculativeDecoder(config=DFlash2Config(), drafter=drafter)
        res = dec.decode_dry_run(
            initial_anchor_token=55,
            max_new_tokens=32,
            step_fn=sim.step_block,
            snapshot_state_fn=sim.snapshot,
            restore_state_fn=sim.restore_and_replay,
            single_token_step_fn=sim.step_token,
        )
        self.assertEqual(res.generated_ids, baseline)
        self.assertEqual(sim.state_signature(), ref.state_signature())
        self.assertTrue(tombstones.isdisjoint(set(sim.last_selected_blocks)))


# ---------------------------------------------------------------------------
# 4. Structured JSON Proof Tree Stats & NVMe Refresh Reduction
# ---------------------------------------------------------------------------


class TestSpeculativeStatsAndNVMeSavings(unittest.TestCase):
    def test_speculative_stats_exact_formulas(self) -> None:
        """Verify acceptance_rate, mean_accepted_per_step, speedup, rollbacks, NVMe savings."""
        empty = SpeculativeStats()
        self.assertEqual(empty.acceptance_rate, 0.0)
        self.assertEqual(empty.mean_accepted_per_step, 0.0)
        self.assertEqual(empty.mean_emitted_per_step, 0.0)
        self.assertEqual(empty.theoretical_step_speedup, 1.0)
        self.assertEqual(empty.nvme_refresh_savings_ratio, 0.0)

        # Mixed schedule: m = 0, 3, 5, 7 (block_size = 8, K_spec = 7)
        stats = SpeculativeStats()
        targets = (10, 11, 12, 13, 14, 15, 16, 17)
        for m in (0, 3, 5, 7):
            drafts = tuple(targets[i] if i < m else targets[i] + 50 for i in range(7))
            vres = verify_speculative_block_greedy(1, drafts, targets)
            stats.record(vres)

        self.assertEqual(stats.steps, 4)
        self.assertEqual(stats.total_draft_proposed, 28)
        self.assertEqual(stats.total_draft_accepted, 15)
        self.assertEqual(stats.total_draft_rejected, 13)
        self.assertEqual(stats.total_emitted_tokens, 19)  # 1 + 4 + 6 + 8
        self.assertEqual(stats.ssm_rollbacks, 3)
        self.assertEqual(stats.total_rollback_tokens, 13)
        self.assertEqual(stats.zero_accept_steps, 1)
        self.assertEqual(stats.full_accept_steps, 1)
        self.assertAlmostEqual(stats.acceptance_rate, 15.0 / 28.0, places=9)
        self.assertAlmostEqual(stats.mean_accepted_per_step, 15.0 / 4.0, places=9)
        self.assertAlmostEqual(stats.mean_emitted_per_step, 19.0 / 4.0, places=9)
        self.assertAlmostEqual(stats.theoretical_step_speedup, 19.0 / 4.0, places=9)
        self.assertAlmostEqual(stats.nvme_refresh_savings_ratio, 1.0 - (4.0 / 19.0), places=9)

        d = stats.to_dict()
        self.assertEqual(d["steps"], 4)
        self.assertEqual(d["ssm_rollbacks"], 3)
        self.assertAlmostEqual(d["acceptance_rate"], round(15.0 / 28.0, 4), places=6)
        self.assertAlmostEqual(d["nvme_refresh_savings_ratio"], round(15.0 / 19.0, 4), places=6)

    def test_structured_json_proof_tree_high_acceptance_nvme_savings(self) -> None:
        """Full 7/7 acceptance on structured JSON Proof Tree yields 8x speedup & 87.5% NVMe savings."""
        proof_tree_json = (
            '{"schema":"assure.proof_tree.v1","verdict":"HOLDS",'
            '"axioms":["propext","Classical.choice","Quot.sound"],"false_holds":0}'
        )
        proof_bytes = list(proof_tree_json.encode("utf-8"))
        # Generate exact 33 tokens (1 anchor + 32 decoded = 4 full blocks of 8!)
        sim = SimulatedHybridState(tombstoned_blocks=frozenset({2, 5}), live_blocks=tuple(range(12)))
        ref = SimulatedHybridState(tombstoned_blocks=frozenset({2, 5}), live_blocks=tuple(range(12)))
        for b in proof_bytes[:-1]:
            sim._advance_one_token(b)
            ref._advance_one_token(b)

        anchor0 = proof_bytes[-1]
        baseline = [anchor0]
        for _ in range(32):
            baseline.append(ref.step_token(baseline[-1]))

        drafter = ExactPrefixMockDrafter(oracle_sequence=baseline, match_prefix_len=7)
        dec = DFlash2SpeculativeDecoder(config=DFlash2Config.for_qwen4_35b(), drafter=drafter)
        res = dec.decode_dry_run(
            initial_anchor_token=anchor0,
            max_new_tokens=33,
            step_fn=sim.step_block,
            snapshot_state_fn=sim.snapshot,
            restore_state_fn=sim.restore_and_replay,
            single_token_step_fn=sim.step_token,
        )
        self.assertEqual(res.generated_ids, baseline)
        self.assertEqual(sim.state_signature(), ref.state_signature())
        self.assertEqual(res.stats.steps, 4)
        self.assertEqual(res.stats.total_emitted_tokens, 32)
        self.assertEqual(res.stats.ssm_rollbacks, 0)
        self.assertAlmostEqual(res.stats.acceptance_rate, 1.0, places=9)
        self.assertAlmostEqual(res.stats.mean_accepted_per_step, 7.0, places=9)
        self.assertAlmostEqual(res.stats.theoretical_step_speedup, 8.0, places=9)
        self.assertAlmostEqual(res.stats.nvme_refresh_savings_ratio, 0.875, places=9)
        self.assertEqual(ref.nvme_fetches, 32)
        self.assertEqual(sim.nvme_fetches, 4)

        # ZDR hygiene: to_public_dict must never contain raw prompt text or token arrays
        pub_json = json.dumps(res.to_public_dict())
        self.assertNotIn("assure.proof_tree.v1", pub_json)
        self.assertNotIn("generated_ids", pub_json)


# ---------------------------------------------------------------------------
# 5. vLLM v1 DFlash 2 Config, Connector Safety & HKVCudaL4Config Compat
# ---------------------------------------------------------------------------


class TestVLLMDFlash2ConfigAndCompatibility(unittest.TestCase):
    def test_build_vllm_dflash2_speculative_config_exact_fields_and_validation(self) -> None:
        """Exact vLLM v1 fields (`hc_mix`, `dflash`, `7`, `(19,23,27,31,35)`) + strict rejections."""
        out = build_vllm_dflash2_speculative_config()
        self.assertEqual(out["hf_overrides"], {"aux_hidden_state": "hc_mix"})
        self.assertEqual(out["speculative_config"]["method"], "dflash")
        self.assertEqual(out["speculative_config"]["model"], DFLASH2_DEFAULT_MODEL_ID)
        self.assertEqual(out["speculative_config"]["num_speculative_tokens"], 7)
        self.assertEqual(out["speculative_config"]["draft_sample_method"], "greedy")
        # vLLM 0.36+ SpeculativeConfig rejects positive draft_temperature_scale under greedy
        self.assertNotIn("draft_temperature_scale", out["speculative_config"])
        self.assertEqual(tuple(out["target_layer_ids"]), (19, 23, 27, 31, 35))
        self.assertEqual(out["block_size"], 8)

        # Re-export identity in vllm_v1_connector
        self.assertIs(connector_build_vllm_dflash2_config, build_vllm_dflash2_speculative_config)
        self.assertEqual(connector_build_vllm_dflash2_config(), out)

        # CLI args parse back to exact dicts
        cli = out["cli_args"]
        self.assertEqual(cli[0], "--hf-overrides")
        self.assertEqual(json.loads(cli[1]), out["hf_overrides"])
        self.assertEqual(cli[2], "--speculative-config")
        self.assertEqual(json.loads(cli[3]), out["speculative_config"])

        # Alt Apache-2.0 RadixArk model + probabilistic method works
        alt_cfg = DFlash2Config(
            block_size=8,
            num_speculative_tokens=7,
            model_id=DFLASH2_ALT_MODEL_ID,
            draft_sample_method="probabilistic",
            draft_temperature_scale=0.8,
        )
        alt_out = build_vllm_dflash2_speculative_config(alt_cfg)
        self.assertEqual(alt_out["speculative_config"]["model"], DFLASH2_ALT_MODEL_ID)
        self.assertEqual(alt_out["speculative_config"]["draft_sample_method"], "probabilistic")

        # Strict rejection of invalid block_size / draft_sample_method / temperature / layers
        for bad_kwargs in (
            {"block_size": 1, "num_speculative_tokens": 0},
            {"block_size": 0, "num_speculative_tokens": 0},
            {"block_size": -8, "num_speculative_tokens": 7},
            {"block_size": True, "num_speculative_tokens": 0},
            {"block_size": 8, "num_speculative_tokens": 6},
            {"draft_sample_method": "beam_search"},
            {"draft_sample_method": ""},
            {"draft_sample_method": 123},
            {"draft_temperature_scale": 0.0},
            {"draft_temperature_scale": -0.5},
            {"draft_temperature_scale": float("nan")},
            {"draft_temperature_scale": float("inf")},
            {"draft_temperature_scale": True},
            {"target_layer_ids": ()},
            {"target_layer_ids": (19, 19)},
            {"target_layer_ids": (-1, 19)},
            {"model_id": "   "},
            {"aux_hidden_state": ""},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    DFlash2Config(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            build_vllm_dflash2_speculative_config({"method": "dflash"})  # type: ignore[arg-type]

    def test_hkv_cuda_l4_config_backwards_compatibility(self) -> None:
        """HKVCudaL4Config defaults `enable_dflash2_speculative=False` and validates cleanly."""
        secret = b"top-secret-hmac-dflash2-do-not-expose"
        for cfg in (
            HKVCudaL4Config(hmac_secret=secret),
            HKVCudaL4Config.for_qwen4_35b(hmac_secret=secret),
            HKVCudaL4Config.for_toy(hmac_secret=secret),
        ):
            self.assertFalse(cfg.enable_dflash2_speculative)
            self.assertEqual(cfg.dflash2_block_size, 8)
            self.assertEqual(cfg.dflash2_target_layer_ids, DFLASH2_QWEN4_TARGET_LAYERS)
            self.assertEqual(cfg.dflash2_model_id, DFLASH2_DEFAULT_MODEL_ID)
            pub = cfg.to_public_dict()
            self.assertIs(pub["enable_dflash2_speculative"], False)
            self.assertEqual(pub["dflash2_block_size"], 8)
            self.assertEqual(tuple(pub["dflash2_target_layer_ids"]), (19, 23, 27, 31, 35))
            self.assertEqual(pub["dflash2_model_id"], DFLASH2_DEFAULT_MODEL_ID)
            self.assertNotIn("hmac_secret", pub)
            self.assertNotIn(secret.decode("ascii"), json.dumps(pub))

        # Derivation via DFlash2Config.from_hkv_config
        opt_cfg = HKVCudaL4Config.for_qwen4_35b(
            enable_dflash2_speculative=True,
            dflash2_block_size=4,
            dflash2_target_layer_ids=(19, 27, 35),
            dflash2_model_id=DFLASH2_ALT_MODEL_ID,
        )
        derived = DFlash2Config.from_hkv_config(opt_cfg)
        self.assertEqual(derived.block_size, 4)
        self.assertEqual(derived.num_speculative_tokens, 3)
        self.assertEqual(derived.target_layer_ids, (19, 27, 35))
        self.assertEqual(derived.model_id, DFLASH2_ALT_MODEL_ID)

        # Validation failures in HKVCudaL4Config
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(dflash2_block_size=1)
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(dflash2_block_size=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(dflash2_target_layer_ids=())
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(dflash2_target_layer_ids=(3, 3))
        with self.assertRaises(ValueError):
            HKVCudaL4Config.for_toy(dflash2_model_id="  ")

    def test_vllm_connector_speculative_unverified_refusal_and_rollback_safety(self) -> None:
        """HKVvLLMConnector refuses `speculative_unverified=True` writes and validates rollback safety."""
        tmp = tempfile.mkdtemp(prefix="hkv_vllm_dflash2_")
        try:
            hkv_cfg = HKVCudaL4Config.for_toy(
                nvme_root=tmp,
                use_direct_io=False,
                enable_dflash2_speculative=True,
            )
            conn_cfg = HKVvLLMConnectorConfig(hkv_config=hkv_cfg)
            conn = HKVvLLMConnector(
                conn_cfg,
                role=KVConnectorRole.WORKER,
            )
            try:
                vllm_df = conn.build_dflash2_speculative_config()
                self.assertEqual(vllm_df["hf_overrides"]["aux_hidden_state"], "hc_mix")
                self.assertEqual(vllm_df["speculative_config"]["method"], "dflash")
                self.assertEqual(vllm_df["speculative_config"]["num_speculative_tokens"], 7)

                # Refusal via kwargs
                with self.assertRaises(ValueError):
                    conn.save_kv_layer("layers.1", {}, speculative_unverified=True)
                # Refusal via attn_metadata dict
                with self.assertRaises(ValueError):
                    conn.save_kv_layer("layers.1", {}, attn_metadata={"speculative_unverified": True})

                # Rollback safety check
                safety = conn.validate_speculative_rollback_safety(
                    request_id="req-spec-1", accepted_tokens=4, rejected_tokens=3
                )
                self.assertTrue(safety["l4_base_immutable"])
                self.assertEqual(safety["nvme_mutation_bytes"], 0)
                self.assertTrue(safety["rollback_safe"])

                # Invalid counts rejected
                with self.assertRaises(ValueError):
                    conn.validate_speculative_rollback_safety("req-spec-1", -1, 2)
                with self.assertRaises(ValueError):
                    conn.validate_speculative_rollback_safety("req-spec-1", True, 2)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    conn.validate_speculative_rollback_safety("req-spec-1", 1, -2)

                self.assertFalse(conn.abort_speculative_save("nonexistent-req"))
            finally:
                conn.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_build_bounded_dflash2_draft_overlay_rewrites_only_max_pos(self) -> None:
        """Pure-stdlib bounded DFlash 2 RoPE overlay preserves weights and fails closed on oversize cap."""
        from hkv_cuda_l4 import build_bounded_dflash2_draft_overlay

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "transformer_layer_config": {
                            "max_position_embeddings": 1048576,
                            "num_attention_heads": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (src / "model.safetensors").write_bytes(b"FAKEWEIGHTS")
            out = build_bounded_dflash2_draft_overlay(src, dst, max_position_embeddings=131072)
            self.assertEqual(out, dst)
            patched = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(patched["transformer_layer_config"]["max_position_embeddings"], 131072)
            self.assertEqual(patched["transformer_layer_config"]["num_attention_heads"], 16)
            self.assertTrue((dst / "model.safetensors").is_symlink())
            self.assertEqual((dst / "model.safetensors").read_bytes(), b"FAKEWEIGHTS")
            with self.assertRaises(ValueError):
                build_bounded_dflash2_draft_overlay(src, Path(td) / "bad", max_position_embeddings=2097152)


# ---------------------------------------------------------------------------
# 6. HiddenStateTapBank Hook Hygiene + Static Audit + Live PyTorch L40S Test
# ---------------------------------------------------------------------------


class _FakeHookHandle:
    def __init__(self, registry: List[Any], fn: Any) -> None:
        self._registry = registry
        self._fn = fn
        self.removed = False

    def remove(self) -> None:
        self.removed = True
        if self._fn in self._registry:
            self._registry.remove(self._fn)


class _FakeLayer:
    def __init__(self, layer_idx: int, *, fail_register: bool = False) -> None:
        self.layer_idx = layer_idx
        self.fail_register = fail_register
        self.hooks: List[Any] = []

    def register_forward_hook(self, fn: Any) -> _FakeHookHandle:
        if self.fail_register:
            raise RuntimeError(f"Simulated register_forward_hook failure at layer {self.layer_idx}")
        self.hooks.append(fn)
        return _FakeHookHandle(self.hooks, fn)

    def forward(self, x: Any) -> Tuple[Any, None]:
        out = (x, None)
        for h in list(self.hooks):
            ret = h(self, (x,), out)
            assert ret is None, "HiddenStateTapBank hook MUST be strictly read-only (return None)"
        return out


class _FakeModel:
    def __init__(self, layers: List[_FakeLayer]) -> None:
        self.layers = layers


class TestHiddenStateTapBankAndStaticAudit(unittest.TestCase):
    def test_hidden_state_tap_bank_read_only_and_finally_cleanup(self) -> None:
        """Read-only hooks detach cleanly in `finally:`, including on exceptions & partial attach."""
        layers = [_FakeLayer(i) for i in range(6)]
        model = _FakeModel(layers)
        bank = HiddenStateTapBank((1, 3, 5))

        with bank.attached(model):
            self.assertTrue(bank.is_attached)
            self.assertEqual(len(layers[1].hooks), 1)
            self.assertEqual(len(layers[3].hooks), 1)
            self.assertEqual(len(layers[5].hooks), 1)
            self.assertEqual(len(layers[0].hooks), 0)

            layers[1].forward("h1")
            layers[3].forward("h3")
            layers[5].forward("h5")
            self.assertEqual(bank.captured, {1: "h1", 3: "h3", 5: "h5"})

        self.assertFalse(bank.is_attached)
        self.assertEqual(bank.captured, {})
        for lyr in layers:
            self.assertEqual(len(lyr.hooks), 0)

        # Exception inside `with bank.attached(model):` MUST detach all hooks!
        with self.assertRaises(RuntimeError):
            with bank.attached(model):
                self.assertTrue(bank.is_attached)
                raise RuntimeError("boom inside forward")
        self.assertFalse(bank.is_attached)
        for lyr in layers:
            self.assertEqual(len(lyr.hooks), 0)

        # Partial attach failure MUST NOT leak earlier layer hooks!
        bad_layers = [_FakeLayer(0), _FakeLayer(1), _FakeLayer(2, fail_register=True), _FakeLayer(3)]
        bad_model = _FakeModel(bad_layers)
        bad_bank = HiddenStateTapBank((0, 1, 2))
        with self.assertRaises(RuntimeError):
            bad_bank.attach(bad_model)
        self.assertFalse(bad_bank.is_attached, "Partial attach failure must clean up earlier hooks!")
        for lyr in bad_layers:
            self.assertEqual(
                len(lyr.hooks),
                0,
                f"Leaked forward hook on layer {lyr.layer_idx} after partial attach failure!",
            )

    def test_static_audit_speculative_engine_rollback_and_hygiene(self) -> None:
        """AST/static audit: hook finally cleanup, exact rollback invariants, attribution, 0 vendor leaks."""
        spec_path = _PROJECT_ROOT / "hkv_cuda_l4" / "speculative_dflash.py"
        bench_path = (
            _PROJECT_ROOT / "benchmarks" / "bench_dflash2_speculative.py"
            if (_PROJECT_ROOT / "benchmarks" / "bench_dflash2_speculative.py").is_file()
            else _PROJECT_ROOT / "bench" / "bench_dflash2_speculative.py"
        )
        engine_path = _PROJECT_ROOT / "hkv_cuda_l4" / "qwen4_hkv_cuda.py"

        spec_src = spec_path.read_text(encoding="utf-8")
        bench_src = bench_path.read_text(encoding="utf-8")
        engine_src = engine_path.read_text(encoding="utf-8")

        # 1. AST verify `HiddenStateTapBank.attached` has Try with finalbody calling `self.detach()`
        spec_tree = ast.parse(spec_src)
        tap_attached_ok = False
        verify_block_finally_ok = False
        verify_block_has_slice_kv = False
        verify_block_has_ssm_clone = False
        verify_block_guards_ssm_before_none = False

        for node in ast.walk(spec_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "attached":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Try) and sub.finalbody:
                        fin_src = ast.unparse(sub.finalbody)
                        if "detach" in fin_src:
                            tap_attached_ok = True
            if isinstance(node, ast.FunctionDef) and node.name == "verify_block_torch":
                fn_src = ast.unparse(node)
                if "_slice_query_delta_kv" in fn_src:
                    verify_block_has_slice_kv = True
                if "_clone_ssm_cache_obj" in fn_src:
                    verify_block_has_ssm_clone = True
                if "ssm_before is not None" in fn_src:
                    verify_block_guards_ssm_before_none = True
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Try) and sub.finalbody:
                        fin_src = ast.unparse(sub.finalbody)
                        if "linear_hook_handles" in fin_src and "remove" in fin_src:
                            verify_block_finally_ok = True

        self.assertTrue(tap_attached_ok, "HiddenStateTapBank.attached must detach in finally:")
        self.assertTrue(verify_block_finally_ok, "verify_block_torch must remove linear hooks in finally:")
        self.assertTrue(verify_block_has_slice_kv, "verify_block_torch must slice QueryDeltaCache KV")
        self.assertTrue(verify_block_has_ssm_clone, "verify_block_torch must snapshot/restore SSM cache")
        self.assertTrue(
            verify_block_guards_ssm_before_none,
            "verify_block_torch must guard `ssm_before is not None` before linear-only replay "
            "(else ssm_before=None overwrites query_cache.ssm_cache back to None)",
        )

        # 2. Verify zero tombstone bypass in qwen4_hkv_cuda.py and speculative_dflash.py
        self.assertIn("invalid_blk_mask", engine_src)
        self.assertIn("tombstoned_blocks_selected", spec_src)

        # 3. Attribution & license hygiene (MIT + Apache-2.0 DFlash 2)
        for p, text in ((spec_path, spec_src), (bench_path, bench_src)):
            self.assertIn("SPDX-License-Identifier: Apache-2.0 AND MIT", text, f"{p.name}: missing SPDX")
            self.assertIn("Apache", text, f"{p.name}: missing Apache-2.0 attribution")
            self.assertIn("MIT", text, f"{p.name}: missing MIT attribution")
            self.assertIn("RedHatAI/Qwen4-35B-A3B-speculator.dflash2", text, f"{p.name}: missing DFlash 2 ID")

        # 4. Zero disallowed vendor mentions or secrets across all hkv-cuda-l4 files
        v1 = "anth" + "ropic"
        v2 = "cla" + "ude"
        disallowed_re = re.compile(rf"\b({v1}|{v2})\b", re.IGNORECASE)
        secret_re = re.compile(r"(AKIA[0-9A-Z]{16}|sk-[a-zA-Z0-9]{20,}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)")
        for py_file in sorted((_PROJECT_ROOT / "hkv_cuda_l4").rglob("*.py")) + sorted(
            (_PROJECT_ROOT / "bench").rglob("*.py")
        ):
            txt = py_file.read_text(encoding="utf-8")
            self.assertIsNone(disallowed_re.search(txt), f"Disallowed vendor mention in {py_file.name}")
            self.assertIsNone(secret_re.search(txt), f"Potential secret in {py_file.name}")


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for live ToyQwen4HybridLM GPU/CPU test")
class TestLivePyTorchToyQwen4DFlash2Parity(unittest.TestCase):
    def test_toy_qwen4_hybrid_lm_bit_exact_parity_ssm_rollback_and_zero_tombstones(self) -> None:
        """End-to-end live PyTorch ToyQwen4HybridLM + NVMeL4 + update_diff() bit-exact parity & rollback."""
        from hkv_cuda_l4.qwen4_hkv_cuda import (
            Qwen4HKVCudaEngine,
            ToyByteTokenizer,
            ToyQwen4Config,
            ToyQwen4HybridLM,
            extract_ssm_checkpoint,
        )

        assert torch is not None
        torch.manual_seed(20261227)
        # Run exact bit-for-bit fp32 rollback proof on CPU (zero cuBLAS M=1 vs M=8 bf16 tiling jitter),
        # plus a CUDA autocast verification pass below when a GPU is available.
        dev = torch.device("cpu")
        model = ToyQwen4HybridLM(ToyQwen4Config()).to(dev).eval()
        tokenizer = ToyByteTokenizer()
        df_cfg = DFlash2Config.for_toy(block_size=8, num_speculative_tokens=7)

        tmp_dir = tempfile.mkdtemp(prefix="hkv_test_dflash2_torch_")
        try:
            hkv_cfg = HKVCudaL4Config.for_toy(
                nvme_root=tmp_dir,
                use_direct_io=False,
                decode_refresh_interval=32,
                enable_dflash2_speculative=True,
                dflash2_block_size=8,
                dflash2_target_layer_ids=(1, 3),
            )
            store = NVMeL4BlockStore(hkv_cfg)
            engine = Qwen4HKVCudaEngine(hkv_cfg, store=store)
            try:
                day0 = engine.prefill_files(
                    model=model,
                    tokenizer=tokenizer,
                    tenant_id="tenant-test-dflash2",
                    repo_id="repo-pqc",
                    commit_sha="c0",
                    files=[
                        ("src/crypto.py", "ALGO = 'rsa-2048'\nPQC = False\n"),
                        ("Cargo.lock", "name = 'rsa-legacy'\nversion = '0.1.0'\n"),
                        ("requirements.md", "- Must use FIPS 203 ML-KEM-768 across all deps.\n"),
                    ],
                )
                diff_h = engine.update_diff(
                    model=model,
                    tokenizer=tokenizer,
                    parent_handle=day0,
                    modified_files=[
                        ("src/crypto.py", "ALGO = 'ml-kem-768'\nPQC = True\n"),
                        ("Cargo.lock", "name = 'ml-kem-768'\nversion = '1.0.0'\n"),
                    ],
                    deleted_files=(),
                    new_commit_sha="c1",
                )
                self.assertGreater(len(diff_h.manifest.tombstoned_blocks), 0)

                prompt = '{"schema":"assure.proof_tree.v1","verdict":'
                q_ids = torch.tensor(
                    [tokenizer.encode(prompt, add_special_tokens=False)],
                    dtype=torch.long,
                    device=dev,
                )
                max_new = 24

                # Sequential 1-token baseline
                with engine.open_query_session(
                    model, diff_h, device=dev, decode_refresh_interval=32
                ) as base_qc:
                    pf_logits = engine.query_prefill(model, base_qc, q_ids)
                    baseline_ids = [int(pf_logits[0, -1, :].detach().float().argmax().item())]
                    for _ in range(max_new - 1):
                        sl = engine.decode_step(model, base_qc, baseline_ids[-1])
                        baseline_ids.append(int(sl[0, -1, :].detach().float().argmax().item()))
                    base_delta_k = [dk.detach().cpu().clone() for dk in base_qc.delta_k if dk is not None]
                    base_delta_v = [dv.detach().cpu().clone() for dv in base_qc.delta_v if dv is not None]
                    base_ssm = extract_ssm_checkpoint(
                        base_qc.ssm_cache,
                        base_qc.linear_layer_indices,
                        seen_tokens=base_qc.current_pos_offset,
                    )

                for label, sched in (
                    ("m_0_all_reject", (0,)),
                    ("m_mixed_rollback", (0, 3, 5, 7, 1, 4, 2, 6)),
                    ("m_7_all_accept", (7,)),
                ):
                    with self.subTest(regime=label):
                        drafter = _PoisonTailDrafter(
                            baseline_ids, sched, vocab_size=model.config.vocab_size
                        )
                        decoder = DFlash2SpeculativeDecoder(
                            config=df_cfg, drafter=drafter, engine=engine, model=model
                        )
                        res = decoder.generate_torch(
                            handle_or_reader=diff_h,
                            query_ids=q_ids,
                            max_new_tokens=max_new,
                            decode_refresh_interval=32,
                            device=dev,
                            capture_final_state=True,
                        )
                        self.assertEqual(res.generated_ids, baseline_ids)
                        self.assertEqual(res.tombstoned_blocks_selected, 0)
                        self.assertIsNotNone(res.final_ssm_checkpoint)
                        self.assertEqual(
                            res.final_delta_lengths,
                            [int(t.shape[2]) for t in base_delta_k],
                        )
                        # Exact linear DeltaNet SSM checkpoint comparison (tolerate <=1e-5 BLAS GEMM rounding,
                        # whereas any unrolled-back poison draft leaks >1e-1 divergence).
                        spec_ssm = res.final_ssm_checkpoint
                        self.assertEqual(spec_ssm.seen_tokens, base_ssm.seen_tokens)
                        self.assertEqual(set(spec_ssm.states.keys()), set(base_ssm.states.keys()))
                        for li in sorted(base_ssm.states.keys()):
                            for key in sorted(base_ssm.states[li].keys()):
                                a_t = base_ssm.states[li][key].detach().cpu().float()
                                b_t = spec_ssm.states[li][key].detach().cpu().float()
                                max_d = float((a_t - b_t).abs().max().item())
                                self.assertTrue(
                                    torch.allclose(a_t, b_t, atol=1e-5, rtol=1e-5),
                                    f"{label}: SSM layer {li}.{key} diverged after rollback (max_abs={max_d:.6g})!",
                                )
                        # Verify direct delta_k/delta_v exactness on an open session
                        with engine.open_query_session(
                            model, diff_h, device=dev, decode_refresh_interval=32
                        ) as chk_qc:
                            engine.query_prefill(model, chk_qc, q_ids)
                            gen = [baseline_ids[0]]
                            step_i = 0
                            while len(gen) < max_new:
                                rem = max_new - len(gen)
                                if rem == 1:
                                    sl = engine.decode_step(model, chk_qc, gen[-1])
                                    gen.append(int(sl[0, -1, :].detach().float().argmax().item()))
                                    break
                                k_s = min(df_cfg.num_speculative_tokens, rem - 1)
                                drafts = drafter.propose_block(
                                    gen[-1], k_s, prefix_tokens=gen, step_index=step_i
                                )
                                _, emitted_k, _, _, _ = decoder.verify_block_torch(
                                    engine=engine,
                                    model=model,
                                    query_cache=chk_qc,
                                    anchor_token=gen[-1],
                                    draft_tokens=drafts,
                                )
                                gen.extend(emitted_k)
                                step_i += 1
                            self.assertEqual(gen, baseline_ids)
                            for li, (bk, bv) in enumerate(zip(base_delta_k, base_delta_v)):
                                self.assertTrue(
                                    torch.allclose(
                                        bk.float(),
                                        chk_qc.delta_k[li].detach().cpu().float(),
                                        atol=1e-5,
                                        rtol=1e-5,
                                    )
                                )
                                self.assertTrue(
                                    torch.allclose(
                                        bv.float(),
                                        chk_qc.delta_v[li].detach().cpu().float(),
                                        atol=1e-5,
                                        rtol=1e-5,
                                    )
                                )
                if torch.cuda.is_available():
                    cuda_dev = torch.device("cuda")
                    cuda_model = model.to(cuda_dev).eval()
                    cuda_q = q_ids.to(cuda_dev)
                    with engine.open_query_session(
                        cuda_model, diff_h, device=cuda_dev, decode_refresh_interval=32
                    ) as c_base_qc:
                        c_pf = engine.query_prefill(cuda_model, c_base_qc, cuda_q)
                        c_base_ids = [int(c_pf[0, -1, :].detach().float().argmax().item())]
                        for _ in range(11):
                            c_sl = engine.decode_step(cuda_model, c_base_qc, c_base_ids[-1])
                            c_base_ids.append(int(c_sl[0, -1, :].detach().float().argmax().item()))
                        c_base_ssm = extract_ssm_checkpoint(
                            c_base_qc.ssm_cache,
                            c_base_qc.linear_layer_indices,
                            seen_tokens=c_base_qc.current_pos_offset,
                        )
                    c_drafter = _PoisonTailDrafter(
                        c_base_ids, (0, 3, 5, 7), vocab_size=cuda_model.config.vocab_size
                    )
                    c_decoder = DFlash2SpeculativeDecoder(
                        config=df_cfg, drafter=c_drafter, engine=engine, model=cuda_model
                    )
                    c_res = c_decoder.generate_torch(
                        handle_or_reader=diff_h,
                        query_ids=cuda_q,
                        max_new_tokens=12,
                        decode_refresh_interval=32,
                        device=cuda_dev,
                        capture_final_state=True,
                    )
                    self.assertEqual(c_res.generated_ids, c_base_ids)
                    self.assertEqual(c_res.tombstoned_blocks_selected, 0)
                    self.assertIsNotNone(c_res.final_ssm_checkpoint)
                    for li in sorted(c_base_ssm.states.keys()):
                        for key in sorted(c_base_ssm.states[li].keys()):
                            self.assertTrue(
                                torch.allclose(
                                    c_base_ssm.states[li][key].detach().cpu().float(),
                                    c_res.final_ssm_checkpoint.states[li][key].detach().cpu().float(),
                                    atol=2e-2,
                                    rtol=2e-2,
                                ),
                                f"CUDA autocast: SSM layer {li}.{key} diverged after rollback!",
                            )
            finally:
                engine.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_v132_bounded_dflash2_overlay_rewrites_max_pos_and_preserves_weights(self) -> None:
        from hkv_cuda_l4 import build_bounded_dflash2_draft_overlay

        with tempfile.TemporaryDirectory(prefix="hkv_v132_dflash_") as td:
            src = Path(td) / "draft_src"
            dst = Path(td) / "draft_128k"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlashDraftModel"],
                        "transformer_layer_config": {"max_position_embeddings": 1048576},
                    }
                ),
                encoding="utf-8",
            )
            (src / "model.safetensors").write_bytes(b"weights")

            overlay = build_bounded_dflash2_draft_overlay(
                src, dst, max_position_embeddings=131072
            )
            self.assertEqual(overlay, dst)
            patched = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                patched["transformer_layer_config"]["max_position_embeddings"], 131072
            )
            self.assertTrue((dst / "model.safetensors").is_symlink())

            with self.assertRaises(ValueError):
                build_bounded_dflash2_draft_overlay(
                    src, Path(td) / "draft_bad", max_position_embeddings=2_000_000
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
