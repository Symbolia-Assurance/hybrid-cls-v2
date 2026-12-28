#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Blind adversarial verification suite for:
#   1. Fused Triton Split-K INT8 GQA FlashDecode kernel (`hkv_cuda_l4/triton_dequant.py`)
#   2. Cell-by-cell benchmark receipt verifier (`scripts/verify_receipts.py`)
#
# Attributes:
#   - HorizonKV v0.4.1 (MIT License): Copyright (c) 2026 Ash Hart
"""Adversarial verification suite for Split-K INT8 GQA FlashDecode & receipt verifier.

Covers:
  1. Pure-stdlib `-IB` import purity blocking `torch`, `numpy`, `triton`, `vllm`
     across `hkv_cuda_l4`, `hkv_cuda_l4.triton_dequant`, and `scripts.verify_receipts`.
  2. `compute_splitk_partitions` pure-stdlib math across edge cases (`0`, `1`,
     `64`, `512`, `max_splits`, invalid inputs) + exact partition coverage proof.
  3. `scripts/verify_receipts.py` adversarial RED -> GREEN checks on the real
     `cls-v2-public-release-v110/repo/README.md` + `l40s_hkv_cuda_v100_sanitized.json`
     receipt, single-digit tamper mutations across Suites 1–4, missing/duplicate
     rows, and CLI exit codes (`0` valid, non-zero tampered).
  4. Static AST/source audit of `triton_dequant.py` (strict `TRITON_AVAILABLE`
     guards, `-inf` tombstone masking BEFORE online softmax, GQA head grouping
     `H_q // G`, fp32 accumulation, NaN-free empty/all-masked handling), pure-stdlib
     mathematical mirror of 2-stage Split-K online softmax, plus MIT / HorizonKV
     v0.4.1 attribution and zero-secret / zero-vendor-leak hygiene checks.
  5. `@unittest.skipUnless(TORCH_AVAILABLE)` live PyTorch/CUDA parity tests
     comparing `flash_decode_int8_gqa` / `flash_decode_int8_gqa_triton` against
     naive `dequant_kv_blocks_torch` + exact fp32 GQA attention, including hostile
     `+127` int8 tombstoned blocks masked out via `block_mask`.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_PACKS_ROOT = _PROJECT_ROOT.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    TORCH_AVAILABLE,
    TRITON_AVAILABLE,
    compute_splitk_partitions,
    dequant_kv_blocks_torch,
    dequant_kv_blocks_triton,
    flash_decode_int8_gqa,
    flash_decode_int8_gqa_torch,
    flash_decode_int8_gqa_triton,
    quantize_index_key_int8,
    quantize_kv_block_int8,
)

_VERIFY_RECEIPTS_SCRIPT = _PROJECT_ROOT / "scripts" / "verify_receipts.py"
_REAL_README = (
    _PROJECT_ROOT / "README.md"
    if (_PROJECT_ROOT / "README.md").is_file()
    else _PACKS_ROOT / "cls-v2-public-release-v110" / "repo" / "README.md"
)
_REAL_RECEIPT = (
    _PROJECT_ROOT / "benchmarks" / "results" / "l40s_hkv_cuda_v100_results.json"
    if (_PROJECT_ROOT / "benchmarks" / "results" / "l40s_hkv_cuda_v100_results.json").is_file()
    else _PROJECT_ROOT / "bench" / "results" / "l40s_hkv_cuda_v100_sanitized.json"
)
_TRITON_DEQUANT_PY = _PROJECT_ROOT / "hkv_cuda_l4" / "triton_dequant.py"


def _load_verify_receipts_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "hkv_verify_receipts_mod", str(_VERIFY_RECEIPTS_SCRIPT)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {_VERIFY_RECEIPTS_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise AssertionError(
            f"Expected exact 1 occurrence of {old!r} in README, found {count}"
        )
    return text.replace(old, new, 1)


def _replace_in_section(
    readme_text: str, heading_marker: str, old: str, new: str
) -> str:
    idx = readme_text.find(heading_marker)
    if idx < 0:
        raise AssertionError(f"Heading marker {heading_marker!r} not found")
    tail = readme_text[idx:]
    next_h = tail.find("\n### ", len(heading_marker))
    section = tail if next_h < 0 else tail[:next_h]
    rest = "" if next_h < 0 else tail[next_h:]
    if old not in section:
        raise AssertionError(f"{old!r} not found under section {heading_marker!r}")
    return readme_text[:idx] + section.replace(old, new, 1) + rest


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib `-IB` Import Purity
# ---------------------------------------------------------------------------


class TestPureStdlibImportPurity(unittest.TestCase):
    def test_fresh_subprocess_import_purity_blocking_heavy_deps(self) -> None:
        """`hkv_cuda_l4`, `triton_dequant`, & `scripts.verify_receipts` import cleanly with heavy deps blocked."""
        has_scripts = "1" if _VERIFY_RECEIPTS_SCRIPT.is_file() else "0"
        probe = r"""
import importlib.abc
import sys

BLOCKED = ("torch", "numpy", "triton", "vllm")

class BlockHeavyDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"{fullname} blocked by pure-stdlib audit")
        return None

sys.meta_path.insert(0, BlockHeavyDeps())
sys.path.insert(0, sys.argv[1])
check_scripts = sys.argv[2] == "1"

import hkv_cuda_l4
import hkv_cuda_l4.triton_dequant as td
from hkv_cuda_l4 import (
    TORCH_AVAILABLE,
    TRITON_AVAILABLE,
    compute_splitk_partitions,
    dequant_kv_blocks_torch,
    dequant_kv_blocks_triton,
    flash_decode_int8_gqa,
    flash_decode_int8_gqa_torch,
    flash_decode_int8_gqa_triton,
    quantize_kv_block_int8,
    quantize_index_key_int8,
)

assert TORCH_AVAILABLE is False, f"Expected TORCH_AVAILABLE=False, got {TORCH_AVAILABLE}"
assert TRITON_AVAILABLE is False, f"Expected TRITON_AVAILABLE=False, got {TRITON_AVAILABLE}"
assert td.compute_splitk_partitions is compute_splitk_partitions
assert td.flash_decode_int8_gqa is flash_decode_int8_gqa
assert compute_splitk_partitions(0, 4) == 1
assert compute_splitk_partitions(512, 4) == 8

# Calling torch-dependent entrypoints without torch must fail cleanly with RuntimeError
for fn, args in (
    (flash_decode_int8_gqa, (None, None, None, None, None)),
    (flash_decode_int8_gqa_torch, (None, None, None, None, None)),
    (flash_decode_int8_gqa_triton, (None, None, None, None, None)),
    (dequant_kv_blocks_torch, (None, None, None, None)),
    (dequant_kv_blocks_triton, (None, None, None, None)),
    (quantize_kv_block_int8, (None, None)),
    (quantize_index_key_int8, (None,)),
):
    try:
        fn(*args)
    except RuntimeError as exc:
        assert "PyTorch" in str(exc), f"Unexpected RuntimeError message: {exc}"
    else:
        raise AssertionError(f"{fn.__name__} did not raise RuntimeError when torch is blocked")

if check_scripts:
    import scripts.verify_receipts as vr
    assert callable(vr.verify_readme_against_receipt)
    assert callable(vr.main)

leaked = [m for m in BLOCKED if m in sys.modules]
assert not leaked, f"Leaked forbidden heavy modules: {leaked}"
print("V120_PURE_STDLIB_PURITY_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-IB", "-c", probe, str(_PROJECT_ROOT), has_scripts],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Pure-stdlib purity probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("V120_PURE_STDLIB_PURITY_OK", proc.stdout)


# ---------------------------------------------------------------------------
# 2. `compute_splitk_partitions` Pure-Stdlib Math & Edge Cases
# ---------------------------------------------------------------------------


class TestComputeSplitKPartitions(unittest.TestCase):
    def test_canonical_and_boundary_block_counts(self) -> None:
        """Verify deterministic split counts across 0, 1, boundary, 64, and 512 blocks."""
        self.assertEqual(compute_splitk_partitions(0, 4), 1)
        self.assertEqual(compute_splitk_partitions(1, 4), 1)
        self.assertEqual(compute_splitk_partitions(3, 4), 1)
        self.assertEqual(compute_splitk_partitions(4, 4), 1)
        self.assertEqual(compute_splitk_partitions(7, 4), 1)
        self.assertEqual(compute_splitk_partitions(8, 4), 2)
        self.assertEqual(compute_splitk_partitions(15, 4), 3)
        self.assertEqual(compute_splitk_partitions(16, 4), 4)
        self.assertEqual(compute_splitk_partitions(31, 4), 7)
        self.assertEqual(compute_splitk_partitions(32, 4), 8)
        self.assertEqual(compute_splitk_partitions(64, 4), 8)
        self.assertEqual(compute_splitk_partitions(512, 4), 8)
        self.assertEqual(compute_splitk_partitions(4096, 4), 8)

    def test_max_splits_and_min_blocks_per_split_bounds(self) -> None:
        """Verify `max_splits` capping, `min_blocks_per_split`, and exact range partition coverage."""
        self.assertEqual(compute_splitk_partitions(512, 4, max_splits=1), 1)
        self.assertEqual(compute_splitk_partitions(512, 4, max_splits=4), 4)
        self.assertEqual(compute_splitk_partitions(512, 4, max_splits=16), 16)
        self.assertEqual(compute_splitk_partitions(512, 4, max_splits=64), 64)
        self.assertEqual(
            compute_splitk_partitions(64, 4, max_splits=32, min_blocks_per_split=8), 8
        )
        self.assertEqual(
            compute_splitk_partitions(7, 4, max_splits=8, min_blocks_per_split=8), 1
        )
        self.assertEqual(
            compute_splitk_partitions(10, 8, max_splits=16, min_blocks_per_split=1), 10
        )

        # Prove Stage-1 split slicing `[blk_start, blk_end)` covers `[0, N)` exactly
        # with zero gaps, zero overlaps, and >= min_blocks_per_split per split!
        for min_bps in (1, 4, 8):
            for max_s in (1, 4, 8, 16):
                for n_blk in (0, 1, 2, 3, 4, 5, 7, 8, 15, 17, 32, 64, 127, 512):
                    splits = compute_splitk_partitions(
                        n_blk,
                        block_size=4,
                        max_splits=max_s,
                        min_blocks_per_split=min_bps,
                    )
                    self.assertIsInstance(splits, int)
                    self.assertGreaterEqual(splits, 1)
                    self.assertLessEqual(splits, max_s)
                    covered: List[int] = []
                    for s in range(splits):
                        start = (s * n_blk) // splits
                        end = ((s + 1) * n_blk) // splits
                        if n_blk >= min_bps:
                            self.assertGreaterEqual(end - start, min_bps)
                        covered.extend(range(start, end))
                    self.assertEqual(covered, list(range(n_blk)))

    def test_invalid_inputs_rejected_strictly(self) -> None:
        """Negative/zero sizes raise ValueError; bool/float/None/str raise TypeError."""
        for bad_val_kwargs in (
            {"num_blocks": -1},
            {"num_blocks": -100},
            {"num_blocks": 16, "block_size": 0},
            {"num_blocks": 16, "block_size": -4},
            {"num_blocks": 16, "max_splits": 0},
            {"num_blocks": 16, "max_splits": -2},
            {"num_blocks": 16, "min_blocks_per_split": 0},
            {"num_blocks": 16, "min_blocks_per_split": -1},
        ):
            with self.subTest(bad_val_kwargs=bad_val_kwargs):
                with self.assertRaises(ValueError):
                    compute_splitk_partitions(**bad_val_kwargs)  # type: ignore[arg-type]

        for bad_type_kwargs in (
            {"num_blocks": True},
            {"num_blocks": False},
            {"num_blocks": 4.0},
            {"num_blocks": "64"},
            {"num_blocks": None},
            {"num_blocks": 16, "block_size": True},
            {"num_blocks": 16, "block_size": 4.5},
            {"num_blocks": 16, "max_splits": True},
            {"num_blocks": 16, "min_blocks_per_split": False},
        ):
            with self.subTest(bad_type_kwargs=bad_type_kwargs):
                with self.assertRaises(TypeError):
                    compute_splitk_partitions(**bad_type_kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. `scripts/verify_receipts.py` Adversarial RED -> GREEN Verification
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _VERIFY_RECEIPTS_SCRIPT.is_file()
    and _REAL_README.is_file()
    and _REAL_RECEIPT.is_file(),
    "scripts/verify_receipts.py and real README/receipt files required",
)
class TestVerifyReceiptsAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vr = _load_verify_receipts_module()
        cls.readme_text = _REAL_README.read_text(encoding="utf-8")
        cls.receipt = json.loads(_REAL_RECEIPT.read_text(encoding="utf-8"))

    def test_real_readme_and_receipt_pass_100_percent(self) -> None:
        """Real `cls-v2-public-release-v110/repo/README.md` + L40S receipt passes with >= 25 cells."""
        res = self.vr.verify_readme_against_receipt(self.readme_text, self.receipt)
        self.assertTrue(res["ok"], f"Expected ok=True on real README, got: {res}")
        self.assertGreaterEqual(res["checked_cells"], 25)
        self.assertEqual(res["failures"], [])

    def test_suite1_single_digit_mutations_all_fail_red(self) -> None:
        """Mutating any single Suite 1 metric MUST fail (`ok == False`, non-empty `failures`)."""
        s1_hdr = "### 1. Parity vs. Stock Full KV"
        mutations: List[Tuple[str, str]] = [
            ("suite1_gen_24_to_23", _replace_in_section(self.readme_text, s1_hdr, "24 / 24", "23 / 24")),
            ("suite1_gen_pct_100_to_99", _replace_in_section(self.readme_text, s1_hdr, "100%", "99%")),
            ("suite1_gen_den_24_to_23", _replace_in_section(self.readme_text, s1_hdr, "24 / 24", "23 / 23")),
            ("suite1_top1_true_to_false", _replace_in_section(self.readme_text, s1_hdr, "`True`", "`False`")),
            ("suite1_top5_080_to_081", _replace_in_section(self.readme_text, s1_hdr, "`0.80`", "`0.81`")),
            ("suite1_cos_09760_to_09750", _replace_in_section(self.readme_text, s1_hdr, "`0.9760`", "`0.9750`")),
            ("suite1_kl_01009_to_01019", _replace_in_section(self.readme_text, s1_hdr, "`0.1009`", "`0.1019`")),
            ("suite1_stock_ms_drift", _replace_in_section(self.readme_text, s1_hdr, "25,024 ms", "25,026 ms")),
            ("suite1_hkv_ms_drift", _replace_in_section(self.readme_text, s1_hdr, "3,292 ms", "3,294 ms")),
            ("suite1_speedup_76_to_86", _replace_in_section(self.readme_text, s1_hdr, "7.6×", "8.6×")),
            ("suite1_stock_vram_drift", _replace_in_section(self.readme_text, s1_hdr, "24.39 GiB", "23.39 GiB")),
            ("suite1_hkv_vram_drift", _replace_in_section(self.readme_text, s1_hdr, "23.69 GiB", "22.69 GiB")),
            ("suite1_active_mib_drift", _replace_in_section(self.readme_text, s1_hdr, "109.46 MiB", "108.46 MiB")),
            ("suite1_ctx_8300_to_8301", _replace_in_section(self.readme_text, s1_hdr, "8,300` Tokens", "8,301` Tokens")),
        ]
        for label, tampered in mutations:
            with self.subTest(mutation=label):
                res = self.vr.verify_readme_against_receipt(tampered, self.receipt)
                self.assertFalse(res["ok"], f"{label} unexpectedly passed!")
                self.assertGreater(len(res["failures"]), 0, f"{label} produced empty failures!")

    def test_suite2_single_digit_mutations_and_structural_tamper_all_fail_red(self) -> None:
        """Mutating any Suite 2 row cell (`20.86 -> 19.86`, `133,256` active MiB, disk, tok/s, rows) MUST fail."""
        s2_hdr = "### 2. `16k → 133k` Memory & Decode Scaling"
        mutations: List[Tuple[str, str]] = [
            ("suite2_vram_16k_2086_to_1986", _replace_in_section(self.readme_text, s2_hdr, "20.86 GiB", "19.86 GiB")),
            ("suite2_vram_133k_2086_to_1986", _replace_in_section(self.readme_text, s2_hdr, "**`20.86 GiB`**", "**`19.86 GiB`**")),
            ("suite2_133k_active_mib", _replace_in_section(self.readme_text, s2_hdr, "**`109.70 MiB`**", "**`109.75 MiB`**")),
            ("suite2_16k_active_mib", _replace_in_section(self.readme_text, s2_hdr, "108.92 MiB", "108.95 MiB")),
            ("suite2_33k_nvme_disk", _replace_in_section(self.readme_text, s2_hdr, "402.1 MiB", "403.1 MiB")),
            ("suite2_66k_rss_drift", _replace_in_section(self.readme_text, s2_hdr, "+8 KiB", "+12 KiB")),
            ("suite2_133k_0mib_ri1", _replace_in_section(self.readme_text, s2_hdr, "`1.89`", "`1.99`")),
            ("suite2_133k_0mib_ri16", _replace_in_section(self.readme_text, s2_hdr, "8.66 tok/s", "8.76 tok/s")),
            ("suite2_133k_64mib_ri1", _replace_in_section(self.readme_text, s2_hdr, "`2.31` / **`8.99 tok/s`**", "`2.41` / **`8.99 tok/s`**")),
            ("suite2_133k_64mib_ri16", _replace_in_section(self.readme_text, s2_hdr, "8.99 tok/s", "9.09 tok/s")),
            ("suite2_ctx_133256_to_133257", _replace_in_section(self.readme_text, s2_hdr, "`133,256`", "`133,257`")),
        ]

        # Delete the 133,256 row completely -> missing row failure
        lines_no_133k = [
            ln for ln in self.readme_text.splitlines() if not ln.strip().startswith("| `133,256`")
        ]
        mutations.append(("suite2_missing_133k_row", "\n".join(lines_no_133k)))

        # Add a fabricated extra row -> unbacked context failure
        fake_row = "| `262,144` | `109.70 MiB` | `20.86 GiB` | `2,849.0 MiB` | `+16 KiB` | `1.89` / **`8.66 tok/s`** | `2.31` / **`8.99 tok/s`** |"
        mutations.append(
            (
                "suite2_fabricated_262k_row",
                _replace_once(
                    self.readme_text,
                    "| `133,256` | **`109.70 MiB`** | **`20.86 GiB`** | `1,424.5 MiB` | `+16 KiB` | `1.89` / **`8.66 tok/s`** | `2.31` / **`8.99 tok/s`** |",
                    "| `133,256` | **`109.70 MiB`** | **`20.86 GiB`** | `1,424.5 MiB` | `+16 KiB` | `1.89` / **`8.66 tok/s`** | `2.31` / **`8.99 tok/s`** |\n"
                    + fake_row,
                ),
            )
        )

        for label, tampered in mutations:
            with self.subTest(mutation=label):
                res = self.vr.verify_readme_against_receipt(tampered, self.receipt)
                self.assertFalse(res["ok"], f"{label} unexpectedly passed!")
                self.assertGreater(len(res["failures"]), 0, f"{label} produced empty failures!")

    def test_suite3_single_digit_mutations_all_fail_red(self) -> None:
        """Mutating Suite 3 (`116.1× -> 216.1×`, `0 -> 1` tombstoned, ms, recall/ghost/false_holds) MUST fail."""
        s3_hdr = "### 3. Multi-File Codebase + `update_diff()` Zero-Ghosting"
        mutations: List[Tuple[str, str]] = [
            ("suite3_speedup_116_to_216", _replace_in_section(self.readme_text, s3_hdr, "116.1×", "216.1×")),
            ("suite3_speedup_377_to_387", _replace_in_section(self.readme_text, s3_hdr, "37.7×", "38.7×")),
            ("suite3_tombstoned_0_to_1_row1", _replace_in_section(self.readme_text, s3_hdr, "**`0`** (`69` masked)", "**`1`** (`69` masked)")),
            ("suite3_masked_69_to_68", _replace_in_section(self.readme_text, s3_hdr, "`69` masked", "`68` masked")),
            ("suite3_full_ms_33k", _replace_in_section(self.readme_text, s3_hdr, "16,703 ms", "16,705 ms")),
            ("suite3_diff_ms_33k", _replace_in_section(self.readme_text, s3_hdr, "443 ms", "445 ms")),
            ("suite3_full_ms_66k", _replace_in_section(self.readme_text, s3_hdr, "40,078 ms", "40,080 ms")),
            ("suite3_diff_ms_66k", _replace_in_section(self.readme_text, s3_hdr, "345 ms", "347 ms")),
            ("suite3_recall_100_to_095", _replace_in_section(self.readme_text, s3_hdr, "**`1.00` / `0.00` / `0`**", "**`0.95` / `0.00` / `0`**")),
            ("suite3_ghost_000_to_005", _replace_in_section(self.readme_text, s3_hdr, "**`1.00` / `0.00` / `0`**", "**`1.00` / `0.05` / `0`**")),
            ("suite3_false_holds_0_to_1", _replace_in_section(self.readme_text, s3_hdr, "**`1.00` / `0.00` / `0`**", "**`1.00` / `0.00` / `1`**")),
        ]
        # Delete the 66,520 row -> missing row failure
        lines_no_66k = [
            ln for ln in self.readme_text.splitlines() if not ln.strip().startswith("| `66,520`")
        ]
        mutations.append(("suite3_missing_66k_row", "\n".join(lines_no_66k)))

        for label, tampered in mutations:
            with self.subTest(mutation=label):
                res = self.vr.verify_readme_against_receipt(tampered, self.receipt)
                self.assertFalse(res["ok"], f"{label} unexpectedly passed!")
                self.assertGreater(len(res["failures"]), 0, f"{label} produced empty failures!")

    def test_suite4_single_digit_mutations_and_receipt_tamper_fail_red(self) -> None:
        """Mutating Suite 4 (`logit_cosine = 1.000000 -> 0.990000`, `io_errors`, `bleeds`, HMAC) MUST fail."""
        s4_hdr = "### 4. 4-Way Concurrent Multi-Tenant Isolation"
        mutations: List[Tuple[str, str]] = [
            ("suite4_cosine_1000000_to_0990000", _replace_in_section(self.readme_text, s4_hdr, "logit_cosine = 1.000000", "logit_cosine = 0.990000")),
            ("suite4_cosine_tight_drift", _replace_in_section(self.readme_text, s4_hdr, "logit_cosine = 1.000000", "logit_cosine = 0.999990")),
            ("suite4_io_errors_0_to_1", _replace_in_section(self.readme_text, s4_hdr, "io_errors = 0", "io_errors = 1")),
            ("suite4_bleeds_0_to_1", _replace_in_section(self.readme_text, s4_hdr, "cross_tenant_bleeds = 0", "cross_tenant_bleeds = 1")),
            ("suite4_max_abs_diff_0_to_001", _replace_in_section(self.readme_text, s4_hdr, "max_abs_diff = 0.0", "max_abs_diff = 0.01")),
        ]
        for label, tampered in mutations:
            with self.subTest(mutation=label):
                res = self.vr.verify_readme_against_receipt(tampered, self.receipt)
                self.assertFalse(res["ok"], f"{label} unexpectedly passed!")
                self.assertGreater(len(res["failures"]), 0, f"{label} produced empty failures!")

        # Tampering the raw receipt HMAC fail-closed flag must also fail!
        bad_receipt = copy.deepcopy(self.receipt)
        bad_receipt["suites"]["suite4_concurrent_multi_tenant"][
            "wrong_hmac_key_raised_tamper_error"
        ] = False
        res = self.vr.verify_readme_against_receipt(self.readme_text, bad_receipt)
        self.assertFalse(res["ok"])
        self.assertGreater(len(res["failures"]), 0)

        # Empty README & invalid argument types
        empty_res = self.vr.verify_readme_against_receipt("", self.receipt)
        self.assertFalse(empty_res["ok"])
        self.assertGreaterEqual(len(empty_res["failures"]), 4)
        with self.assertRaises(TypeError):
            self.vr.verify_readme_against_receipt(123, self.receipt)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.vr.verify_readme_against_receipt(self.readme_text, [])  # type: ignore[arg-type]

    def test_cli_exit_codes_valid_and_tampered(self) -> None:
        """CLI exits 0 on valid README and non-zero on tampered README (text & --json)."""
        proc_ok = subprocess.run(
            [
                sys.executable,
                "-B",
                str(_VERIFY_RECEIPTS_SCRIPT),
                "--readme",
                str(_REAL_README),
                "--receipt",
                str(_REAL_RECEIPT),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc_ok.returncode,
            0,
            f"Valid CLI run returned {proc_ok.returncode}:\n{proc_ok.stdout}\n{proc_ok.stderr}",
        )
        parsed_ok = json.loads(proc_ok.stdout)
        self.assertTrue(parsed_ok["ok"])
        self.assertGreaterEqual(parsed_ok["checked_cells"], 25)
        self.assertEqual(parsed_ok["failures"], [])

        with tempfile.TemporaryDirectory(prefix="hkv_vr_cli_") as td:
            tampered_path = Path(td) / "README_tampered.md"
            tampered_text = _replace_in_section(
                self.readme_text,
                "### 3. Multi-File Codebase + `update_diff()` Zero-Ghosting",
                "116.1×",
                "216.1×",
            )
            tampered_path.write_text(tampered_text, encoding="utf-8")

            proc_bad_json = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(_VERIFY_RECEIPTS_SCRIPT),
                    "--readme",
                    str(tampered_path),
                    "--receipt",
                    str(_REAL_RECEIPT),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_json.returncode, 0)
            parsed_bad = json.loads(proc_bad_json.stdout)
            self.assertFalse(parsed_bad["ok"])
            self.assertGreater(len(parsed_bad["failures"]), 0)

            proc_bad_text = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(_VERIFY_RECEIPTS_SCRIPT),
                    "--readme",
                    str(tampered_path),
                    "--receipt",
                    str(_REAL_RECEIPT),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_text.returncode, 0)
            self.assertIn("[FAIL]", proc_bad_text.stdout)


# ---------------------------------------------------------------------------
# 4. Static AST/Source Audit + Pure-Stdlib Mathematical Split-K Mirror + Hygiene
# ---------------------------------------------------------------------------


def _pure_stdlib_splitk_online_softmax_gqa(
    q: Sequence[Sequence[float]],  # [H_q, D]
    k_i8: Sequence[Sequence[Sequence[Sequence[int]]]],  # [N_blk, G, B, D]
    v_i8: Sequence[Sequence[Sequence[Sequence[int]]]],  # [N_blk, G, B, D]
    k_scales: Sequence[Sequence[Sequence[float]]],  # [N_blk, G, B]
    v_scales: Sequence[Sequence[Sequence[float]]],  # [N_blk, G, B]
    *,
    block_mask: Optional[Sequence[bool]],
    scale: float,
    num_splits: int,
) -> List[List[float]]:
    """Exact pure-Python mirror of Stage 1 + Stage 2 Split-K online FlashAttention-2."""
    n_blk = len(k_i8)
    h_q = len(q)
    d = len(q[0])
    if n_blk == 0:
        return [[0.0] * d for _ in range(h_q)]
    g = len(k_i8[0])
    b = len(k_i8[0][0])
    gqa_group_size = h_q // g
    actual_splits = max(1, min(num_splits, n_blk))

    out: List[List[float]] = []
    for head_idx in range(h_q):
        kv_head = head_idx // gqa_group_size
        q_vec = q[head_idx]
        part_m: List[float] = []
        part_l: List[float] = []
        part_acc: List[List[float]] = []

        # Stage 1
        for split_idx in range(actual_splits):
            blk_start = (split_idx * n_blk) // actual_splits
            blk_end = ((split_idx + 1) * n_blk) // actual_splits
            m_i = float("-inf")
            l_i = 0.0
            acc_i = [0.0] * d
            for blk in range(blk_start, blk_end):
                valid = True if block_mask is None else bool(block_mask[blk])
                if not valid:
                    scores = [float("-inf")] * b
                else:
                    scores = []
                    for bi in range(b):
                        ks = float(k_scales[blk][kv_head][bi])
                        dot = sum(
                            float(k_i8[blk][kv_head][bi][di]) * ks * float(q_vec[di])
                            for di in range(d)
                        )
                        scores.append(dot * scale)
                block_max = max(scores)
                m_new = max(m_i, block_max)
                safe_m_new = m_new if m_new > float("-inf") else 0.0
                alpha = math.exp(m_i - safe_m_new) if m_i > float("-inf") else 0.0
                ps = [
                    math.exp(sc - safe_m_new) if (valid and sc > float("-inf")) else 0.0
                    for sc in scores
                ]
                for di in range(d):
                    v_contrib = 0.0
                    if valid:
                        for bi in range(b):
                            vs = float(v_scales[blk][kv_head][bi])
                            v_contrib += ps[bi] * float(v_i8[blk][kv_head][bi][di]) * vs
                    acc_i[di] = acc_i[di] * alpha + v_contrib
                l_i = l_i * alpha + sum(ps)
                m_i = m_new
            part_m.append(m_i)
            part_l.append(l_i)
            part_acc.append(acc_i)

        # Stage 2 log-sum-exp reduction across splits
        m_global = max(part_m)
        safe_m_global = m_global if m_global > float("-inf") else 0.0
        w_s = [
            math.exp(ms - safe_m_global) if ms > float("-inf") else 0.0 for ms in part_m
        ]
        l_total = sum(ls * ws for ls, ws in zip(part_l, w_s))
        if l_total > 0.0:
            head_out = [
                sum(part_acc[s][di] * w_s[s] for s in range(actual_splits)) / l_total
                for di in range(d)
            ]
        else:
            head_out = [0.0] * d
        out.append(head_out)
    return out


class TestFlashDecodeStaticAuditAndHygiene(unittest.TestCase):
    def test_ast_audit_triton_flashdecode_guards_masking_gqa_and_fp32(self) -> None:
        """AST/source audit of `triton_dequant.py` verifying all kernel safety & math invariants."""
        src = _TRITON_DEQUANT_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)

        # 1. Every `@triton.jit` kernel MUST live strictly inside `if TRITON_AVAILABLE:`
        triton_guard_kernels: Dict[str, ast.FunctionDef] = {}
        top_level_triton_kernels: List[str] = []

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                dec_src = " ".join(ast.unparse(d) for d in node.decorator_list)
                if "triton.jit" in dec_src:
                    top_level_triton_kernels.append(node.name)
            elif isinstance(node, ast.If) and ast.unparse(node.test) == "TRITON_AVAILABLE":
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        dec_src = " ".join(ast.unparse(d) for d in sub.decorator_list)
                        if "triton.jit" in dec_src:
                            triton_guard_kernels[sub.name] = sub

        self.assertEqual(
            top_level_triton_kernels,
            [],
            f"Unguarded @triton.jit kernels found outside `if TRITON_AVAILABLE:`: {top_level_triton_kernels}",
        )
        self.assertIn("_dequant_kv_blocks_triton_kernel", triton_guard_kernels)
        self.assertIn("_flash_decode_int8_gqa_stage1_kernel", triton_guard_kernels)
        self.assertIn("_flash_decode_int8_gqa_stage2_kernel", triton_guard_kernels)

        # 2. Stage 1 audit: GQA head grouping (`head_idx // GQA_GROUP_SIZE`),
        #    `-inf` tombstone masking BEFORE online softmax (`tl.max` / `tl.exp`),
        #    and fp32 accumulation.
        s1_fn = triton_guard_kernels["_flash_decode_int8_gqa_stage1_kernel"]
        s1_src = ast.unparse(s1_fn)
        self.assertIn("head_idx // GQA_GROUP_SIZE", s1_src)
        self.assertIn("HAS_MASK", s1_src)
        self.assertIn("block_mask_ptr", s1_src)
        self.assertIn("tl.float32", s1_src)
        self.assertIn("k_q * k_s[:, None]", s1_src)
        self.assertIn("v_q * v_s[:, None]", s1_src)

        # Ordering check inside Stage 1: tombstone mask -> -inf scores -> tl.max -> tl.exp
        idx_mask = s1_src.find("block_mask_ptr")
        idx_scores_inf = s1_src.find("tl.where(mask_b_eff, dots, -float('inf'))")
        if idx_scores_inf < 0:
            idx_scores_inf = s1_src.find('tl.where(mask_b_eff, dots, -float("inf"))')
        idx_max = s1_src.find("tl.max(scores")
        idx_exp = s1_src.find("tl.exp(scores")
        self.assertGreater(idx_mask, 0, "Stage 1 missing block_mask_ptr tombstone load")
        self.assertGreater(idx_scores_inf, idx_mask, "Stage 1 must mask scores to -inf after loading block_mask")
        self.assertGreater(idx_max, idx_scores_inf, "Stage 1 must mask tombstones to -inf BEFORE tl.max")
        self.assertGreater(idx_exp, idx_max, "Stage 1 must compute tl.max BEFORE tl.exp online softmax")

        # 3. Stage 2 audit: exact fp32 log-sum-exp reduction & NaN-free zero guard
        s2_fn = triton_guard_kernels["_flash_decode_int8_gqa_stage2_kernel"]
        s2_src = ast.unparse(s2_fn)
        self.assertIn("tl.float32", s2_src)
        self.assertIn("tl.max(m_s", s2_src)
        self.assertIn("tl.exp(m_s - safe_m_global)", s2_src)
        self.assertIn("l_total > 0.0", s2_src)

        # 4. Caller audit: `flash_decode_int8_gqa_triton` passes `GQA_GROUP_SIZE=h_q // g`
        #    and falls back cleanly to `flash_decode_int8_gqa_torch` when not TRITON_AVAILABLE / not CUDA.
        triton_caller = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "flash_decode_int8_gqa_triton"
        )
        caller_src = ast.unparse(triton_caller)
        self.assertIn("TRITON_AVAILABLE", caller_src)
        self.assertIn("flash_decode_int8_gqa_torch", caller_src)
        self.assertIn("GQA_GROUP_SIZE=h_q // g", caller_src)
        self.assertIn("compute_splitk_partitions", caller_src)

        # 5. PyTorch fallback audit: masks tombstones to `-inf` BEFORE `t.softmax(` and accumulates in fp32
        torch_fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "flash_decode_int8_gqa_torch"
        )
        torch_body_src = "\n".join(ast.unparse(stmt) for stmt in torch_fn.body[1:])
        self.assertIn("t.float32", torch_body_src)
        self.assertIn("h_q // g", torch_body_src)
        idx_mf = torch_body_src.find("masked_fill")
        idx_sm = torch_body_src.find("t.softmax(")
        self.assertGreater(idx_mf, 0)
        self.assertGreater(idx_sm, idx_mf, "PyTorch fallback must mask tombstones BEFORE t.softmax()")

    def test_pure_stdlib_splitk_algorithm_matches_exact_naive_attention_with_hostile_tombstones(
        self,
    ) -> None:
        """Pure-stdlib exact numerical proof of Stage 1 + Stage 2 Split-K online softmax with hostile +127 tombstones."""
        rng = random.Random(20261227)
        n_blk, g, b, d = 17, 2, 4, 8
        h_q = 8  # GQA rep = 4
        scale = 1.0 / math.sqrt(float(d))

        q = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(h_q)]
        k_i8 = [
            [[[rng.randint(-127, 127) for _ in range(d)] for _ in range(b)] for _ in range(g)]
            for _ in range(n_blk)
        ]
        v_i8 = [
            [[[rng.randint(-127, 127) for _ in range(d)] for _ in range(b)] for _ in range(g)]
            for _ in range(n_blk)
        ]
        k_scales = [
            [[rng.uniform(0.01, 0.25) for _ in range(b)] for _ in range(g)]
            for _ in range(n_blk)
        ]
        v_scales = [
            [[rng.uniform(0.01, 0.25) for _ in range(b)] for _ in range(g)]
            for _ in range(n_blk)
        ]

        # Poison blocks 0, 4, 5, 6, 7 (entire middle split!) and 16 with hostile +127 & huge scale!
        tombstoned = {0, 4, 5, 6, 7, 16}
        block_mask = [blk not in tombstoned for blk in range(n_blk)]
        for blk in tombstoned:
            for gi in range(g):
                for bi in range(b):
                    k_i8[blk][gi][bi] = [127] * d
                    v_i8[blk][gi][bi] = [127] * d
                    k_scales[blk][gi][bi] = 50.0
                    v_scales[blk][gi][bi] = 500.0

        # Exact naive reference over valid blocks only
        ref_out: List[List[float]] = []
        for head_idx in range(h_q):
            kv_head = head_idx // (h_q // g)
            logits: List[float] = []
            vals: List[List[float]] = []
            for blk in range(n_blk):
                if not block_mask[blk]:
                    continue
                for bi in range(b):
                    ks = k_scales[blk][kv_head][bi]
                    vs = v_scales[blk][kv_head][bi]
                    dot = sum(
                        k_i8[blk][kv_head][bi][di] * ks * q[head_idx][di] for di in range(d)
                    )
                    logits.append(dot * scale)
                    vals.append([v_i8[blk][kv_head][bi][di] * vs for di in range(d)])
            m_max = max(logits)
            exps = [math.exp(x - m_max) for x in logits]
            denom = sum(exps)
            ref_out.append(
                [
                    sum(exps[t_i] * vals[t_i][di] for t_i in range(len(vals))) / denom
                    for di in range(d)
                ]
            )

        for splits in (1, 2, 4, 8):
            got = _pure_stdlib_splitk_online_softmax_gqa(
                q,
                k_i8,
                v_i8,
                k_scales,
                v_scales,
                block_mask=block_mask,
                scale=scale,
                num_splits=splits,
            )
            max_diff = max(
                abs(got[hi][di] - ref_out[hi][di]) for hi in range(h_q) for di in range(d)
            )
            self.assertLess(
                max_diff,
                1e-11,
                f"Split-K online softmax diverged for splits={splits}: max_diff={max_diff}",
            )

        # All-masked blocks -> exact finite zeros (never NaN)
        all_false = [False] * n_blk
        got_zero = _pure_stdlib_splitk_online_softmax_gqa(
            q, k_i8, v_i8, k_scales, v_scales, block_mask=all_false, scale=scale, num_splits=4
        )
        for row in got_zero:
            for val in row:
                self.assertTrue(math.isfinite(val))
                self.assertEqual(val, 0.0)

    def test_attribution_license_and_security_hygiene(self) -> None:
        """Verify MIT + HorizonKV v0.4.1 attribution, 0 secrets, and 0 disallowed vendor mentions."""
        check_files: List[Path] = [_TRITON_DEQUANT_PY]
        if _VERIFY_RECEIPTS_SCRIPT.is_file():
            check_files.append(_VERIFY_RECEIPTS_SCRIPT)

        for path in check_files:
            txt = path.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0 AND MIT", txt, path.name)
            self.assertIn("MIT", txt, path.name)
            self.assertIn("HorizonKV", txt, path.name)
            self.assertIn("v0.4.1", txt, path.name)
            self.assertIn("Ash Hart", txt, path.name)

        v1 = "anth" + "ropic"
        v2 = "cla" + "ude"
        disallowed_re = re.compile(rf"\b({v1}|{v2})\b", re.IGNORECASE)
        secret_re = re.compile(
            r"(AKIA[0-9A-Z]{16}|sk-[a-zA-Z0-9]{20,}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)"
        )
        scan_dirs = [_PROJECT_ROOT / "hkv_cuda_l4", _PROJECT_ROOT / "bench", _PROJECT_ROOT / "tests"]
        if (_PROJECT_ROOT / "scripts").is_dir():
            scan_dirs.append(_PROJECT_ROOT / "scripts")

        for root in scan_dirs:
            for py_file in sorted(root.rglob("*.py")):
                txt = py_file.read_text(encoding="utf-8")
                self.assertIsNone(
                    disallowed_re.search(txt), f"Disallowed vendor mention in {py_file.name}"
                )
                self.assertIsNone(
                    secret_re.search(txt), f"Potential secret in {py_file.name}"
                )


# ---------------------------------------------------------------------------
# 5. Live PyTorch / CUDA Parity Tests (Ready for L40S)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    TORCH_AVAILABLE, "PyTorch required for live Split-K INT8 GQA FlashDecode parity tests"
)
class TestLivePyTorchFlashDecodeParity(unittest.TestCase):
    @staticmethod
    def _naive_dequant_fp32_gqa_attention(
        q: Any,
        k_i8: Any,
        v_i8: Any,
        k_scales: Any,
        v_scales: Any,
        *,
        scale: Optional[float] = None,
        block_mask: Optional[Any] = None,
    ) -> Any:
        import torch

        n_blk, g, b, d = (int(x) for x in k_i8.shape)
        h_q = int(q.shape[1])
        rep = h_q // g
        scale_val = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

        k_fp32, v_fp32 = dequant_kv_blocks_torch(
            k_i8, v_i8, k_scales, v_scales, out_dtype=torch.float32
        )
        # Expand GQA KV heads [1, G, T, D] -> [1, H_q, T, D]
        k_exp = k_fp32.repeat_interleave(rep, dim=1)
        v_exp = v_fp32.repeat_interleave(rep, dim=1)
        q_fp32 = q.to(torch.float32)  # [1, H_q, 1, D]

        scores = torch.matmul(q_fp32, k_exp.transpose(-2, -1)) * scale_val  # [1, H_q, 1, T]
        if block_mask is not None:
            tok_mask = block_mask.to(dtype=torch.bool, device=q.device).unsqueeze(-1).expand(n_blk, b).reshape(1, 1, 1, n_blk * b)
            scores = scores.masked_fill(~tok_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v_exp)

    def test_flash_decode_int8_gqa_parity_and_hostile_tombstones(self) -> None:
        """Compare `flash_decode_int8_gqa` / `_triton` vs naive dequant + exact fp32 GQA attention."""
        import torch

        torch.manual_seed(20261227)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        configs = (
            # (N_blk, H_q, G, B, D)
            (1, 8, 2, 4, 64),
            (17, 16, 2, 4, 64),
            (37, 8, 4, 4, 48),  # non-power-of-2 D and prime N_blk
            (64, 4, 4, 4, 32),  # MHA (rep = 1)
        )

        for n_blk, h_q, g, b, d in configs:
            k_raw = torch.randn((n_blk, g, b, d), device=dev, dtype=torch.float32)
            v_raw = torch.randn((n_blk, g, b, d), device=dev, dtype=torch.float32)
            k_i8, v_i8, k_scales, v_scales = quantize_kv_block_int8(k_raw, v_raw)

            # Inject hostile +127 int8 tombstoned blocks (masked out via block_mask)
            block_mask = torch.ones((n_blk,), dtype=torch.bool, device=dev)
            if n_blk >= 4:
                tomb_idx = [0, n_blk // 2, n_blk - 1]
                for ti in tomb_idx:
                    block_mask[ti] = False
                    k_i8[ti].fill_(127)
                    v_i8[ti].fill_(127)
                    k_scales[ti].fill_(100.0)
                    v_scales[ti].fill_(100.0)

            for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
                q = torch.randn((1, h_q, 1, d), device=dev, dtype=dtype)
                ref = self._naive_dequant_fp32_gqa_attention(
                    q, k_i8, v_i8, k_scales, v_scales, block_mask=block_mask
                ).to(dtype=dtype)

                for num_splits in (0, 1, 2, 8):
                    with self.subTest(
                        n_blk=n_blk, h_q=h_q, g=g, d=d, dtype=dtype, splits=num_splits
                    ):
                        out_disp = flash_decode_int8_gqa(
                            q,
                            k_i8,
                            v_i8,
                            k_scales,
                            v_scales,
                            block_mask=block_mask,
                            block_size=b,
                            num_splits=num_splits,
                        )
                        out_triton = flash_decode_int8_gqa_triton(
                            q,
                            k_i8,
                            v_i8,
                            k_scales,
                            v_scales,
                            block_mask=block_mask,
                            block_size=b,
                            num_splits=num_splits,
                        )
                        out_torch = flash_decode_int8_gqa_torch(
                            q,
                            k_i8,
                            v_i8,
                            k_scales,
                            v_scales,
                            block_mask=block_mask,
                            block_size=b,
                        )
                        for name, cand in (
                            ("dispatch", out_disp),
                            ("triton", out_triton),
                            ("torch", out_torch),
                        ):
                            self.assertEqual(tuple(cand.shape), (1, h_q, 1, d))
                            self.assertEqual(cand.dtype, dtype)
                            self.assertTrue(cand.is_contiguous())
                            self.assertTrue(
                                bool(torch.isfinite(cand).all().item()),
                                f"{name} produced non-finite values",
                            )
                            diff = float((cand.float() - ref.float()).abs().max().item())
                            self.assertLess(
                                diff,
                                tol,
                                f"{name} max_abs_diff={diff:.6g} >= {tol} (dtype={dtype})",
                            )

    def test_flash_decode_empty_all_masked_and_validation_errors(self) -> None:
        """Empty (`N_blk=0`) and all-masked blocks return finite zeros; invalid shapes raise ValueError."""
        import torch

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        q = torch.randn((1, 8, 1, 32), device=dev, dtype=torch.float32)

        # N_blk == 0
        empty_kv = torch.empty((0, 2, 4, 32), device=dev, dtype=torch.int8)
        empty_sc = torch.empty((0, 2, 4), device=dev, dtype=torch.float16)
        out_empty = flash_decode_int8_gqa(q, empty_kv, empty_kv, empty_sc, empty_sc)
        self.assertEqual(tuple(out_empty.shape), (1, 8, 1, 32))
        self.assertTrue(bool(torch.equal(out_empty, torch.zeros_like(q))))

        # All blocks tombstoned with hostile +127 -> exact finite zeros (no NaN!)
        k_i8 = torch.full((12, 2, 4, 32), 127, device=dev, dtype=torch.int8)
        v_i8 = torch.full((12, 2, 4, 32), 127, device=dev, dtype=torch.int8)
        sc = torch.full((12, 2, 4), 100.0, device=dev, dtype=torch.float16)
        all_masked = torch.zeros((12,), dtype=torch.bool, device=dev)
        for splits in (0, 1, 4):
            out_m = flash_decode_int8_gqa(
                q, k_i8, v_i8, sc, sc, block_mask=all_masked, num_splits=splits
            )
            self.assertTrue(bool(torch.isfinite(out_m).all().item()))
            self.assertTrue(bool(torch.equal(out_m, torch.zeros_like(q))))

        # Invalid H_q not divisible by G, wrong mask len, negative num_splits
        q_bad_h = torch.randn((1, 5, 1, 32), device=dev, dtype=torch.float32)
        with self.assertRaises(ValueError):
            flash_decode_int8_gqa(q_bad_h, k_i8, v_i8, sc, sc)
        with self.assertRaises(ValueError):
            flash_decode_int8_gqa(
                q, k_i8, v_i8, sc, sc, block_mask=torch.ones((11,), dtype=torch.bool, device=dev)
            )
        with self.assertRaises(ValueError):
            flash_decode_int8_gqa(q, k_i8, v_i8, sc, sc, num_splits=-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
