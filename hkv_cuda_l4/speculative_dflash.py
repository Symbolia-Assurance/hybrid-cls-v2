# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# DFlash 2 (Block Diffusion for Flash Speculative Decoding) integration for
# Qwen4-35B-A3B (`RedHatAI/Qwen4-35B-A3B-speculator.dflash2` and
# `RadixArk/Qwen4-35B-A3B-Dflash2`), licensed under the Apache License,
# Version 2.0.
#
# Portions composing with HorizonKV (HKV) NVMe L4 sparse decode working sets
# and `QueryDeltaCache` are derived from / inspired by HorizonKV (HKV):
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

"""DFlash 2 parallel block-diffusion speculative decoding for HKV-CUDA-L4.

Composes Apache-2.0 DFlash 2 (`RedHatAI/Qwen4-35B-A3B-speculator.dflash2` /
`RadixArk/Qwen4-35B-A3B-Dflash2`, 395M parallel block-diffusion drafter with
`block_size=8` = 1 anchor + 7 draft proposals, `target_layer_ids=(19, 23, 27, 31, 35)`)
with `Qwen4HKVCudaEngine`, `QueryDeltaCache`, `-inf` tombstone masking,
`AsyncLookaheadPrefetcher`, and `HKVvLLMConnector`.

Key architectural guarantees:
  1. **100% Pure-Stdlib Importability**: Zero top-level `torch`, `numpy`, or
     `vllm` imports. All core config validation, greedy block verification,
     vLLM v1 config builders, ZDR telemetry, mock drafters, and dry-run hybrid
     rollback simulation execute cleanly on pure-stdlib Python 3.
  2. **Lossless Bit-Exact Greedy Verification**: Every speculative step verifies
     `[anchor_token] + draft_tokens` (length `block_size = 1 + K_spec`) in ONE
     batched target forward pass (1 MoE weight read + at most 1 NVMe L4
     working-set fetch) and emits `draft_tokens[:m] + (target_argmax[m],)` where
     `0 <= m <= K_spec`. Always advances by `1 <= m + 1 <= block_size` tokens.
  3. **Exact Hybrid DeltaNet SSM + `QueryDeltaCache` Rollback (Zero Ghosting)**:
     Before every speculative block verification, snapshots BOTH full-attention
     `QueryDeltaCache` delta lengths (`delta_len_before`) AND linear Gated
     DeltaNet `ssm_before`. On any rejection (`m < K_spec`), cleanly slices
     `delta_k`/`delta_v` to `delta_len_before + m + 1` and restores `ssm_before`
     followed by linear-layer replay over ONLY the `m + 1` accepted tokens so
     both full-attention KV and linear SSM states remain 100% bit-exact to
     sequential token-by-token decoding.
  4. **Zero-Data-Retention Telemetry**: `SpeculativeStats` records only numeric
     counters and ratios — never raw prompts, tokens, paths, or secrets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib
import json
import math
import os
from pathlib import Path
import time
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .config import (
    DFLASH2_DEFAULT_MODEL_ID,
    DFLASH2_QWEN4_TARGET_LAYERS,
    HKVCudaL4Config,
)

# ---------------------------------------------------------------------------
# Canonical DFlash 2 Constants
# ---------------------------------------------------------------------------

DFLASH2_ALT_MODEL_ID: str = "RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH2_DEFAULT_BLOCK_SIZE: int = 8
VALID_DRAFT_SAMPLE_METHODS: FrozenSet[str] = frozenset({"greedy", "probabilistic"})


# ---------------------------------------------------------------------------
# Pure-Stdlib Validation Helpers
# ---------------------------------------------------------------------------


def _require_int(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool), got {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return int(val)


def _require_token_id(val: Any, name: str) -> int:
    return _require_int(val, name, min_val=0)


def _validate_target_layer_ids(layer_ids: Sequence[int]) -> Tuple[int, ...]:
    raw = tuple(layer_ids)
    if not raw:
        raise ValueError("target_layer_ids must be a non-empty sequence of layer indices")
    validated: List[int] = []
    seen = set()
    for idx, lid in enumerate(raw):
        v = _require_int(lid, f"target_layer_ids[{idx}]", min_val=0)
        if v in seen:
            raise ValueError(f"target_layer_ids contains duplicate layer index {v}")
        seen.add(v)
        validated.append(v)
    return tuple(validated)


# ---------------------------------------------------------------------------
# DFlash 2 Configuration
# ---------------------------------------------------------------------------


@dataclass
class DFlash2Config:
    """Validated configuration for DFlash 2 block-diffusion speculative decoding.

    Defaults match Apache-2.0 ``RedHatAI/Qwen4-35B-A3B-speculator.dflash2`` on
    ``gr0010/Qwen4-35B-A3B-TableFree`` (`block_size=8` = 1 anchor + 7 draft
    tokens, auxiliary hidden states tapped from layers `(19, 23, 27, 31, 35)`).
    """

    block_size: int = DFLASH2_DEFAULT_BLOCK_SIZE
    num_speculative_tokens: int = DFLASH2_DEFAULT_BLOCK_SIZE - 1
    target_layer_ids: Tuple[int, ...] = DFLASH2_QWEN4_TARGET_LAYERS
    model_id: str = DFLASH2_DEFAULT_MODEL_ID
    aux_hidden_state: str = "hc_mix"
    draft_sample_method: str = "greedy"
    draft_temperature_scale: float = 0.6
    exact_ssm_rollback: bool = True
    max_rejected_retry_guard: bool = True

    def __post_init__(self) -> None:
        self.block_size = _require_int(self.block_size, "block_size", min_val=2)
        self.num_speculative_tokens = _require_int(
            self.num_speculative_tokens, "num_speculative_tokens", min_val=1
        )
        if self.num_speculative_tokens != self.block_size - 1:
            raise ValueError(
                f"num_speculative_tokens ({self.num_speculative_tokens}) must equal "
                f"block_size - 1 ({self.block_size - 1})"
            )
        self.target_layer_ids = _validate_target_layer_ids(self.target_layer_ids)
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError(f"model_id must be a non-empty str, got {self.model_id!r}")
        self.model_id = self.model_id.strip()
        if not isinstance(self.aux_hidden_state, str) or not self.aux_hidden_state.strip():
            raise ValueError(
                f"aux_hidden_state must be a non-empty str, got {self.aux_hidden_state!r}"
            )
        self.aux_hidden_state = self.aux_hidden_state.strip()
        if (
            not isinstance(self.draft_sample_method, str)
            or self.draft_sample_method not in VALID_DRAFT_SAMPLE_METHODS
        ):
            raise ValueError(
                f"draft_sample_method must be one of {sorted(VALID_DRAFT_SAMPLE_METHODS)}, "
                f"got {self.draft_sample_method!r}"
            )
        if isinstance(self.draft_temperature_scale, bool) or not isinstance(
            self.draft_temperature_scale, (int, float)
        ):
            raise ValueError(
                f"draft_temperature_scale must be a finite float > 0.0, "
                f"got {self.draft_temperature_scale!r}"
            )
        self.draft_temperature_scale = float(self.draft_temperature_scale)
        if not math.isfinite(self.draft_temperature_scale) or self.draft_temperature_scale <= 0.0:
            raise ValueError(
                f"draft_temperature_scale must be finite and > 0.0, "
                f"got {self.draft_temperature_scale!r}"
            )
        self.exact_ssm_rollback = bool(self.exact_ssm_rollback)
        self.max_rejected_retry_guard = bool(self.max_rejected_retry_guard)

    def to_public_dict(self) -> Dict[str, Any]:
        """ZDR-clean public config dict (zero secrets or tenant data)."""
        return {
            "block_size": self.block_size,
            "num_speculative_tokens": self.num_speculative_tokens,
            "target_layer_ids": list(self.target_layer_ids),
            "model_id": self.model_id,
            "aux_hidden_state": self.aux_hidden_state,
            "draft_sample_method": self.draft_sample_method,
            "draft_temperature_scale": self.draft_temperature_scale,
            "exact_ssm_rollback": self.exact_ssm_rollback,
            "max_rejected_retry_guard": self.max_rejected_retry_guard,
        }

    @classmethod
    def for_qwen4_35b(cls, **overrides: Any) -> "DFlash2Config":
        """Canonical preset for ``gr0010/Qwen4-35B-A3B-TableFree`` + DFlash 2."""
        params: Dict[str, Any] = {
            "block_size": DFLASH2_DEFAULT_BLOCK_SIZE,
            "num_speculative_tokens": DFLASH2_DEFAULT_BLOCK_SIZE - 1,
            "target_layer_ids": DFLASH2_QWEN4_TARGET_LAYERS,
            "model_id": DFLASH2_DEFAULT_MODEL_ID,
            "aux_hidden_state": "hc_mix",
            "draft_sample_method": "greedy",
            "draft_temperature_scale": 0.6,
            "exact_ssm_rollback": True,
            "max_rejected_retry_guard": True,
        }
        if "block_size" in overrides and "num_speculative_tokens" not in overrides:
            params["num_speculative_tokens"] = int(overrides["block_size"]) - 1
        params.update(overrides)
        return cls(**params)

    @classmethod
    def for_toy(cls, **overrides: Any) -> "DFlash2Config":
        """Compact preset targeting 4-layer ``ToyQwen4HybridLM`` (layers 1 and 3)."""
        params: Dict[str, Any] = {
            "block_size": DFLASH2_DEFAULT_BLOCK_SIZE,
            "num_speculative_tokens": DFLASH2_DEFAULT_BLOCK_SIZE - 1,
            "target_layer_ids": (1, 3),
            "model_id": DFLASH2_DEFAULT_MODEL_ID,
            "aux_hidden_state": "hc_mix",
            "draft_sample_method": "greedy",
            "draft_temperature_scale": 0.6,
            "exact_ssm_rollback": True,
            "max_rejected_retry_guard": True,
        }
        if "block_size" in overrides and "num_speculative_tokens" not in overrides:
            params["num_speculative_tokens"] = int(overrides["block_size"]) - 1
        params.update(overrides)
        return cls(**params)

    @classmethod
    def from_hkv_config(
        cls,
        hkv_config: HKVCudaL4Config,
        **overrides: Any,
    ) -> "DFlash2Config":
        """Derive a validated ``DFlash2Config`` from an ``HKVCudaL4Config``."""
        if not isinstance(hkv_config, HKVCudaL4Config):
            raise TypeError(
                f"hkv_config must be an HKVCudaL4Config, got {type(hkv_config).__name__}"
            )
        block_size = int(overrides.get("block_size", hkv_config.dflash2_block_size))
        params: Dict[str, Any] = {
            "block_size": block_size,
            "num_speculative_tokens": int(
                overrides.get("num_speculative_tokens", block_size - 1)
            ),
            "target_layer_ids": hkv_config.dflash2_target_layer_ids,
            "model_id": hkv_config.dflash2_model_id,
        }
        params.update(overrides)
        return cls(**params)


# ---------------------------------------------------------------------------
# Exact Lossless Greedy Block Verification (Pure-Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeculativeVerifyResult:
    """Exact outcome of verifying one `[anchor_token] + draft_tokens` block."""

    anchor_token: int
    draft_tokens: Tuple[int, ...]
    target_argmax_tokens: Tuple[int, ...]
    accepted_draft_count: int
    rejected_draft_count: int
    bonus_token: int
    emitted_tokens: Tuple[int, ...]
    needs_ssm_rollback: bool
    rollback_delta_tokens: int
    block_size: int

    @property
    def kept_kv_tokens(self) -> int:
        """Number of input block tokens (`[anchor] + draft[:m]`) committed to KV/SSM."""
        return 1 + self.accepted_draft_count

    def to_dict(self) -> Dict[str, Any]:
        """ZDR-clean structural summary (counts/booleans only, no raw token IDs)."""
        return {
            "block_size": self.block_size,
            "accepted_draft_count": self.accepted_draft_count,
            "rejected_draft_count": self.rejected_draft_count,
            "emitted_count": len(self.emitted_tokens),
            "needs_ssm_rollback": self.needs_ssm_rollback,
            "rollback_delta_tokens": self.rollback_delta_tokens,
        }


def verify_speculative_block_greedy(
    anchor_token: int,
    draft_tokens: Sequence[int],
    target_argmax_tokens: Sequence[int],
) -> SpeculativeVerifyResult:
    """Verify one speculative block greedily with bit-exact sequential parity.

    Given a target forward pass over ``[anchor_token] + list(draft_tokens)``
    (length ``block_size = 1 + K_spec``) producing greedy argmax predictions
    ``target_argmax_tokens`` (length ``1 + K_spec``):

    - Finds the longest matching prefix ``m`` (``0 <= m <= K_spec``) such that
      ``draft_tokens[i] == target_argmax_tokens[i]`` for every ``0 <= i < m``.
    - Always emits ``tuple(draft_tokens[:m]) + (target_argmax_tokens[m],)`` so
      ``1 <= len(emitted_tokens) <= block_size`` and the emitted sequence is
      mathematically identical to sequential target greedy decoding.
    - Sets ``needs_ssm_rollback = (m < K_spec)`` and
      ``rollback_delta_tokens = K_spec - m``, denoting the exact count of
      speculative KV/SSM positions past the accepted prefix that must be
      discarded.
    """
    anchor = _require_token_id(anchor_token, "anchor_token")
    drafts = tuple(_require_token_id(tok, f"draft_tokens[{i}]") for i, tok in enumerate(draft_tokens))
    k_spec = len(drafts)
    if k_spec <= 0:
        raise ValueError("draft_tokens must contain at least 1 speculative token")

    targets = tuple(
        _require_token_id(tok, f"target_argmax_tokens[{i}]")
        for i, tok in enumerate(target_argmax_tokens)
    )
    expected_len = 1 + k_spec
    if len(targets) != expected_len:
        raise ValueError(
            f"len(target_argmax_tokens)={len(targets)} must equal "
            f"1 + len(draft_tokens)={expected_len}"
        )

    accepted = 0
    while accepted < k_spec and drafts[accepted] == targets[accepted]:
        accepted += 1

    bonus_token = targets[accepted]
    emitted = drafts[:accepted] + (bonus_token,)
    rejected = k_spec - accepted
    return SpeculativeVerifyResult(
        anchor_token=anchor,
        draft_tokens=drafts,
        target_argmax_tokens=targets,
        accepted_draft_count=accepted,
        rejected_draft_count=rejected,
        bonus_token=bonus_token,
        emitted_tokens=emitted,
        needs_ssm_rollback=(accepted < k_spec),
        rollback_delta_tokens=rejected,
        block_size=expected_len,
    )


# ---------------------------------------------------------------------------
# ZDR-Clean Cumulative Speculative Telemetry
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeStats:
    """Zero-Data-Retention cumulative telemetry for DFlash 2 speculative decoding."""

    steps: int = 0
    total_emitted_tokens: int = 0
    total_draft_proposed: int = 0
    total_draft_accepted: int = 0
    ssm_rollbacks: int = 0
    total_rollback_tokens: int = 0
    zero_accept_steps: int = 0
    full_accept_steps: int = 0
    tail_single_steps: int = 0

    @property
    def total_draft_rejected(self) -> int:
        return max(0, self.total_draft_proposed - self.total_draft_accepted)

    @property
    def mean_accepted_per_step(self) -> float:
        if self.steps <= 0:
            return 0.0
        return float(self.total_draft_accepted) / float(self.steps)

    @property
    def mean_emitted_per_step(self) -> float:
        if self.steps <= 0:
            return 0.0
        return float(self.total_emitted_tokens) / float(self.steps)

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_proposed <= 0:
            return 0.0
        return float(self.total_draft_accepted) / float(self.total_draft_proposed)

    @property
    def theoretical_step_speedup(self) -> float:
        """Ratio of emitted tokens to target verification steps (`>= 1.0`)."""
        if self.steps <= 0:
            return 1.0
        return float(self.total_emitted_tokens) / float(self.steps)

    @property
    def nvme_refresh_savings_ratio(self) -> float:
        """Fraction of decode-step NVMe L4 fetches eliminated by block verification."""
        if self.steps <= 0 or self.total_emitted_tokens <= 0:
            return 0.0
        ratio = 1.0 - (float(self.steps) / float(self.total_emitted_tokens))
        return max(0.0, min(1.0, ratio))

    def record(
        self,
        result: SpeculativeVerifyResult,
        *,
        emitted_kept: Optional[int] = None,
        accepted_kept: Optional[int] = None,
        rolled_back: Optional[bool] = None,
        rollback_delta_tokens: Optional[int] = None,
    ) -> None:
        """Accumulate one speculative verification step."""
        proposed = len(result.draft_tokens)
        eff_accepted = (
            result.accepted_draft_count
            if accepted_kept is None
            else max(0, min(proposed, int(accepted_kept)))
        )
        eff_emitted = (
            len(result.emitted_tokens)
            if emitted_kept is None
            else max(1, int(emitted_kept))
        )
        did_rollback = result.needs_ssm_rollback if rolled_back is None else bool(rolled_back)
        eff_rollback_toks = (
            result.rollback_delta_tokens
            if rollback_delta_tokens is None
            else max(0, int(rollback_delta_tokens))
        )

        self.steps += 1
        self.total_emitted_tokens += eff_emitted
        self.total_draft_proposed += proposed
        self.total_draft_accepted += eff_accepted
        if did_rollback:
            self.ssm_rollbacks += 1
            self.total_rollback_tokens += eff_rollback_toks
        if eff_accepted == 0:
            self.zero_accept_steps += 1
        elif eff_accepted == proposed:
            self.full_accept_steps += 1

    def record_tail_single_step(self) -> None:
        """Accumulate a 1-token final step when `remaining == 1`."""
        self.steps += 1
        self.total_emitted_tokens += 1
        self.tail_single_steps += 1

    def to_dict(self) -> Dict[str, Any]:
        """ZDR-clean telemetry dictionary."""
        return {
            "steps": self.steps,
            "total_emitted_tokens": self.total_emitted_tokens,
            "total_draft_proposed": self.total_draft_proposed,
            "total_draft_accepted": self.total_draft_accepted,
            "total_draft_rejected": self.total_draft_rejected,
            "mean_accepted_per_step": round(self.mean_accepted_per_step, 4),
            "mean_emitted_per_step": round(self.mean_emitted_per_step, 4),
            "acceptance_rate": round(self.acceptance_rate, 4),
            "theoretical_step_speedup": round(self.theoretical_step_speedup, 4),
            "ssm_rollbacks": self.ssm_rollbacks,
            "total_rollback_tokens": self.total_rollback_tokens,
            "zero_accept_steps": self.zero_accept_steps,
            "full_accept_steps": self.full_accept_steps,
            "tail_single_steps": self.tail_single_steps,
            "nvme_refresh_savings_ratio": round(self.nvme_refresh_savings_ratio, 4),
        }


# ---------------------------------------------------------------------------
# vLLM v1 Configuration Builder (Pure-Stdlib)
# ---------------------------------------------------------------------------


def build_vllm_dflash2_speculative_config(
    cfg: Optional[DFlash2Config] = None,
) -> Dict[str, Any]:
    """Build exact vLLM v1 ``--hf-overrides`` and ``--speculative-config`` dicts.

    Produces JSON-serializable dictionaries matching vLLM v1 DFlash 2 serving
    flags for ``Qwen4-35B-A3B-TableFree`` + ``RedHatAI/Qwen4-35B-A3B-speculator.dflash2``:
      - ``hf_overrides``: ``{"aux_hidden_state": cfg.aux_hidden_state}``
      - ``speculative_config``: ``{"method": "dflash", "model": ..., "num_speculative_tokens": 7,
        "draft_sample_method": ..., "draft_temperature_scale": ...}``
      - ``cli_args``: ready-to-pass vLLM CLI flag list.
    """
    c = cfg if cfg is not None else DFlash2Config()
    if not isinstance(c, DFlash2Config):
        raise TypeError(f"cfg must be a DFlash2Config or None, got {type(c).__name__}")

    hf_overrides: Dict[str, Any] = {
        "aux_hidden_state": c.aux_hidden_state,
    }
    speculative_config: Dict[str, Any] = {
        "method": "dflash",
        "model": c.model_id,
        "num_speculative_tokens": c.num_speculative_tokens,
        "draft_sample_method": c.draft_sample_method,
    }
    if c.draft_sample_method == "probabilistic":
        speculative_config["draft_temperature_scale"] = c.draft_temperature_scale
    cli_args: List[str] = [
        "--hf-overrides",
        json.dumps(hf_overrides, separators=(",", ":"), sort_keys=True),
        "--speculative-config",
        json.dumps(speculative_config, separators=(",", ":"), sort_keys=True),
    ]
    return {
        "hf_overrides": hf_overrides,
        "speculative_config": speculative_config,
        "target_layer_ids": list(c.target_layer_ids),
        "block_size": c.block_size,
        "cli_args": cli_args,
    }


def build_bounded_dflash2_draft_overlay(
    source_draft_dir: Union[str, Path],
    overlay_dir: Union[str, Path],
    *,
    max_position_embeddings: int = 131072,
) -> Path:
    """Create a read-only symlink overlay of a DFlash 2 draft snapshot with bounded RoPE positions.

    Rewrites ONLY ``transformer_layer_config.max_position_embeddings`` in a fresh copy of
    ``config.json`` (default ``1,048,576 -> 131,072``), cutting DFlash 2 MRotaryEmbedding
    initialization overhead cleanly (4.00 GiB -> 0.25–0.50 GiB) without mutating the
    immutable HF cache snapshot or changing any retained position entries.
    """
    cap = _require_int(max_position_embeddings, "max_position_embeddings", min_val=256)
    src = Path(source_draft_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"DFlash 2 draft snapshot directory not found: {src}")
    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"DFlash 2 draft config.json missing in {src}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}")
    tlc = raw_cfg.get("transformer_layer_config")
    if not isinstance(tlc, dict) or "max_position_embeddings" not in tlc:
        raise ValueError(
            f"Unexpected DFlash 2 draft config schema in {cfg_path}: "
            "missing transformer_layer_config.max_position_embeddings"
        )
    orig_max = int(tlc["max_position_embeddings"])
    if cap > orig_max:
        raise ValueError(
            f"Requested max_position_embeddings ({cap}) exceeds source draft limit ({orig_max})"
        )

    dst = Path(overlay_dir)
    dst.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(dst, 0o700)
    except OSError:
        pass

    patched = json.loads(json.dumps(raw_cfg))
    patched["transformer_layer_config"]["max_position_embeddings"] = cap
    dst_cfg = dst / "config.json"
    dst_cfg.write_text(json.dumps(patched, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(dst_cfg, 0o600)
    except OSError:
        pass

    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        if entry.name == "config.json":
            continue
        link_path = dst / entry.name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(entry.resolve(strict=True))

    return dst


# ---------------------------------------------------------------------------
# Drafter Protocol / ABC, Pure-Stdlib Mock Drafter & Lazy-Torch Hidden Tap Bank
# ---------------------------------------------------------------------------


class DFlash2DraftAdapter(ABC):
    """Abstract interface for DFlash 2 parallel block-diffusion drafters."""

    @abstractmethod
    def propose_block(
        self,
        anchor_token: int,
        num_speculative_tokens: int,
        *,
        aux_hidden_states: Optional[Mapping[int, Any]] = None,
        prefix_tokens: Optional[Sequence[int]] = None,
        step_index: int = 0,
    ) -> Tuple[int, ...]:
        """Propose ``num_speculative_tokens`` candidate tokens following ``anchor_token``."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset any per-sequence stateful counters between requests."""
        return None


class ExactPrefixMockDrafter(DFlash2DraftAdapter):
    """Deterministic pure-stdlib drafter for CPU tests of 0/partial/full acceptance.

    Supports three deterministic modes:
      1. ``oracle_sequence`` + ``match_prefix_len`` (scalar int or per-step sequence):
         Given the full expected generated sequence ``[t_0, t_1, t_2, ...]`` where
         ``prefix_tokens`` currently has length ``L`` (ending with ``anchor_token = t_{L-1}``),
         proposes exact matches for the first ``m`` positions and guaranteed-mismatching
         tokens ``(truth + mismatch_delta) % vocab_size`` thereafter.
      2. ``scripted_drafts``: Explicit per-step draft token tuples/lists.
      3. ``propose_fn``: Custom pure-stdlib callback ``(anchor, k, step_idx, prefix) -> seq``.
    """

    def __init__(
        self,
        *,
        oracle_sequence: Optional[Sequence[int]] = None,
        match_prefix_len: Union[int, Sequence[int]] = 0,
        scripted_drafts: Optional[Sequence[Sequence[int]]] = None,
        propose_fn: Optional[
            Callable[[int, int, int, Optional[Sequence[int]]], Sequence[int]]
        ] = None,
        vocab_size: int = 256,
        fallback_token: int = 0,
        mismatch_delta: int = 1,
    ) -> None:
        self.oracle_sequence: Optional[Tuple[int, ...]] = (
            tuple(_require_token_id(t, f"oracle_sequence[{i}]") for i, t in enumerate(oracle_sequence))
            if oracle_sequence is not None
            else None
        )
        if isinstance(match_prefix_len, bool):
            raise ValueError("match_prefix_len must be an int or sequence of ints, not bool")
        if isinstance(match_prefix_len, int):
            self._match_schedule: Optional[Tuple[int, ...]] = None
            self._match_scalar: int = _require_int(match_prefix_len, "match_prefix_len", min_val=0)
        else:
            sched = tuple(
                _require_int(v, f"match_prefix_len[{i}]", min_val=0)
                for i, v in enumerate(match_prefix_len)
            )
            if not sched:
                raise ValueError("match_prefix_len sequence must be non-empty")
            self._match_schedule = sched
            self._match_scalar = 0

        self.scripted_drafts: Optional[Tuple[Tuple[int, ...], ...]] = (
            tuple(
                tuple(_require_token_id(t, f"scripted_drafts[{si}][{ti}]") for ti, t in enumerate(row))
                for si, row in enumerate(scripted_drafts)
            )
            if scripted_drafts is not None
            else None
        )
        self.propose_fn = propose_fn
        self.vocab_size = _require_int(vocab_size, "vocab_size", min_val=2)
        self.fallback_token = _require_token_id(fallback_token, "fallback_token")
        self.mismatch_delta = _require_int(mismatch_delta, "mismatch_delta", min_val=1)
        self._call_count: int = 0

    def reset(self) -> None:
        self._call_count = 0

    def _effective_match_len(self, step_index: int) -> int:
        if self._match_schedule is not None:
            return self._match_schedule[step_index % len(self._match_schedule)]
        return self._match_scalar

    def propose_block(
        self,
        anchor_token: int,
        num_speculative_tokens: int,
        *,
        aux_hidden_states: Optional[Mapping[int, Any]] = None,
        prefix_tokens: Optional[Sequence[int]] = None,
        step_index: int = 0,
    ) -> Tuple[int, ...]:
        del aux_hidden_states
        anchor = _require_token_id(anchor_token, "anchor_token")
        k_spec = _require_int(num_speculative_tokens, "num_speculative_tokens", min_val=1)
        idx = self._call_count if step_index < 0 else int(step_index)
        self._call_count += 1

        if self.propose_fn is not None:
            raw = tuple(
                _require_token_id(t, f"propose_fn_out[{i}]")
                for i, t in enumerate(self.propose_fn(anchor, k_spec, idx, prefix_tokens))
            )
            if len(raw) != k_spec:
                raise ValueError(
                    f"propose_fn returned {len(raw)} tokens, expected {k_spec}"
                )
            return raw

        if self.scripted_drafts is not None and len(self.scripted_drafts) > 0:
            row = self.scripted_drafts[idx % len(self.scripted_drafts)]
            if len(row) >= k_spec:
                return row[:k_spec]
            return row + (self.fallback_token,) * (k_spec - len(row))

        if self.oracle_sequence is not None:
            # `prefix_tokens` holds emitted tokens so far `[t_0, ..., t_{L-1}]`
            # where `t_{L-1} == anchor_token`. The next target predictions are
            # `oracle_sequence[L : L + k_spec]`.
            start = len(prefix_tokens) if prefix_tokens is not None else 1
            match_n = min(k_spec, self._effective_match_len(idx))
            out: List[int] = []
            for offset in range(k_spec):
                pos = start + offset
                if pos < len(self.oracle_sequence):
                    truth = self.oracle_sequence[pos]
                    if offset < match_n:
                        out.append(truth)
                    else:
                        out.append((truth + self.mismatch_delta) % self.vocab_size)
                else:
                    out.append(self.fallback_token)
            return tuple(out)

        return tuple((anchor + i + 1) % self.vocab_size for i in range(k_spec))


class HiddenStateTapBank:
    """Lazy-torch read-only forward-hook bank tapping DFlash 2 target layers.

    Captures decoder-layer output hidden states at ``target_layer_ids`` (e.g.
    ``(19, 23, 27, 31, 35)`` on Qwen4-35B-A3B) without mutating or replacing
    the target model's forward outputs. Safe to import with zero ``torch``.
    """

    def __init__(
        self,
        target_layer_ids: Sequence[int] = DFLASH2_QWEN4_TARGET_LAYERS,
        *,
        detach: bool = True,
        clone_on_capture: bool = False,
    ) -> None:
        self.target_layer_ids: Tuple[int, ...] = _validate_target_layer_ids(target_layer_ids)
        self.detach_tensors: bool = bool(detach)
        self.clone_on_capture: bool = bool(clone_on_capture)
        self._handles: List[Any] = []
        self._captured: Dict[int, Any] = {}
        self._attached_model_id: Optional[int] = None

    @property
    def is_attached(self) -> bool:
        return len(self._handles) > 0

    @property
    def captured(self) -> Dict[int, Any]:
        return dict(self._captured)

    def clear(self) -> None:
        self._captured.clear()

    @staticmethod
    def _locate_layers(model: Any) -> Sequence[Any]:
        target: Any = model
        bm = getattr(target, "base_model", None)
        if bm is not None and getattr(bm, "model", None) is not None:
            target = bm.model
        for path in (
            ("language_model", "layers"),
            ("language_model", "model", "layers"),
            ("model", "language_model", "layers"),
            ("model", "layers"),
            ("layers",),
            ("transformer", "h"),
        ):
            cur = target
            ok = True
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    ok = False
                    break
            if ok and hasattr(cur, "__len__") and len(cur) > 0:
                return cur
        raise ValueError(
            f"Unable to locate decoder layers on model {type(model).__name__}"
        )

    def attach(self, model: Any) -> "HiddenStateTapBank":
        """Register strictly read-only forward hooks on ``target_layer_ids``."""
        if self._attached_model_id == id(model) and self._handles:
            return self
        self.detach()
        layers = self._locate_layers(model)
        n_layers = len(layers)
        for lid in self.target_layer_ids:
            if lid >= n_layers:
                raise IndexError(
                    f"target_layer_id {lid} out of range for model with {n_layers} layers"
                )

        def _make_hook(layer_idx: int) -> Callable[[Any, Any, Any], None]:
            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                hs = output[0] if isinstance(output, (tuple, list)) and len(output) > 0 else output
                if hs is None:
                    return None
                if self.detach_tensors and hasattr(hs, "detach"):
                    hs = hs.detach()
                if self.clone_on_capture and hasattr(hs, "clone"):
                    hs = hs.clone()
                self._captured[layer_idx] = hs
                # Returning None guarantees target forward output is strictly unaltered.
                return None

            return _hook

        try:
            for lid in self.target_layer_ids:
                handle = layers[lid].register_forward_hook(_make_hook(lid))
                self._handles.append(handle)
        except Exception:
            self.detach()
            raise
        self._attached_model_id = id(model)
        return self

    def detach(self) -> None:
        """Remove all registered forward hooks and release captured references."""
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self._captured.clear()
        self._attached_model_id = None

    def slice_captured(self, keep_tokens: int) -> Dict[int, Any]:
        """Return captured hidden states sliced strictly to accepted prefix ``[:keep_tokens]``."""
        k = _require_int(keep_tokens, "keep_tokens", min_val=0)
        sliced: Dict[int, Any] = {}
        for lid in self.target_layer_ids:
            t = self._captured.get(lid)
            if t is None:
                continue
            if hasattr(t, "ndim") and int(t.ndim) >= 3:
                sliced[lid] = t[:, :k, :]
            elif hasattr(t, "ndim") and int(t.ndim) == 2:
                sliced[lid] = t[:k, :]
            else:
                sliced[lid] = t
        return sliced

    def hc_mix(self, *, keep_tokens: Optional[int] = None) -> Any:
        """Fuse captured target layers in canonical ``target_layer_ids`` order (lazy torch)."""
        torch = importlib.import_module("torch")
        source = self.slice_captured(keep_tokens) if keep_tokens is not None else self._captured
        tensors = [source[lid] for lid in self.target_layer_ids if lid in source]
        if not tensors:
            raise RuntimeError("HiddenStateTapBank has no captured hidden states to fuse")
        if len(tensors) == 1:
            return tensors[0]
        return torch.cat(tensors, dim=-1)

    @contextmanager
    def attached(self, model: Any) -> Iterator["HiddenStateTapBank"]:
        self.attach(model)
        try:
            yield self
        finally:
            self.detach()

    def __enter__(self) -> "HiddenStateTapBank":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()


# ---------------------------------------------------------------------------
# Pure-Stdlib Hybrid DeltaNet SSM + QueryDeltaCache Simulation Helper
# ---------------------------------------------------------------------------


@dataclass
class SimulatedHybridState:
    """Pure-stdlib hybrid state (full-attention `delta_kv` + recurrent DeltaNet `ssm_state`).

    Allows deterministic, zero-torch verification of exact speculative block
    decoding, partial/full/zero acceptance, NVMe working-set fetch counting,
    and bit-exact KV + recurrent SSM rollback with zero ghosting.
    """

    delta_kv: List[int] = field(default_factory=list)
    ssm_acc: int = 0
    ssm_conv_window: Tuple[int, ...] = (0, 0, 0, 0)
    seen_tokens: int = 0
    nvme_fetches: int = 0
    vocab_size: int = 256
    conv_kernel: int = 4
    tombstoned_blocks: FrozenSet[int] = field(default_factory=frozenset)
    live_blocks: Tuple[int, ...] = ()
    last_selected_blocks: Tuple[int, ...] = ()

    def _advance_one_token(self, tok: int) -> int:
        t = _require_token_id(tok, "token")
        self.delta_kv.append(t)
        # Non-linear recurrent SSM update + fixed conv window (highly sensitive to ghosting!).
        self.ssm_acc = ((self.ssm_acc * 131 + t * 37 + self.seen_tokens * 17 + 19) ^ (t << 3)) & 0xFFFFFFFF
        window = list(self.ssm_conv_window)
        window.append(t)
        self.ssm_conv_window = tuple(window[-self.conv_kernel :])
        self.seen_tokens += 1
        # Next-token prediction depends on BOTH delta_kv length/tail AND recurrent SSM + conv state!
        kv_mix = (self.delta_kv[-1] * 11 + len(self.delta_kv) * 7) & 0xFFFFFFFF
        conv_mix = sum((i + 1) * v for i, v in enumerate(self.ssm_conv_window))
        live_mix = sum(self.last_selected_blocks) if self.last_selected_blocks else 0
        pred = (self.ssm_acc + kv_mix + conv_mix + live_mix) % self.vocab_size
        return int(pred)

    def _select_live_blocks_once(self) -> Tuple[int, ...]:
        """Simulate one NVMe L4 working-set fetch preserving strict `-inf` tombstone exclusion."""
        self.nvme_fetches += 1
        selected = tuple(b for b in self.live_blocks if b not in self.tombstoned_blocks)
        self.last_selected_blocks = selected
        return selected

    def step_token(self, tok: int) -> int:
        """Sequential 1-token decode baseline (1 NVMe fetch + 1 KV/SSM advance)."""
        self._select_live_blocks_once()
        return self._advance_one_token(tok)

    def step_block(self, block_tokens: Sequence[int]) -> Tuple[int, ...]:
        """Batched speculative verification pass (1 NVMe fetch for the entire block!)."""
        if not block_tokens:
            raise ValueError("block_tokens must be non-empty")
        self._select_live_blocks_once()
        return tuple(self._advance_one_token(tok) for tok in block_tokens)

    def snapshot(self) -> Dict[str, Any]:
        """Snapshot full-attention `delta_len_before` and linear DeltaNet `ssm_before`."""
        return {
            "delta_len_before": len(self.delta_kv),
            "ssm_acc": self.ssm_acc,
            "ssm_conv_window": tuple(self.ssm_conv_window),
            "seen_tokens": self.seen_tokens,
            "last_selected_blocks": tuple(self.last_selected_blocks),
        }

    def restore_and_replay(
        self,
        snap: Mapping[str, Any],
        accepted_tokens: Sequence[int],
        verify_result: Optional[SpeculativeVerifyResult] = None,
    ) -> None:
        """Slice full-attention `delta_kv` and restore+replay linear SSM on accepted prefix ONLY."""
        del verify_result
        delta_len_before = int(snap["delta_len_before"])
        keep_count = len(accepted_tokens)
        # 1. Slice full-attention delta KV cleanly to delta_len_before + m + 1
        self.delta_kv = self.delta_kv[: delta_len_before + keep_count]
        # 2. Restore linear DeltaNet SSM state to ssm_before and replay ONLY accepted tokens
        self.ssm_acc = int(snap["ssm_acc"])
        self.ssm_conv_window = tuple(snap["ssm_conv_window"])
        self.seen_tokens = int(snap["seen_tokens"])
        for tok in accepted_tokens:
            t = _require_token_id(tok, "accepted_token")
            self.ssm_acc = (
                (self.ssm_acc * 131 + t * 37 + self.seen_tokens * 17 + 19) ^ (t << 3)
            ) & 0xFFFFFFFF
            window = list(self.ssm_conv_window)
            window.append(t)
            self.ssm_conv_window = tuple(window[-self.conv_kernel :])
            self.seen_tokens += 1

    def state_signature(self) -> Tuple[Any, ...]:
        """Exact immutable signature for bit-exact parity assertions."""
        return (
            tuple(self.delta_kv),
            self.ssm_acc,
            tuple(self.ssm_conv_window),
            self.seen_tokens,
        )


# ---------------------------------------------------------------------------
# Apache-2.0 HF DFlash 2 Drafter Loader (Lazy Torch/Transformers)
# ---------------------------------------------------------------------------


class DFlash2DrafterLoadError(RuntimeError):
    """Raised cleanly when a DFlash 2 drafter checkpoint cannot be loaded offline/locally."""


class DFlash2HFBlockDrafter(DFlash2DraftAdapter):
    """Lazy-torch wrapper around an Apache-2.0 DFlash 2 parallel block-diffusion drafter.

    Compatible with ``RedHatAI/Qwen4-35B-A3B-speculator.dflash2`` and
    ``RadixArk/Qwen4-35B-A3B-Dflash2`` checkpoints when running on a CUDA/PyTorch host.
    """

    def __init__(
        self,
        drafter_model: Any,
        config: Optional[DFlash2Config] = None,
        *,
        device: Optional[Any] = None,
        mask_token_id: int = 0,
    ) -> None:
        self.drafter_model = drafter_model
        self.config = config if config is not None else DFlash2Config()
        self.device = device
        self.mask_token_id = _require_token_id(mask_token_id, "mask_token_id")

    def propose_block(
        self,
        anchor_token: int,
        num_speculative_tokens: int,
        *,
        aux_hidden_states: Optional[Mapping[int, Any]] = None,
        prefix_tokens: Optional[Sequence[int]] = None,
        step_index: int = 0,
    ) -> Tuple[int, ...]:
        del prefix_tokens, step_index
        torch = importlib.import_module("torch")
        anchor = _require_token_id(anchor_token, "anchor_token")
        k_spec = _require_int(num_speculative_tokens, "num_speculative_tokens", min_val=1)

        dev = self.device
        if dev is None:
            try:
                dev = next(self.drafter_model.parameters()).device
            except Exception:
                dev = torch.device("cpu")

        # Prepare block input: [anchor_token, mask, ..., mask] of length 1 + k_spec
        block_ids = torch.full((1, 1 + k_spec), self.mask_token_id, dtype=torch.long, device=dev)
        block_ids[0, 0] = anchor

        fused_hidden: Optional[Any] = None
        if aux_hidden_states:
            ordered = [
                aux_hidden_states[lid]
                for lid in self.config.target_layer_ids
                if lid in aux_hidden_states and aux_hidden_states[lid] is not None
            ]
            if ordered:
                # Condition on the anchor's last accepted hidden representation.
                tail_slices = [
                    (t[:, -1:, :] if int(t.ndim) >= 3 else t).to(device=dev)
                    for t in ordered
                ]
                fused_hidden = (
                    tail_slices[0] if len(tail_slices) == 1 else torch.cat(tail_slices, dim=-1)
                )

        with torch.no_grad():
            # Support native DFlash 2 `.draft_block(...)` if provided, else standard HF forward.
            draft_fn = getattr(self.drafter_model, "draft_block", None)
            if callable(draft_fn):
                out = draft_fn(
                    anchor_token_id=anchor,
                    num_speculative_tokens=k_spec,
                    target_hidden_states=fused_hidden,
                    sample_method=self.config.draft_sample_method,
                    temperature_scale=self.config.draft_temperature_scale,
                )
                if isinstance(out, torch.Tensor):
                    return tuple(int(x) for x in out.reshape(-1)[:k_spec].tolist())
                return tuple(int(x) for x in list(out)[:k_spec])

            kwargs: Dict[str, Any] = {"input_ids": block_ids}
            if fused_hidden is not None:
                kwargs["target_hidden_states"] = fused_hidden
            try:
                out = self.drafter_model(**kwargs)
            except TypeError:
                out = self.drafter_model(input_ids=block_ids)

            logits = out.logits if hasattr(out, "logits") else out
            # Positions 1..k_spec (or 0..k_spec-1 if drafter returns k_spec positions directly)
            if int(logits.shape[1]) >= 1 + k_spec:
                draft_logits = logits[0, 1 : 1 + k_spec, :]
            else:
                draft_logits = logits[0, :k_spec, :]
            if self.config.draft_sample_method == "probabilistic":
                probs = torch.softmax(
                    draft_logits.float() / float(self.config.draft_temperature_scale), dim=-1
                )
                sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                return tuple(int(x) for x in sampled.tolist())
            return tuple(int(x) for x in draft_logits.float().argmax(dim=-1).tolist())


def load_dflash2_drafter(
    model_id: str = DFLASH2_DEFAULT_MODEL_ID,
    *,
    local_files_only: bool = True,
    device: Optional[Any] = None,
    dtype: Optional[Any] = None,
    config: Optional[DFlash2Config] = None,
    revision: Optional[str] = None,
    trust_remote_code: bool = True,
) -> DFlash2HFBlockDrafter:
    """Load an Apache-2.0 DFlash 2 drafter checkpoint with graceful offline fallback error.

    Supports ``RedHatAI/Qwen4-35B-A3B-speculator.dflash2`` and
    ``RadixArk/Qwen4-35B-A3B-Dflash2``. Defaults to ``local_files_only=True`` so
    offline/air-gapped hosts never attempt unexpected network downloads.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"model_id must be a non-empty str, got {model_id!r}")
    resolved_id = model_id.strip()

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise DFlash2DrafterLoadError(
            f"Cannot load DFlash 2 drafter {resolved_id!r}: PyTorch is not installed in this environment."
        ) from exc

    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise DFlash2DrafterLoadError(
            f"Cannot load DFlash 2 drafter {resolved_id!r}: transformers is not installed."
        ) from exc

    auto_cls = getattr(transformers, "AutoModelForCausalLM", None) or getattr(
        transformers, "AutoModel", None
    )
    if auto_cls is None:
        raise DFlash2DrafterLoadError(
            f"Cannot load DFlash 2 drafter {resolved_id!r}: transformers AutoModel class unavailable."
        )

    load_kwargs: Dict[str, Any] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": bool(trust_remote_code),
    }
    if revision is not None:
        load_kwargs["revision"] = str(revision)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    elif torch.cuda.is_available():
        load_kwargs["torch_dtype"] = torch.bfloat16

    try:
        drafter_mod = auto_cls.from_pretrained(resolved_id, **load_kwargs)
    except Exception as exc:
        hint = (
            "Weights are not cached locally (local_files_only=True). "
            "Pre-stage the Apache-2.0 checkpoint or pass local_files_only=False on an authorized GPU host."
            if local_files_only
            else f"Failed to load checkpoint {resolved_id!r}."
        )
        raise DFlash2DrafterLoadError(
            f"Unable to load DFlash 2 drafter {resolved_id!r}: {hint} (cause: {exc})"
        ) from exc

    drafter_mod.eval()
    if device is not None:
        drafter_mod = drafter_mod.to(device)
    eff_cfg = config if config is not None else DFlash2Config(model_id=resolved_id)
    mask_id = int(getattr(getattr(drafter_mod, "config", None), "mask_token_id", 0) or 0)
    return DFlash2HFBlockDrafter(
        drafter_model=drafter_mod,
        config=eff_cfg,
        device=device,
        mask_token_id=mask_id,
    )


# ---------------------------------------------------------------------------
# Speculative Decoding Result & Exact Hybrid Rollback Decoder
# ---------------------------------------------------------------------------


@dataclass
class DFlash2DecodeResult:
    """Output and honest ZDR-clean telemetry for one DFlash 2 speculative run."""

    generated_ids: List[int]
    stats: SpeculativeStats
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    decode_tokens_per_sec: float = 0.0
    nvme_reads_prefill: int = 0
    nvme_reads_decode: int = 0
    memory: Optional[Any] = None
    tombstoned_blocks_selected: int = 0
    final_delta_lengths: List[int] = field(default_factory=list)
    final_ssm_checkpoint: Optional[Any] = None
    used_fallback_replay_count: int = 0
    step_results: List[SpeculativeVerifyResult] = field(default_factory=list)

    def to_public_dict(self) -> Dict[str, Any]:
        """ZDR-clean telemetry summary (counts, timings, stats — zero raw tokens)."""
        return {
            "num_generated_tokens": len(self.generated_ids),
            "prefill_ms": round(float(self.prefill_ms), 4),
            "decode_ms": round(float(self.decode_ms), 4),
            "decode_tokens_per_sec": round(float(self.decode_tokens_per_sec), 3),
            "nvme_reads_prefill": int(self.nvme_reads_prefill),
            "nvme_reads_decode": int(self.nvme_reads_decode),
            "tombstoned_blocks_selected": int(self.tombstoned_blocks_selected),
            "final_delta_lengths": list(self.final_delta_lengths),
            "used_fallback_replay_count": int(self.used_fallback_replay_count),
            "stats": self.stats.to_dict(),
        }


def _slice_linear_call_inputs(
    args: Tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    block_len: int,
    kept_len: int,
    old_cache: Any,
    new_cache: Any,
    torch_mod: Any,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """Slice captured linear-layer inputs to accepted prefix `[:kept_len]` and swap in `new_cache`."""
    tensor_cls = torch_mod.Tensor

    def _transform_arg(val: Any, key: Optional[str] = None) -> Any:
        if old_cache is not None and val is old_cache:
            return new_cache
        if key in ("past_key_values", "cache_params", "cache") and val is not None:
            return new_cache
        if isinstance(val, tensor_cls):
            if key == "cache_position" and val.ndim == 1 and int(val.shape[0]) == block_len:
                return val[:kept_len].contiguous()
            if key == "attention_mask":
                if val.ndim == 2 and int(val.shape[1]) == block_len:
                    return val[:, :kept_len].contiguous()
                if val.ndim == 4 and int(val.shape[2]) == block_len and int(val.shape[3]) == block_len:
                    return val[:, :, :kept_len, :kept_len].contiguous()
                return val
            if val.ndim == 3 and int(val.shape[1]) == block_len:
                return val[:, :kept_len, :].contiguous()
            if val.ndim == 2 and int(val.shape[1]) == block_len and key in ("position_ids",):
                return val[:, :kept_len].contiguous()
        return val

    new_args = tuple(_transform_arg(a) for a in args)
    new_kwargs = {k: _transform_arg(v, key=k) for k, v in kwargs.items()}
    return new_args, new_kwargs


class DFlash2SpeculativeDecoder:
    """Exact Hybrid DeltaNet SSM + `QueryDeltaCache` DFlash 2 speculative decoder.

    Operates seamlessly in TWO modes:
      1. **Pure-stdlib dry-run/simulation mode** (`decode_dry_run`): zero
         PyTorch required; accepts abstract ``step_fn``, ``snapshot_state_fn``,
         and ``restore_state_fn`` callbacks to verify greedy block parity,
         partial/full/zero acceptance, rollback accounting, and ZDR telemetry.
      2. **Live PyTorch/CUDA `Qwen4HKVCudaEngine` mode** (`verify_block_torch`,
         `generate_torch`): snapshots `QueryDeltaCache.delta_k/v` lengths AND
         linear Gated DeltaNet `ssm_before`, executes ONE batched `block_size`
         verification pass (preserving `-inf` tombstone masking and
         `AsyncLookaheadPrefetcher`), cleanly slices rejected full-attention KV,
         and restores + replays linear DeltaNet SSM over ONLY the accepted
         prefix (`[anchor] + draft[:m]`) for 100% bit-exact parity.
    """

    def __init__(
        self,
        config: Optional[DFlash2Config] = None,
        drafter: Optional[DFlash2DraftAdapter] = None,
        *,
        engine: Optional[Any] = None,
        model: Optional[Any] = None,
    ) -> None:
        self.config: DFlash2Config = config if config is not None else DFlash2Config()
        if not isinstance(self.config, DFlash2Config):
            raise TypeError(f"config must be a DFlash2Config, got {type(self.config).__name__}")
        self.drafter: Optional[DFlash2DraftAdapter] = drafter
        self.engine = engine
        self.model = model

    def _resolve_drafter(self, drafter: Optional[DFlash2DraftAdapter]) -> DFlash2DraftAdapter:
        eff = drafter if drafter is not None else self.drafter
        if eff is None:
            raise ValueError(
                "A DFlash2DraftAdapter instance must be provided at construction or call time."
            )
        return eff

    # ------------------------------------------------------------------
    # Mode 1: Pure-Stdlib Simulation / Dry-Run Execution (Zero Torch!)
    # ------------------------------------------------------------------

    def decode_dry_run(
        self,
        *,
        initial_anchor_token: int,
        max_new_tokens: int,
        step_fn: Callable[[Tuple[int, ...]], Sequence[int]],
        snapshot_state_fn: Callable[[], Any],
        restore_state_fn: Callable[[Any, Tuple[int, ...], SpeculativeVerifyResult], None],
        drafter: Optional[DFlash2DraftAdapter] = None,
        eos_token_id: Optional[int] = None,
        single_token_step_fn: Optional[Callable[[int], int]] = None,
    ) -> DFlash2DecodeResult:
        """Pure-stdlib speculative decode loop with exact state snapshot & rollback.

        Matches ``Qwen4HKVCudaEngine.generate()`` semantics:
          - Starts with ``generated = [initial_anchor_token]`` (emitted by prefill).
          - Runs speculative verification steps until ``len(generated) == max_new_tokens``
            or ``eos_token_id`` is emitted.
          - When ``remaining == 1``, executes a single 1-token step so final KV/SSM
            state matches sequential decoding with zero overshoot.
        """
        eff_drafter = self._resolve_drafter(drafter)
        eff_drafter.reset()
        anchor0 = _require_token_id(initial_anchor_token, "initial_anchor_token")
        n_max = _require_int(max_new_tokens, "max_new_tokens", min_val=0)
        eff_eos = _require_token_id(eos_token_id, "eos_token_id") if eos_token_id is not None else None

        stats = SpeculativeStats()
        step_results: List[SpeculativeVerifyResult] = []
        if n_max == 0:
            return DFlash2DecodeResult(generated_ids=[], stats=stats, step_results=step_results)

        generated: List[int] = [anchor0]
        if eff_eos is not None and anchor0 == eff_eos:
            return DFlash2DecodeResult(generated_ids=generated, stats=stats, step_results=step_results)

        t0 = time.perf_counter()
        step_idx = 0
        while len(generated) < n_max:
            if self.config.max_rejected_retry_guard and step_idx >= n_max:
                raise RuntimeError(
                    f"Speculative retry guard tripped: step_idx={step_idx} >= max_new_tokens={n_max}"
                )
            remaining = n_max - len(generated)
            anchor = generated[-1]

            if remaining == 1:
                if single_token_step_fn is not None:
                    nxt = _require_token_id(single_token_step_fn(anchor), "single_token_step_fn")
                else:
                    out_seq = tuple(step_fn((anchor,)))
                    if len(out_seq) != 1:
                        raise ValueError(
                            f"step_fn((anchor,)) must return 1 prediction, got {len(out_seq)}"
                        )
                    nxt = _require_token_id(out_seq[0], "step_fn_single_out")
                generated.append(nxt)
                stats.record_tail_single_step()
                step_idx += 1
                break

            k_step = min(self.config.num_speculative_tokens, remaining - 1)
            draft_tokens = tuple(
                eff_drafter.propose_block(
                    anchor,
                    k_step,
                    aux_hidden_states=None,
                    prefix_tokens=generated,
                    step_index=step_idx,
                )
            )
            if len(draft_tokens) != k_step:
                raise ValueError(
                    f"Drafter proposed {len(draft_tokens)} tokens, expected {k_step}"
                )

            block_tokens = (anchor,) + draft_tokens
            snap = snapshot_state_fn()
            target_argmax = tuple(step_fn(block_tokens))
            vres = verify_speculative_block_greedy(anchor, draft_tokens, target_argmax)

            # Check early EOS inside emitted_tokens so we NEVER commit tokens past EOS.
            hit_eos = False
            effective_accepted = vres.accepted_draft_count
            emitted_kept = vres.emitted_tokens
            needs_rollback = vres.needs_ssm_rollback
            rollback_delta = vres.rollback_delta_tokens

            if eff_eos is not None:
                for idx_e, tok_e in enumerate(vres.emitted_tokens):
                    if tok_e == eff_eos:
                        hit_eos = True
                        emitted_kept = vres.emitted_tokens[: idx_e + 1]
                        if idx_e < len(vres.emitted_tokens) - 1:
                            effective_accepted = idx_e
                            needs_rollback = True
                            rollback_delta = k_step - effective_accepted
                        break

            kept_input_tokens = block_tokens[: 1 + effective_accepted]
            did_ssm_rollback = needs_rollback and self.config.exact_ssm_rollback
            if did_ssm_rollback:
                restore_state_fn(snap, kept_input_tokens, vres)

            stats.record(
                vres,
                emitted_kept=len(emitted_kept),
                accepted_kept=effective_accepted,
                rolled_back=did_ssm_rollback,
                rollback_delta_tokens=(rollback_delta if did_ssm_rollback else 0),
            )
            step_results.append(vres)
            generated.extend(emitted_kept)
            step_idx += 1

            if hit_eos:
                break

        decode_ms = (time.perf_counter() - t0) * 1000.0
        toks_decoded = max(0, len(generated) - 1)
        tok_per_s = (toks_decoded / (decode_ms / 1000.0)) if (toks_decoded > 0 and decode_ms > 0.0) else 0.0
        return DFlash2DecodeResult(
            generated_ids=generated,
            stats=stats,
            decode_ms=round(decode_ms, 4),
            decode_tokens_per_sec=round(tok_per_s, 3),
            step_results=step_results,
        )

    # ------------------------------------------------------------------
    # Mode 2: Live PyTorch/CUDA Qwen4HKVCudaEngine + Exact SSM Rollback
    # ------------------------------------------------------------------

    @staticmethod
    def _slice_query_delta_kv(
        query_cache: Any,
        target_lens: Sequence[int],
    ) -> None:
        """Cleanly slice `QueryDeltaCache.delta_k`/`delta_v` to exact accepted lengths."""
        for dense_li, target_len in enumerate(target_lens):
            dk = query_cache.delta_k[dense_li]
            dv = query_cache.delta_v[dense_li]
            if dk is None or dv is None:
                continue
            cur_len = int(dk.shape[2])
            if target_len <= 0:
                query_cache.delta_k[dense_li] = None
                query_cache.delta_v[dense_li] = None
            elif target_len < cur_len:
                query_cache.delta_k[dense_li] = dk[:, :, :target_len, :].contiguous()
                query_cache.delta_v[dense_li] = dv[:, :, :target_len, :].contiguous()

    def verify_block_torch(
        self,
        *,
        engine: Any,
        model: Any,
        query_cache: Any,
        anchor_token: int,
        draft_tokens: Sequence[int],
        tap_bank: Optional[HiddenStateTapBank] = None,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[SpeculativeVerifyResult, Tuple[int, ...], int, bool, bool]:
        """Run ONE batched speculative verification pass with exact KV + DeltaNet SSM rollback.

        Returns:
            ``(verify_result, emitted_kept, effective_accepted, hit_eos, used_fallback_replay)``
        """
        torch = importlib.import_module("torch")
        qwen4_mod = importlib.import_module(".qwen4_hkv_cuda", __package__)
        _ActiveRunContext = qwen4_mod._ActiveRunContext
        _clone_ssm_cache_obj = qwen4_mod._clone_ssm_cache_obj
        locate_decoder_layers = qwen4_mod.locate_decoder_layers

        engine.attach_hooks(model)
        anchor = _require_token_id(anchor_token, "anchor_token")
        drafts = tuple(_require_token_id(t, f"draft_tokens[{i}]") for i, t in enumerate(draft_tokens))
        k_spec = len(drafts)
        if k_spec <= 0:
            raise ValueError("draft_tokens must contain at least 1 speculative token")
        block_tokens = (anchor,) + drafts
        block_len = len(block_tokens)

        # 1. Snapshot QueryDeltaCache full-attention delta lengths AND linear DeltaNet SSM state.
        delta_lens_before: List[int] = [
            int(dk.shape[2]) if dk is not None else 0 for dk in query_cache.delta_k
        ]
        ssm_before = _clone_ssm_cache_obj(query_cache.ssm_cache, device=query_cache.device)
        pos_offset_before = int(query_cache.current_pos_offset)
        query_seen_before = int(query_cache.query_seen_tokens)
        decode_step_before = int(query_cache.decode_step)

        # Register lightweight pre-hooks on linear-attention sublayers to capture their
        # causal block inputs `(args, kwargs)` so rejected tokens can be rolled back by
        # replaying ONLY the linear layers over `[:, :m+1, :]` (zero MLP/MoE/full-attn recompute!).
        decoder_layers = locate_decoder_layers(model)
        linear_layer_set = set(int(i) for i in query_cache.linear_layer_indices)
        captured_linear_calls: List[Tuple[int, Any, Tuple[Any, ...], Dict[str, Any]]] = []
        linear_hook_handles: List[Any] = []

        def _make_lin_pre_hook(li: int, lin_mod: Any) -> Callable[..., None]:
            def _pre(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                captured_linear_calls.append((li, lin_mod, args, dict(kwargs)))

            return _pre

        for li, layer in enumerate(decoder_layers):
            if linear_layer_set and li not in linear_layer_set:
                continue
            lin_mod = getattr(layer, "linear_attn", None)
            if lin_mod is not None:
                try:
                    h = lin_mod.register_forward_pre_hook(
                        _make_lin_pre_hook(li, lin_mod), with_kwargs=True
                    )
                    linear_hook_handles.append(h)
                except TypeError:
                    # Fallback for older PyTorch without with_kwargs=True
                    def _make_legacy_pre(layer_i: int, lm: Any) -> Callable[..., None]:
                        def _legacy_pre(_mod: Any, args: Tuple[Any, ...]) -> None:
                            captured_linear_calls.append((layer_i, lm, args, {}))

                        return _legacy_pre

                    h = lin_mod.register_forward_pre_hook(_make_legacy_pre(li, lin_mod))
                    linear_hook_handles.append(h)

        block_t = torch.tensor([list(block_tokens)], dtype=torch.long, device=query_cache.device)
        query_cache.phase = "decode"
        query_cache._current_step_refreshes = 0
        ctx = _ActiveRunContext(
            phase="decode",
            pos_offset=pos_offset_before,
            query_cache=query_cache,
        )

        # 2. Execute ONE batched `block_size` verification forward pass (1 MoE weight read
        #    + at most 1 NVMe L4 working-set fetch, preserving `-inf` tombstone masking!).
        try:
            if tap_bank is not None:
                tap_bank.clear()
            with torch.no_grad():
                with engine._run_context(ctx):
                    if query_cache.device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, next_ssm = engine._model_step(
                                model,
                                block_t,
                                past_key_values=query_cache.ssm_cache,
                                pos_offset=pos_offset_before,
                            )
                    else:
                        logits, next_ssm = engine._model_step(
                            model,
                            block_t,
                            past_key_values=query_cache.ssm_cache,
                            pos_offset=pos_offset_before,
                        )
        finally:
            for h in linear_hook_handles:
                try:
                    h.remove()
                except Exception:
                    pass
            if engine.prefetcher is not None and not engine.prefetcher.closed:
                engine.prefetcher.cancel_inflight(
                    partition_id=query_cache.reader.partition_id,
                    request_id=str(id(query_cache)),
                )

        query_cache.decode_refreshes_per_step.append(query_cache._current_step_refreshes)
        query_cache.ssm_cache = next_ssm

        # 3. Exact lossless greedy verification over all `block_len` positions.
        target_argmax = tuple(int(x) for x in logits[0, :, :].float().argmax(dim=-1).tolist())
        vres = verify_speculative_block_greedy(anchor, drafts, target_argmax)

        hit_eos = False
        effective_accepted = vres.accepted_draft_count
        emitted_kept = vres.emitted_tokens
        needs_rollback = vres.needs_ssm_rollback

        if eos_token_id is not None:
            eff_eos = int(eos_token_id)
            for idx_e, tok_e in enumerate(vres.emitted_tokens):
                if tok_e == eff_eos:
                    hit_eos = True
                    emitted_kept = vres.emitted_tokens[: idx_e + 1]
                    if idx_e < len(vres.emitted_tokens) - 1:
                        effective_accepted = idx_e
                        needs_rollback = True
                    break

        kept_block_len = 1 + effective_accepted
        used_fallback_replay = False

        # 4. Exact Rollback on Rejection:
        #    (a) Slice full-attention delta_k/delta_v back to delta_len_before + m + 1.
        #    (b) Restore linear DeltaNet SSM from ssm_before and replay ONLY the m + 1
        #        accepted tokens cleanly through linear layers (with fail-closed fallback).
        if needs_rollback:
            target_delta_lens = [d0 + kept_block_len for d0 in delta_lens_before]
            self._slice_query_delta_kv(query_cache, target_delta_lens)

            if self.config.exact_ssm_rollback and query_cache.linear_layer_indices:
                replayed_ok = False
                if captured_linear_calls and ssm_before is not None:
                    restored_ssm = _clone_ssm_cache_obj(ssm_before, device=query_cache.device)
                    try:
                        with torch.no_grad():
                            for _li, lin_mod, call_args, call_kwargs in captured_linear_calls:
                                s_args, s_kwargs = _slice_linear_call_inputs(
                                    call_args,
                                    call_kwargs,
                                    block_len=block_len,
                                    kept_len=kept_block_len,
                                    old_cache=next_ssm,
                                    new_cache=restored_ssm,
                                    torch_mod=torch,
                                )
                                if query_cache.device.type == "cuda":
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                        lin_mod(*s_args, **s_kwargs)
                                else:
                                    lin_mod(*s_args, **s_kwargs)
                        if hasattr(restored_ssm, "seen_tokens"):
                            restored_ssm.seen_tokens = pos_offset_before + kept_block_len
                        query_cache.ssm_cache = restored_ssm
                        replayed_ok = True
                    except Exception:
                        replayed_ok = False

                if not replayed_ok:
                    # Fail-closed exact fallback: restore BOTH delta_k/v and ssm_before,
                    # temporarily freeze working-set refresh, and replay ONLY accepted tokens.
                    used_fallback_replay = True
                    self._slice_query_delta_kv(query_cache, delta_lens_before)
                    query_cache.ssm_cache = _clone_ssm_cache_obj(ssm_before, device=query_cache.device)
                    accepted_t = torch.tensor(
                        [list(block_tokens[:kept_block_len])],
                        dtype=torch.long,
                        device=query_cache.device,
                    )
                    saved_interval = query_cache.decode_refresh_interval
                    saved_dec_age = list(query_cache.dec_age)
                    saved_seeded = list(query_cache.has_seeded_dec)
                    saved_decode_step = int(query_cache.decode_step)
                    query_cache.decode_refresh_interval = 10**9
                    query_cache.decode_step = 1
                    query_cache.dec_age = [0] * query_cache.num_full_attn_layers
                    query_cache.has_seeded_dec = [True] * query_cache.num_full_attn_layers
                    replay_ctx = _ActiveRunContext(
                        phase="decode",
                        pos_offset=pos_offset_before,
                        query_cache=query_cache,
                    )
                    try:
                        with torch.no_grad():
                            with engine._run_context(replay_ctx):
                                if query_cache.device.type == "cuda":
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                        _, replayed_ssm = engine._model_step(
                                            model,
                                            accepted_t,
                                            past_key_values=query_cache.ssm_cache,
                                            pos_offset=pos_offset_before,
                                        )
                                else:
                                    _, replayed_ssm = engine._model_step(
                                        model,
                                        accepted_t,
                                        past_key_values=query_cache.ssm_cache,
                                        pos_offset=pos_offset_before,
                                    )
                        query_cache.ssm_cache = replayed_ssm
                    finally:
                        query_cache.decode_refresh_interval = saved_interval
                        query_cache.decode_step = saved_decode_step
                        query_cache.dec_age = saved_dec_age
                        query_cache.has_seeded_dec = saved_seeded

        # 5. Advance QueryDeltaCache counters by the EXACT accepted token count (`kept_block_len`).
        query_cache.query_seen_tokens = query_seen_before + kept_block_len
        query_cache.decode_step = decode_step_before + kept_block_len
        if query_cache.reader.total_blocks > 0 and kept_block_len > 1:
            # `_full_attn_forward` incremented `dec_age` by 1 during the batched pass;
            # add the remaining `kept_block_len - 1` accepted tokens cleanly.
            for dense_li in range(query_cache.num_full_attn_layers):
                query_cache.dec_age[dense_li] += kept_block_len - 1

        return vres, emitted_kept, effective_accepted, hit_eos, used_fallback_replay

    def generate_torch(
        self,
        *,
        handle_or_reader: Any,
        query_ids: Any,
        max_new_tokens: int = 32,
        engine: Optional[Any] = None,
        model: Optional[Any] = None,
        drafter: Optional[DFlash2DraftAdapter] = None,
        eos_token_id: Optional[int] = None,
        decode_refresh_interval: Optional[int] = None,
        device: Optional[Any] = None,
        load_hot_pins: bool = True,
        stagger_decode_refresh: Optional[bool] = None,
        capture_final_state: bool = False,
    ) -> DFlash2DecodeResult:
        """End-to-end timed `query_prefill` + DFlash 2 speculative decode on `Qwen4HKVCudaEngine`."""
        torch = importlib.import_module("torch")
        qwen4_mod = importlib.import_module(".qwen4_hkv_cuda", __package__)
        _infer_model_device = qwen4_mod._infer_model_device
        _sync_cuda_if_needed = qwen4_mod._sync_cuda_if_needed
        extract_ssm_checkpoint = qwen4_mod.extract_ssm_checkpoint

        eff_engine = engine if engine is not None else self.engine
        eff_model = model if model is not None else self.model
        if eff_engine is None or eff_model is None:
            raise ValueError("Both `engine` and `model` are required for generate_torch().")
        eff_drafter = self._resolve_drafter(drafter)
        eff_drafter.reset()

        n_max = _require_int(max_new_tokens, "max_new_tokens", min_val=0)
        dev = device if device is not None else _infer_model_device(eff_model)
        eff_refresh = (
            eff_engine.config.decode_refresh_interval
            if decode_refresh_interval is None
            else max(1, int(decode_refresh_interval))
        )

        stats = SpeculativeStats()
        step_results: List[SpeculativeVerifyResult] = []
        used_fallback_count = 0
        final_delta_lengths: List[int] = []
        final_ssm_ckpt: Optional[Any] = None

        tap_bank = HiddenStateTapBank(self.config.target_layer_ids)

        with eff_engine.open_query_session(
            eff_model,
            handle_or_reader,
            device=dev,
            decode_refresh_interval=eff_refresh,
            load_hot_pins=load_hot_pins,
            stagger_decode_refresh=stagger_decode_refresh,
        ) as qc:
            with tap_bank.attached(eff_model):
                qc.reset_io_telemetry()
                _sync_cuda_if_needed(dev)
                t_pf0 = time.perf_counter()
                pf_logits = eff_engine.query_prefill(eff_model, qc, query_ids)
                _sync_cuda_if_needed(dev)
                prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
                nvme_reads_prefill = qc.reader.telemetry_snapshot().nvme_reads_count
                last_aux_hidden = tap_bank.captured

                if n_max == 0:
                    mem = qc.memory_breakdown()
                    return DFlash2DecodeResult(
                        generated_ids=[],
                        stats=stats,
                        prefill_ms=round(prefill_ms, 4),
                        nvme_reads_prefill=nvme_reads_prefill,
                        memory=mem,
                    )

                first_tok = int(pf_logits[0, -1, :].detach().float().argmax().item())
                generated: List[int] = [first_tok]

                _sync_cuda_if_needed(dev)
                t_dec0 = time.perf_counter()
                step_idx = 0
                if eos_token_id is None or first_tok != int(eos_token_id):
                    while len(generated) < n_max:
                        if self.config.max_rejected_retry_guard and step_idx >= n_max:
                            raise RuntimeError(
                                f"Speculative retry guard tripped: step_idx={step_idx} >= {n_max}"
                            )
                        remaining = n_max - len(generated)
                        anchor = generated[-1]

                        if remaining == 1:
                            step_logits = eff_engine.decode_step(eff_model, qc, anchor)
                            next_tok = int(step_logits[0, -1, :].float().argmax().item())
                            generated.append(next_tok)
                            stats.record_tail_single_step()
                            step_idx += 1
                            break

                        k_step = min(self.config.num_speculative_tokens, remaining - 1)
                        draft_tokens = tuple(
                            eff_drafter.propose_block(
                                anchor,
                                k_step,
                                aux_hidden_states=last_aux_hidden,
                                prefix_tokens=generated,
                                step_index=step_idx,
                            )
                        )
                        if len(draft_tokens) != k_step:
                            raise ValueError(
                                f"Drafter proposed {len(draft_tokens)} tokens, expected {k_step}"
                            )

                        vres, emitted_kept, eff_acc, hit_eos, used_fb = self.verify_block_torch(
                            engine=eff_engine,
                            model=eff_model,
                            query_cache=qc,
                            anchor_token=anchor,
                            draft_tokens=draft_tokens,
                            tap_bank=tap_bank,
                            eos_token_id=eos_token_id,
                        )
                        if used_fb:
                            used_fallback_count += 1

                        kept_block_len = 1 + eff_acc
                        last_aux_hidden = tap_bank.slice_captured(kept_block_len)
                        needs_rb = eff_acc < k_step
                        did_ssm_rb = needs_rb and self.config.exact_ssm_rollback
                        stats.record(
                            vres,
                            emitted_kept=len(emitted_kept),
                            accepted_kept=eff_acc,
                            rolled_back=did_ssm_rb,
                            rollback_delta_tokens=((k_step - eff_acc) if did_ssm_rb else 0),
                        )
                        step_results.append(vres)
                        generated.extend(emitted_kept)
                        step_idx += 1

                        if hit_eos:
                            break

                _sync_cuda_if_needed(dev)
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0

                tombstoned = qc.reader.manifest.tombstoned_blocks
                tombstoned_selected = sum(
                    1
                    for blks in qc.last_selected_blocks.values()
                    for b in blks
                    if b in tombstoned
                )
                final_delta_lengths = [
                    int(dk.shape[2]) if dk is not None else 0 for dk in qc.delta_k
                ]
                if capture_final_state:
                    final_ssm_ckpt = extract_ssm_checkpoint(
                        qc.ssm_cache,
                        qc.linear_layer_indices,
                        seen_tokens=qc.current_pos_offset,
                    )

                mem = qc.memory_breakdown()
                nvme_reads_decode = max(0, mem.nvme_reads_count - nvme_reads_prefill)
                toks_decoded = max(0, len(generated) - 1)
                tok_per_s = (
                    (toks_decoded / (decode_ms / 1000.0))
                    if (toks_decoded > 0 and decode_ms > 0.0)
                    else 0.0
                )
                return DFlash2DecodeResult(
                    generated_ids=generated,
                    stats=stats,
                    prefill_ms=round(prefill_ms, 4),
                    decode_ms=round(decode_ms, 4),
                    decode_tokens_per_sec=round(tok_per_s, 3),
                    nvme_reads_prefill=nvme_reads_prefill,
                    nvme_reads_decode=nvme_reads_decode,
                    memory=mem,
                    tombstoned_blocks_selected=tombstoned_selected,
                    final_delta_lengths=final_delta_lengths,
                    final_ssm_checkpoint=final_ssm_ckpt,
                    used_fallback_replay_count=used_fallback_count,
                    step_results=step_results,
                )


__all__ = [
    "DFLASH2_DEFAULT_MODEL_ID",
    "DFLASH2_ALT_MODEL_ID",
    "DFLASH2_QWEN4_TARGET_LAYERS",
    "DFLASH2_DEFAULT_BLOCK_SIZE",
    "VALID_DRAFT_SAMPLE_METHODS",
    "DFlash2Config",
    "SpeculativeVerifyResult",
    "SpeculativeStats",
    "DFlash2DecodeResult",
    "DFlash2DraftAdapter",
    "ExactPrefixMockDrafter",
    "HiddenStateTapBank",
    "SimulatedHybridState",
    "DFlash2DrafterLoadError",
    "DFlash2HFBlockDrafter",
    "DFlash2SpeculativeDecoder",
    "verify_speculative_block_greedy",
    "build_vllm_dflash2_speculative_config",
    "build_bounded_dflash2_draft_overlay",
    "load_dflash2_drafter",
]
