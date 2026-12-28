# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions of the 4-token per-head symmetric int8 KV block quantization,
# dequantization layout, and fused Split-K INT8 GQA FlashDecode kernel design
# are adapted from HorizonKV (v0.4.1, MIT License):
#   Copyright (c) 2026 Ash Hart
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
"""Fused Triton int8 -> bf16 KV dequantizer & Split-K INT8 GQA FlashDecode kernel.

Operates on HorizonKV-L4's 4-token block layout:
  - Input K/V int8 blocks:  [N_blk, G, B, D] (int8)
  - Input K/V block scales: [N_blk, G, B]    (float16)
  - Output K/V tensors:     [1, G, N_blk * B, D] (bfloat16 / float16 / float32)

Provides two Triton GPU paths (each with exact PyTorch CPU/non-Triton fallbacks):
  1. `dequant_kv_blocks_triton`: single-kernel K+V int8 -> out_dtype dequant +
     transpose from `[N_blk, G, B, D]` into `[1, G, N_blk * B, D]`.
  2. `flash_decode_int8_gqa_triton` / `flash_decode_int8_gqa`: fused 2-stage
     Split-K INT8 GQA FlashDecode attention (Stage 1 dequantizes K/V directly in
     SRAM/registers with online FlashAttention-2 fp32 softmax and `-inf`
     tombstone block masking, avoiding the 2nd HBM KV round-trip; Stage 2
     performs exact log-sum-exp reduction across splits).

Pure-stdlib importable: `compute_splitk_partitions` and module constants import
cleanly without `torch` or `triton` installed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    import torch

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - pure-stdlib environments without torch
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = bool(TORCH_AVAILABLE)
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


# Minimum positive scale floor safely representable in IEEE-754 float16
# (above smallest fp16 subnormal 5.96e-8) to prevent divide-by-zero on zero rows.
_FP16_SCALE_FLOOR: float = 1e-6
_DEFAULT_OUT_DTYPE: Any = torch.bfloat16 if TORCH_AVAILABLE else None


def _require_torch(func_name: str) -> Any:
    if not TORCH_AVAILABLE or torch is None:
        raise RuntimeError(f"PyTorch is required to call {func_name}()")
    return torch


def compute_splitk_partitions(
    num_blocks: int,
    block_size: int = 4,
    max_splits: int = 8,
    min_blocks_per_split: int = 4,
) -> int:
    """Deterministic pure-stdlib Split-K partition count for INT8 GQA FlashDecode.

    Guarantees:
      - Returns an ``int`` in ``[1, max_splits]``.
      - Returns ``1`` when ``num_blocks < min_blocks_per_split`` (including 0).
      - Every split covers at least ``min_blocks_per_split`` blocks whenever
        ``num_blocks >= min_blocks_per_split`` (each split handles
        ``floor(num_blocks / splits)`` or ``ceil(num_blocks / splits)`` blocks
        of ``block_size`` tokens).
    """
    for arg_name, arg_val in (
        ("num_blocks", num_blocks),
        ("block_size", block_size),
        ("max_splits", max_splits),
        ("min_blocks_per_split", min_blocks_per_split),
    ):
        if isinstance(arg_val, bool) or not isinstance(arg_val, int):
            raise TypeError(f"{arg_name} must be an int, got {type(arg_val).__name__}")

    if num_blocks < 0:
        raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
    if block_size <= 0:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if max_splits <= 0:
        raise ValueError(f"max_splits must be >= 1, got {max_splits}")
    if min_blocks_per_split <= 0:
        raise ValueError(
            f"min_blocks_per_split must be >= 1, got {min_blocks_per_split}"
        )

    if num_blocks < min_blocks_per_split:
        return 1
    return min(max_splits, max(1, num_blocks // min_blocks_per_split))


if TRITON_AVAILABLE:

    @triton.jit
    def _dequant_kv_blocks_triton_kernel(
        k_i8_ptr,
        v_i8_ptr,
        k_scales_ptr,
        v_scales_ptr,
        k_out_ptr,
        v_out_ptr,
        N_blk,
        G: tl.constexpr,
        B: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused K+V int8 -> out_dtype dequantization and layout transpose.

        Each program handles one `(blk, g, b)` vector of length `D`:
          - Input row index  in `[N_blk, G, B, D]`     is `pid = (blk * G + g) * B + b`
          - Output row index in `[1, G, N_blk * B, D]` is `g * (N_blk * B) + blk * B + b`
        """
        pid = tl.program_id(0).to(tl.int64)
        b = pid % B
        tmp = pid // B
        g = tmp % G
        blk = tmp // G

        out_row = (g * B) * N_blk + blk * B + b

        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs_d < D

        in_base = pid * D + offs_d
        out_base = out_row * D + offs_d

        k_scale = tl.load(k_scales_ptr + pid).to(tl.float32)
        v_scale = tl.load(v_scales_ptr + pid).to(tl.float32)

        k_q = tl.load(k_i8_ptr + in_base, mask=mask, other=0).to(tl.float32)
        v_q = tl.load(v_i8_ptr + in_base, mask=mask, other=0).to(tl.float32)

        tl.store(
            k_out_ptr + out_base,
            (k_q * k_scale).to(k_out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            v_out_ptr + out_base,
            (v_q * v_scale).to(v_out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _flash_decode_int8_gqa_stage1_kernel(
        q_ptr,
        k_i8_ptr,
        v_i8_ptr,
        k_scales_ptr,
        v_scales_ptr,
        block_mask_ptr,
        partial_m_ptr,
        partial_l_ptr,
        partial_acc_ptr,
        scale,
        N_blk,
        num_splits,
        G: tl.constexpr,
        GQA_GROUP_SIZE: tl.constexpr,
        B: tl.constexpr,
        D: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Stage 1 of fused Split-K INT8 GQA FlashDecode.

        Grid: `(H_q, num_splits)`. Each program owns one `(head_idx, split_idx)`
        over a contiguous slice `[blk_start, blk_end)` of int8 KV blocks,
        dequantizing `k_i8 * k_scales` and `v_i8 * v_scales` directly in
        SRAM/registers with online FlashAttention-2 fp32 accumulation `(m_i, l_i, acc_i)`
        and `-inf` masking for tombstoned blocks before softmax.
        """
        head_idx = tl.program_id(0).to(tl.int64)
        split_idx = tl.program_id(1).to(tl.int64)
        kv_head = head_idx // GQA_GROUP_SIZE

        zero64 = head_idx * 0
        n_blk_i64 = zero64 + N_blk
        n_splits_i64 = zero64 + num_splits
        blk_start = (split_idx * n_blk_i64) // n_splits_i64
        blk_end = ((split_idx + 1) * n_blk_i64) // n_splits_i64

        offs_b = tl.arange(0, BLOCK_B).to(tl.int64)
        mask_b = offs_b < B
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D

        q_vec = tl.load(q_ptr + head_idx * D + offs_d, mask=mask_d, other=0.0).to(
            tl.float32
        )

        m_i = tl.full([1], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([1], dtype=tl.float32)
        acc_i = tl.zeros([BLOCK_D], dtype=tl.float32)

        for blk in range(blk_start, blk_end):
            blk64 = zero64 + blk
            if HAS_MASK:
                blk_valid = tl.load(block_mask_ptr + blk64) != 0
                mask_b_eff = mask_b & blk_valid
            else:
                mask_b_eff = mask_b

            mask_bd_eff = mask_b_eff[:, None] & mask_d[None, :]
            row_idx = (blk64 * G + kv_head) * B + offs_b
            elem_off = row_idx[:, None] * D + offs_d[None, :]

            k_s = tl.load(k_scales_ptr + row_idx, mask=mask_b_eff, other=0.0).to(
                tl.float32
            )
            k_q = tl.load(k_i8_ptr + elem_off, mask=mask_bd_eff, other=0).to(tl.float32)
            k_f = k_q * k_s[:, None]

            dots = tl.sum(k_f * q_vec[None, :], axis=1) * scale
            scores = tl.where(mask_b_eff, dots, -float("inf"))

            block_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, block_max)
            safe_m_new = tl.where(m_new > -float("inf"), m_new, 0.0)
            alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m_new), 0.0)
            p = tl.where(mask_b_eff, tl.exp(scores - safe_m_new), 0.0)

            v_s = tl.load(v_scales_ptr + row_idx, mask=mask_b_eff, other=0.0).to(
                tl.float32
            )
            v_q = tl.load(v_i8_ptr + elem_off, mask=mask_bd_eff, other=0).to(tl.float32)
            v_f = v_q * v_s[:, None]

            acc_i = acc_i * alpha + tl.sum(p[:, None] * v_f, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        out_scalar_off = head_idx * n_splits_i64 + split_idx
        offs_1 = tl.arange(0, 1).to(tl.int64)
        tl.store(partial_m_ptr + out_scalar_off + offs_1, m_i)
        tl.store(partial_l_ptr + out_scalar_off + offs_1, l_i)
        tl.store(partial_acc_ptr + out_scalar_off * D + offs_d, acc_i, mask=mask_d)

    @triton.jit
    def _flash_decode_int8_gqa_stage2_kernel(
        partial_m_ptr,
        partial_l_ptr,
        partial_acc_ptr,
        out_ptr,
        num_splits,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Stage 2 of fused Split-K INT8 GQA FlashDecode.

        Grid: `(H_q,)`. Performs exact float32 log-sum-exp reduction across all
        Split-K partitions, returning finite `0.0` (never NaN) if all blocks are
        tombstoned/masked.
        """
        head_idx = tl.program_id(0).to(tl.int64)
        n_splits_i64 = (head_idx * 0) + num_splits

        offs_s = tl.arange(0, BLOCK_S).to(tl.int64)
        mask_s = offs_s < n_splits_i64
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D

        scalar_base = head_idx * n_splits_i64 + offs_s
        m_s = tl.load(
            partial_m_ptr + scalar_base, mask=mask_s, other=-float("inf")
        ).to(tl.float32)
        l_s = tl.load(partial_l_ptr + scalar_base, mask=mask_s, other=0.0).to(
            tl.float32
        )

        m_global = tl.max(m_s, axis=0)
        safe_m_global = tl.where(m_global > -float("inf"), m_global, 0.0)
        valid_s = mask_s & (m_s > -float("inf"))
        w_s = tl.where(valid_s, tl.exp(m_s - safe_m_global), 0.0)
        l_total = tl.sum(l_s * w_s, axis=0)

        acc_offs = (head_idx * n_splits_i64 + offs_s[:, None]) * D + offs_d[None, :]
        acc_mask = valid_s[:, None] & mask_d[None, :]
        acc_s = tl.load(partial_acc_ptr + acc_offs, mask=acc_mask, other=0.0).to(
            tl.float32
        )
        acc_total = tl.sum(acc_s * w_s[:, None], axis=0)

        safe_l = tl.where(l_total > 0.0, l_total, 1.0)
        out_d = tl.where(l_total > 0.0, acc_total / safe_l, 0.0)
        tl.store(
            out_ptr + head_idx * D + offs_d,
            out_d.to(out_ptr.dtype.element_ty),
            mask=mask_d,
        )


def _validate_kv_dequant_inputs(
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
) -> Tuple[int, int, int, int]:
    if k_i8.ndim != 4:
        raise ValueError(
            f"Expected k_i8 shape [N_blk, G, B, D], got {tuple(k_i8.shape)}"
        )
    if v_i8.shape != k_i8.shape:
        raise ValueError(
            f"v_i8 shape {tuple(v_i8.shape)} must match k_i8 shape {tuple(k_i8.shape)}"
        )
    expected_scale_shape = k_i8.shape[:3]
    if k_scales.shape != expected_scale_shape:
        raise ValueError(
            f"Expected k_scales shape {tuple(expected_scale_shape)}, got {tuple(k_scales.shape)}"
        )
    if v_scales.shape != expected_scale_shape:
        raise ValueError(
            f"Expected v_scales shape {tuple(expected_scale_shape)}, got {tuple(v_scales.shape)}"
        )
    n_blk, g, b, d = (int(x) for x in k_i8.shape)
    return n_blk, g, b, d


def dequant_kv_blocks_torch(
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    out_dtype: Any = _DEFAULT_OUT_DTYPE,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Exact PyTorch reference dequantizer: `[N_blk, G, B, D]` int8 -> `[1, G, N_blk*B, D]`."""
    t = _require_torch("dequant_kv_blocks_torch")
    if out_dtype is None:
        out_dtype = t.bfloat16
    n_blk, g, b, d = _validate_kv_dequant_inputs(k_i8, v_i8, k_scales, v_scales)
    if n_blk == 0:
        empty = t.empty((1, g, 0, d), dtype=out_dtype, device=k_i8.device)
        return empty, empty.clone()

    k_f = k_i8.to(t.float32) * k_scales.to(t.float32).unsqueeze(-1)
    v_f = v_i8.to(t.float32) * v_scales.to(t.float32).unsqueeze(-1)

    k_out = (
        k_f.permute(1, 0, 2, 3)
        .reshape(1, g, n_blk * b, d)
        .to(dtype=out_dtype)
        .contiguous()
    )
    v_out = (
        v_f.permute(1, 0, 2, 3)
        .reshape(1, g, n_blk * b, d)
        .to(dtype=out_dtype)
        .contiguous()
    )
    return k_out, v_out


def dequant_kv_blocks_triton(
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    out_dtype: Any = _DEFAULT_OUT_DTYPE,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Fused Triton GPU dequantizer with automatic exact PyTorch fallback on CPU.

    Args:
        k_i8: `[N_blk, G, B, D]` int8 key blocks.
        v_i8: `[N_blk, G, B, D]` int8 value blocks.
        k_scales: `[N_blk, G, B]` float16 (or float32) key scales.
        v_scales: `[N_blk, G, B]` float16 (or float32) value scales.
        out_dtype: Target floating dtype (default `torch.bfloat16`).

    Returns:
        `(k_out, v_out)`, each contiguous `[1, G, N_blk * B, D]` of `out_dtype`.
    """
    t = _require_torch("dequant_kv_blocks_triton")
    if out_dtype is None:
        out_dtype = t.bfloat16
    n_blk, g, b, d = _validate_kv_dequant_inputs(k_i8, v_i8, k_scales, v_scales)
    if n_blk == 0:
        empty = t.empty((1, g, 0, d), dtype=out_dtype, device=k_i8.device)
        return empty, empty.clone()

    if not (
        TRITON_AVAILABLE
        and k_i8.is_cuda
        and v_i8.is_cuda
        and k_scales.is_cuda
        and v_scales.is_cuda
        and d > 0
        and g > 0
        and b > 0
    ):
        return dequant_kv_blocks_torch(
            k_i8, v_i8, k_scales, v_scales, out_dtype=out_dtype
        )

    k_i8_c = k_i8.contiguous()
    v_i8_c = v_i8.contiguous()
    k_scales_c = k_scales.contiguous()
    v_scales_c = v_scales.contiguous()

    k_out = torch.empty((1, g, n_blk * b, d), dtype=out_dtype, device=k_i8.device)
    v_out = torch.empty((1, g, n_blk * b, d), dtype=out_dtype, device=v_i8.device)

    block_d = int(triton.next_power_of_2(d))
    grid = (n_blk * g * b,)
    _dequant_kv_blocks_triton_kernel[grid](
        k_i8_c,
        v_i8_c,
        k_scales_c,
        v_scales_c,
        k_out,
        v_out,
        n_blk,
        G=g,
        B=b,
        D=d,
        BLOCK_D=block_d,
    )
    return k_out, v_out


def _validate_flash_decode_inputs(
    q: "torch.Tensor",
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    block_mask: Optional["torch.Tensor"] = None,
    block_size: int = 4,
) -> Tuple[int, int, int, int, int]:
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive int, got {block_size!r}")

    n_blk, g, b, d = _validate_kv_dequant_inputs(k_i8, v_i8, k_scales, v_scales)
    if q.ndim != 4 or int(q.shape[0]) != 1 or int(q.shape[2]) != 1:
        raise ValueError(
            f"Expected single-step query q shape [1, H_q, 1, D], got {tuple(q.shape)}"
        )
    h_q = int(q.shape[1])
    q_d = int(q.shape[3])
    if q_d != d:
        raise ValueError(f"Query head dim D={q_d} must match KV head dim D={d}")
    if g <= 0 or h_q <= 0 or (h_q % g) != 0:
        raise ValueError(
            f"Query heads H_q={h_q} must be a positive multiple of KV heads G={g}"
        )
    if b <= 0 or d <= 0:
        raise ValueError(f"Block size B={b} and head dim D={d} must be positive")
    if block_mask is not None:
        if block_mask.ndim != 1 or int(block_mask.shape[0]) != n_blk:
            raise ValueError(
                f"Expected block_mask shape ({n_blk},), got {tuple(block_mask.shape)}"
            )
    return n_blk, h_q, g, b, d


def flash_decode_int8_gqa_torch(
    q: "torch.Tensor",
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    *,
    scale: Optional[float] = None,
    block_mask: Optional["torch.Tensor"] = None,
    block_size: int = 4,
) -> "torch.Tensor":
    """Exact float32-accumulated GQA decode attention over symmetric int8 KV blocks.

    Args:
        q: `[1, H_q, 1, D]` single-step decode query tensor.
        k_i8: `[N_blk, G, B, D]` int8 key blocks (`H_q = G * rep`).
        v_i8: `[N_blk, G, B, D]` int8 value blocks.
        k_scales: `[N_blk, G, B]` fp16 (or fp32) key scales.
        v_scales: `[N_blk, G, B]` fp16 (or fp32) value scales.
        scale: Optional softmax scale (defaults to `1 / sqrt(D)`).
        block_mask: Optional `[N_blk]` boolean mask (`True` = valid, `False` =
            tombstoned/masked -> `-inf` strictly BEFORE softmax).
        block_size: Nominal KV block size (default `4`).

    Returns:
        Contiguous `[1, H_q, 1, D]` tensor in `q.dtype`. Returns exact finite
        zeros (never NaN) if `N_blk == 0` or every block is masked.
    """
    t = _require_torch("flash_decode_int8_gqa_torch")
    n_blk, h_q, g, b, d = _validate_flash_decode_inputs(
        q,
        k_i8,
        v_i8,
        k_scales,
        v_scales,
        block_mask=block_mask,
        block_size=block_size,
    )
    if n_blk == 0:
        return t.zeros((1, h_q, 1, d), dtype=q.dtype, device=q.device)

    scale_val = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    rep = h_q // g

    mask_b: Optional["torch.Tensor"] = None
    if block_mask is not None:
        mask_b = block_mask.to(dtype=t.bool, device=q.device)
        if not bool(mask_b.any().item()):
            return t.zeros((1, h_q, 1, d), dtype=q.dtype, device=q.device)

    k_f = k_i8.to(t.float32) * k_scales.to(t.float32).unsqueeze(-1)
    v_f = v_i8.to(t.float32) * v_scales.to(t.float32).unsqueeze(-1)

    k_g = k_f.permute(1, 0, 2, 3).reshape(g, n_blk * b, d)
    v_g = v_f.permute(1, 0, 2, 3).reshape(g, n_blk * b, d)
    q_f = q.to(t.float32).reshape(g, rep, d)

    scores = t.bmm(q_f, k_g.transpose(1, 2)) * scale_val
    if mask_b is not None:
        tok_mask = mask_b.unsqueeze(-1).expand(n_blk, b).reshape(1, 1, n_blk * b)
        scores = scores.masked_fill(~tok_mask, float("-inf"))

    attn = t.softmax(scores, dim=-1)
    out_f = t.bmm(attn, v_g)
    return out_f.reshape(1, h_q, 1, d).to(dtype=q.dtype).contiguous()


def flash_decode_int8_gqa_triton(
    q: "torch.Tensor",
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    *,
    scale: Optional[float] = None,
    block_mask: Optional["torch.Tensor"] = None,
    block_size: int = 4,
    num_splits: int = 0,
) -> "torch.Tensor":
    """Fused 2-stage Split-K Triton INT8 GQA FlashDecode with exact PyTorch fallback.

    Dequantizes `k_i8 * k_scales` and `v_i8 * v_scales` directly in SRAM/registers
    during single-pass online-softmax attention (eliminating the materialized bf16
    HBM KV round-trip), with `-inf` tombstone block masking before softmax.
    Automatically falls back to `flash_decode_int8_gqa_torch` when `not TRITON_AVAILABLE`
    or tensors are not on CUDA.
    """
    t = _require_torch("flash_decode_int8_gqa_triton")
    if isinstance(num_splits, bool) or not isinstance(num_splits, int) or num_splits < 0:
        raise ValueError(f"num_splits must be an int >= 0, got {num_splits!r}")

    n_blk, h_q, g, b, d = _validate_flash_decode_inputs(
        q,
        k_i8,
        v_i8,
        k_scales,
        v_scales,
        block_mask=block_mask,
        block_size=block_size,
    )
    if n_blk == 0:
        return t.zeros((1, h_q, 1, d), dtype=q.dtype, device=q.device)

    if not (
        TRITON_AVAILABLE
        and q.is_cuda
        and k_i8.is_cuda
        and v_i8.is_cuda
        and k_scales.is_cuda
        and v_scales.is_cuda
    ):
        return flash_decode_int8_gqa_torch(
            q,
            k_i8,
            v_i8,
            k_scales,
            v_scales,
            scale=scale,
            block_mask=block_mask,
            block_size=block_size,
        )

    scale_val = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    if num_splits == 0:
        actual_splits = compute_splitk_partitions(n_blk, b)
    else:
        actual_splits = max(1, min(num_splits, n_blk))

    q_c = q.contiguous()
    k_i8_c = k_i8.contiguous()
    v_i8_c = v_i8.contiguous()
    k_scales_c = k_scales.contiguous()
    v_scales_c = v_scales.contiguous()

    has_mask = block_mask is not None
    if has_mask:
        assert block_mask is not None
        mask_i8 = block_mask.to(dtype=t.int8, device=q.device).contiguous()
    else:
        mask_i8 = q_c  # unused when HAS_MASK=False

    partial_m = t.empty((h_q, actual_splits), dtype=t.float32, device=q.device)
    partial_l = t.empty((h_q, actual_splits), dtype=t.float32, device=q.device)
    partial_acc = t.empty((h_q, actual_splits, d), dtype=t.float32, device=q.device)
    out = t.empty((1, h_q, 1, d), dtype=q.dtype, device=q.device)

    block_b = max(2, int(triton.next_power_of_2(b)))
    block_d = max(16, int(triton.next_power_of_2(d)))
    block_s = max(2, int(triton.next_power_of_2(actual_splits)))

    _flash_decode_int8_gqa_stage1_kernel[(h_q, actual_splits)](
        q_c,
        k_i8_c,
        v_i8_c,
        k_scales_c,
        v_scales_c,
        mask_i8,
        partial_m,
        partial_l,
        partial_acc,
        scale_val,
        n_blk,
        actual_splits,
        G=g,
        GQA_GROUP_SIZE=h_q // g,
        B=b,
        D=d,
        BLOCK_B=block_b,
        BLOCK_D=block_d,
        HAS_MASK=has_mask,
    )

    _flash_decode_int8_gqa_stage2_kernel[(h_q,)](
        partial_m,
        partial_l,
        partial_acc,
        out,
        actual_splits,
        D=d,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
    )
    return out


def flash_decode_int8_gqa(
    q: "torch.Tensor",
    k_i8: "torch.Tensor",
    v_i8: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_scales: "torch.Tensor",
    *,
    scale: Optional[float] = None,
    block_mask: Optional["torch.Tensor"] = None,
    block_size: int = 4,
    num_splits: int = 0,
) -> "torch.Tensor":
    """Unified dispatcher for fused Split-K INT8 GQA FlashDecode.

    Routes to the 2-stage Triton kernel on CUDA when Triton is available and
    falls back transparently to `flash_decode_int8_gqa_torch` on CPU or when
    Triton is absent.
    """
    return flash_decode_int8_gqa_triton(
        q,
        k_i8,
        v_i8,
        k_scales,
        v_scales,
        scale=scale,
        block_mask=block_mask,
        block_size=block_size,
        num_splits=num_splits,
    )


def quantize_kv_block_int8(
    k: "torch.Tensor",
    v: "torch.Tensor",
    block_size: Optional[int] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Symmetric per-token-per-head int8 quantization matching NVMe L4's block format.

    Supported input shapes:
      1. `[N_blk, G, B, D]` (when `block_size is None`) ->
         returns `(k_i8 [N_blk, G, B, D], v_i8 [N_blk, G, B, D], k_scales [N_blk, G, B] fp16, v_scales [N_blk, G, B] fp16)`.
      2. `[G, B, D]` (single 4-token block, `block_size is None`) ->
         returns `(k_i8 [G, B, D], v_i8 [G, B, D], k_scales [G, B] fp16, v_scales [G, B] fp16)`.
      3. `[1, G, T, D]` with explicit `block_size=B` (`T % B == 0`) ->
         reshapes to `[T // B, G, B, D]` and returns 4D `(k_i8, v_i8)` + 3D `(k_scales, v_scales)`.
    """
    _require_torch("quantize_kv_block_int8")
    if k.shape != v.shape:
        raise ValueError(
            f"k shape {tuple(k.shape)} must match v shape {tuple(v.shape)}"
        )

    if block_size is not None:
        if k.ndim != 4 or int(k.shape[0]) != 1:
            raise ValueError(
                f"When block_size is specified, expected [1, G, T, D], got {tuple(k.shape)}"
            )
        bsz, g, t_len, d = (int(x) for x in k.shape)
        del bsz
        b = int(block_size)
        if b <= 0 or (t_len % b) != 0:
            raise ValueError(
                f"Token length T={t_len} must be divisible by block_size={b}"
            )
        n_blk = t_len // b
        k = k.squeeze(0).reshape(g, n_blk, b, d).permute(1, 0, 2, 3).contiguous()
        v = v.squeeze(0).reshape(g, n_blk, b, d).permute(1, 0, 2, 3).contiguous()
    elif k.ndim not in (3, 4):
        raise ValueError(
            f"Expected k/v of shape [N_blk, G, B, D] or [G, B, D], got {tuple(k.shape)}"
        )

    k_f = k.detach().to(torch.float32)
    v_f = v.detach().to(torch.float32)

    k_max = k_f.abs().amax(dim=-1)
    v_max = v_f.abs().amax(dim=-1)

    # Convert scales to fp16 first and quantize against the exact stored fp16
    # scale value so dequantization has zero scale-rounding drift.
    k_scales_fp16 = (k_max / 127.0).clamp(min=_FP16_SCALE_FLOOR).to(torch.float16)
    v_scales_fp16 = (v_max / 127.0).clamp(min=_FP16_SCALE_FLOOR).to(torch.float16)

    # For exact-zero rows, keep scale=0.0 so dequantized output is exact 0.0.
    k_zero_mask = k_max == 0.0
    v_zero_mask = v_max == 0.0

    k_div = k_scales_fp16.to(torch.float32).clamp(min=_FP16_SCALE_FLOOR).unsqueeze(-1)
    v_div = v_scales_fp16.to(torch.float32).clamp(min=_FP16_SCALE_FLOOR).unsqueeze(-1)

    k_i8 = torch.round(k_f / k_div).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    v_i8 = torch.round(v_f / v_div).clamp(-127.0, 127.0).to(torch.int8).contiguous()

    if k_zero_mask.any():
        k_scales_fp16 = torch.where(
            k_zero_mask, torch.zeros_like(k_scales_fp16), k_scales_fp16
        )
    if v_zero_mask.any():
        v_scales_fp16 = torch.where(
            v_zero_mask, torch.zeros_like(v_scales_fp16), v_scales_fp16
        )

    return k_i8, v_i8, k_scales_fp16.contiguous(), v_scales_fp16.contiguous()


def quantize_index_key_int8(
    idx_keys: "torch.Tensor",
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Symmetric per-block int8 quantization for compressed QSAIndexer keys.

    Args:
        idx_keys: `[N_blk, D_idx]` (or `[D_idx]`) floating tensor.

    Returns:
        `(bk_i8, bs_fp16)` with `bk_i8` int8 of same shape as `idx_keys` and
        `bs_fp16` float16 of shape `idx_keys.shape[:-1]`.
    """
    _require_torch("quantize_index_key_int8")
    if idx_keys.ndim not in (1, 2):
        raise ValueError(
            f"Expected idx_keys shape [N_blk, D_idx] or [D_idx], got {tuple(idx_keys.shape)}"
        )
    x_f = idx_keys.detach().to(torch.float32)
    x_max = x_f.abs().amax(dim=-1)
    scales_fp16 = (x_max / 127.0).clamp(min=_FP16_SCALE_FLOOR).to(torch.float16)
    zero_mask = x_max == 0.0
    div = scales_fp16.to(torch.float32).clamp(min=_FP16_SCALE_FLOOR).unsqueeze(-1)
    bk_i8 = torch.round(x_f / div).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    if zero_mask.any():
        scales_fp16 = torch.where(
            zero_mask, torch.zeros_like(scales_fp16), scales_fp16
        )
    return bk_i8, scales_fp16.contiguous()


__all__ = [
    "TORCH_AVAILABLE",
    "TRITON_AVAILABLE",
    "compute_splitk_partitions",
    "dequant_kv_blocks_torch",
    "dequant_kv_blocks_triton",
    "flash_decode_int8_gqa",
    "flash_decode_int8_gqa_torch",
    "flash_decode_int8_gqa_triton",
    "quantize_index_key_int8",
    "quantize_kv_block_int8",
]
