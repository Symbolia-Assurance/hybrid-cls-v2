# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions of the 4-token per-head symmetric int8 KV block quantization and
# dequantization layout are adapted from HorizonKV (MIT License):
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
"""Fused Triton int8 -> bf16 KV block dequantization kernel + PyTorch fallback.

Operates on HorizonKV-L4's 4-token block layout:
  - Input K/V int8 blocks:  [N_blk, G, B, D] (int8)
  - Input K/V block scales: [N_blk, G, B]    (float16)
  - Output K/V tensors:     [1, G, N_blk * B, D] (bfloat16 / float16 / float32)

On CUDA with Triton available, both K and V are dequantized and transposed from
block-major `[N_blk, G, B, D]` into attention-ready `[1, G, N_blk * B, D]` in a
single GPU kernel launch with 64-bit byte addressing. When CUDA or Triton is
unavailable (e.g., CPU toy tests), an exact numerical PyTorch fallback runs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


# Minimum positive scale floor safely representable in IEEE-754 float16
# (above smallest fp16 subnormal 5.96e-8) to prevent divide-by-zero on zero rows.
_FP16_SCALE_FLOOR: float = 1e-6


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


def _validate_kv_dequant_inputs(
    k_i8: torch.Tensor,
    v_i8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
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
    k_i8: torch.Tensor,
    v_i8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference dequantizer: `[N_blk, G, B, D]` int8 -> `[1, G, N_blk*B, D]`."""
    n_blk, g, b, d = _validate_kv_dequant_inputs(k_i8, v_i8, k_scales, v_scales)
    if n_blk == 0:
        empty = torch.empty((1, g, 0, d), dtype=out_dtype, device=k_i8.device)
        return empty, empty.clone()

    k_f = k_i8.to(torch.float32) * k_scales.to(torch.float32).unsqueeze(-1)
    v_f = v_i8.to(torch.float32) * v_scales.to(torch.float32).unsqueeze(-1)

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
    k_i8: torch.Tensor,
    v_i8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    n_blk, g, b, d = _validate_kv_dequant_inputs(k_i8, v_i8, k_scales, v_scales)
    if n_blk == 0:
        empty = torch.empty((1, g, 0, d), dtype=out_dtype, device=k_i8.device)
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


def quantize_kv_block_int8(
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-token-per-head int8 quantization matching NVMe L4's block format.

    Supported input shapes:
      1. `[N_blk, G, B, D]` (when `block_size is None`) ->
         returns `(k_i8 [N_blk, G, B, D], v_i8 [N_blk, G, B, D], k_scales [N_blk, G, B] fp16, v_scales [N_blk, G, B] fp16)`.
      2. `[G, B, D]` (single 4-token block, `block_size is None`) ->
         returns `(k_i8 [G, B, D], v_i8 [G, B, D], k_scales [G, B] fp16, v_scales [G, B] fp16)`.
      3. `[1, G, T, D]` with explicit `block_size=B` (`T % B == 0`) ->
         reshapes to `[T // B, G, B, D]` and returns 4D `(k_i8, v_i8)` + 3D `(k_scales, v_scales)`.
    """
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
    idx_keys: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-block int8 quantization for compressed QSAIndexer keys.

    Args:
        idx_keys: `[N_blk, D_idx]` (or `[D_idx]`) floating tensor.

    Returns:
        `(bk_i8, bs_fp16)` with `bk_i8` int8 of same shape as `idx_keys` and
        `bs_fp16` float16 of shape `idx_keys.shape[:-1]`.
    """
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
    "TRITON_AVAILABLE",
    "dequant_kv_blocks_torch",
    "dequant_kv_blocks_triton",
    "quantize_index_key_int8",
    "quantize_kv_block_int8",
]
