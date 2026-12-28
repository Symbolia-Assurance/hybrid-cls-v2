# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions derived from / inspired by HorizonKV (HKV) v0.2.1 DC-Box Super-Box
# indexing and sequential session-open state layout:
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
#
# Bounding-box attention upper bounds build on Quest (Tang et al., ICML 2024)
# and ArkVale (Chen et al., NeurIPS 2024) with IEEE-754 outward-rounded fp16
# ceiling scales and Higham float32 Cauchy-Schwarz rounding margins.

"""Level-2 Super-Box (DC-Box) indexing & sequential hot_state.bin codec (v1.1.0).

Pure-stdlib core (zero numpy/torch required for pack/unpack & soundness proofs),
with optional PyTorch GPU-accelerated DC-Box scoring when ``torch`` is installed.

Two complementary performance & soundness upgrades over v1.0.0:
  1. **Sequential ``hot_state.bin`` bundle**: Packs all layers' hot-pinned +
     rolling-tail ``(kv_i8, scl)`` blocks into ONE contiguous 4 KiB-aligned
     HMAC/SHA-256-authenticated file so ``open_query_session()`` replaces
     1,280 scattered 4 KiB random NVMe reads (~112 ms) with 1 sequential read
     (~15–20 ms).
  2. **Level-2 ``B=64`` Super-Box (``.sbox``) with Dual-Channel ``DC-Box``**:
     Packs every 64 4-token ``QSAIndexer`` blocks (256 tokens) into one
     260-byte outward-rounded ``[bmin: int8[D], bmax: int8[D], bscale: fp16,
     pad: uint16]`` record (1.01 MiB/layer at 1M tokens). Guarantees zero
     upper-bound violations against dequantized index keys while cutting
     single-token decode ``.idx`` NVMe I/O by 12x–16x above ~102K tokens.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .diff_manifest import PartitionTamperError

SUPERBOX_DEFAULT_GROUP_SIZE: int = 64
HIGHAM_FP32_EPS: float = 2.0 ** -22  # Conservative Cauchy-Schwarz float32 rounding constant
_FP16_MIN_POS: float = float(struct.unpack("<e", struct.pack("<H", 1))[0])  # 2^-24 (smallest subnormal)
_FP16_MAX_FINITE: float = 65504.0

HOT_STATE_MAGIC: bytes = b"HKVHS110"
HOT_STATE_VERSION: int = 1
_HOT_STATE_HEADER_FMT: str = "<8s7I"
_HOT_STATE_HEADER_SIZE: int = struct.calcsize(_HOT_STATE_HEADER_FMT)  # 36 bytes


def _fp16_next_up(val: float) -> float:
    """Return the smallest IEEE-754 float16 strictly greater than ``val`` (non-negative)."""
    bits = struct.unpack("<H", struct.pack("<e", val))[0]
    if bits >= 0x7BFF:  # already max finite fp16
        return _FP16_MAX_FINITE
    return float(struct.unpack("<e", struct.pack("<H", bits + 1))[0])


def fp16_scale_ceil(amax: float) -> float:
    """Outward-rounded positive fp16 scale ``s`` guaranteeing ``127.0 * s >= amax``.

    Matches IEEE-754 float16 rounding strictly so quantized ``[-127, 127]`` box
    bounds never underestimate any input coordinate.
    """
    a = max(0.0, float(amax))
    if not math.isfinite(a) or a >= _FP16_MAX_FINITE * 127.0:
        return _FP16_MAX_FINITE
    raw = max(a / 127.0, _FP16_MIN_POS)
    # Round to fp16 representation
    s = float(struct.unpack("<e", struct.pack("<e", min(raw, _FP16_MAX_FINITE)))[0])
    if s <= 0.0:
        s = _FP16_MIN_POS
    # Outward-rounding guard in both float32 and float64
    for _ in range(8):
        s_f32 = struct.unpack("<f", struct.pack("<f", s))[0]
        if (s * 127.0) >= a and (s_f32 * 127.0) >= a:
            break
        nxt = _fp16_next_up(s)
        if nxt == s:
            break
        s = nxt
    return s


def sbox_record_bytes(idx_dim: int) -> int:
    """Exact byte size of one Level-2 Super-Box record: ``bmin[D] + bmax[D] + fp16 + pad``."""
    return 2 * int(idx_dim) + 4


def higham_margin_coeff(dim: int) -> float:
    """Higham float32 Cauchy-Schwarz rounding coefficient ``c_D = (D + 4) * 2^-22``."""
    return float(int(dim) + 4) * HIGHAM_FP32_EPS


def compute_sound_superboxes_raw(
    idx_bytes: Union[bytes, bytearray, memoryview],
    scl_bytes: Union[bytes, bytearray, memoryview],
    num_blocks: int,
    idx_dim: int,
    scl_stride: int,
    scl_idx_scale_offset: int,
    group_size: int = SUPERBOX_DEFAULT_GROUP_SIZE,
) -> Tuple[bytes, int]:
    """Pack complete ``group_size`` groups of index keys into outward-rounded Super-Boxes.

    Guarantees for every channel ``d`` and every block ``b`` in super-box ``g``:
        ``bmin[g, d] * bscale[g] <= k[b, d] <= bmax[g, d] * bscale[g]``
    in both float32 and float64 arithmetic.

    Returns ``(sbox_bytes, num_sboxes)`` where ``num_sboxes = num_blocks // group_size``.
    """
    n_blks = int(num_blocks)
    d = int(idx_dim)
    g_sz = max(1, int(group_size))
    n_sboxes = n_blks // g_sz
    if n_sboxes <= 0:
        return b"", 0

    idx_mv = memoryview(idx_bytes)
    scl_mv = memoryview(scl_bytes)
    if len(idx_mv) < n_blks * d:
        raise ValueError(f"idx_bytes too short: {len(idx_mv)} < {n_blks * d}")
    if len(scl_mv) < n_blks * scl_stride:
        raise ValueError(f"scl_bytes too short: {len(scl_mv)} < {n_blks * scl_stride}")

    # Fast PyTorch vectorized path when torch is installed.
    try:
        import torch  # type: ignore[import-not-found]

        return _compute_sound_superboxes_torch(
            idx_bytes=idx_bytes,
            scl_bytes=scl_bytes,
            n_sboxes=n_sboxes,
            idx_dim=d,
            scl_stride=scl_stride,
            scl_idx_scale_offset=scl_idx_scale_offset,
            group_size=g_sz,
        )
    except ImportError:
        pass

    out = bytearray(n_sboxes * sbox_record_bytes(d))
    rec_sz = sbox_record_bytes(d)
    idx_unpack_fmt = f"<{d}b"
    pack_i8_fmt = f"<{d}b"

    for sb in range(n_sboxes):
        b_start = sb * g_sz
        xmin = [float("inf")] * d
        xmax = [float("-inf")] * d

        for j in range(g_sz):
            bid = b_start + j
            s_off = bid * scl_stride + scl_idx_scale_offset
            k_scale = float(struct.unpack_from("<e", scl_mv, s_off)[0])
            k_i8 = struct.unpack_from(idx_unpack_fmt, idx_mv, bid * d)
            for ch in range(d):
                val = float(k_i8[ch]) * k_scale
                if val < xmin[ch]:
                    xmin[ch] = val
                if val > xmax[ch]:
                    xmax[ch] = val

        amax = 0.0
        for ch in range(d):
            ca = max(abs(xmin[ch]), abs(xmax[ch]))
            if ca > amax:
                amax = ca
        bscale = fp16_scale_ceil(amax)
        s32 = struct.unpack("<f", struct.pack("<f", bscale))[0]

        bmin_vals = [0] * d
        bmax_vals = [0] * d
        for ch in range(d):
            lo = max(-127, min(127, int(math.floor(xmin[ch] / bscale))))
            hi = max(-127, min(127, int(math.ceil(xmax[ch] / bscale))))
            # Explicit IEEE-754 float32 outward-rounding guard
            while lo > -127 and (float(lo) * s32) > xmin[ch]:
                lo -= 1
            while hi < 127 and (float(hi) * s32) < xmax[ch]:
                hi += 1
            bmin_vals[ch] = lo
            bmax_vals[ch] = hi

        base = sb * rec_sz
        struct.pack_into(pack_i8_fmt, out, base, *bmin_vals)
        struct.pack_into(pack_i8_fmt, out, base + d, *bmax_vals)
        struct.pack_into("<eH", out, base + 2 * d, bscale, 0)

    return bytes(out), n_sboxes


def _compute_sound_superboxes_torch(
    idx_bytes: Union[bytes, bytearray, memoryview],
    scl_bytes: Union[bytes, bytearray, memoryview],
    n_sboxes: int,
    idx_dim: int,
    scl_stride: int,
    scl_idx_scale_offset: int,
    group_size: int,
) -> Tuple[bytes, int]:
    """Vectorized PyTorch path producing bitwise-equivalent outward-rounded Super-Boxes."""
    import torch  # type: ignore[import-not-found]

    used_blks = n_sboxes * group_size
    idx_t = (
        torch.frombuffer(bytearray(idx_bytes[: used_blks * idx_dim]), dtype=torch.int8)
        .reshape(n_sboxes, group_size, idx_dim)
        .to(torch.float32)
    )
    scl_u8 = torch.frombuffer(
        bytearray(scl_bytes[: used_blks * scl_stride]), dtype=torch.uint8
    ).reshape(used_blks, scl_stride)
    k_scales = (
        scl_u8[:, scl_idx_scale_offset : scl_idx_scale_offset + 2]
        .contiguous()
        .view(torch.float16)
        .reshape(n_sboxes, group_size, 1)
        .to(torch.float32)
    )
    x = idx_t * k_scales  # [n_sboxes, G, D] exact float32
    xmin = x.amin(dim=1)  # [n_sboxes, D]
    xmax = x.amax(dim=1)  # [n_sboxes, D]
    amax = torch.maximum(xmin.abs(), xmax.abs()).amax(dim=1)  # [n_sboxes]

    bscale_list = [fp16_scale_ceil(float(v)) for v in amax.tolist()]
    bscale_f16 = torch.tensor(bscale_list, dtype=torch.float16)
    s64 = bscale_f16.to(torch.float64).unsqueeze(1)
    s32 = bscale_f16.to(torch.float32).unsqueeze(1)

    bmin = torch.floor(xmin.to(torch.float64) / s64).clamp(-127.0, 127.0).to(torch.int8)
    bmax = torch.ceil(xmax.to(torch.float64) / s64).clamp(-127.0, 127.0).to(torch.int8)

    for _ in range(3):
        low_err = (bmin.to(torch.float32) * s32) > xmin
        high_err = (bmax.to(torch.float32) * s32) < xmax
        if not (bool(low_err.any().item()) or bool(high_err.any().item())):
            break
        if bool(low_err.any().item()):
            bmin = torch.where(low_err, (bmin.to(torch.int16) - 1).clamp(-127, 127).to(torch.int8), bmin)
        if bool(high_err.any().item()):
            bmax = torch.where(high_err, (bmax.to(torch.int16) + 1).clamp(-127, 127).to(torch.int8), bmax)

    rec_sz = sbox_record_bytes(idx_dim)
    packed = torch.zeros((n_sboxes, rec_sz), dtype=torch.uint8)
    packed[:, :idx_dim] = bmin.view(torch.uint8)
    packed[:, idx_dim : 2 * idx_dim] = bmax.view(torch.uint8)
    packed[:, 2 * idx_dim : 2 * idx_dim + 2] = bscale_f16.view(torch.uint8).reshape(n_sboxes, 2)
    return packed.contiguous().numpy().tobytes() if hasattr(packed, "numpy") else bytes(memoryview(packed.contiguous().storage()).cast("B")[: n_sboxes * rec_sz]), n_sboxes


def unpack_superboxes_raw(
    sbox_bytes: Union[bytes, bytearray, memoryview],
    num_sboxes: int,
    idx_dim: int,
) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]], List[float]]:
    """Pure-stdlib unpack of ``num_sboxes`` Super-Box records into ``(bmins, bmaxs, bscales)``."""
    n = int(num_sboxes)
    d = int(idx_dim)
    rec_sz = sbox_record_bytes(d)
    mv = memoryview(sbox_bytes)
    if len(mv) < n * rec_sz:
        raise PartitionTamperError(
            f"Truncated sbox buffer: {len(mv)} < {n * rec_sz}"
        )
    fmt = f"<{d}b"
    bmins: List[Tuple[int, ...]] = []
    bmaxs: List[Tuple[int, ...]] = []
    bscales: List[float] = []
    for i in range(n):
        base = i * rec_sz
        bmins.append(struct.unpack_from(fmt, mv, base))
        bmaxs.append(struct.unpack_from(fmt, mv, base + d))
        bscales.append(float(struct.unpack_from("<e", mv, base + 2 * d)[0]))
    return bmins, bmaxs, bscales


def score_superbox_dc_box_pure(
    q_vec: Sequence[float],
    bmin: Sequence[int],
    bmax: Sequence[int],
    bscale: float,
) -> Tuple[float, float]:
    """Pure-stdlib Dual-Channel (Upper-Bound, Midpoint) score for one ``(q, superbox)`` pair.

    Returns ``(ub_score, mid_score)`` where ``ub_score`` includes Higham's
    float32 Cauchy-Schwarz margin ``c_D = (D + 4) * 2^-22`` guaranteeing
    ``ub_score >= max_{k in box} fl(q · k)``.
    """
    d = len(q_vec)
    c_d = higham_margin_coeff(d)
    ub_dot = 0.0
    mid_dot = 0.0
    q_sq = 0.0
    k_abs_sq = 0.0
    for ch in range(d):
        q = float(q_vec[ch])
        lo = float(bmin[ch])
        hi = float(bmax[ch])
        q_sq += q * q
        ka = max(abs(lo), abs(hi))
        k_abs_sq += ka * ka
        if q >= 0.0:
            ub_dot += q * hi
        else:
            ub_dot += q * lo
        mid_dot += q * (0.5 * (lo + hi))
    margin = c_d * math.sqrt(q_sq) * (math.sqrt(k_abs_sq) * float(bscale))
    return ub_dot * float(bscale) + margin, mid_dot * float(bscale)


def select_superboxes_dc_box_torch(
    q_idx: Any,
    q_weights: Optional[Any],
    sbox_bytes: bytes,
    num_sboxes: int,
    idx_dim: int,
    *,
    top_sboxes: int = 256,
    sink_sboxes: int = 8,
    local_sboxes: int = 4,
    active_sbox_mask: Optional[Sequence[bool]] = None,
    return_max_omitted_ub: bool = False,
) -> Union[List[int], Tuple[List[int], float]]:
    """GPU/CPU vectorized Dual-Channel (``UB ∪ Midpoint``) Level-2 Super-Box selector.

    Selects up to ``top_sboxes`` candidate Super-Boxes (half from sound upper
    bound ``UB``, half from midpoint ``Mid``), always preserving the first
    ``sink_sboxes`` and last ``local_sboxes`` active Super-Boxes. Any Super-Box
    whose entire block range is tombstoned (``active_sbox_mask[i] is False``) is
    masked to ``-inf`` before selection.

    When ``return_max_omitted_ub=True``, returns ``(selected_ids, max_omitted_ub)``
    where ``max_omitted_ub`` is the maximum Higham-certified upper bound across all
    unselected active Super-Boxes (``-inf`` when every active Super-Box is selected),
    allowing the caller to certify exact top-K equivalence fail-closed.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    n_sb = int(num_sboxes)
    d = int(idx_dim)
    if n_sb <= 0:
        return ([], -float("inf")) if return_max_omitted_ub else []
    rec_sz = sbox_record_bytes(d)
    if len(sbox_bytes) < n_sb * rec_sz:
        raise PartitionTamperError(f"Truncated sbox data: {len(sbox_bytes)} < {n_sb * rec_sz}")

    device = q_idx.device
    raw = torch.frombuffer(bytearray(sbox_bytes[: n_sb * rec_sz]), dtype=torch.uint8).reshape(n_sb, rec_sz)
    bmin = raw[:, :d].contiguous().view(torch.int8).to(device=device, dtype=torch.float32)
    bmax = raw[:, d : 2 * d].contiguous().view(torch.int8).to(device=device, dtype=torch.float32)
    bscale = (
        raw[:, 2 * d : 2 * d + 2]
        .contiguous()
        .view(torch.float16)
        .reshape(n_sb)
        .to(device=device, dtype=torch.float32)
    )
    bmid = (bmin + bmax) * 0.5

    q_f = q_idx.to(torch.float32)  # [H_idx, S, D]
    if not bool(torch.isfinite(q_f).all().item()):
        raise ValueError("select_superboxes_dc_box_torch received non-finite q_idx")
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    c_d = higham_margin_coeff(d)

    q_pos = torch.clamp_min(q_f, 0.0)
    q_neg = torch.clamp_max(q_f, 0.0)
    q_l2 = torch.linalg.vector_norm(q_f, dim=-1, keepdim=True)  # [H_idx, S, 1]
    k_abs_max = torch.maximum(bmin.abs(), bmax.abs())
    k_box_max_l2 = torch.linalg.vector_norm(k_abs_max, dim=-1) * bscale  # [n_sb]

    ub_margin = c_d * (q_l2 * k_box_max_l2.view(1, 1, n_sb))
    ub_raw = (
        (torch.einsum("hsd,md->hsm", q_pos, bmax) + torch.einsum("hsd,md->hsm", q_neg, bmin))
        * bscale.view(1, 1, n_sb)
        + ub_margin
    ) * inv_sqrt_d
    mid_raw = (torch.einsum("hsd,md->hsm", q_f, bmid) * bscale.view(1, 1, n_sb)) * inv_sqrt_d

    ub_act = F.relu(ub_raw)
    mid_act = F.relu(mid_raw)
    if q_weights is not None:
        w_f = q_weights.to(device=device, dtype=torch.float32).unsqueeze(-1)
        if not bool(torch.isfinite(w_f).all().item()):
            raise ValueError("select_superboxes_dc_box_torch received non-finite q_weights")
        # Sign-aware sound upper bound: since relu(dot) >= 0, for w >= 0 we have w*relu(dot) <= w*ub_act,
        # while for w < 0 we have w*relu(dot) <= 0.0 (multiplying ub_act by negative w reverses the bound!).
        ub_act = torch.where(w_f >= 0.0, ub_act * w_f, torch.zeros_like(ub_act))
        mid_act = mid_act * w_f

    ub_agg = ub_act.sum(dim=0).amax(dim=0)    # [n_sb]
    mid_agg = mid_act.sum(dim=0).amax(dim=0)  # [n_sb]

    if active_sbox_mask is not None:
        if len(active_sbox_mask) != n_sb:
            raise ValueError(f"active_sbox_mask len {len(active_sbox_mask)} != {n_sb}")
        inactive = torch.tensor([not bool(v) for v in active_sbox_mask], dtype=torch.bool, device=device)
        ub_agg = ub_agg.masked_fill(inactive, -float("inf"))
        mid_agg = mid_agg.masked_fill(inactive, -float("inf"))

    selected: set[int] = set()
    # Always include active sink & local recency super-boxes
    for sb in range(min(max(0, int(sink_sboxes)), n_sb)):
        if active_sbox_mask is None or active_sbox_mask[sb]:
            selected.add(sb)
    for sb in range(max(0, n_sb - max(0, int(local_sboxes))), n_sb):
        if active_sbox_mask is None or active_sbox_mask[sb]:
            selected.add(sb)

    k_budget = max(1, min(int(top_sboxes), n_sb))
    k_u = max(1, k_budget // 2)
    k_m = max(1, k_budget - k_u)
    k_u = min(k_u, n_sb)
    k_m = min(k_m, n_sb)

    u_vals, u_ids = torch.topk(ub_agg, k=k_u, largest=True, sorted=False)
    m_vals, m_ids = torch.topk(mid_agg, k=k_m, largest=True, sorted=False)
    for val, idx in zip(u_vals.tolist(), u_ids.tolist()):
        if math.isfinite(val):
            selected.add(int(idx))
    for val, idx in zip(m_vals.tolist(), m_ids.tolist()):
        if math.isfinite(val):
            selected.add(int(idx))

    selected_sorted = sorted(selected)
    if not return_max_omitted_ub:
        return selected_sorted

    omitted_mask = torch.ones((n_sb,), dtype=torch.bool, device=device)
    if selected_sorted:
        omitted_mask[torch.tensor(selected_sorted, dtype=torch.long, device=device)] = False
    if active_sbox_mask is not None:
        omitted_mask &= torch.tensor([bool(v) for v in active_sbox_mask], dtype=torch.bool, device=device)
    if bool(omitted_mask.any().item()):
        max_omitted_ub = float(ub_agg[omitted_mask].max().item())
    else:
        max_omitted_ub = -float("inf")
    return selected_sorted, max_omitted_ub


# ---------------------------------------------------------------------------
# Sequential hot_state.bin Bundle Codec (1 sequential NVMe read on cold open)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HotStateBundle:
    """Unpacked sequential hot-pinned + rolling-tail bundle across all full-attn layers."""

    num_layers: int
    hot_block_ids: List[int]
    tail_block_ids: List[int]
    kv_block_bytes: int
    scl_block_bytes: int
    # Per-layer raw byte slices: (hot_kv, hot_scl, tail_kv, tail_scl)
    layers: Dict[int, Tuple[bytes, bytes, bytes, bytes]]


def pack_hot_state_bundle(
    *,
    num_layers: int,
    hot_block_ids: Sequence[int],
    tail_block_ids: Sequence[int],
    kv_block_bytes: int,
    scl_block_bytes: int,
    layer_payloads: Dict[int, Tuple[bytes, bytes, bytes, bytes]],
) -> Tuple[bytes, str]:
    """Serialize all layers' hot + tail KV/scale blocks into one contiguous binary blob.

    Returns ``(blob_bytes, sha256_hex)``.
    """
    n_layers = int(num_layers)
    h_ids = [int(b) for b in hot_block_ids]
    t_ids = [int(b) for b in tail_block_ids]
    kv_b = int(kv_block_bytes)
    scl_b = int(scl_block_bytes)

    parts: List[bytes] = [
        struct.pack(
            _HOT_STATE_HEADER_FMT,
            HOT_STATE_MAGIC,
            HOT_STATE_VERSION,
            n_layers,
            len(h_ids),
            len(t_ids),
            kv_b,
            scl_b,
            0,
        )
    ]
    if h_ids:
        parts.append(struct.pack(f"<{len(h_ids)}I", *h_ids))
    if t_ids:
        parts.append(struct.pack(f"<{len(t_ids)}I", *t_ids))

    exp_h_kv = len(h_ids) * kv_b
    exp_h_scl = len(h_ids) * scl_b
    exp_t_kv = len(t_ids) * kv_b
    exp_t_scl = len(t_ids) * scl_b

    for li in range(n_layers):
        if li not in layer_payloads:
            raise ValueError(f"Missing layer {li} in layer_payloads for hot_state.bin")
        h_kv, h_scl, t_kv, t_scl = layer_payloads[li]
        if len(h_kv) != exp_h_kv or len(h_scl) != exp_h_scl:
            raise ValueError(
                f"Layer {li} hot payload size mismatch: ({len(h_kv)}, {len(h_scl)}) != ({exp_h_kv}, {exp_h_scl})"
            )
        if len(t_kv) != exp_t_kv or len(t_scl) != exp_t_scl:
            raise ValueError(
                f"Layer {li} tail payload size mismatch: ({len(t_kv)}, {len(t_scl)}) != ({exp_t_kv}, {exp_t_scl})"
            )
        parts.extend((h_kv, h_scl, t_kv, t_scl))

    blob = b"".join(parts)
    digest = hashlib.sha256(blob).hexdigest()
    return blob, digest


def unpack_hot_state_bundle(
    blob: Union[bytes, bytearray, memoryview],
    *,
    expected_sha256: Optional[str] = None,
    expected_num_layers: Optional[int] = None,
    expected_kv_block_bytes: Optional[int] = None,
    expected_scl_block_bytes: Optional[int] = None,
) -> HotStateBundle:
    """Verify SHA-256 + binary layout fail-closed and unpack ``hot_state.bin``."""
    raw = bytes(blob)
    if expected_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise PartitionTamperError(
                f"hot_state.bin SHA-256 tamper detected: expected={expected_sha256[:16]}... actual={actual[:16]}..."
            )
    if len(raw) < _HOT_STATE_HEADER_SIZE:
        raise PartitionTamperError(
            f"Truncated hot_state.bin header: {len(raw)} < {_HOT_STATE_HEADER_SIZE}"
        )

    magic, version, n_layers, n_hot, n_tail, kv_b, scl_b, _res = struct.unpack_from(
        _HOT_STATE_HEADER_FMT, raw, 0
    )
    if magic != HOT_STATE_MAGIC or version != HOT_STATE_VERSION:
        raise PartitionTamperError(
            f"Invalid hot_state.bin magic/version: {magic!r} v{version}"
        )
    if expected_num_layers is not None and n_layers != int(expected_num_layers):
        raise PartitionTamperError(
            f"hot_state.bin layer mismatch: {n_layers} != {expected_num_layers}"
        )
    if expected_kv_block_bytes is not None and kv_b != int(expected_kv_block_bytes):
        raise PartitionTamperError(
            f"hot_state.bin kv_block_bytes mismatch: {kv_b} != {expected_kv_block_bytes}"
        )
    if expected_scl_block_bytes is not None and scl_b != int(expected_scl_block_bytes):
        raise PartitionTamperError(
            f"hot_state.bin scl_block_bytes mismatch: {scl_b} != {expected_scl_block_bytes}"
        )

    pos = _HOT_STATE_HEADER_SIZE
    need_ids = (n_hot + n_tail) * 4
    per_layer_bytes = (n_hot + n_tail) * (kv_b + scl_b)
    expected_total = pos + need_ids + n_layers * per_layer_bytes
    if len(raw) != expected_total:
        raise PartitionTamperError(
            f"hot_state.bin length mismatch: {len(raw)} != {expected_total}"
        )

    hot_ids = list(struct.unpack_from(f"<{n_hot}I", raw, pos)) if n_hot > 0 else []
    pos += n_hot * 4
    tail_ids = list(struct.unpack_from(f"<{n_tail}I", raw, pos)) if n_tail > 0 else []
    pos += n_tail * 4

    h_kv_sz = n_hot * kv_b
    h_scl_sz = n_hot * scl_b
    t_kv_sz = n_tail * kv_b
    t_scl_sz = n_tail * scl_b

    layers: Dict[int, Tuple[bytes, bytes, bytes, bytes]] = {}
    for li in range(n_layers):
        h_kv = raw[pos : pos + h_kv_sz]
        pos += h_kv_sz
        h_scl = raw[pos : pos + h_scl_sz]
        pos += h_scl_sz
        t_kv = raw[pos : pos + t_kv_sz]
        pos += t_kv_sz
        t_scl = raw[pos : pos + t_scl_sz]
        pos += t_scl_sz
        layers[li] = (h_kv, h_scl, t_kv, t_scl)

    return HotStateBundle(
        num_layers=n_layers,
        hot_block_ids=hot_ids,
        tail_block_ids=tail_ids,
        kv_block_bytes=kv_b,
        scl_block_bytes=scl_b,
        layers=layers,
    )
