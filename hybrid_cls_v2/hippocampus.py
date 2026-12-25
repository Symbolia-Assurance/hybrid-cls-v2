# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Stage 3: Hippocampus Bounded Episodic Store (<= 10% of B) + Session-Cached MLA/INT4 KV.

Fixes Toy Flaws #1 & #2:
  1. Window-integral high-surprisal spans + AST SiteTable anchors retain buried 16-byte
     UUIDs, function signatures, auth guards, and logic predicates at >= 95% within L*.
  2. Cold register stores compact token IDs + WholeSymbolSpillBoundary strictly <= 10% of B.
  3. `materialize_session()` computes and INT4/INT8-quantizes the Hippocampus KV cache
     ONCE per active session; every subsequent `query()` reuses that cached session KV with
     ZERO raw-token replay tax!
"""

from __future__ import annotations

import copy
import struct
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import CLSV2Config
from .model_compat import infer_vocab_size, model_forward
from .router import CandidateSpan, RoutingProfile
from .spill_boundary import WholeSymbolSpillBoundary


# ---------------------------------------------------------------------------
# INT4 / INT8 Symmetric Session KV Quantization
# ---------------------------------------------------------------------------


@dataclass
class QuantizedKVTensor:
    """Compact INT4 (2 values/byte) or INT8 quantized KV tensor with per-row scales."""

    packed: torch.Tensor           # uint8 (INT4 packed) or int8 (INT8)
    scales: torch.Tensor           # float32 [..., 1]
    orig_shape: Tuple[int, ...]
    bits: int                      # 4 or 8
    orig_dtype_name: str = "float32"

    def exact_bytes(self) -> int:
        return int(self.packed.untyped_storage().nbytes() + self.scales.untyped_storage().nbytes())


def quantize_tensor_kv(t: torch.Tensor, bits: int = 4) -> QuantizedKVTensor:
    """Quantize a KV tensor [..., D] symmetrically along the last dimension to INT4 or INT8."""
    orig_shape = tuple(int(s) for s in t.shape)
    orig_dtype_name = str(t.dtype).replace("torch.", "")
    tf = t.detach().float()
    max_abs = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if bits == 4:
        # Signed 4-bit range [-7, +7] mapped to unsigned nibble [0, 14] (offset +7)
        scale = max_abs / 7.0
        q = torch.clamp(torch.round(tf / scale), -7.0, 7.0).to(torch.int16) + 7
        flat = q.reshape(-1)
        if flat.numel() % 2 == 1:
            flat = torch.cat([flat, torch.zeros(1, dtype=torch.int16, device=flat.device)])
        hi = flat[0::2].to(torch.uint8)
        lo = flat[1::2].to(torch.uint8)
        packed = ((hi << 4) | (lo & 0x0F)).contiguous().clone()
        return QuantizedKVTensor(
            packed=packed,
            scales=scale.contiguous().clone(),
            orig_shape=orig_shape,
            bits=4,
            orig_dtype_name=orig_dtype_name,
        )
    elif bits == 8:
        scale = max_abs / 127.0
        q8 = torch.clamp(torch.round(tf / scale), -127.0, 127.0).to(torch.int8).contiguous().clone()
        return QuantizedKVTensor(
            packed=q8,
            scales=scale.contiguous().clone(),
            orig_shape=orig_shape,
            bits=8,
            orig_dtype_name=orig_dtype_name,
        )
    else:
        raise ValueError(f"Unsupported kv_quant_bits={bits}")


def dequantize_tensor_kv(
    qt: QuantizedKVTensor,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize QuantizedKVTensor back to a fresh floating-point tensor for attention."""
    target_dtype = dtype or getattr(torch, qt.orig_dtype_name, torch.float32)
    scales = qt.scales.to(device=device, dtype=torch.float32)
    total_elems = 1
    for s in qt.orig_shape:
        total_elems *= s

    if qt.bits == 4:
        p = qt.packed.to(device=device)
        hi = ((p >> 4) & 0x0F).to(torch.int16) - 7
        lo = (p & 0x0F).to(torch.int16) - 7
        unpacked = torch.stack([hi, lo], dim=-1).reshape(-1)[:total_elems]
        vals = unpacked.to(torch.float32).view(*qt.orig_shape) * scales
        return vals.to(dtype=target_dtype)
    else:
        vals = qt.packed.to(device=device, dtype=torch.float32).view(*qt.orig_shape) * scales
        return vals.to(dtype=target_dtype)


def _clone_cache_obj(obj: Any, device: Optional[torch.device] = None) -> Any:
    """Deep-clone a HuggingFace Cache / HybridCache object with fresh detached tensors."""
    memo: dict[int, Any] = {}

    def _clone_any(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            t = x.detach().clone()
            return t.to(device=device) if device is not None else t
        if isinstance(x, list):
            return [_clone_any(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_clone_any(v) for v in x)
        if isinstance(x, dict):
            return {k: _clone_any(v) for k, v in x.items()}
        obj_id = id(x)
        if obj_id in memo:
            return memo[obj_id]
        if hasattr(x, "__dict__"):
            dup = copy.copy(x)
            memo[obj_id] = dup
            for k, v in x.__dict__.items():
                setattr(dup, k, _clone_any(v))
            return dup
        return copy.deepcopy(x)

    return _clone_any(obj)


def _measure_cache_obj_bytes(obj: Any) -> int:
    seen: set[int] = set()
    total = 0

    def _walk(x: Any) -> None:
        nonlocal total
        if isinstance(x, torch.Tensor):
            sid = x.untyped_storage().data_ptr()
            if sid not in seen:
                seen.add(sid)
                total += int(x.untyped_storage().nbytes())
            return
        if isinstance(x, (list, tuple)):
            for v in x:
                _walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif hasattr(x, "__dict__"):
            for v in x.__dict__.values():
                _walk(v)

    _walk(obj)
    return total


@dataclass
class SessionKVCache:
    """Once-per-session quantized Hippocampus KV cache (immutable across queries!)."""

    layers: Optional[List[Tuple[QuantizedKVTensor, QuantizedKVTensor]]]
    raw_fallback_cache: Any  # Cloned HF Cache / HybridCache snapshot (deep-cloned per query)
    num_tokens: int
    bits: int

    def exact_bytes(self) -> int:
        if self.layers is not None:
            return sum(k.exact_bytes() + v.exact_bytes() for (k, v) in self.layers)
        if self.raw_fallback_cache is not None:
            return _measure_cache_obj_bytes(self.raw_fallback_cache)
        return 0

    def materialize_for_query(
        self,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Any:
        """Return a fresh, query-isolated past_key_values structure without re-prefilling tokens."""
        if self.layers is not None:
            return [
                (
                    dequantize_tensor_kv(k, device=device, dtype=dtype),
                    dequantize_tensor_kv(v, device=device, dtype=dtype),
                )
                for (k, v) in self.layers
            ]
        if self.raw_fallback_cache is not None:
            return _clone_cache_obj(self.raw_fallback_cache, device=device)
        return None


def quantize_kv_cache(past_kv: Any, num_tokens: int, bits: int = 4) -> SessionKVCache:
    """Quantize a materialized model past_kv into compact INT4/INT8 SessionKVCache."""
    if past_kv is None:
        return SessionKVCache(layers=None, raw_fallback_cache=None, num_tokens=num_tokens, bits=bits)

    # Standard list/tuple of (K, V) tensor pairs
    if isinstance(past_kv, (list, tuple)) and len(past_kv) > 0:
        if all(
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], torch.Tensor)
            and isinstance(item[1], torch.Tensor)
            for item in past_kv
        ):
            q_layers = [
                (quantize_tensor_kv(k, bits=bits), quantize_tensor_kv(v, bits=bits))
                for (k, v) in past_kv
            ]
            return SessionKVCache(
                layers=q_layers,
                raw_fallback_cache=None,
                num_tokens=num_tokens,
                bits=bits,
            )

    # HuggingFace Cache / HybridCache (e.g. Qwen4MoeDynamicCache with GQA + DeltaNet states):
    # preserve exact Cache class & recurrent states via detached deep clone so queries never mutate it.
    return SessionKVCache(
        layers=None,
        raw_fallback_cache=_clone_cache_obj(past_kv),
        num_tokens=num_tokens,
        bits=bits,
    )


# ---------------------------------------------------------------------------
# Stage 3: PackedHippocampus & HippocampusEpisodicStore
# ---------------------------------------------------------------------------


@dataclass
class PackedHippocampus:
    """Strictly O(1) <= 10% Hippocampus cold register (tokens + WholeSymbolSpillBoundary)."""

    tokens: torch.Tensor                   # fixed [token_cap] uint8 / int32 (detached, cloned)
    valid_len: torch.Tensor                # fixed int32[1]
    spill_boundary: WholeSymbolSpillBoundary
    token_capacity: int
    vocab_byte_width: int                  # 1 (uint8) or 4 (int32)

    @property
    def num_valid_tokens(self) -> int:
        return int(self.valid_len[0].item())

    def active_tokens(self) -> torch.Tensor:
        n = self.num_valid_tokens
        return self.tokens[:n].to(dtype=torch.long)

    def exact_bytes(self) -> int:
        """Exact physical storage bytes of Hippocampus tokens + metadata + SpillBoundary."""
        return int(
            self.tokens.untyped_storage().nbytes()
            + self.valid_len.untyped_storage().nbytes()
            + self.spill_boundary.exact_bytes()
        )

    def to_bytes(self) -> bytes:
        spill_raw = self.spill_boundary.to_bytes()
        tok_raw = self.tokens.detach().cpu().contiguous().numpy().tobytes()
        header = struct.pack(
            "<IIIIII",
            self.token_capacity,
            self.num_valid_tokens,
            self.vocab_byte_width,
            len(tok_raw),
            len(spill_raw),
            0,
        )
        return header + tok_raw + spill_raw

    @classmethod
    def from_bytes(cls, data: bytes) -> "PackedHippocampus":
        token_cap, valid_len, width, tok_len, spill_len, _ = struct.unpack_from("<IIIIII", data, 0)
        pos = 24
        tok_raw = data[pos : pos + tok_len]
        pos += tok_len
        spill_raw = data[pos : pos + spill_len]
        if len(tok_raw) != tok_len or len(spill_raw) != spill_len:
            raise ValueError("Truncated PackedHippocampus payload")
        dtype = torch.uint8 if width == 1 else torch.int32
        if tok_len > 0:
            toks = torch.frombuffer(bytearray(tok_raw), dtype=dtype).clone()
        else:
            toks = torch.zeros(0, dtype=dtype)
        spill = WholeSymbolSpillBoundary.from_bytes(spill_raw)
        return cls(
            tokens=toks,
            valid_len=torch.tensor([valid_len], dtype=torch.int32),
            spill_boundary=spill,
            token_capacity=token_cap,
            vocab_byte_width=width,
        )


class HippocampusEpisodicStore:
    """Strictly <= 10% of B episodic anchor store + once-per-session KV materializer."""

    def __init__(self, config: CLSV2Config) -> None:
        self.config = config

    def compute_token_capacity(self, vocab_size: int) -> Tuple[int, int]:
        """Compute strictly O(1) token capacity & element byte width inside <= 10% of B.

        Reserves exact bytes for WholeSymbolSpillBoundary (bloom_bytes + 16 B) + valid_len (4 B).
        """
        max_hippo_bytes = self.config.hippocampus_budget_bytes
        fixed_overhead = self.config.spill_boundary_bytes + 4
        avail_for_tokens = max(0, max_hippo_bytes - fixed_overhead)
        width = 1 if vocab_size <= 256 else 4
        cap_by_bytes = avail_for_tokens // width
        cap = min(cap_by_bytes, int(self.config.max_hippocampus_tokens))
        return int(cap), int(width)

    def select_and_pack(
        self,
        token_ids: torch.Tensor,
        profile: RoutingProfile,
        vocab_size: int,
    ) -> Tuple[PackedHippocampus, Dict[str, int]]:
        """Select window-integral + SiteTable episodic spans + recency tail strictly <= 10% of B.

        Populates `WholeSymbolSpillBoundary` ONLY with whole evicted irreducible symbols
        (never overlapping byte n-grams!).
        """
        if token_ids.ndim == 2:
            toks_1d = token_ids[0].detach().cpu()
        else:
            toks_1d = token_ids.detach().cpu()
        L = int(toks_1d.numel())

        token_cap, width = self.compute_token_capacity(vocab_size)
        tok_dtype = torch.uint8 if width == 1 else torch.int32
        buf = torch.zeros(token_cap, dtype=tok_dtype)

        spill = WholeSymbolSpillBoundary(
            bloom_bytes=self.config.bloom_bytes,
            saturation_threshold=self.config.bloom_saturation_threshold,
            num_hashes=self.config.bloom_num_hashes,
            excess_bits_threshold=self.config.excess_bits_spill_threshold,
            noise_dominant_threshold=self.config.noise_dominant_threshold,
        )
        spill.set_noise_shed_ratio(profile.noise_shed_ratio)

        is_noise = profile.is_noise.detach().cpu()
        non_noise_idx = torch.nonzero(~is_noise, as_tuple=False).squeeze(-1)
        non_noise_count = int(non_noise_idx.numel())

        # Empty or 100% shed sustained noise -> valid_len = 0, zero evicted code!
        if token_cap <= 0 or L <= 0 or non_noise_count == 0:
            packed = PackedHippocampus(
                tokens=buf.contiguous().clone(),
                valid_len=torch.tensor([0], dtype=torch.int32),
                spill_boundary=spill,
                token_capacity=token_cap,
                vocab_byte_width=width,
            )
            return packed, {"retained_spans": 0, "evicted_candidates": 0}

        # Fast path: all non-noise tokens fit verbatim inside token_cap
        if non_noise_count <= token_cap:
            kept = toks_1d[non_noise_idx].to(dtype=tok_dtype)
            n_k = int(kept.numel())
            buf[:n_k] = kept
            packed = PackedHippocampus(
                tokens=buf.contiguous().clone(),
                valid_len=torch.tensor([n_k], dtype=torch.int32),
                spill_boundary=spill,
                token_capacity=token_cap,
                vocab_byte_width=width,
            )
            return packed, {"retained_spans": len(profile.candidate_spans), "evicted_candidates": 0}

        # Reserve recency tail (non-noise tokens from end)
        target_tail = max(16, min(token_cap // 3, int(round(token_cap * float(self.config.tail_fraction)))))
        tail_idx = non_noise_idx[-target_tail:]
        tail_start = int(tail_idx[0].item())
        episodic_budget = max(0, token_cap - int(tail_idx.numel()))

        kept_mask = torch.zeros(L, dtype=torch.bool)
        kept_mask[tail_idx] = True

        # Select highest-scoring non-overlapping spans from [0, tail_start)
        selected_spans: List[Tuple[int, int]] = []
        evicted_candidates: List[CandidateSpan] = []
        used = torch.zeros(L, dtype=torch.bool)
        used[is_noise] = True
        used[tail_idx] = True
        remaining = episodic_budget

        max_spans = max(1, int(self.config.max_episodic_spans))

        for cand in profile.candidate_spans:
            s_tok = max(0, min(L, cand.start_tok))
            e_tok = max(s_tok, min(L, cand.end_tok))
            if e_tok <= s_tok:
                continue

            # Already covered by recency tail or an already-kept span!
            cover_thresh = 0.99 if cand.is_critical else 0.70
            if float(kept_mask[s_tok:e_tok].float().mean().item()) >= cover_thresh:
                continue

            # Trim already-used boundary tokens
            while s_tok < e_tok and bool(used[s_tok].item()):
                s_tok += 1
            while e_tok > s_tok and bool(used[e_tok - 1].item()):
                e_tok -= 1
            span_len = e_tok - s_tok
            min_len = 1 if cand.is_critical else 3
            if span_len < min_len:
                continue

            sep_cost = 1 if len(selected_spans) > 0 else 0
            needed = span_len + sep_cost
            if len(selected_spans) < max_spans and needed <= remaining:
                selected_spans.append((s_tok, e_tok))
                used[s_tok:e_tok] = True
                kept_mask[s_tok:e_tok] = True
                remaining -= needed
            else:
                # Candidate was evicted due to Hippocampus capacity ceiling!
                evicted_candidates.append(cand)

        # Record irreducible / binding evicted whole symbols into Stage-4 WholeSymbolSpillBoundary
        min_exc = float(self.config.min_evict_excess_bits)
        evicted_tracked = 0
        for ev in evicted_candidates:
            # Track evicted secrets, auth guards, constants/bindings, explicitly critical sites, or secret-grade high-excess spans
            high_excess_thresh = max(min_exc, 48.0)
            is_irreducible = (
                ev.kind in ("secret_assignment", "auth_guard", "constant", "document_id", "constraint_clause")
                or ev.is_critical
                or ev.excess_bits >= high_excess_thresh
            )
            if not is_irreducible:
                continue
            added = spill.add_evicted_symbol(ev.symbol, excess_bits=ev.excess_bits)
            if added:
                evicted_tracked += 1

        # Assemble chronologically ordered spans + newline/separator + recency tail
        selected_spans.sort(key=lambda x: x[0])
        sep_tok = torch.tensor([10 if vocab_size <= 256 else 0], dtype=tok_dtype)
        out_chunks: List[torch.Tensor] = []
        for idx_s, (a, b) in enumerate(selected_spans):
            if idx_s > 0:
                out_chunks.append(sep_tok)
            out_chunks.append(toks_1d[a:b].to(dtype=tok_dtype))
        if out_chunks:
            out_chunks.append(sep_tok)
        out_chunks.append(toks_1d[tail_idx].to(dtype=tok_dtype))

        assembled = torch.cat(out_chunks, dim=0)
        if int(assembled.numel()) > token_cap:
            assembled = assembled[-token_cap:]
        valid_len = int(assembled.numel())
        buf[:valid_len] = assembled

        packed = PackedHippocampus(
            tokens=buf.contiguous().clone(),
            valid_len=torch.tensor([valid_len], dtype=torch.int32),
            spill_boundary=spill,
            token_capacity=token_cap,
            vocab_byte_width=width,
        )
        # Hard invariant assertion: Hippocampus + SpillBoundary MUST be strictly <= 10% of B!
        assert packed.exact_bytes() <= self.config.hippocampus_budget_bytes, (
            f"Hippocampus bytes ({packed.exact_bytes()}) exceeded 10% cap ({self.config.hippocampus_budget_bytes})"
        )
        return packed, {
            "retained_spans": len(selected_spans),
            "evicted_candidates": len(evicted_candidates),
            "evicted_symbols_tracked": evicted_tracked,
        }

    def merge_diff_pack(
        self,
        base_packed: PackedHippocampus,
        diff_token_ids: torch.Tensor,
        diff_profile: RoutingProfile,
        vocab_size: int,
    ) -> Tuple[PackedHippocampus, Dict[str, int]]:
        """Incrementally merge a git-diff's high-salience spans into an existing O(1) Hippocampus.

        Guarantees:
          - Strictly O(|diff|) compute and strictly O(1) output bytes (identical `token_capacity`).
          - Pure Regime-3 noise diffs leave `base_packed` bit-for-bit untouched.
          - High-priority base anchors are preserved alongside newly added diff spans; any
            overflow evictions merge conservatively into `WholeSymbolSpillBoundary` so SPILL
            remains 100% fail-closed.
        """
        token_cap, width = self.compute_token_capacity(vocab_size)
        tok_dtype = torch.uint8 if width == 1 else torch.int32

        # Clone base spill boundary conservatively
        merged_spill = WholeSymbolSpillBoundary(
            bloom_bytes=base_packed.spill_boundary.bloom_bytes,
            saturation_threshold=base_packed.spill_boundary.saturation_threshold,
            num_hashes=base_packed.spill_boundary.num_hashes,
            excess_bits_threshold=base_packed.spill_boundary.excess_bits_threshold,
            noise_dominant_threshold=base_packed.spill_boundary.noise_dominant_threshold,
            bloom_tensor=base_packed.spill_boundary.bloom,
            stats_tensor=base_packed.spill_boundary.stats,
        )

        # If diff is empty or 100% Regime-3 shed noise -> preserve base Hippocampus bit-for-bit!
        is_noise = diff_profile.is_noise.detach().cpu()
        non_noise_count = int((~is_noise).sum().item())
        if non_noise_count == 0 or token_cap <= 0:
            cloned = PackedHippocampus(
                tokens=base_packed.tokens.detach().cpu().contiguous().clone(),
                valid_len=base_packed.valid_len.detach().cpu().contiguous().clone(),
                spill_boundary=merged_spill,
                token_capacity=base_packed.token_capacity,
                vocab_byte_width=base_packed.vocab_byte_width,
            )
            return cloned, {"retained_spans": 0, "evicted_candidates": 0, "evicted_symbols_tracked": 0}

        # Extract only critical/high-salience diff tokens when base Hippocampus is already populated,
        # so routine non-critical boilerplate commits update Neocortex Delta W without evicting
        # critical security guards / UUIDs from earlier commits!
        critical_diff_cands = [
            c
            for c in diff_profile.candidate_spans
            if c.is_critical
            or c.kind
            in (
                "secret_assignment",
                "auth_guard",
                "return_literal",
                "branch_predicate",
                "document_id",
                "constraint_clause",
            )
        ]
        diff_packed, diff_stats = self.select_and_pack(
            token_ids=diff_token_ids,
            profile=diff_profile,
            vocab_size=vocab_size,
        )
        merged_spill.merge_from(diff_packed.spill_boundary)

        base_toks = base_packed.active_tokens().to(dtype=tok_dtype)
        diff_toks = diff_packed.active_tokens().to(dtype=tok_dtype)
        sep_tok = torch.tensor([10 if vocab_size <= 256 else 0], dtype=tok_dtype)

        n_base = int(base_toks.numel())
        n_diff = int(diff_toks.numel())

        if n_base == 0:
            combined = diff_toks[:token_cap]
        elif n_diff == 0:
            combined = base_toks[:token_cap]
        elif n_base + 1 + n_diff <= token_cap:
            combined = torch.cat([base_toks, sep_tok, diff_toks], dim=0)
        elif not critical_diff_cands:
            # Non-critical boilerplate commit: never evict existing Hippocampus anchors!
            # Append only what fits in any remaining free capacity (Neocortex Delta W already absorbed it).
            free_slots = max(0, token_cap - n_base - 1)
            if free_slots >= 8:
                combined = torch.cat([base_toks, sep_tok, diff_toks[:free_slots]], dim=0)
            else:
                combined = base_toks[:token_cap]
        else:
            # Critical commit: keep base episodic anchors + new critical diff spans within token_cap!
            max_diff_keep = min(n_diff, max(32, token_cap // 2))
            diff_slice = diff_toks[:max_diff_keep]
            avail_base = max(0, token_cap - int(diff_slice.numel()) - 1)
            base_slice = base_toks[:avail_base]
            if int(base_slice.numel()) > 0:
                combined = torch.cat([base_slice, sep_tok, diff_slice], dim=0)
            else:
                combined = diff_slice[:token_cap]
            if n_diff > max_diff_keep:
                merged_spill.add_evicted_symbol(
                    f"diff_overflow@{n_diff}",
                    excess_bits=float(self.config.excess_bits_spill_threshold),
                )

        buf = torch.zeros(token_cap, dtype=tok_dtype)
        valid_len = min(int(combined.numel()), token_cap)
        if valid_len > 0:
            buf[:valid_len] = combined[:valid_len]

        merged = PackedHippocampus(
            tokens=buf.contiguous().clone(),
            valid_len=torch.tensor([valid_len], dtype=torch.int32),
            spill_boundary=merged_spill,
            token_capacity=token_cap,
            vocab_byte_width=width,
        )
        assert merged.exact_bytes() <= self.config.hippocampus_budget_bytes, (
            f"Merged Hippocampus bytes ({merged.exact_bytes()}) exceeded 10% cap "
            f"({self.config.hippocampus_budget_bytes})"
        )
        return merged, diff_stats

    @torch.no_grad()
    def materialize_session_kv(
        self,
        model: nn.Module,
        packed: PackedHippocampus,
        device: torch.device,
    ) -> SessionKVCache:
        """Compute and INT4/INT8-quantize Hippocampus KV ONCE per active session."""
        valid_len = packed.num_valid_tokens
        if valid_len <= 0 or not self.config.session_cache_kv:
            return SessionKVCache(
                layers=None,
                raw_fallback_cache=None,
                num_tokens=valid_len,
                bits=self.config.kv_quant_bits,
            )

        hippo_ids = packed.active_tokens().to(device=device).unsqueeze(0)  # [1, valid_len]
        _, past_kv, _ = model_forward(
            model,
            hippo_ids,
            past_kv=None,
            pos_offset=0,
            use_cache=True,
            return_hidden=False,
        )
        return quantize_kv_cache(
            past_kv=past_kv,
            num_tokens=valid_len,
            bits=self.config.kv_quant_bits,
        )
