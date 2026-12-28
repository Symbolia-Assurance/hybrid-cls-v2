# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Stage 4: Calibrated O(1) Whole-Symbol Spill Boundary.

Replaces saturated 128-bit overlapping 5-gram Bloom filters (which hit 100% decoy FPR
on clean code) with a >= 64 B (default 128 B = 1,024-bit) whole-symbol Bloom filter
hashing ONLY whole evicted identifiers, bindings, or canonical span keys (1 insertion
per distinct evicted symbol), paired with:
  - excess_dropped_bits (bits above ambient manifold)
  - evicted_symbol_count
  - noise_shed_ratio
  - 1-bit BLOOM_SATURATED -> GLOBAL_SPILL fuse (trips at > 50% popcount)
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import torch

_VALID_STATUSES = ("WITHIN_CAPACITY", "NOISE_SHED", "CAPACITY_EXCEEDED")
_SYMBOL_CLEAN_RE = re.compile(r"\s+")


def normalize_symbol(symbol: str) -> str:
    """Canonicalize a whole symbol / identifier / binding key for Bloom hashing."""
    s = _SYMBOL_CLEAN_RE.sub(" ", symbol.strip())
    return s


@dataclass(frozen=True)
class SpillDecision:
    """Explicit O(1) overflow / escalation decision emitted by Stage 4."""

    status: str
    should_escalate_to_ol: bool
    evicted_symbol_hit: bool
    bloom_saturated: bool
    bloom_fill_ratio: float
    excess_dropped_bits: float
    noise_shed_ratio: float
    evicted_symbol_count: int = 0
    matched_symbols: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"Invalid SpillDecision status: {self.status!r}")

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "should_escalate_to_ol": bool(self.should_escalate_to_ol),
            "evicted_symbol_hit": bool(self.evicted_symbol_hit),
            "bloom_saturated": bool(self.bloom_saturated),
            "bloom_fill_ratio": float(self.bloom_fill_ratio),
            "excess_dropped_bits": float(self.excess_dropped_bits),
            "noise_shed_ratio": float(self.noise_shed_ratio),
            "evicted_symbol_count": int(self.evicted_symbol_count),
            "matched_symbols": list(self.matched_symbols),
        }


class WholeSymbolSpillBoundary:
    """Fixed-size O(1) whole-symbol Bloom filter + overflow telemetry + saturation fuse.

    Physical tensor storage is strictly fixed at `bloom_bytes + 16` bytes:
      - `bloom`: uint8[bloom_bytes]  (default 128 B = 1,024 bits)
      - `stats`: float32[4]          ([evicted_symbol_count, excess_dropped_bits,
                                       noise_shed_ratio, bloom_saturated_fuse])
    """

    def __init__(
        self,
        bloom_bytes: int = 128,
        saturation_threshold: float = 0.50,
        num_hashes: int = 4,
        excess_bits_threshold: float = 48.0,
        noise_dominant_threshold: float = 0.80,
        bloom_tensor: Optional[torch.Tensor] = None,
        stats_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        if bloom_bytes < 64:
            raise ValueError(f"bloom_bytes must be >= 64, got {bloom_bytes}")
        if num_hashes < 2 or num_hashes > 8:
            raise ValueError(f"num_hashes must be in [2, 8], got {num_hashes}")

        self.bloom_bytes = int(bloom_bytes)
        self.num_bits = self.bloom_bytes * 8
        self.saturation_threshold = float(saturation_threshold)
        self.num_hashes = int(num_hashes)
        self.excess_bits_threshold = float(excess_bits_threshold)
        self.noise_dominant_threshold = float(noise_dominant_threshold)

        if bloom_tensor is not None:
            if bloom_tensor.dtype != torch.uint8 or int(bloom_tensor.numel()) != self.bloom_bytes:
                raise ValueError(
                    f"Expected uint8[{self.bloom_bytes}] bloom_tensor, got "
                    f"{bloom_tensor.dtype}{tuple(bloom_tensor.shape)}"
                )
            self.bloom = bloom_tensor.detach().cpu().contiguous().clone()
        else:
            self.bloom = torch.zeros(self.bloom_bytes, dtype=torch.uint8)

        if stats_tensor is not None:
            if stats_tensor.dtype != torch.float32 or int(stats_tensor.numel()) != 4:
                raise ValueError(
                    f"Expected float32[4] stats_tensor, got "
                    f"{stats_tensor.dtype}{tuple(stats_tensor.shape)}"
                )
            self.stats = stats_tensor.detach().cpu().contiguous().clone()
        else:
            self.stats = torch.zeros(4, dtype=torch.float32)

    def _hash_positions(self, symbol: str) -> Tuple[int, ...]:
        """Deterministic Kirsch-Mitzenmacher double hashing via BLAKE2b over whole symbol."""
        norm = normalize_symbol(symbol)
        digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
        h1, h2 = struct.unpack("<QQ", digest)
        # Ensure h2 is odd / non-zero to guarantee full-cycle probing modulo num_bits
        h2 = (h2 | 1) % self.num_bits
        if h2 == 0:
            h2 = 1
        m = self.num_bits
        return tuple((h1 + i * h2) % m for i in range(self.num_hashes))

    def _bit_is_set(self, bit_idx: int) -> bool:
        return bool((int(self.bloom[bit_idx >> 3].item()) >> (bit_idx & 7)) & 1)

    def _set_bit(self, bit_idx: int) -> None:
        byte_idx = bit_idx >> 3
        cur = int(self.bloom[byte_idx].item())
        self.bloom[byte_idx] = cur | (1 << (bit_idx & 7))

    def contains_symbol(self, symbol: str) -> bool:
        """Return True iff all k Bloom bit positions for the whole symbol are set."""
        norm = normalize_symbol(symbol)
        if not norm:
            return False
        if int(self.stats[0].item()) <= 0 and int(self.bloom.sum().item()) == 0:
            return False
        for pos in self._hash_positions(norm):
            if not self._bit_is_set(pos):
                return False
        return True

    def add_evicted_symbol(self, symbol: str, excess_bits: float = 0.0) -> bool:
        """Insert one whole evicted symbol (1 insertion, never n-grams).

        Returns True if the symbol was newly added (not already present in Bloom).
        Updates evicted_symbol_count, excess_dropped_bits, and the 1-bit saturation fuse.
        """
        norm = normalize_symbol(symbol)
        if not norm:
            return False

        already_present = self.contains_symbol(norm)
        for pos in self._hash_positions(norm):
            self._set_bit(pos)

        if not already_present:
            self.stats[0] = float(self.stats[0].item()) + 1.0
        if excess_bits > 0.0:
            self.stats[1] = float(self.stats[1].item()) + float(excess_bits)

        if self.bloom_fill_ratio > self.saturation_threshold:
            self.stats[3] = 1.0

        return not already_present

    def add_evicted_symbols(
        self, symbols: Iterable[Tuple[str, float]]
    ) -> int:
        """Batch-insert (symbol, excess_bits) pairs. Returns count of newly inserted symbols."""
        added = 0
        for sym, bits in symbols:
            if self.add_evicted_symbol(sym, bits):
                added += 1
        return added

    def set_noise_shed_ratio(self, ratio: float) -> None:
        self.stats[2] = float(max(0.0, min(1.0, ratio)))

    def merge_from(self, other: "WholeSymbolSpillBoundary") -> None:
        """Merge another O(1) spill boundary into self (bitwise-OR Bloom + conservative stats)."""
        if other.bloom_bytes != self.bloom_bytes:
            raise ValueError(
                f"Cannot merge WholeSymbolSpillBoundary of mismatched size "
                f"({self.bloom_bytes} vs {other.bloom_bytes})"
            )
        self.bloom = torch.bitwise_or(self.bloom, other.bloom).detach().cpu().contiguous().clone()
        self.stats[0] = float(self.stats[0].item()) + float(other.stats[0].item())
        self.stats[1] = float(self.stats[1].item()) + float(other.stats[1].item())
        if other.bloom_saturated or (self.bloom_fill_ratio > self.saturation_threshold):
            self.stats[3] = 1.0

    @property
    def evicted_symbol_count(self) -> int:
        return int(round(float(self.stats[0].item())))

    @property
    def excess_dropped_bits(self) -> float:
        return float(self.stats[1].item())

    @property
    def noise_shed_ratio(self) -> float:
        return float(self.stats[2].item())

    @property
    def popcount(self) -> int:
        return int(sum(bin(int(b)).count("1") for b in self.bloom.tolist()))

    @property
    def bloom_fill_ratio(self) -> float:
        return float(self.popcount) / float(self.num_bits)

    @property
    def bloom_saturated(self) -> bool:
        return bool(self.stats[3].item() >= 0.5) or (
            self.bloom_fill_ratio > self.saturation_threshold
        )

    def exact_bytes(self) -> int:
        """Exact physical storage bytes of this O(1) spill boundary."""
        return int(self.bloom.untyped_storage().nbytes() + self.stats.untyped_storage().nbytes())

    def evaluate(
        self, query_symbols: Optional[Sequence[str]] = None
    ) -> SpillDecision:
        """Evaluate O(1) boundary state and optional query symbols into a SpillDecision."""
        fill_ratio = self.bloom_fill_ratio
        saturated = self.bloom_saturated
        evicted_count = self.evicted_symbol_count
        dropped_bits = self.excess_dropped_bits
        noise_ratio = self.noise_shed_ratio

        matched: List[str] = []
        if query_symbols:
            for sym in query_symbols:
                norm = normalize_symbol(sym)
                if norm and self.contains_symbol(norm):
                    matched.append(norm)

        evicted_hit = len(matched) > 0

        if saturated:
            # 1-bit BLOOM_SATURATED -> GLOBAL_SPILL fail-closed escalation!
            return SpillDecision(
                status="CAPACITY_EXCEEDED",
                should_escalate_to_ol=True,
                evicted_symbol_hit=evicted_hit,
                bloom_saturated=True,
                bloom_fill_ratio=fill_ratio,
                excess_dropped_bits=dropped_bits,
                noise_shed_ratio=noise_ratio,
                evicted_symbol_count=evicted_count,
                matched_symbols=tuple(matched),
            )

        has_targeted_query = bool(query_symbols) and any(
            bool(normalize_symbol(s)) for s in query_symbols
        )
        # Targeted symbol queries use the calibrated Whole-Symbol Bloom + saturation fuse:
        # escalate iff bloom_saturated (handled above) OR a queried symbol hit the evicted Bloom.
        # Untargeted queries (no query_symbols) conservatively escalate if excess dropped bits >= threshold.
        if evicted_hit or ((not has_targeted_query) and (dropped_bits >= self.excess_bits_threshold)):
            return SpillDecision(
                status="CAPACITY_EXCEEDED",
                should_escalate_to_ol=True,
                evicted_symbol_hit=evicted_hit,
                bloom_saturated=False,
                bloom_fill_ratio=fill_ratio,
                excess_dropped_bits=dropped_bits,
                noise_shed_ratio=noise_ratio,
                evicted_symbol_count=evicted_count,
                matched_symbols=tuple(matched),
            )

        if noise_ratio >= self.noise_dominant_threshold and evicted_count == 0:
            return SpillDecision(
                status="NOISE_SHED",
                should_escalate_to_ol=False,
                evicted_symbol_hit=False,
                bloom_saturated=False,
                bloom_fill_ratio=fill_ratio,
                excess_dropped_bits=dropped_bits,
                noise_shed_ratio=noise_ratio,
                evicted_symbol_count=evicted_count,
                matched_symbols=(),
            )

        return SpillDecision(
            status="WITHIN_CAPACITY",
            should_escalate_to_ol=False,
            evicted_symbol_hit=False,
            bloom_saturated=False,
            bloom_fill_ratio=fill_ratio,
            excess_dropped_bits=dropped_bits,
            noise_shed_ratio=noise_ratio,
            evicted_symbol_count=evicted_count,
            matched_symbols=(),
        )

    def to_bytes(self) -> bytes:
        """Serialize fixed-size Bloom + stats payload."""
        header = struct.pack(
            "<IIffff",
            self.bloom_bytes,
            self.num_hashes,
            self.saturation_threshold,
            self.excess_bits_threshold,
            self.noise_dominant_threshold,
            0.0,
        )
        stats_bytes = struct.pack("<4f", *[float(x) for x in self.stats.tolist()])
        return header + stats_bytes + bytes(self.bloom.tolist())

    @classmethod
    def from_bytes(cls, data: bytes) -> "WholeSymbolSpillBoundary":
        if len(data) < 40:
            raise ValueError("Truncated WholeSymbolSpillBoundary payload")
        bloom_bytes, num_hashes, sat_thr, exc_thr, noise_thr, _ = struct.unpack(
            "<IIffff", data[:24]
        )
        stats_vals = struct.unpack("<4f", data[24:40])
        bloom_raw = data[40 : 40 + bloom_bytes]
        if len(bloom_raw) != bloom_bytes:
            raise ValueError("Truncated Bloom buffer in WholeSymbolSpillBoundary payload")
        bloom_t = torch.tensor(list(bloom_raw), dtype=torch.uint8)
        stats_t = torch.tensor(list(stats_vals), dtype=torch.float32)
        return cls(
            bloom_bytes=bloom_bytes,
            saturation_threshold=sat_thr,
            num_hashes=num_hashes,
            excess_bits_threshold=exc_thr,
            noise_dominant_threshold=noise_thr,
            bloom_tensor=bloom_t,
            stats_tensor=stats_t,
        )
