# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions derived from / inspired by HorizonKV (HKV) NVMe L4 block storage
# architecture:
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

"""File-aligned update_diff() tombstone manifest and HMAC-SHA256 signing.

Implements an immutable parent-base + child-delta-append block lineage so
concurrent readers on a parent commit NEVER see in-place writes from a child
diff commit, while modified and deleted file block ranges are tombstoned and
masked to ``-inf`` before ``QSAIndexer`` top-K selection (zero stale-code
ghosting).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union


MANIFEST_SCHEMA_VERSION: int = 1


class PartitionTamperError(RuntimeError):
    """Fail-closed exception raised on HMAC mismatch, missing/corrupt files, or replay."""


def compute_partition_id(
    secret: bytes,
    tenant_id: str,
    repo_id: str,
    commit_sha: str,
) -> str:
    """Derive per-tenant / per-repo / per-commit HMAC-SHA256 partition identifier."""
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("secret must be non-empty bytes")
    if not tenant_id or not repo_id or not commit_sha:
        raise ValueError("tenant_id, repo_id, and commit_sha must be non-empty strings")
    payload = f"{tenant_id}|{repo_id}|{commit_sha}".encode("utf-8")
    return hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()


def compute_tenant_bucket(secret: bytes, tenant_id: str) -> str:
    """Derive opaque directory bucket name for a tenant (no plaintext tenant_id on disk)."""
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("secret must be non-empty bytes")
    if not tenant_id:
        raise ValueError("tenant_id must be non-empty")
    payload = f"tenant|{tenant_id}".encode("utf-8")
    return hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()[:32]


@dataclass(frozen=True)
class SegmentRef:
    """Immutable reference to one contiguous range of blocks stored in a partition."""

    partition_id: str
    start_block: int
    num_blocks: int
    file_prefix: str = "L"

    def __post_init__(self) -> None:
        if not self.partition_id:
            raise ValueError("SegmentRef.partition_id must be non-empty")
        if self.start_block < 0:
            raise ValueError(f"SegmentRef.start_block must be >= 0, got {self.start_block}")
        if self.num_blocks < 0:
            raise ValueError(f"SegmentRef.num_blocks must be >= 0, got {self.num_blocks}")
        if self.file_prefix not in ("L", "delta_L"):
            raise ValueError(f"SegmentRef.file_prefix must be 'L' or 'delta_L', got {self.file_prefix!r}")

    @property
    def end_block(self) -> int:
        return self.start_block + self.num_blocks

    @property
    def is_delta(self) -> bool:
        return self.file_prefix != "L"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "partition_id": self.partition_id,
            "start_block": int(self.start_block),
            "num_blocks": int(self.num_blocks),
            "file_prefix": self.file_prefix,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SegmentRef":
        try:
            return cls(
                partition_id=str(data["partition_id"]),
                start_block=int(data["start_block"]),
                num_blocks=int(data["num_blocks"]),
                file_prefix=str(data.get("file_prefix", "L")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PartitionTamperError(f"Malformed SegmentRef in manifest: {exc}") from exc


@dataclass
class FileBlockManifest:
    """HMAC-SHA256-sealed manifest mapping repo files to NVMe L4 block ranges and tombstones."""

    partition_id: str
    tenant_id: str
    repo_id: str
    commit_sha: str
    file_block_ranges: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    total_blocks: int = 0
    tombstoned_blocks: Set[int] = field(default_factory=set)
    pinned_block_ids: List[int] = field(default_factory=list)
    parent_partition_id: Optional[str] = None
    ssm_checkpoint_path: str = ""
    compaction_tombstone_threshold: float = 0.25
    segments: List[SegmentRef] = field(default_factory=list)
    layout: Dict[str, int] = field(default_factory=dict)
    file_metadata: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    created_at_unix: float = field(default_factory=lambda: round(time.time(), 6))
    schema_version: int = MANIFEST_SCHEMA_VERSION
    hmac_tag: str = ""
    # v1.1.0 optional authenticated extensions (omitted from JSON when empty for v1.0.0 HMAC parity)
    hot_state_path: str = ""
    hot_state_sha256: str = ""
    hot_state_bytes: int = 0
    sbox_group_size: int = 0

    def __post_init__(self) -> None:
        normalized_ranges: Dict[str, Tuple[int, int]] = {}
        for path, rng in self.file_block_ranges.items():
            b0, b1 = int(rng[0]), int(rng[1])
            if b0 < 0 or b1 < b0:
                raise ValueError(f"Invalid block range for {path!r}: ({b0}, {b1})")
            normalized_ranges[str(path)] = (b0, b1)
        self.file_block_ranges = normalized_ranges
        self.total_blocks = int(self.total_blocks)
        if self.total_blocks < 0:
            raise ValueError(f"total_blocks must be >= 0, got {self.total_blocks}")
        self.tombstoned_blocks = {int(b) for b in self.tombstoned_blocks}
        self.pinned_block_ids = [int(b) for b in self.pinned_block_ids]
        self.compaction_tombstone_threshold = float(self.compaction_tombstone_threshold)
        if not (0.0 <= self.compaction_tombstone_threshold <= 1.0):
            raise ValueError(
                f"compaction_tombstone_threshold must be in [0.0, 1.0], got {self.compaction_tombstone_threshold}"
            )
        self.layout = {str(k): int(v) for k, v in self.layout.items()}

    @property
    def tombstone_ratio(self) -> float:
        """Fraction of total blocks currently tombstoned."""
        if self.total_blocks <= 0:
            return 0.0
        valid_tombstones = sum(1 for b in self.tombstoned_blocks if 0 <= b < self.total_blocks)
        return valid_tombstones / float(self.total_blocks)

    @property
    def needs_compaction(self) -> bool:
        """True strictly when ``tombstone_ratio > compaction_tombstone_threshold``."""
        return self.tombstone_ratio > self.compaction_tombstone_threshold

    @property
    def live_blocks(self) -> int:
        """Number of non-tombstoned blocks in ``[0, total_blocks)``."""
        if self.total_blocks <= 0:
            return 0
        valid_tombstones = sum(1 for b in self.tombstoned_blocks if 0 <= b < self.total_blocks)
        return max(0, self.total_blocks - valid_tombstones)

    def is_block_tombstoned(self, block_id: int) -> bool:
        return int(block_id) in self.tombstoned_blocks

    def effective_segments(self) -> List[SegmentRef]:
        """Return explicit segment list (synthesizing root segment if omitted)."""
        if self.segments:
            return list(self.segments)
        if self.total_blocks > 0:
            return [SegmentRef(self.partition_id, 0, self.total_blocks, "L")]
        return []

    def resolve_block_segment(self, block_id: int) -> Tuple[SegmentRef, int]:
        """Map a global block index to ``(SegmentRef, local_block_id)``."""
        bid = int(block_id)
        if bid < 0 or bid >= self.total_blocks:
            raise IndexError(f"block_id {bid} out of range [0, {self.total_blocks})")
        for seg in self.effective_segments():
            if seg.start_block <= bid < seg.end_block:
                return seg, bid - seg.start_block
        raise PartitionTamperError(
            f"block_id {bid} not covered by manifest segments (total_blocks={self.total_blocks})"
        )

    def build_invalid_block_mask_list(self, num_blocks: Optional[int] = None) -> List[bool]:
        """Pure-Python bool mask of length ``num_blocks`` (``True`` for tombstoned blocks)."""
        n = self.total_blocks if num_blocks is None else int(num_blocks)
        if n < 0:
            raise ValueError(f"num_blocks must be >= 0, got {n}")
        mask = [False] * n
        for b in self.tombstoned_blocks:
            if 0 <= b < n:
                mask[b] = True
        return mask

    def build_invalid_block_mask(
        self,
        num_blocks: Optional[int] = None,
        device: Any = None,
    ) -> Any:
        """Build ``torch.bool`` tensor ``[num_blocks]`` (``True`` for tombstoned blocks).

        Passed into ``QSAIndexer`` scoring to apply
        ``scores.masked_fill_(invalid_blk_mask, -float("inf"))`` before ``topk``.
        """
        import torch  # Lazy import so pure-stdlib tests work without PyTorch.

        n = self.total_blocks if num_blocks is None else int(num_blocks)
        if n < 0:
            raise ValueError(f"num_blocks must be >= 0, got {n}")
        mask = torch.zeros((n,), dtype=torch.bool, device="cpu")
        if self.tombstoned_blocks:
            in_range = sorted(b for b in self.tombstoned_blocks if 0 <= b < n)
            if in_range:
                idx = torch.tensor(in_range, dtype=torch.long, device="cpu")
                mask.index_fill_(0, idx, True)
        if device is not None:
            mask = mask.to(device=device)
        return mask

    def to_dict(self, include_hmac: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "partition_id": self.partition_id,
            "tenant_id": self.tenant_id,
            "repo_id": self.repo_id,
            "commit_sha": self.commit_sha,
            "file_block_ranges": {
                k: [int(v[0]), int(v[1])] for k, v in sorted(self.file_block_ranges.items())
            },
            "total_blocks": int(self.total_blocks),
            "tombstoned_blocks": sorted(int(b) for b in self.tombstoned_blocks),
            "pinned_block_ids": [int(b) for b in self.pinned_block_ids],
            "parent_partition_id": self.parent_partition_id,
            "ssm_checkpoint_path": self.ssm_checkpoint_path,
            "compaction_tombstone_threshold": float(self.compaction_tombstone_threshold),
            "tombstone_ratio": round(self.tombstone_ratio, 8),
            "needs_compaction": bool(self.needs_compaction),
            "segments": [seg.to_dict() for seg in self.effective_segments()],
            "layout": {str(k): int(v) for k, v in sorted(self.layout.items())},
            "file_metadata": self.file_metadata,
            "created_at_unix": float(self.created_at_unix),
        }
        if self.hot_state_path or self.hot_state_sha256 or self.hot_state_bytes > 0:
            payload["hot_state_path"] = str(self.hot_state_path)
            payload["hot_state_sha256"] = str(self.hot_state_sha256)
            payload["hot_state_bytes"] = int(self.hot_state_bytes)
        if self.sbox_group_size > 0:
            payload["sbox_group_size"] = int(self.sbox_group_size)
        if include_hmac:
            payload["hmac_tag"] = self.hmac_tag
        return payload

    def to_json(self, include_hmac: bool = True) -> str:
        return json.dumps(self.to_dict(include_hmac=include_hmac), sort_keys=True, indent=2)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FileBlockManifest":
        try:
            raw_ranges = data["file_block_ranges"]
            if not isinstance(raw_ranges, Mapping):
                raise TypeError("file_block_ranges must be a mapping")
            file_block_ranges: Dict[str, Tuple[int, int]] = {}
            for path, rng in raw_ranges.items():
                if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                    raise ValueError(f"Invalid range for {path!r}: {rng!r}")
                file_block_ranges[str(path)] = (int(rng[0]), int(rng[1]))

            raw_segments = data.get("segments", [])
            if not isinstance(raw_segments, list):
                raise TypeError("segments must be a list")
            segments = [SegmentRef.from_dict(s) for s in raw_segments]

            raw_layout = data.get("layout", {})
            if not isinstance(raw_layout, Mapping):
                raise TypeError("layout must be a mapping")
            layout = {str(k): int(v) for k, v in raw_layout.items()}

            raw_meta = data.get("file_metadata", {})
            if not isinstance(raw_meta, Mapping):
                raise TypeError("file_metadata must be a mapping")

            parent_pid = data.get("parent_partition_id")
            return cls(
                partition_id=str(data["partition_id"]),
                tenant_id=str(data["tenant_id"]),
                repo_id=str(data["repo_id"]),
                commit_sha=str(data["commit_sha"]),
                file_block_ranges=file_block_ranges,
                total_blocks=int(data["total_blocks"]),
                tombstoned_blocks={int(b) for b in data.get("tombstoned_blocks", [])},
                pinned_block_ids=[int(b) for b in data.get("pinned_block_ids", [])],
                parent_partition_id=None if parent_pid is None else str(parent_pid),
                ssm_checkpoint_path=str(data.get("ssm_checkpoint_path", "")),
                compaction_tombstone_threshold=float(data.get("compaction_tombstone_threshold", 0.25)),
                segments=segments,
                layout=layout,
                file_metadata=dict(raw_meta),
                created_at_unix=float(data.get("created_at_unix", 0.0)),
                schema_version=int(data.get("schema_version", MANIFEST_SCHEMA_VERSION)),
                hmac_tag=str(data.get("hmac_tag", "")),
                hot_state_path=str(data.get("hot_state_path", "")),
                hot_state_sha256=str(data.get("hot_state_sha256", "")),
                hot_state_bytes=int(data.get("hot_state_bytes", 0)),
                sbox_group_size=int(data.get("sbox_group_size", 0)),
            )
        except PartitionTamperError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise PartitionTamperError(f"Malformed FileBlockManifest: {exc}") from exc

    @classmethod
    def from_json(cls, raw: str) -> "FileBlockManifest":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PartitionTamperError(f"Invalid JSON in manifest: {exc}") from exc
        if not isinstance(data, Mapping):
            raise PartitionTamperError("Manifest JSON root must be an object")
        return cls.from_dict(data)

    @classmethod
    def load_and_verify(
        cls,
        path: str,
        secret: bytes,
        expected_tenant_id: Optional[str] = None,
        expected_repo_id: Optional[str] = None,
        expected_commit_sha: Optional[str] = None,
    ) -> "FileBlockManifest":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as exc:
            raise PartitionTamperError(f"Unable to read manifest at {path!r}: {exc}") from exc
        manifest = cls.from_json(raw)
        verify_manifest(
            manifest,
            secret=secret,
            expected_tenant_id=expected_tenant_id,
            expected_repo_id=expected_repo_id,
            expected_commit_sha=expected_commit_sha,
        )
        return manifest


def canonical_manifest_bytes(manifest_dict: Mapping[str, Any]) -> bytes:
    """Produce canonical deterministic JSON bytes over all manifest fields except ``hmac_tag``."""
    stripped = {k: v for k, v in manifest_dict.items() if k != "hmac_tag"}
    return json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_manifest(manifest: FileBlockManifest, secret: bytes) -> str:
    """Compute and attach HMAC-SHA256 tag to ``manifest``."""
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("secret must be non-empty bytes")
    payload = canonical_manifest_bytes(manifest.to_dict(include_hmac=False))
    tag = hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()
    manifest.hmac_tag = tag
    return tag


def verify_manifest(
    manifest: FileBlockManifest,
    secret: bytes,
    expected_tenant_id: Optional[str] = None,
    expected_repo_id: Optional[str] = None,
    expected_commit_sha: Optional[str] = None,
) -> bool:
    """Fail-closed verification of manifest HMAC, partition binding, and segment contiguity."""
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise PartitionTamperError("Missing or empty HMAC verification secret")
    if not manifest.hmac_tag:
        raise PartitionTamperError("Manifest is missing hmac_tag")

    payload = canonical_manifest_bytes(manifest.to_dict(include_hmac=False))
    expected_tag = hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_tag, manifest.hmac_tag):
        raise PartitionTamperError("Manifest HMAC-SHA256 verification failed")

    expected_pid = compute_partition_id(
        bytes(secret),
        manifest.tenant_id,
        manifest.repo_id,
        manifest.commit_sha,
    )
    if not hmac.compare_digest(expected_pid, manifest.partition_id):
        raise PartitionTamperError("Manifest partition_id does not match HMAC(tenant|repo|commit)")

    if expected_tenant_id is not None and manifest.tenant_id != expected_tenant_id:
        raise PartitionTamperError("Manifest tenant_id mismatch (cross-tenant replay rejected)")
    if expected_repo_id is not None and manifest.repo_id != expected_repo_id:
        raise PartitionTamperError("Manifest repo_id mismatch")
    if expected_commit_sha is not None and manifest.commit_sha != expected_commit_sha:
        raise PartitionTamperError("Manifest commit_sha mismatch")

    # Validate segment coverage is strictly contiguous over [0, total_blocks).
    cursor = 0
    for seg in manifest.effective_segments():
        if seg.start_block != cursor:
            raise PartitionTamperError(
                f"Non-contiguous manifest segment: expected start_block={cursor}, got {seg.start_block}"
            )
        cursor = seg.end_block
    if cursor != manifest.total_blocks:
        raise PartitionTamperError(
            f"Manifest segments cover {cursor} blocks != total_blocks={manifest.total_blocks}"
        )

    return True


def build_invalid_block_mask(
    manifest: FileBlockManifest,
    num_blocks: Optional[int] = None,
    device: Any = None,
) -> Any:
    """Module-level convenience wrapper for ``manifest.build_invalid_block_mask``."""
    return manifest.build_invalid_block_mask(num_blocks=num_blocks, device=device)


@dataclass
class DiffCommitPlan:
    """Immutable-base + child-delta plan produced by ``prepare_diff_commit()``."""

    parent_partition_id: str
    child_partition_id: str
    tenant_id: str
    repo_id: str
    parent_commit_sha: str
    new_commit_sha: str
    modified_files: Tuple[str, ...]
    deleted_files: Tuple[str, ...]
    newly_tombstoned_blocks: Set[int]
    tombstoned_blocks: Set[int]
    retained_file_block_ranges: Dict[str, Tuple[int, int]]
    retained_pinned_block_ids: List[int]
    parent_segments: List[SegmentRef]
    delta_start_block: int
    parent_ssm_checkpoint_path: str
    compaction_tombstone_threshold: float
    retained_file_metadata: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def estimated_tombstone_ratio(self, delta_num_blocks: int = 0) -> float:
        total = self.delta_start_block + max(0, int(delta_num_blocks))
        if total <= 0:
            return 0.0
        return len(self.tombstoned_blocks) / float(total)

    def estimated_needs_compaction(self, delta_num_blocks: int = 0) -> bool:
        return self.estimated_tombstone_ratio(delta_num_blocks) > self.compaction_tombstone_threshold

    def finalize_manifest(
        self,
        added_file_block_ranges: Mapping[str, Tuple[int, int]],
        delta_num_blocks: int,
        ssm_checkpoint_path: str,
        layout: Mapping[str, int],
        new_pinned_block_ids: Optional[Sequence[int]] = None,
        max_pinned_blocks: Optional[int] = None,
        added_file_metadata: Optional[Mapping[str, Dict[str, Any]]] = None,
        secret: Optional[bytes] = None,
        hot_state_path: str = "",
        hot_state_sha256: str = "",
        hot_state_bytes: int = 0,
        sbox_group_size: int = 0,
    ) -> FileBlockManifest:
        """Assemble (and optionally HMAC-sign) the child ``FileBlockManifest``.

        Parent segments remain untouched & immutable at ``[0, delta_start_block)``.
        New blocks from ``modified_files`` live exclusively in the child's
        ``delta_L{li}.{kv,idx,scl}`` files at ``[delta_start_block, total_blocks)``.
        """
        delta_n = int(delta_num_blocks)
        if delta_n < 0:
            raise ValueError(f"delta_num_blocks must be >= 0, got {delta_n}")
        total_blocks = self.delta_start_block + delta_n

        merged_ranges = dict(self.retained_file_block_ranges)
        for path, (b0, b1) in added_file_block_ranges.items():
            b0_i, b1_i = int(b0), int(b1)
            if b0_i < self.delta_start_block or b1_i > total_blocks or b1_i < b0_i:
                raise ValueError(
                    f"Added range ({b0_i}, {b1_i}) for {path!r} outside child delta "
                    f"[{self.delta_start_block}, {total_blocks})"
                )
            merged_ranges[str(path)] = (b0_i, b1_i)

        segments = list(self.parent_segments)
        if delta_n > 0:
            segments.append(
                SegmentRef(
                    partition_id=self.child_partition_id,
                    start_block=self.delta_start_block,
                    num_blocks=delta_n,
                    file_prefix="delta_L",
                )
            )

        # Preserve non-tombstoned pinned blocks and append newly pinned delta blocks.
        merged_pins: List[int] = []
        seen_pins: Set[int] = set()
        for b in self.retained_pinned_block_ids:
            if b not in self.tombstoned_blocks and 0 <= b < total_blocks and b not in seen_pins:
                seen_pins.add(b)
                merged_pins.append(b)
        if new_pinned_block_ids:
            for b_raw in new_pinned_block_ids:
                b = int(b_raw)
                if b not in self.tombstoned_blocks and 0 <= b < total_blocks and b not in seen_pins:
                    seen_pins.add(b)
                    merged_pins.append(b)
        if max_pinned_blocks is not None and max_pinned_blocks >= 0:
            merged_pins = merged_pins[:max_pinned_blocks]

        merged_meta = dict(self.retained_file_metadata)
        if added_file_metadata:
            for k, v in added_file_metadata.items():
                merged_meta[str(k)] = dict(v)

        manifest = FileBlockManifest(
            partition_id=self.child_partition_id,
            tenant_id=self.tenant_id,
            repo_id=self.repo_id,
            commit_sha=self.new_commit_sha,
            file_block_ranges=merged_ranges,
            total_blocks=total_blocks,
            tombstoned_blocks=set(self.tombstoned_blocks),
            pinned_block_ids=merged_pins,
            parent_partition_id=self.parent_partition_id,
            ssm_checkpoint_path=ssm_checkpoint_path,
            compaction_tombstone_threshold=self.compaction_tombstone_threshold,
            segments=segments,
            layout={str(k): int(v) for k, v in layout.items()},
            file_metadata=merged_meta,
            hot_state_path=str(hot_state_path),
            hot_state_sha256=str(hot_state_sha256),
            hot_state_bytes=int(hot_state_bytes),
            sbox_group_size=int(sbox_group_size),
        )
        if secret is not None:
            sign_manifest(manifest, secret)
        return manifest


def _extract_file_paths(items: Sequence[Union[str, Tuple[str, Any]]]) -> Tuple[str, ...]:
    paths: List[str] = []
    seen: Set[str] = set()
    for item in items:
        path = str(item[0]) if isinstance(item, (tuple, list)) else str(item)
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return tuple(paths)


def prepare_diff_commit(
    parent_manifest: FileBlockManifest,
    modified_files: Sequence[Union[str, Tuple[str, Any]]],
    deleted_files: Sequence[str],
    new_commit_sha: str,
    secret: bytes,
    compaction_tombstone_threshold: Optional[float] = None,
) -> DiffCommitPlan:
    """Plan an immutable-base + child-delta diff commit with zero stale-code ghosting.

    Computes the exact union of old ``file_block_ranges`` for all modified and
    deleted files into ``tombstoned_blocks``, strips tombstoned blocks from
    ``pinned_block_ids``, and isolates all new writes into child delta files
    starting at ``delta_start_block = parent_manifest.total_blocks``.
    """
    if not new_commit_sha:
        raise ValueError("new_commit_sha must be non-empty")
    if new_commit_sha == parent_manifest.commit_sha:
        raise ValueError(
            "new_commit_sha must differ from parent commit_sha so immutable parent base is never overwritten"
        )

    mod_paths = _extract_file_paths(modified_files)
    del_paths = _extract_file_paths(deleted_files)
    overlap = set(mod_paths) & set(del_paths)
    if overlap:
        raise ValueError(f"Files cannot appear in both modified_files and deleted_files: {sorted(overlap)}")

    invalidated_paths = set(mod_paths) | set(del_paths)
    newly_tombstoned: Set[int] = set()
    for path in invalidated_paths:
        if path in parent_manifest.file_block_ranges:
            b0, b1 = parent_manifest.file_block_ranges[path]
            newly_tombstoned.update(range(b0, b1))

    all_tombstoned = set(parent_manifest.tombstoned_blocks) | newly_tombstoned
    retained_ranges = {
        path: rng
        for path, rng in parent_manifest.file_block_ranges.items()
        if path not in invalidated_paths
    }
    retained_meta = {
        path: dict(meta)
        for path, meta in parent_manifest.file_metadata.items()
        if path not in invalidated_paths
    }
    retained_pins = [b for b in parent_manifest.pinned_block_ids if b not in all_tombstoned]

    child_pid = compute_partition_id(
        secret=secret,
        tenant_id=parent_manifest.tenant_id,
        repo_id=parent_manifest.repo_id,
        commit_sha=new_commit_sha,
    )
    threshold = (
        parent_manifest.compaction_tombstone_threshold
        if compaction_tombstone_threshold is None
        else float(compaction_tombstone_threshold)
    )

    return DiffCommitPlan(
        parent_partition_id=parent_manifest.partition_id,
        child_partition_id=child_pid,
        tenant_id=parent_manifest.tenant_id,
        repo_id=parent_manifest.repo_id,
        parent_commit_sha=parent_manifest.commit_sha,
        new_commit_sha=new_commit_sha,
        modified_files=mod_paths,
        deleted_files=del_paths,
        newly_tombstoned_blocks=newly_tombstoned,
        tombstoned_blocks=all_tombstoned,
        retained_file_block_ranges=retained_ranges,
        retained_pinned_block_ids=retained_pins,
        parent_segments=parent_manifest.effective_segments(),
        delta_start_block=parent_manifest.total_blocks,
        parent_ssm_checkpoint_path=parent_manifest.ssm_checkpoint_path,
        compaction_tombstone_threshold=threshold,
        retained_file_metadata=retained_meta,
    )
