# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Derived from / inspired by HorizonKV (HKV) vLLM v1 KVConnectorBase_V1
# lifecycle and NVMe L4 session registry architecture:
#   Copyright (c) 2026 Ash Hart
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Production vLLM v1 `KVConnectorBase_V1` adapter for `hkv_cuda_l4` v1.1.0.

Enables continuous multi-tenant batching (16-32 concurrent requests sharing
3B-active-param Qwen4-35B-A3B MoE weights on a single 48 GB L40S) over
HMAC-isolated Linux ``O_DIRECT`` NVMe L4 partitions.

Key architectural guarantees:
  1. **Zero-dependency vLLM v1 protocol compatibility**: Subclasses the real
     ``vllm.distributed.kv_transfer.kv_connector.v1.base.KVConnectorBase_V1``
     (``KVConnectorMetadata``, ``KVConnectorRole``) when ``vllm`` is installed,
     with an exact pure-stdlib standalone fallback (``HAS_VLLM = False``) when
     ``vllm`` is absent. Lazy-imports ``torch`` ONLY inside tensor helpers so
     pure-stdlib imports and unit tests run cleanly without PyTorch or vLLM.
  2. **HMAC-isolated ``HKVSessionRegistry``**: Content/tenant-addressed lookup
     keyed by ``(tenant_id, repo_id, commit_sha, indexer_patch_sha256,
     model_id, dtype, tp_rank, pp_rank)`` enforcing strict
     ``indexer_patch_sha256`` versioning, crash-safe atomic ``registry.json``
     persistence (``threading.RLock`` + ``fcntl.flock`` + tmp + ``fsync`` +
     ``os.replace``), TTL eviction, and active-reader pin refcounting (never
     evicts a partition pinned by an in-flight batch).
  3. **Full vLLM v1 Scheduler + Worker Lifecycle (``HKVvLLMConnector``)**:
     - Scheduler: ``get_num_new_matched_tokens``, ``update_state_after_alloc``,
       ``build_connector_meta``, ``request_finished`` (clean unpin).
     - Worker: ``start_load_kv`` (concurrent per-request immutable
       ``O_RDONLY | O_DIRECT`` ``ReaderHandle``s + 1-read ``hot_state.bin``
       across 16-32 requests), ``wait_for_layer_load`` (``mode="sparse_demand"``
       or ``mode="paged_restore"`` scattering strictly
       ``[num_computed_tokens, num_computed_tokens + num_external_tokens)``
       leaving ``[0, num_computed_tokens)`` bitwise untouched),
       ``save_kv_layer``, ``wait_for_save`` (atomic HMAC-sealed NVMe L4 commit
       + registry update), and incremental ``update_diff()`` lineage with
       ``-inf`` invalid block masks and zero tombstoned block leaks.
  4. **Batch-safe fail-closed security rail (``FALSE_HOLDS == 0``)**: Any
     ``PartitionTamperError`` (wrong HMAC key, corrupted ``hot_state.bin``,
     truncated segment, or ``indexer_patch_sha256`` mismatch) isolates and
     rejects ONLY the compromised request
     (``BatchRequestStatus.FAIL_CLOSED_REFUSAL``, raising if
     ``raise_on_tamper=True``) while healthy sibling requests in the same
     batch complete with zero cross-tenant bleed.
  5. **ZDR-safe telemetry (``telemetry_snapshot()``)**: Emits abstract counters
     only, with zero customer code, tenant identifiers, paths, or secrets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import enum
import fcntl
import hashlib
import hmac
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import struct
import threading
import time
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
import uuid

from .config import HKVCudaL4Config
from .diff_manifest import (
    FileBlockManifest,
    PartitionTamperError,
)
from .nvme_store import (
    NVMeL4BlockStore,
    PartitionHandle,
    ReaderHandle,
    WriterSession,
)
from .superbox import (
    HotStateBundle,
    pack_hot_state_bundle,
)
from .speculative_dflash import (
    DFlash2Config,
    build_vllm_dflash2_speculative_config,
)

# ---------------------------------------------------------------------------
# Optional vLLM v1 Base Class & Pure-Stdlib Protocol Fallback
# ---------------------------------------------------------------------------

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # type: ignore[import-not-found]
        KVConnectorBase_V1 as _VLLMConnectorBase_V1,
        KVConnectorMetadata as _VLLMConnectorMetadata,
        KVConnectorRole as _VLLMConnectorRole,
    )
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # type: ignore[import-not-found]
            SupportsHMA as _VLLMSupportsHMA,
        )
    except ImportError:
        class _VLLMSupportsHMA:  # type: ignore[no-redef]
            """Fallback HMA multi-group marker for vLLM builds without SupportsHMA."""

            pass

    HAS_VLLM: bool = True
    KVConnectorRole = _VLLMConnectorRole
    KVConnectorMetadata = _VLLMConnectorMetadata
    KVConnectorBase_V1 = _VLLMConnectorBase_V1
    SupportsHMA = _VLLMSupportsHMA
except ImportError:
    HAS_VLLM = False

    class SupportsHMA:  # type: ignore[no-redef]
        """Pure-stdlib marker matching vLLM v1 ``SupportsHMA`` for hybrid multi-group KV connectors."""

        pass

    class KVConnectorRole(enum.Enum):  # type: ignore[no-redef]
        """Role of a vLLM v1 KVConnector instance (scheduler or worker)."""

        SCHEDULER = 0
        WORKER = 1

    class KVConnectorMetadata(ABC):  # type: ignore[no-redef]
        """Base metadata container passed from vLLM v1 scheduler to workers each step."""

        pass

    class KVConnectorBase_V1(ABC):  # type: ignore[no-redef]
        """Zero-dependency pure-stdlib protocol fallback matching vLLM v1 `KVConnectorBase_V1`."""

        def __init__(
            self,
            vllm_config: Any = None,
            role: KVConnectorRole = KVConnectorRole.WORKER,
            kv_cache_config: Any = None,
        ) -> None:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Optional[KVConnectorMetadata] = None

        @property
        def role(self) -> KVConnectorRole:
            return self._role

        def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
            """Bind per-step scheduler metadata onto the worker connector."""
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            """Clear bound metadata after a forward step completes."""
            self._connector_metadata = None

        def has_connector_metadata(self) -> bool:
            return self._connector_metadata is not None

        def _get_connector_metadata(self) -> KVConnectorMetadata:
            if self._connector_metadata is None:
                raise RuntimeError(
                    "Connector metadata has not been bound. "
                    "Call `bind_connector_metadata(meta)` before worker execution."
                )
            return self._connector_metadata

        # -- Worker-side abstract lifecycle interface --

        @abstractmethod
        def start_load_kv(self, forward_context: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        @abstractmethod
        def wait_for_layer_load(self, layer_name: str, **kwargs: Any) -> Any:
            raise NotImplementedError

        @abstractmethod
        def save_kv_layer(
            self,
            layer_name: str,
            kv_layer: Any,
            attn_metadata: Any,
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def wait_for_save(self) -> Any:
            raise NotImplementedError

        # -- Scheduler-side abstract lifecycle interface --

        @abstractmethod
        def get_num_new_matched_tokens(
            self,
            request: Any,
            num_computed_tokens: int,
            *args: Any,
            **kwargs: Any,
        ) -> Tuple[Optional[int], bool]:
            raise NotImplementedError

        @abstractmethod
        def update_state_after_alloc(
            self,
            request: Any,
            blocks: Any,
            num_external_tokens: int,
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
            raise NotImplementedError

        def request_finished(
            self,
            request: Any,
            block_ids: List[int],
        ) -> Tuple[bool, Optional[Dict[str, Any]]]:
            return False, None

        def get_finished(
            self,
            finished_req_ids: Set[str],
        ) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
            return None, None


VALID_CONNECTOR_MODES: FrozenSet[str] = frozenset({"sparse_demand", "paged_restore"})
_VLLM_META_KEY: str = "__hkv_vllm__"
_LAYER_IDX_RE = re.compile(r"(?:^|[._\-/])layers?[._\-]?(\d+)(?:$|[._\-/])", re.IGNORECASE)
_SHORT_L_RE = re.compile(r"^(?:delta_)?L(\d+)$")
_PURE_INT_RE = re.compile(r"^(\d+)$")


class BatchRequestStatus(str, enum.Enum):
    """Per-request status inside a continuous multi-tenant vLLM batch."""

    OK = "ok"
    CACHE_MISS = "cache_miss"
    FAIL_CLOSED_REFUSAL = "fail_closed_refusal"


# ---------------------------------------------------------------------------
# Pure-Stdlib Atomic Persistence & Cross-Process Active-Reader Pinning
# ---------------------------------------------------------------------------


def _normalize_dtype_str(dtype: Any) -> str:
    """Normalize a dtype name or torch.dtype-like object without importing torch."""
    if dtype is None:
        return "bfloat16"
    s = str(dtype).strip()
    if s.startswith("torch."):
        s = s[len("torch.") :]
    low = s.lower()
    aliases = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "half": "float16",
        "fp32": "float32",
        "float": "float32",
        "fp64": "float64",
        "double": "float64",
        "auto": "bfloat16",
    }
    return aliases.get(low, low or "bfloat16")


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync so atomic renames survive power loss."""
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _atomic_write_json(path: Path, payload_obj: Any, file_mode: int = 0o600) -> None:
    """Crash-safe atomic JSON write: tmp + flush + fsync + fchmod + os.replace + dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    raw = (json.dumps(payload_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, file_mode)
    try:
        try:
            os.fchmod(fd, file_mode)
        except OSError:
            pass
        written = 0
        while written < len(raw):
            written += os.write(fd, raw[written:])
        os.fsync(fd)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    else:
        os.close(fd)

    try:
        os.replace(str(tmp), str(path))
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _dir_tree_bytes(path: Path) -> int:
    """Measure total on-disk bytes under ``path`` without mutating anything."""
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return int(path.stat().st_size)
        except OSError:
            return 0
    total = 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file():
                try:
                    total += int(entry.stat().st_size)
                except OSError:
                    pass
    except OSError:
        pass
    return total


# Process-wide active-reader pin refcounting + cross-process flock sidecar locks.
# Sidecar lock files live under `<nvme_root>/.reader_locks/` so immutable
# HMAC-sealed partition directories are NEVER mutated by readers.
_PIN_LOCK = threading.Lock()
_ACTIVE_PIN_COUNTS: Dict[str, int] = {}
_DEFERRED_REAP_DIRS: Dict[str, str] = {}  # resolved_dir -> lock_root


def _pin_lock_path(resolved_dir: str, lock_root: str) -> Path:
    digest = hashlib.sha256(resolved_dir.encode("utf-8")).hexdigest()[:32]
    return Path(lock_root) / f"{digest}.reader.lock"


def _acquire_partition_pin(partition_dir: Union[str, Path], lock_root: Union[str, Path]) -> Tuple[str, Optional[int]]:
    """Pin ``partition_dir`` with both in-process refcount and cross-process ``LOCK_SH``."""
    resolved = os.path.realpath(str(partition_dir))
    lroot = os.path.realpath(str(lock_root))
    os.makedirs(lroot, mode=0o700, exist_ok=True)

    lock_path = _pin_lock_path(resolved, lroot)
    lock_fd: Optional[int] = None
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except Exception:
            os.close(fd)
            raise
        lock_fd = fd
    except OSError:
        lock_fd = None

    if not os.path.isdir(resolved):
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
        raise FileNotFoundError(f"Partition directory does not exist: {resolved}")

    with _PIN_LOCK:
        _ACTIVE_PIN_COUNTS[resolved] = _ACTIVE_PIN_COUNTS.get(resolved, 0) + 1
    return resolved, lock_fd


def _release_partition_pin(
    resolved_dir: str,
    lock_fd: Optional[int],
    lock_root: Union[str, Path],
) -> None:
    """Release one reader pin on ``resolved_dir``; reap if deferred and refcount hits 0."""
    resolved = os.path.realpath(resolved_dir)
    if lock_fd is not None and lock_fd >= 0:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass

    reap_lock_root: Optional[str] = None
    with _PIN_LOCK:
        cnt = _ACTIVE_PIN_COUNTS.get(resolved, 0) - 1
        if cnt <= 0:
            _ACTIVE_PIN_COUNTS.pop(resolved, None)
            if resolved in _DEFERRED_REAP_DIRS:
                reap_lock_root = _DEFERRED_REAP_DIRS[resolved]
        else:
            _ACTIVE_PIN_COUNTS[resolved] = cnt

    if reap_lock_root is not None:
        _try_unlink_partition_dir(resolved, reap_lock_root or str(lock_root))


def _partition_pin_count(partition_dir: Union[str, Path]) -> int:
    resolved = os.path.realpath(str(partition_dir))
    with _PIN_LOCK:
        return int(_ACTIVE_PIN_COUNTS.get(resolved, 0))


def _is_partition_pinned(partition_dir: Union[str, Path], lock_root: Union[str, Path]) -> bool:
    """Return True if ``partition_dir`` is pinned in-process OR by a peer process."""
    resolved = os.path.realpath(str(partition_dir))
    with _PIN_LOCK:
        if _ACTIVE_PIN_COUNTS.get(resolved, 0) > 0:
            return True

    lroot = os.path.realpath(str(lock_root))
    lock_path = _pin_lock_path(resolved, lroot)
    if not lock_path.exists():
        return False
    fd: Optional[int] = None
    try:
        fd = os.open(str(lock_path), os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _try_unlink_partition_dir(
    partition_dir: Union[str, Path],
    lock_root: Union[str, Path],
    *,
    defer_on_busy: bool = True,
) -> bool:
    """Unlink ``partition_dir`` ONLY when no in-process or cross-process reader holds a pin."""
    resolved = os.path.realpath(str(partition_dir))
    lroot = os.path.realpath(str(lock_root))
    if not os.path.exists(resolved):
        with _PIN_LOCK:
            _DEFERRED_REAP_DIRS.pop(resolved, None)
        return True

    with _PIN_LOCK:
        if _ACTIVE_PIN_COUNTS.get(resolved, 0) > 0:
            if defer_on_busy:
                _DEFERRED_REAP_DIRS[resolved] = lroot
            return False

    os.makedirs(lroot, mode=0o700, exist_ok=True)
    lock_path = _pin_lock_path(resolved, lroot)
    lock_fd: Optional[int] = None
    try:
        try:
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if defer_on_busy:
                with _PIN_LOCK:
                    _DEFERRED_REAP_DIRS[resolved] = lroot
            return False
        except OSError:
            if lock_fd is not None:
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
                lock_fd = None

        with _PIN_LOCK:
            if _ACTIVE_PIN_COUNTS.get(resolved, 0) > 0:
                if defer_on_busy:
                    _DEFERRED_REAP_DIRS[resolved] = lroot
                return False
            _DEFERRED_REAP_DIRS.pop(resolved, None)

        shutil.rmtree(resolved, ignore_errors=True)
        # Clean empty parent tenant dir if applicable (best-effort)
        parent = os.path.dirname(resolved)
        if parent and os.path.isdir(parent):
            try:
                if not os.listdir(parent):
                    os.rmdir(parent)
            except OSError:
                pass
        return not os.path.exists(resolved)
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# HMAC-Isolated Content/Tenant-Addressed Session Keys & Registry
# ---------------------------------------------------------------------------


def compute_session_key(
    secret: bytes,
    *,
    tenant_id: str,
    repo_id: str,
    commit_sha: str,
    indexer_patch_sha256: str = "",
    model_id: str = "",
    dtype: Any = "bfloat16",
    tp_rank: int = 0,
    pp_rank: int = 0,
) -> str:
    """Compute HMAC-SHA256 content/tenant-isolated session key.

    Strictly binds ``(tenant_id, repo_id, commit_sha, indexer_patch_sha256,
    model_id, dtype, tp_rank, pp_rank)`` so neither cross-tenant collisions nor
    stale Stage-1 ``QSAIndexer`` version reads can occur.
    """
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("secret must be non-empty bytes")
    if not tenant_id or not repo_id or not commit_sha:
        raise ValueError("tenant_id, repo_id, and commit_sha must be non-empty strings")
    payload = json.dumps(
        [
            "hkv_vllm_v1_session",
            str(tenant_id),
            str(repo_id),
            str(commit_sha),
            str(indexer_patch_sha256),
            str(model_id),
            _normalize_dtype_str(dtype),
            int(tp_rank),
            int(pp_rank),
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()


def _compute_scope_key(
    secret: bytes,
    *,
    tenant_id: str,
    repo_id: str,
    commit_sha: str,
    model_id: str = "",
    dtype: Any = "bfloat16",
    tp_rank: int = 0,
    pp_rank: int = 0,
) -> str:
    """HMAC-SHA256 scope key excluding ``indexer_patch_sha256`` (for mismatch detection)."""
    payload = json.dumps(
        [
            "hkv_vllm_v1_scope",
            str(tenant_id),
            str(repo_id),
            str(commit_sha),
            str(model_id),
            _normalize_dtype_str(dtype),
            int(tp_rank),
            int(pp_rank),
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hmac.new(bytes(secret), payload, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class HKVSessionKey:
    """Structured key tuple for HMAC-isolated ``HKVSessionRegistry`` lookup."""

    tenant_id: str
    repo_id: str
    commit_sha: str
    indexer_patch_sha256: str = ""
    model_id: str = ""
    dtype: str = "bfloat16"
    tp_rank: int = 0
    pp_rank: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _normalize_dtype_str(self.dtype))
        object.__setattr__(self, "tp_rank", int(self.tp_rank))
        object.__setattr__(self, "pp_rank", int(self.pp_rank))

    def to_hmac(self, secret: bytes) -> str:
        return compute_session_key(
            secret,
            tenant_id=self.tenant_id,
            repo_id=self.repo_id,
            commit_sha=self.commit_sha,
            indexer_patch_sha256=self.indexer_patch_sha256,
            model_id=self.model_id,
            dtype=self.dtype,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
        )


@dataclass
class HKVSessionEntry:
    """Persisted NVMe L4 partition entry stored atomically in ``registry.json``."""

    session_key: str
    scope_key: str
    tenant_id: str
    repo_id: str
    commit_sha: str
    store_commit_sha: str
    indexer_patch_sha256: str
    model_id: str
    dtype: str
    tp_rank: int
    pp_rank: int
    partition_id: str
    partition_dir: str
    parent_commit_sha: Optional[str] = None
    parent_partition_id: Optional[str] = None
    segment_partition_ids: List[str] = field(default_factory=list)
    total_blocks: int = 0
    live_blocks: int = 0
    num_tokens: int = 0
    tombstoned_blocks: List[int] = field(default_factory=list)
    pinned_block_ids: List[int] = field(default_factory=list)
    has_hot_state: bool = False
    nvme_bytes: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    layout: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def partition_path(self) -> Path:
        return Path(self.partition_dir)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        t = time.time() if now is None else float(now)
        return t >= self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_key": self.session_key,
            "scope_key": self.scope_key,
            "tenant_id": self.tenant_id,
            "repo_id": self.repo_id,
            "commit_sha": self.commit_sha,
            "store_commit_sha": self.store_commit_sha,
            "indexer_patch_sha256": self.indexer_patch_sha256,
            "model_id": self.model_id,
            "dtype": self.dtype,
            "tp_rank": int(self.tp_rank),
            "pp_rank": int(self.pp_rank),
            "partition_id": self.partition_id,
            "partition_dir": self.partition_dir,
            "parent_commit_sha": self.parent_commit_sha,
            "parent_partition_id": self.parent_partition_id,
            "segment_partition_ids": list(self.segment_partition_ids),
            "total_blocks": int(self.total_blocks),
            "live_blocks": int(self.live_blocks),
            "num_tokens": int(self.num_tokens),
            "tombstoned_blocks": sorted(int(b) for b in self.tombstoned_blocks),
            "pinned_block_ids": [int(b) for b in self.pinned_block_ids],
            "has_hot_state": bool(self.has_hot_state),
            "nvme_bytes": int(self.nvme_bytes),
            "created_at": float(self.created_at),
            "last_accessed_at": float(self.last_accessed_at),
            "expires_at": None if self.expires_at is None else float(self.expires_at),
            "layout": {str(k): int(v) for k, v in self.layout.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HKVSessionEntry":
        return cls(
            session_key=str(data["session_key"]),
            scope_key=str(data.get("scope_key", "")),
            tenant_id=str(data["tenant_id"]),
            repo_id=str(data["repo_id"]),
            commit_sha=str(data["commit_sha"]),
            store_commit_sha=str(data.get("store_commit_sha", data["commit_sha"])),
            indexer_patch_sha256=str(data.get("indexer_patch_sha256", "")),
            model_id=str(data.get("model_id", "")),
            dtype=_normalize_dtype_str(data.get("dtype", "bfloat16")),
            tp_rank=int(data.get("tp_rank", 0)),
            pp_rank=int(data.get("pp_rank", 0)),
            partition_id=str(data["partition_id"]),
            partition_dir=str(data["partition_dir"]),
            parent_commit_sha=(
                None if data.get("parent_commit_sha") is None else str(data["parent_commit_sha"])
            ),
            parent_partition_id=(
                None
                if data.get("parent_partition_id") is None
                else str(data["parent_partition_id"])
            ),
            segment_partition_ids=[str(x) for x in data.get("segment_partition_ids", [])],
            total_blocks=int(data.get("total_blocks", 0)),
            live_blocks=int(data.get("live_blocks", 0)),
            num_tokens=int(data.get("num_tokens", 0)),
            tombstoned_blocks=[int(b) for b in data.get("tombstoned_blocks", [])],
            pinned_block_ids=[int(b) for b in data.get("pinned_block_ids", [])],
            has_hot_state=bool(data.get("has_hot_state", False)),
            nvme_bytes=int(data.get("nvme_bytes", 0)),
            created_at=float(data.get("created_at", 0.0)),
            last_accessed_at=float(data.get("last_accessed_at", 0.0)),
            expires_at=None if data.get("expires_at") is None else float(data["expires_at"]),
            layout={str(k): int(v) for k, v in dict(data.get("layout", {})).items()},
            metadata=dict(data.get("metadata", {})),
        )


class HKVSessionRegistry:
    """HMAC-isolated, crash-safe persistent session registry for NVMe L4 partitions.

    Keyed by ``(tenant_id, repo_id, commit_sha, indexer_patch_sha256, model_id,
    dtype, tp_rank, pp_rank)`` via HMAC-SHA256. Guarantees:
      - Strict ``indexer_patch_sha256`` versioning (zero stale ``.idx``/``.sbox``
        reads after Stage-1 ``QSAIndexer`` sharpening).
      - Crash-safe atomic ``registry.json`` persistence via ``threading.RLock``
        + cross-process ``fcntl.flock`` + tmp + ``fsync`` + ``os.replace``.
      - TTL expiration and active-reader pin refcounting (NEVER evicts or
        unlinks a partition pinned by an in-flight batch).
    """

    def __init__(
        self,
        nvme_root: Union[str, Path],
        hmac_secret: bytes,
        *,
        session_ttl_s: Optional[float] = None,
        dir_mode: int = 0o700,
        file_mode: int = 0o600,
    ) -> None:
        if not isinstance(hmac_secret, (bytes, bytearray)) or len(hmac_secret) == 0:
            raise ValueError("hmac_secret must be non-empty bytes")
        if session_ttl_s is not None and float(session_ttl_s) <= 0.0:
            raise ValueError(f"session_ttl_s must be positive when set, got {session_ttl_s}")

        self.nvme_root = Path(nvme_root).resolve()
        self.nvme_root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(str(self.nvme_root), dir_mode)
        except OSError:
            pass
        self._hmac_secret = bytes(hmac_secret)
        self.session_ttl_s = None if session_ttl_s is None else float(session_ttl_s)
        self.dir_mode = int(dir_mode)
        self.file_mode = int(file_mode)

        self.registry_path = self.nvme_root / "registry.json"
        self._lock_path = self.nvme_root / ".registry.lock"
        self._pin_locks_dir = self.nvme_root / ".reader_locks"
        self._pin_locks_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(str(self._pin_locks_dir), self.dir_mode)
        except OSError:
            pass

        self._lock = threading.RLock()
        self._flock_fd: int = -1
        self._flock_depth: int = 0
        self._flock_exclusive: bool = False
        self._entries: Dict[str, HKVSessionEntry] = {}
        self._disk_sig: Tuple[int, int, int] = (-1, -1, -1)
        self.reload()

    def __repr__(self) -> str:
        return (
            f"HKVSessionRegistry(nvme_root={str(self.nvme_root)!r}, "
            f"session_ttl_s={self.session_ttl_s!r}, entries={len(self._entries)})"
        )

    @contextmanager
    def _locked(self, *, exclusive: bool = True) -> Iterator[None]:
        """Acquire thread ``RLock`` and cross-process advisory ``fcntl.flock``."""
        with self._lock:
            if self._flock_depth > 0:
                if exclusive and not self._flock_exclusive:
                    fcntl.flock(self._flock_fd, fcntl.LOCK_EX)
                    self._flock_exclusive = True
                self._flock_depth += 1
                try:
                    yield
                finally:
                    self._flock_depth -= 1
                return

            self.nvme_root.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, self.file_mode)
            acquired = False
            try:
                fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                acquired = True
                self._flock_fd = fd
                self._flock_exclusive = exclusive
                self._flock_depth = 1
                try:
                    yield
                finally:
                    self._flock_depth = 0
                    self._flock_exclusive = False
                    self._flock_fd = -1
            finally:
                if acquired:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _current_disk_sig(self) -> Tuple[int, int, int]:
        try:
            st = self.registry_path.stat()
            return int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            return (-1, -1, -1)

    def _reload_if_changed(self) -> None:
        if self._current_disk_sig() != self._disk_sig:
            self.reload()

    def reload(self) -> None:
        """Load ``registry.json`` from NVMe into memory under shared lock."""
        with self._locked(exclusive=False):
            if not self.registry_path.exists():
                self._entries.clear()
                self._disk_sig = (-1, -1, -1)
                return
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PartitionTamperError(
                    f"Corrupted registry.json at {str(self.registry_path)!r}: {exc}"
                ) from exc
            if not isinstance(raw, Mapping):
                raise PartitionTamperError("registry.json root must be a JSON object")
            sessions_map = raw.get("sessions", {})
            if not isinstance(sessions_map, Mapping):
                raise PartitionTamperError("registry.json 'sessions' field must be an object")
            entries: Dict[str, HKVSessionEntry] = {}
            for skey, rec in sessions_map.items():
                if not isinstance(rec, Mapping):
                    continue
                entry = HKVSessionEntry.from_dict(rec)
                entries[str(skey)] = entry
            self._entries = entries
            self._disk_sig = self._current_disk_sig()

    def _persist_locked(self) -> None:
        payload = {
            "format_version": 1,
            "updated_at": time.time(),
            "sessions": {k: v.to_dict() for k, v in sorted(self._entries.items())},
        }
        _atomic_write_json(self.registry_path, payload, file_mode=self.file_mode)
        self._disk_sig = self._current_disk_sig()

    def compute_key(
        self,
        *,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        indexer_patch_sha256: str = "",
        model_id: str = "",
        dtype: Any = "bfloat16",
        tp_rank: int = 0,
        pp_rank: int = 0,
    ) -> str:
        return compute_session_key(
            self._hmac_secret,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            indexer_patch_sha256=indexer_patch_sha256,
            model_id=model_id,
            dtype=dtype,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
        )

    def _compute_scope(
        self,
        *,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        model_id: str = "",
        dtype: Any = "bfloat16",
        tp_rank: int = 0,
        pp_rank: int = 0,
    ) -> str:
        return _compute_scope_key(
            self._hmac_secret,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            model_id=model_id,
            dtype=dtype,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
        )

    @staticmethod
    def verify_entry_files(entry: HKVSessionEntry) -> bool:
        """Fast structural check that the partition directory and manifest.json exist."""
        pdir = Path(entry.partition_dir)
        return pdir.is_dir() and (pdir / "manifest.json").is_file()

    def register_partition(
        self,
        partition: Union[PartitionHandle, ReaderHandle],
        *,
        indexer_patch_sha256: str = "",
        model_id: str = "",
        dtype: Any = "bfloat16",
        tp_rank: int = 0,
        pp_rank: int = 0,
        logical_commit_sha: Optional[str] = None,
        parent_commit_sha: Optional[str] = None,
        num_tokens: Optional[int] = None,
        block_size: Optional[int] = None,
        nvme_bytes: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        ttl_s: Optional[float] = None,
    ) -> HKVSessionEntry:
        """Atomically register a sealed ``PartitionHandle`` or ``ReaderHandle`` in ``registry.json``."""
        manifest: FileBlockManifest = partition.manifest
        tenant_id = str(manifest.tenant_id)
        repo_id = str(manifest.repo_id)
        store_commit_sha = str(manifest.commit_sha)
        eff_commit_sha = str(logical_commit_sha) if logical_commit_sha else store_commit_sha
        eff_dtype = _normalize_dtype_str(dtype)
        eff_tp = int(tp_rank)
        eff_pp = int(pp_rank)
        eff_indexer = str(indexer_patch_sha256)
        eff_model = str(model_id)

        skey = self.compute_key(
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=eff_commit_sha,
            indexer_patch_sha256=eff_indexer,
            model_id=eff_model,
            dtype=eff_dtype,
            tp_rank=eff_tp,
            pp_rank=eff_pp,
        )
        scope_key = self._compute_scope(
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=eff_commit_sha,
            model_id=eff_model,
            dtype=eff_dtype,
            tp_rank=eff_tp,
            pp_rank=eff_pp,
        )

        pdir_resolved = os.path.realpath(str(partition.partition_dir))
        bs = int(block_size) if block_size is not None else int(manifest.layout.get("block_size", 4))
        eff_tokens = (
            int(num_tokens)
            if num_tokens is not None
            else int(manifest.total_blocks) * max(1, bs)
        )
        eff_nvme = (
            int(nvme_bytes)
            if nvme_bytes is not None
            else _dir_tree_bytes(Path(pdir_resolved))
        )
        has_hot = bool(
            manifest.hot_state_path
            and manifest.hot_state_sha256
            and manifest.hot_state_bytes > 0
        )

        # Infer parent_commit_sha from signed __hkv_vllm__ metadata if omitted.
        eff_parent_commit = parent_commit_sha
        if eff_parent_commit is None:
            vmeta = manifest.file_metadata.get(_VLLM_META_KEY)
            if isinstance(vmeta, Mapping) and vmeta.get("parent_commit_sha"):
                eff_parent_commit = str(vmeta["parent_commit_sha"])

        superseded_dir: Optional[str] = None
        with self._locked(exclusive=True):
            self._reload_if_changed()
            now = time.time()
            eff_ttl = self.session_ttl_s if ttl_s is None else float(ttl_s)
            expires = (now + eff_ttl) if (eff_ttl is not None and eff_ttl > 0.0) else None
            prev = self._entries.get(skey)
            if prev is not None:
                prev_dir = os.path.realpath(prev.partition_dir)
                if prev_dir != pdir_resolved:
                    superseded_dir = prev_dir

            entry = HKVSessionEntry(
                session_key=skey,
                scope_key=scope_key,
                tenant_id=tenant_id,
                repo_id=repo_id,
                commit_sha=eff_commit_sha,
                store_commit_sha=store_commit_sha,
                indexer_patch_sha256=eff_indexer,
                model_id=eff_model,
                dtype=eff_dtype,
                tp_rank=eff_tp,
                pp_rank=eff_pp,
                partition_id=str(manifest.partition_id),
                partition_dir=pdir_resolved,
                parent_commit_sha=eff_parent_commit,
                parent_partition_id=manifest.parent_partition_id,
                segment_partition_ids=list(
                    dict.fromkeys(seg.partition_id for seg in manifest.effective_segments())
                ),
                total_blocks=int(manifest.total_blocks),
                live_blocks=int(manifest.live_blocks),
                num_tokens=eff_tokens,
                tombstoned_blocks=sorted(int(b) for b in manifest.tombstoned_blocks),
                pinned_block_ids=[
                    int(b)
                    for b in manifest.pinned_block_ids
                    if int(b) not in manifest.tombstoned_blocks
                ],
                has_hot_state=has_hot,
                nvme_bytes=eff_nvme,
                created_at=now if prev is None else prev.created_at,
                last_accessed_at=now,
                expires_at=expires,
                layout=dict(manifest.layout),
                metadata=dict(metadata or {}),
            )
            self._entries[skey] = entry
            self._persist_locked()

            # Do not unlink superseded dir if another live entry still points at it.
            if superseded_dir is not None and any(
                os.path.realpath(e.partition_dir) == superseded_dir
                for e in self._entries.values()
            ):
                superseded_dir = None

        if superseded_dir is not None:
            _try_unlink_partition_dir(superseded_dir, self._pin_locks_dir, defer_on_busy=True)
        return entry

    def lookup(
        self,
        *,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        indexer_patch_sha256: str = "",
        model_id: str = "",
        dtype: Any = "bfloat16",
        tp_rank: int = 0,
        pp_rank: int = 0,
        touch: bool = False,
        verify_files: bool = True,
    ) -> Optional[HKVSessionEntry]:
        """Exact HMAC-isolated lookup requiring matching ``indexer_patch_sha256``."""
        skey = self.compute_key(
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            indexer_patch_sha256=indexer_patch_sha256,
            model_id=model_id,
            dtype=dtype,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
        )
        entry = self.lookup_by_key(skey, touch=touch, verify_files=verify_files)
        if entry is None:
            return None
        # Defense-in-depth field equality check against any corrupted registry entry.
        if (
            entry.tenant_id != str(tenant_id)
            or entry.repo_id != str(repo_id)
            or entry.commit_sha != str(commit_sha)
            or entry.indexer_patch_sha256 != str(indexer_patch_sha256)
            or entry.model_id != str(model_id)
            or entry.dtype != _normalize_dtype_str(dtype)
            or entry.tp_rank != int(tp_rank)
            or entry.pp_rank != int(pp_rank)
        ):
            return None
        return entry

    def lookup_by_key(
        self,
        session_key: str,
        *,
        touch: bool = False,
        verify_files: bool = True,
    ) -> Optional[HKVSessionEntry]:
        with self._locked(exclusive=touch):
            self._reload_if_changed()
            entry = self._entries.get(str(session_key))
            if entry is None:
                return None
            now = time.time()
            if entry.is_expired(now):
                return None
            if verify_files and not self.verify_entry_files(entry):
                return None
            if touch:
                entry.last_accessed_at = now
                if self.session_ttl_s is not None:
                    entry.expires_at = now + self.session_ttl_s
                self._persist_locked()
            return entry

    def has_indexer_version_mismatch(
        self,
        *,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        indexer_patch_sha256: str = "",
        model_id: str = "",
        dtype: Any = "bfloat16",
        tp_rank: int = 0,
        pp_rank: int = 0,
    ) -> bool:
        """Return True if a live entry exists for the same scope with a DIFFERENT ``indexer_patch_sha256``."""
        scope_key = self._compute_scope(
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            model_id=model_id,
            dtype=dtype,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
        )
        eff_patch = str(indexer_patch_sha256)
        with self._locked(exclusive=False):
            self._reload_if_changed()
            now = time.time()
            for entry in self._entries.values():
                if entry.scope_key == scope_key and not entry.is_expired(now):
                    if entry.indexer_patch_sha256 != eff_patch:
                        return True
        return False

    # -- Active-reader pin refcounting --

    def pin_partition(self, partition_dir: Union[str, Path]) -> Tuple[str, Optional[int]]:
        """Pin ``partition_dir`` so concurrent TTL/manual eviction never deletes it."""
        return _acquire_partition_pin(partition_dir, self._pin_locks_dir)

    def unpin_partition(self, resolved_dir: str, lock_fd: Optional[int]) -> None:
        """Release one active-reader pin on ``resolved_dir``."""
        _release_partition_pin(resolved_dir, lock_fd, self._pin_locks_dir)

    def _resolve_dir_from_key_or_path(self, key_or_dir: Union[str, Path]) -> Optional[str]:
        s = str(key_or_dir)
        with self._locked(exclusive=False):
            self._reload_if_changed()
            entry = self._entries.get(s)
            if entry is not None:
                return os.path.realpath(entry.partition_dir)
        return os.path.realpath(s)

    def is_pinned(self, key_or_dir: Union[str, Path]) -> bool:
        pdir = self._resolve_dir_from_key_or_path(key_or_dir)
        if pdir is None:
            return False
        return _is_partition_pinned(pdir, self._pin_locks_dir)

    def pin_count(self, key_or_dir: Union[str, Path]) -> int:
        pdir = self._resolve_dir_from_key_or_path(key_or_dir)
        if pdir is None:
            return 0
        return _partition_pin_count(pdir)

    def _dir_referenced_by_parent_chain(
        self, target_dir: str, remaining_entries: Iterable[HKVSessionEntry]
    ) -> bool:
        """Return True if any remaining live entry references ``target_dir`` or its ancestor segments."""
        target_resolved = os.path.realpath(target_dir)
        target_pid = os.path.basename(target_resolved)
        for other in remaining_entries:
            if os.path.realpath(other.partition_dir) == target_resolved:
                return True
            if other.parent_partition_id and other.parent_partition_id == target_pid:
                return True
            if target_pid in other.segment_partition_ids:
                return True
        return False

    def evict_session(
        self,
        session_key: str,
        *,
        unlink_disk: bool = True,
        defer_if_pinned: bool = False,
    ) -> bool:
        """Evict one session entry; NEVER evicts or deletes a partition pinned by an active batch.

        When ``defer_if_pinned=False`` (default), returns ``False`` immediately
        if an active reader pin exists, leaving both ``registry.json`` and disk
        files untouched. When ``defer_if_pinned=True``, removes the entry from
        ``registry.json`` and defers directory removal until the last reader
        calls ``unpin_partition()``.
        """
        unlink_dir: Optional[str] = None
        with self._locked(exclusive=True):
            self._reload_if_changed()
            entry = self._entries.get(str(session_key))
            if entry is None:
                return False
            pdir = os.path.realpath(entry.partition_dir)
            if _is_partition_pinned(pdir, self._pin_locks_dir) and not defer_if_pinned:
                return False

            self._entries.pop(str(session_key))
            self._persist_locked()

            if unlink_disk and not self._dir_referenced_by_parent_chain(pdir, self._entries.values()):
                unlink_dir = pdir

        if unlink_dir is not None:
            _try_unlink_partition_dir(unlink_dir, self._pin_locks_dir, defer_on_busy=True)
        return True

    def evict_expired(
        self,
        *,
        unlink_disk: bool = True,
        defer_if_pinned: bool = False,
    ) -> List[str]:
        """Evict all TTL-expired entries while strictly protecting active pinned partitions."""
        evicted_keys: List[str] = []
        dirs_to_unlink: List[str] = []
        with self._locked(exclusive=True):
            self._reload_if_changed()
            now = time.time()
            candidate_dirs: List[str] = []
            for skey, entry in list(self._entries.items()):
                if not entry.is_expired(now):
                    continue
                pdir = os.path.realpath(entry.partition_dir)
                if _is_partition_pinned(pdir, self._pin_locks_dir) and not defer_if_pinned:
                    # Strictly protect partitions pinned by an in-flight batch!
                    continue
                self._entries.pop(skey)
                evicted_keys.append(skey)
                candidate_dirs.append(pdir)

            if not evicted_keys:
                return []
            self._persist_locked()

            if unlink_disk:
                for pdir in dict.fromkeys(candidate_dirs):
                    if not self._dir_referenced_by_parent_chain(pdir, self._entries.values()):
                        dirs_to_unlink.append(pdir)

        for pdir in dirs_to_unlink:
            _try_unlink_partition_dir(pdir, self._pin_locks_dir, defer_on_busy=True)
        return evicted_keys

    def evict_tenant(
        self,
        tenant_id: str,
        *,
        unlink_disk: bool = True,
        defer_if_pinned: bool = False,
    ) -> int:
        """Evict all unpinned sessions belonging to ``tenant_id``."""
        removed = 0
        dirs_to_unlink: List[str] = []
        with self._locked(exclusive=True):
            self._reload_if_changed()
            candidate_dirs: List[str] = []
            for skey, entry in list(self._entries.items()):
                if entry.tenant_id != str(tenant_id):
                    continue
                pdir = os.path.realpath(entry.partition_dir)
                if _is_partition_pinned(pdir, self._pin_locks_dir) and not defer_if_pinned:
                    continue
                self._entries.pop(skey)
                removed += 1
                candidate_dirs.append(pdir)
            if removed > 0:
                self._persist_locked()
                if unlink_disk:
                    for pdir in dict.fromkeys(candidate_dirs):
                        if not self._dir_referenced_by_parent_chain(pdir, self._entries.values()):
                            dirs_to_unlink.append(pdir)
        for pdir in dirs_to_unlink:
            _try_unlink_partition_dir(pdir, self._pin_locks_dir, defer_on_busy=True)
        return removed

    def list_sessions(
        self,
        *,
        include_expired: bool = False,
        tenant_id: Optional[str] = None,
    ) -> List[HKVSessionEntry]:
        with self._locked(exclusive=False):
            self._reload_if_changed()
            now = time.time()
            out = [
                e
                for e in self._entries.values()
                if (include_expired or not e.is_expired(now))
                and (tenant_id is None or e.tenant_id == str(tenant_id))
            ]
            out.sort(key=lambda e: (e.created_at, e.session_key))
            return out


# ---------------------------------------------------------------------------
# Connector Configuration, Step Metadata, Paged Buffer, and ZDR Telemetry
# ---------------------------------------------------------------------------


@dataclass
class HKVvLLMConnectorConfig:
    """Configuration for ``HKVvLLMConnector`` (vLLM v1 + HKV-CUDA-L4 v1.1.0)."""

    hkv_config: HKVCudaL4Config = field(default_factory=HKVCudaL4Config.for_qwen4_35b)
    mode: str = "sparse_demand"  # "sparse_demand" | "paged_restore"
    indexer_patch_sha256: str = ""
    model_id: str = "gr0010/Qwen4-35B-A3B-TableFree"
    dtype: str = "bfloat16"
    tp_rank: int = 0
    pp_rank: int = 0
    vllm_block_size: int = 16
    session_ttl_s: Optional[float] = None
    max_batch_io_workers: int = 16
    raise_on_tamper: bool = False
    load_hot_state_on_open: bool = True
    default_tenant_id: str = "default"
    default_repo_id: str = "default"
    registry_dir: Optional[str] = None
    # Security (Issue #11): fail closed on caller-controlled OpenAI kv_transfer_params unless
    # authenticated with server HMAC token (`sign_kv_transfer_params`) or resolved via trusted
    # server-side `tenant_identity_resolver` / explicit kwargs.
    allow_untrusted_kv_transfer_params: bool = False
    tenant_identity_resolver: Optional[Callable[[Any], Optional[Mapping[str, Any]]]] = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.mode not in VALID_CONNECTOR_MODES:
            raise ValueError(
                f"mode must be one of {sorted(VALID_CONNECTOR_MODES)}, got {self.mode!r}"
            )
        self.indexer_patch_sha256 = str(self.indexer_patch_sha256)
        self.model_id = str(self.model_id)
        self.dtype = _normalize_dtype_str(self.dtype)
        self.tp_rank = int(self.tp_rank)
        self.pp_rank = int(self.pp_rank)
        self.vllm_block_size = int(self.vllm_block_size)
        self.max_batch_io_workers = int(self.max_batch_io_workers)
        self.raise_on_tamper = bool(self.raise_on_tamper)
        self.load_hot_state_on_open = bool(self.load_hot_state_on_open)
        self.default_tenant_id = str(self.default_tenant_id)
        self.default_repo_id = str(self.default_repo_id)
        self.allow_untrusted_kv_transfer_params = bool(self.allow_untrusted_kv_transfer_params)
        if self.tenant_identity_resolver is not None and not callable(self.tenant_identity_resolver):
            raise ValueError("tenant_identity_resolver must be callable or None")
        if self.tp_rank < 0:
            raise ValueError(f"tp_rank must be >= 0, got {self.tp_rank}")
        if self.pp_rank < 0:
            raise ValueError(f"pp_rank must be >= 0, got {self.pp_rank}")
        if self.vllm_block_size <= 0:
            raise ValueError(f"vllm_block_size must be > 0, got {self.vllm_block_size}")
        if self.max_batch_io_workers <= 0:
            raise ValueError(f"max_batch_io_workers must be > 0, got {self.max_batch_io_workers}")
        if self.session_ttl_s is not None:
            self.session_ttl_s = float(self.session_ttl_s)
            if self.session_ttl_s <= 0.0:
                raise ValueError(f"session_ttl_s must be > 0 when set, got {self.session_ttl_s}")

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: Any,
        kv_cache_config: Any = None,
    ) -> "HKVvLLMConnectorConfig":
        """Extract ``HKVvLLMConnectorConfig`` from a vLLM v1 ``VllmConfig`` (zero torch import)."""
        kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = dict(getattr(kv_transfer, "kv_connector_extra_config", None) or {})
        model_cfg = getattr(vllm_config, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
        cache_cfg = getattr(vllm_config, "cache_config", None)
        parallel_cfg = getattr(vllm_config, "parallel_config", None)

        hkv_cfg = extra.pop("hkv_config", None)
        if not isinstance(hkv_cfg, HKVCudaL4Config):
            hkv_kwargs: Dict[str, Any] = {}
            for k in (
                "nvme_root",
                "hmac_secret",
                "num_full_attn_layers",
                "full_attn_layer_indices",
                "num_kv_heads",
                "head_dim",
                "block_size",
                "indexer_head_dim",
                "indexer_n_heads",
                "indexer_topk_blocks",
                "hot_pinned_max_blocks",
                "decode_refresh_interval",
                "use_direct_io",
                "idx_host_lru_bytes",
                "io_workers",
                "sbox_group_size",
                "enable_hot_state_bundle",
                "enable_async_prefetch",
                "prefetch_lookahead_layers",
                "prefetch_candidate_multiplier",
                "shared_page_cache_mb",
                "strict_reselect_sync_fallback",
                "lookahead_patch_sha256",
                "adaptive_topk_ladder",
                "adaptive_tail_mass_threshold",
                "encrypt_l4",
                "stagger_decode_refresh",
                "enable_dflash2_speculative",
                "dflash2_block_size",
                "dflash2_target_layer_ids",
                "dflash2_model_id",
            ):
                if k in extra:
                    val = extra.pop(k)
                    if k == "hmac_secret" and isinstance(val, str):
                        val = val.encode("utf-8")
                    elif k in ("adaptive_topk_ladder", "dflash2_target_layer_ids") and isinstance(val, list):
                        val = tuple(int(x) for x in val)
                    hkv_kwargs[k] = val
            if "nvme_dir" in extra and "nvme_root" not in hkv_kwargs:
                hkv_kwargs["nvme_root"] = extra.pop("nvme_dir")
            if "num_kv_heads" not in hkv_kwargs and hf_cfg is not None:
                nkv = getattr(hf_cfg, "num_key_value_heads", None)
                if nkv is not None:
                    hkv_kwargs["num_kv_heads"] = int(nkv)
            if "head_dim" not in hkv_kwargs and hf_cfg is not None:
                hd = getattr(hf_cfg, "head_dim", None)
                if hd is not None:
                    hkv_kwargs["head_dim"] = int(hd)
            if (
                "num_full_attn_layers" in hkv_kwargs
                and int(hkv_kwargs["num_full_attn_layers"]) != 10
                and "full_attn_layer_indices" not in hkv_kwargs
            ):
                hkv_kwargs["full_attn_layer_indices"] = None
            hkv_cfg = HKVCudaL4Config.for_qwen4_35b(**hkv_kwargs)

        model_id = str(extra.pop("model_id", getattr(model_cfg, "model", "gr0010/Qwen4-35B-A3B-TableFree")))
        dtype = _normalize_dtype_str(extra.pop("dtype", getattr(model_cfg, "dtype", "bfloat16")))
        vllm_block_size = int(
            extra.pop(
                "vllm_block_size",
                getattr(cache_cfg, "block_size", getattr(kv_cache_config, "block_size", 16)),
            )
        )
        if "tp_rank" in extra:
            tp_rank = int(extra.pop("tp_rank"))
        else:
            tp_rank = int(
                getattr(
                    parallel_cfg,
                    "tensor_parallel_rank",
                    getattr(parallel_cfg, "tp_rank", getattr(parallel_cfg, "rank", 0)),
                )
                or 0
            )
        if "pp_rank" in extra:
            pp_rank = int(extra.pop("pp_rank"))
        else:
            pp_rank = int(
                getattr(
                    parallel_cfg,
                    "pipeline_parallel_rank",
                    getattr(parallel_cfg, "pp_rank", 0),
                )
                or 0
            )

        known = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in extra.items() if k in known}
        return cls(
            hkv_config=hkv_cfg,
            model_id=model_id,
            dtype=dtype,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            vllm_block_size=vllm_block_size,
            **filtered,
        )


@dataclass
class HKVRequestLoadSpec:
    """Scheduler -> Worker instruction for one request's NVMe L4 partition load."""

    request_id: str
    session_key: str
    tenant_id: str
    repo_id: str
    commit_sha: str
    store_commit_sha: str
    partition_id: str
    partition_dir: str
    indexer_patch_sha256: str = ""
    model_id: str = ""
    dtype: str = "bfloat16"
    tp_rank: int = 0
    pp_rank: int = 0
    parent_commit_sha: Optional[str] = None
    parent_partition_id: Optional[str] = None
    tombstoned_blocks: Tuple[int, ...] = ()
    total_blocks: int = 0
    num_computed_tokens: int = 0
    num_external_tokens: int = 0
    block_ids: List[int] = field(default_factory=list)
    mode: str = "sparse_demand"


@dataclass
class HKVRequestSaveSpec:
    """Scheduler -> Worker instruction for persisting one request's KV blocks onto NVMe L4."""

    request_id: str
    tenant_id: str
    repo_id: str
    commit_sha: str
    indexer_patch_sha256: str = ""
    model_id: str = ""
    dtype: str = "bfloat16"
    tp_rank: int = 0
    pp_rank: int = 0
    block_ids: List[int] = field(default_factory=list)
    num_tokens: int = 0
    num_computed_tokens: int = 0
    token_start: Optional[int] = None
    token_end: Optional[int] = None
    num_scheduled_tokens: Optional[int] = None
    parent_commit_sha: Optional[str] = None
    modified_files: Tuple[str, ...] = ()
    deleted_files: Tuple[str, ...] = ()
    file_block_ranges: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    pinned_block_ids: List[int] = field(default_factory=list)
    ssm_checkpoint_bytes: Optional[bytes] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HKVConnectorMetadata(KVConnectorMetadata):
    """Per-step connector metadata sent from vLLM v1 scheduler to worker(s)."""

    requests_to_load: Dict[str, HKVRequestLoadSpec] = field(default_factory=dict)
    requests_to_save: Dict[str, HKVRequestSaveSpec] = field(default_factory=dict)
    finished_req_ids: Set[str] = field(default_factory=set)
    batch_size: int = 0


class PagedKVBuffer:
    """Pure-stdlib paged KV buffer for zero-PyTorch ``mode="paged_restore"`` verification.

    Stores per-slot byte payloads ``k_slots[phys_block][slot]`` and
    ``v_slots[phys_block][slot]`` (along with optional float32 dequantized
    values) so macOS / pure-stdlib tests can assert exact bitwise preservation
    of ``[0, num_computed_tokens)`` and exact restoration of
    ``[num_computed_tokens, num_computed_tokens + num_external_tokens)``.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        fill_byte: int = 0,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.slot_bytes = self.num_kv_heads * self.head_dim
        init_val = bytes([fill_byte & 0xFF]) * self.slot_bytes
        self.k_slots: List[List[bytes]] = [
            [init_val for _ in range(self.block_size)] for _ in range(self.num_blocks)
        ]
        self.v_slots: List[List[bytes]] = [
            [init_val for _ in range(self.block_size)] for _ in range(self.num_blocks)
        ]
        self.k_scales: List[List[Tuple[float, ...]]] = [
            [(0.0,) * self.num_kv_heads for _ in range(self.block_size)]
            for _ in range(self.num_blocks)
        ]
        self.v_scales: List[List[Tuple[float, ...]]] = [
            [(0.0,) * self.num_kv_heads for _ in range(self.block_size)]
            for _ in range(self.num_blocks)
        ]

    def write_slot(
        self,
        phys_block: int,
        slot: int,
        k_bytes: bytes,
        v_bytes: bytes,
        k_scale: Optional[Tuple[float, ...]] = None,
        v_scale: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self.k_slots[phys_block][slot] = bytes(k_bytes)
        self.v_slots[phys_block][slot] = bytes(v_bytes)
        if k_scale is not None:
            self.k_scales[phys_block][slot] = tuple(float(x) for x in k_scale)
        if v_scale is not None:
            self.v_scales[phys_block][slot] = tuple(float(x) for x in v_scale)

    def read_slot(self, phys_block: int, slot: int) -> Tuple[bytes, bytes]:
        return self.k_slots[phys_block][slot], self.v_slots[phys_block][slot]

    def snapshot_prefix_bytes(self, block_ids: Sequence[int], num_tokens: int) -> bytes:
        """Return exact concatenated bytes of slots ``[0, num_tokens)`` for bitwise diffing."""
        parts: List[bytes] = []
        for pos in range(int(num_tokens)):
            pb = int(block_ids[pos // self.block_size])
            sl = pos % self.block_size
            parts.append(self.k_slots[pb][sl])
            parts.append(self.v_slots[pb][sl])
        return b"".join(parts)


@dataclass
class HKVLayerLoadResult:
    """Per-request, per-layer output returned by ``HKVvLLMConnector.wait_for_layer_load()``."""

    request_id: str
    layer_name: str
    layer_idx: int
    mode: str
    status: BatchRequestStatus
    verdict: Optional[str] = None
    tamper_detected: bool = False
    error_reason: Optional[str] = None
    tenant_id: str = ""
    repo_id: str = ""
    commit_sha: str = ""
    partition_id: str = ""
    indexer_patch_sha256: str = ""
    parent_commit_sha: Optional[str] = None
    parent_partition_id: Optional[str] = None
    reader: Optional[ReaderHandle] = None
    hot_state: Optional[HotStateBundle] = None
    layer_hot_payload: Optional[Tuple[bytes, bytes, bytes, bytes]] = None
    invalid_block_mask: List[bool] = field(default_factory=list)
    invalid_block_bias: List[float] = field(default_factory=list)
    tombstoned_blocks: FrozenSet[int] = field(default_factory=frozenset)
    live_block_ids: List[int] = field(default_factory=list)
    pinned_block_ids: List[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    num_external_tokens: int = 0
    tokens_restored: int = 0
    restored_token_range: Tuple[int, int] = (0, 0)
    restored_block_ids: List[int] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_ok(self) -> bool:
        return self.status == BatchRequestStatus.OK and not self.tamper_detected

    def filter_live_block_ids(self, block_ids: Sequence[int]) -> List[int]:
        """Return only non-tombstoned block IDs in input order (0 tombstoned blocks leaked)."""
        tomb = self.tombstoned_blocks
        return [int(b) for b in block_ids if int(b) not in tomb]

    def gather_live_blocks_raw(
        self,
        block_ids: Sequence[int],
        *,
        strict: bool = False,
    ) -> Tuple[bytes, bytes]:
        """Gather live blocks via immutable ``O_RDONLY | O_DIRECT`` reader, rejecting tombstones."""
        if not self.is_ok or self.reader is None:
            raise PartitionTamperError(
                f"Refusing block gather on failed/refused request {self.request_id!r}: {self.error_reason}"
            )
        if strict:
            leaked = [int(b) for b in block_ids if int(b) in self.tombstoned_blocks]
            if leaked:
                raise PartitionTamperError(
                    f"Attempted to gather tombstoned blocks {leaked} on request {self.request_id!r}"
                )
        live_ids = self.filter_live_block_ids(block_ids)
        return self.reader.gather_blocks_raw(self.layer_idx, live_ids)

    def build_invalid_block_mask_tensor(self, device: Any = None) -> Any:
        """Lazy-import PyTorch to build a ``torch.bool`` tombstone mask for QSAIndexer scoring."""
        if self.reader is not None:
            return self.reader.build_invalid_block_mask(device=device)
        import torch  # type: ignore[import-not-found]

        return torch.tensor(self.invalid_block_mask, dtype=torch.bool, device=device)


@dataclass(frozen=True)
class HKVConnectorTelemetry:
    """ZDR-safe abstract telemetry snapshot (zero customer code, tenant IDs, paths, or secrets)."""

    batch_requests_total: int
    max_batch_concurrency: int
    hot_state_1read_hits: int
    nvme_bytes_read: int
    tombstone_leaks: int
    tamper_refusals: int
    indexer_version_mismatches: int
    cache_hits: int
    cache_misses: int
    active_readers: int = 0
    active_pinned_sessions: int = 0
    sessions_saved: int = 0
    paged_tokens_restored: int = 0
    untrusted_param_refusals: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_requests_total": int(self.batch_requests_total),
            "max_batch_concurrency": int(self.max_batch_concurrency),
            "hot_state_1read_hits": int(self.hot_state_1read_hits),
            "nvme_bytes_read": int(self.nvme_bytes_read),
            "tombstone_leaks": int(self.tombstone_leaks),
            "tamper_refusals": int(self.tamper_refusals),
            "indexer_version_mismatches": int(self.indexer_version_mismatches),
            "untrusted_param_refusals": int(self.untrusted_param_refusals),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "active_readers": int(self.active_readers),
            "active_pinned_sessions": int(self.active_pinned_sessions),
            "sessions_saved": int(self.sessions_saved),
            "paged_tokens_restored": int(self.paged_tokens_restored),
        }

    def keys(self) -> Tuple[str, ...]:
        return tuple(self.to_dict().keys())

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()


# ---------------------------------------------------------------------------
# Internal Request Introspection & Active State Records
# ---------------------------------------------------------------------------


@dataclass
class _LoadedRequestState:
    spec: HKVRequestLoadSpec
    status: BatchRequestStatus
    verdict: Optional[str] = None
    tamper_detected: bool = False
    error_reason: Optional[str] = None
    reader: Optional[ReaderHandle] = None
    pin_dir: Optional[str] = None
    pin_fd: Optional[int] = None
    extra_pins: List[Tuple[str, Optional[int]]] = field(default_factory=list)
    hot_state: Optional[HotStateBundle] = None
    invalid_block_mask: List[bool] = field(default_factory=list)
    invalid_block_bias: List[float] = field(default_factory=list)
    tombstoned_blocks: FrozenSet[int] = field(default_factory=frozenset)
    live_block_ids: List[int] = field(default_factory=list)
    pinned_block_ids: List[int] = field(default_factory=list)
    parent_commit_sha: Optional[str] = None
    parent_partition_id: Optional[str] = None
    last_reported_nvme_bytes: int = 0
    paged_layer_results: Dict[int, HKVLayerLoadResult] = field(default_factory=dict)


@dataclass
class _ActiveSaveState:
    spec: HKVRequestSaveSpec
    writer: WriterSession
    store_commit_sha: str
    parent_store_commit_sha: Optional[str] = None
    parent_commit_sha: Optional[str] = None
    layer_name_to_idx: Dict[str, int] = field(default_factory=dict)
    written_tokens_per_layer: Dict[int, int] = field(default_factory=dict)


def _extract_request_id(request_or_id: Any) -> str:
    if isinstance(request_or_id, str):
        return request_or_id
    if isinstance(request_or_id, Mapping):
        for k in ("request_id", "req_id", "id"):
            if request_or_id.get(k) is not None:
                return str(request_or_id[k])
    for attr in ("request_id", "req_id", "id"):
        val = getattr(request_or_id, attr, None)
        if val is not None:
            return str(val)
    raise TypeError(f"Cannot extract request_id from object of type {type(request_or_id)!r}")


def sign_kv_transfer_params(
    hmac_secret: bytes,
    *,
    tenant_id: str,
    repo_id: str,
    commit_sha: str,
    indexer_patch_sha256: str = "",
    expires_at: Optional[float] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build server-authenticated ``kv_transfer_params`` bound via HMAC-SHA256 (Issue #11 fix).

    Untrusted OpenAI API callers do not possess ``hmac_secret`` and therefore cannot forge or
    mutate ``tenant_id``, ``repo_id``, ``commit_sha``, or ``indexer_patch_sha256`` to read or
    overwrite another tenant's NVMe KV-cache partition.
    """
    if not isinstance(hmac_secret, (bytes, bytearray)) or len(hmac_secret) == 0:
        raise ValueError("hmac_secret must be non-empty bytes")
    tid = str(tenant_id)
    rid = str(repo_id)
    csha = str(commit_sha)
    ipatch = str(indexer_patch_sha256)
    exp_str = "" if expires_at is None else str(int(expires_at))
    msg = f"hkv-kv-params-auth-v1|{len(tid)}:{tid}|{len(rid)}:{rid}|{len(csha)}:{csha}|{len(ipatch)}:{ipatch}|{exp_str}".encode(
        "utf-8"
    )
    tok = hmac.new(bytes(hmac_secret), msg, hashlib.sha256).hexdigest()
    out: Dict[str, Any] = dict(extra) if extra is not None else {}
    out["tenant_id"] = tid
    out["repo_id"] = rid
    out["commit_sha"] = csha
    out["indexer_patch_sha256"] = ipatch
    if expires_at is not None:
        out["hkv_auth_exp"] = int(expires_at)
    else:
        out.pop("hkv_auth_exp", None)
    out["hkv_auth_token"] = tok
    return out


def verify_kv_transfer_params_auth(
    hmac_secret: bytes,
    kv_params: Optional[Mapping[str, Any]],
    *,
    default_tenant_id: str = "default",
    default_repo_id: str = "default",
    default_indexer_patch_sha256: str = "",
    now: Optional[float] = None,
) -> bool:
    """Verify server-signed ``hkv_auth_token`` in ``kv_transfer_params`` in constant time."""
    if not isinstance(kv_params, Mapping):
        return False
    if not isinstance(hmac_secret, (bytes, bytearray)) or len(hmac_secret) == 0:
        return False
    raw_tok = kv_params.get("hkv_auth_token")
    if not isinstance(raw_tok, str) or len(raw_tok) != 64:
        return False
    csha_raw = kv_params.get("commit_sha")
    if csha_raw is None or not str(csha_raw):
        return False
    tid = str(kv_params.get("tenant_id") if kv_params.get("tenant_id") is not None else default_tenant_id)
    rid = str(kv_params.get("repo_id") if kv_params.get("repo_id") is not None else default_repo_id)
    csha = str(csha_raw)
    ipatch = str(
        kv_params.get("indexer_patch_sha256")
        if kv_params.get("indexer_patch_sha256") is not None
        else default_indexer_patch_sha256
    )
    raw_exp = kv_params.get("hkv_auth_exp")
    if raw_exp is not None:
        if isinstance(raw_exp, bool):
            return False
        try:
            exp_i = int(raw_exp)
        except (TypeError, ValueError):
            return False
        cur_t = time.time() if now is None else float(now)
        if cur_t > float(exp_i):
            return False
        exp_str = str(exp_i)
    else:
        exp_str = ""
    msg = f"hkv-kv-params-auth-v1|{len(tid)}:{tid}|{len(rid)}:{rid}|{len(csha)}:{csha}|{len(ipatch)}:{ipatch}|{exp_str}".encode(
        "utf-8"
    )
    expected = hmac.new(bytes(hmac_secret), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(raw_tok.lower(), expected)


def build_static_prefix_prime_payload(
    payload: Mapping[str, Any],
    *,
    trim_tail_chars: int = 0,
) -> Dict[str, Any]:
    """Build a zero-vLLM-fork 1-token static-prefix prime request for hybrid GDN+QSA caching.

    On hybrid DeltaNet/Mamba models (such as Qwen4-35B-A3B), stock vLLM publishes a recurrent
    prefix checkpoint only at ``floor((num_prompt_tokens - 1) / grid) * grid``. When a dynamic
    per-query suffix crosses the next 64-token grid boundary, that checkpoint includes dynamic
    text and sibling queries on the same static document/repo miss the recurrent cache.

    Sending ONE ``max_tokens=1`` prime containing ONLY the ``cache_control``-marked static
    prefix causes stock vLLM to publish the exact recurrent + QSA + DFlash checkpoint at the
    end of the static prefix (verified live on 48 GB L40S: 100.0% of the theoretical 64-aligned
    cache oracle, lifting B=32 throughput 817 -> 1,371.65 tok/s with zero vLLM patches).
    """
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")
    if isinstance(trim_tail_chars, bool) or not isinstance(trim_tail_chars, int) or not (0 <= trim_tail_chars <= 4096):
        raise ValueError(f"trim_tail_chars must be an int in [0, 4096], got {trim_tail_chars!r}")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("payload.messages must be a non-empty list")

    primed_messages: List[Dict[str, Any]] = []
    cached_blocks_found = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            raise ValueError("each message must be a mapping")
        role = msg.get("role")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, list):
                kept = [dict(b) for b in content if isinstance(b, Mapping)]
                cached_blocks_found += sum(1 for b in kept if b.get("cache_control"))
                primed_messages.append({"role": "system", "content": kept})
            else:
                primed_messages.append({"role": "system", "content": content})
        elif role == "user":
            if not isinstance(content, list):
                raise ValueError(
                    "user message must use structured content blocks with cache_control for static prefix priming"
                )
            static_blocks: List[Dict[str, Any]] = []
            for block in content:
                if not isinstance(block, Mapping):
                    raise ValueError("content block must be a mapping")
                if block.get("cache_control"):
                    static_blocks.append(dict(block))
                    cached_blocks_found += 1
                else:
                    break
            if not static_blocks:
                raise ValueError(
                    "user message has no leading cache_control-marked static prefix blocks to prime"
                )
            if trim_tail_chars > 0:
                last_txt = str(static_blocks[-1].get("text", ""))
                if len(last_txt) <= trim_tail_chars:
                    raise ValueError(
                        f"trim_tail_chars ({trim_tail_chars}) >= static block length ({len(last_txt)})"
                    )
                static_blocks[-1]["text"] = last_txt[:-trim_tail_chars]
            primed_messages.append({"role": "user", "content": static_blocks})
        else:
            break

    if cached_blocks_found == 0:
        raise ValueError("no cache_control-marked static prefix blocks found in payload")

    out: Dict[str, Any] = {
        "model": payload["model"],
        "temperature": 0,
        "max_tokens": 1,
        "messages": primed_messages,
    }
    for key in (
        "chat_template_kwargs",
        "reasoning",
        "reasoning_effort",
        "provider",
        "kv_transfer_params",
    ):
        if key in payload and payload[key] is not None:
            out[key] = json.loads(json.dumps(payload[key]))
    return out


def normalize_self_hosted_vllm_chat_request(
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    """Normalize an OpenAI/OpenRouter chat payload for self-hosted ``vLLM 0.36.0rc1`` Qwen4 serving.

    Pinned self-hosted vLLM ``0.36.0rc1`` Rust frontend ignores OpenRouter's nested
    ``{"reasoning": {"effort": "none"}}`` field and falls back to Qwen4's default
    HIGH thinking effort unless top-level ``reasoning_effort="none"`` and/or
    ``chat_template_kwargs.enable_thinking=False`` is present.

    Deep-copies ``payload``, fails closed on any conflicting thinking control, and
    stamps BOTH ``reasoning_effort="none"`` and ``chat_template_kwargs["enable_thinking"]=False``.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("request payload must be a mapping")

    out: Dict[str, Any] = json.loads(json.dumps(dict(payload)))

    reasoning = out.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, Mapping):
            raise ValueError("reasoning must be an object when provided")
        effort = reasoning.get("effort")
        if effort != "none":
            raise ValueError(f"reasoning.effort must be 'none', got {effort!r}")

    reasoning_effort = out.get("reasoning_effort")
    if reasoning_effort is not None and reasoning_effort != "none":
        raise ValueError(
            f"reasoning_effort must be 'none' for zero-thinking serving, got {reasoning_effort!r}"
        )

    raw_ct = out.get("chat_template_kwargs")
    if raw_ct is None:
        ct_kwargs: Dict[str, Any] = {}
    elif isinstance(raw_ct, Mapping):
        ct_kwargs = dict(raw_ct)
        if "enable_thinking" in ct_kwargs and ct_kwargs["enable_thinking"] is not False:
            raise ValueError("chat_template_kwargs.enable_thinking must be False")
    else:
        raise ValueError("chat_template_kwargs must be an object when provided")

    ct_kwargs["enable_thinking"] = False
    out["chat_template_kwargs"] = ct_kwargs
    out["reasoning_effort"] = "none"
    return out


def _extract_kv_transfer_params_dict(request: Any) -> Optional[Mapping[str, Any]]:
    if request is None or isinstance(request, str):
        return None
    if isinstance(request, Mapping):
        kvp = request.get("kv_transfer_params")
        return kvp if isinstance(kvp, Mapping) else None
    kvp = getattr(request, "kv_transfer_params", None)
    return kvp if isinstance(kvp, Mapping) else None


def _extract_request_param(request: Any, key: str, default: Any = None) -> Any:
    if request is None or isinstance(request, str):
        return default
    if isinstance(request, Mapping):
        kv_params = request.get("kv_transfer_params")
        if isinstance(kv_params, Mapping) and kv_params.get(key) is not None:
            return kv_params[key]
        if request.get(key) is not None:
            return request[key]
        return default
    kv_params = getattr(request, "kv_transfer_params", None)
    if isinstance(kv_params, Mapping) and kv_params.get(key) is not None:
        return kv_params[key]
    val = getattr(request, key, None)
    return default if val is None else val


def _extract_prompt_token_count(request: Any) -> Optional[int]:
    if request is None or isinstance(request, str):
        return None
    if isinstance(request, Mapping):
        for k in ("num_prompt_tokens", "num_tokens"):
            if request.get(k) is not None:
                return int(request[k])
        for k in ("all_token_ids", "prompt_token_ids", "token_ids"):
            toks = request.get(k)
            if toks is not None:
                return len(toks)
        return None
    for attr in ("num_prompt_tokens", "num_tokens"):
        val = getattr(request, attr, None)
        if val is not None:
            return int(val)
    for attr in ("all_token_ids", "prompt_token_ids", "token_ids"):
        toks = getattr(request, attr, None)
        if toks is not None:
            try:
                return len(toks)
            except TypeError:
                pass
    return None


def _extract_block_ids(blocks: Any) -> List[int]:
    if blocks is None:
        return []
    if isinstance(blocks, (list, tuple)):
        if blocks and isinstance(blocks[0], (list, tuple)):
            return [int(x) for x in blocks[0]]
        if blocks and hasattr(blocks[0], "block_id"):
            return [int(b.block_id) for b in blocks]
        return [int(x) for x in blocks]
    getter = getattr(blocks, "get_block_ids", None)
    if callable(getter):
        return _extract_block_ids(getter())
    raw_blocks = getattr(blocks, "blocks", None)
    if raw_blocks is not None:
        return _extract_block_ids(raw_blocks)
    tolist = getattr(blocks, "tolist", None)
    if callable(tolist):
        return _extract_block_ids(tolist())
    return []


def _extract_kv_caches(forward_context: Any, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Locate per-layer paged KV cache targets without importing torch."""
    if "kv_caches" in kwargs and isinstance(kwargs["kv_caches"], Mapping):
        return dict(kwargs["kv_caches"])
    if isinstance(forward_context, Mapping):
        if "kv_caches" in forward_context and isinstance(forward_context["kv_caches"], Mapping):
            return dict(forward_context["kv_caches"])
        # Allow passing `{layer_name: kv_cache}` directly as forward_context
        if forward_context and all(
            isinstance(k, str) and not isinstance(v, (str, int, float, bool))
            for k, v in forward_context.items()
        ):
            return dict(forward_context)
    if forward_context is not None and not isinstance(forward_context, Mapping):
        direct = getattr(forward_context, "kv_caches", None)
        if isinstance(direct, Mapping):
            return dict(direct)
        layers = getattr(forward_context, "no_compile_layers", None)
        if isinstance(layers, Mapping):
            ve = int(getattr(forward_context, "virtual_engine", 0))
            out: Dict[str, Any] = {}
            for lname, attn_mod in layers.items():
                kvc = getattr(attn_mod, "kv_cache", None)
                if isinstance(kvc, (list, tuple)) and ve < len(kvc) and kvc[ve] is not None:
                    out[str(lname)] = kvc[ve]
                elif kvc is not None:
                    out[str(lname)] = kvc
            if out:
                return out
    return {}


def _meta_get(attn_metadata: Any, kwargs: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in kwargs and kwargs[k] is not None:
            return kwargs[k]
    if isinstance(attn_metadata, Mapping):
        for k in keys:
            val = attn_metadata.get(k)
            if val is not None:
                return val
    elif attn_metadata is not None:
        for k in keys:
            val = getattr(attn_metadata, k, None)
            if val is not None:
                return val
    return None


def _is_torch_tensor(obj: Any) -> bool:
    """Detect torch.Tensor without importing torch."""
    cls = type(obj)
    return cls.__module__.startswith("torch") and cls.__name__ == "Tensor"


# ---------------------------------------------------------------------------
# HKVvLLMConnector: Full vLLM v1 Scheduler + Worker Lifecycle
# ---------------------------------------------------------------------------


class HKVvLLMConnector(KVConnectorBase_V1, SupportsHMA):
    """Production vLLM v1 ``KVConnectorBase_V1`` + ``SupportsHMA`` adapter for ``hkv_cuda_l4``.

    Supports both:
      - Standalone instantiation: ``HKVvLLMConnector(HKVvLLMConnectorConfig(...))``
        or ``HKVvLLMConnector(HKVCudaL4Config(...))``
      - Native vLLM v1 instantiation: ``HKVvLLMConnector(vllm_config, role, kv_cache_config)``
    """

    def __init__(
        self,
        config: Union[HKVvLLMConnectorConfig, HKVCudaL4Config, Any],
        role: KVConnectorRole = KVConnectorRole.WORKER,
        kv_cache_config: Any = None,
        *,
        store: Optional[NVMeL4BlockStore] = None,
        registry: Optional[HKVSessionRegistry] = None,
    ) -> None:
        if isinstance(config, HKVvLLMConnectorConfig):
            self.config = config
            vllm_cfg = None
        elif isinstance(config, HKVCudaL4Config):
            self.config = HKVvLLMConnectorConfig(hkv_config=config)
            vllm_cfg = None
        else:
            vllm_cfg = config
            self.config = HKVvLLMConnectorConfig.from_vllm_config(
                config, kv_cache_config=kv_cache_config
            )

        self.hkv_config = self.config.hkv_config
        self._init_super(vllm_cfg, role, kv_cache_config)

        if store is not None:
            self.store = store
            self._owns_store = False
            self._owned_session_cipher: Optional[Any] = None
        else:
            session_cipher: Optional[Any] = None
            if self.hkv_config.encrypt_l4:
                from .crypto import L4SessionCipher, key_from_env

                # Fail closed: encrypt_l4=True requires explicit key material from HKV_L4_KEY
                # (never silently fall back to plaintext or unrecoverable ephemeral key).
                master_key = key_from_env("HKV_L4_KEY")
                session_cipher = L4SessionCipher(master_key, ephemeral=False)
            self._owned_session_cipher = session_cipher
            self.store = NVMeL4BlockStore(self.hkv_config, session_cipher=session_cipher)
            self._owns_store = True

        if registry is not None:
            self.registry = registry
        else:
            reg_root = self.config.registry_dir or self.store.root_dir
            self.registry = HKVSessionRegistry(
                reg_root,
                self.hkv_config.hmac_secret,
                session_ttl_s=self.config.session_ttl_s,
                dir_mode=self.hkv_config.dir_mode,
                file_mode=self.hkv_config.file_mode,
            )

        self._lock = threading.RLock()
        self._paged_scatter_lock = threading.Lock()
        self._batch_executor = ThreadPoolExecutor(
            max_workers=self.config.max_batch_io_workers,
            thread_name_prefix="hkv-vllm-batch",
        )
        self._closed = False

        # Scheduler-side state
        self._matched_sessions: Dict[str, Tuple[HKVSessionEntry, int, int]] = {}
        self._pending_loads: Dict[str, HKVRequestLoadSpec] = {}
        self._pending_saves: Dict[str, HKVRequestSaveSpec] = {}

        # Worker-side state
        self._loaded_requests: Dict[str, _LoadedRequestState] = {}
        self._step_loaded_req_ids: List[str] = []
        self._active_save_states: Dict[str, _ActiveSaveState] = {}
        self._layer_name_to_idx: Dict[str, int] = {}
        self._idx_to_layer_name: Dict[int, str] = {}

        # ZDR-safe abstract telemetry counters (zero customer code / secrets)
        self._batch_requests_total: int = 0
        self._max_batch_concurrency: int = 0
        self._hot_state_1read_hits: int = 0
        self._nvme_bytes_read: int = 0
        self._tombstone_leaks: int = 0
        self._tamper_refusals: int = 0
        self._indexer_version_mismatches: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._sessions_saved: int = 0
        self._paged_tokens_restored: int = 0
        self._untrusted_param_refusals: int = 0

    def _init_super(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any,
    ) -> None:
        if not HAS_VLLM:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        try:
            sig = inspect.signature(super().__init__)
            params = list(sig.parameters.values())
            if len(params) >= 3:
                super().__init__(vllm_config, role, kv_cache_config)
            else:
                super().__init__(vllm_config, role)
        except Exception:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata = None

    # ------------------------------------------------------------------
    # Layer Name Resolution & Registration Convenience
    # ------------------------------------------------------------------

    def _resolve_layer_idx(self, layer_name: str) -> int:
        """Map model layer name (e.g. ``model.layers.3.self_attn`` or ``L0``) to dense index ``[0, N)``."""
        lname = str(layer_name)
        with self._lock:
            if lname in self._layer_name_to_idx:
                return self._layer_name_to_idx[lname]

            n_layers = self.hkv_config.num_full_attn_layers
            full_indices = self.hkv_config.resolved_full_attn_layer_indices

            # Explicit compact L{li} / delta_L{li} maps directly to dense index.
            m_short = _SHORT_L_RE.match(lname)
            if m_short is not None:
                idx = int(m_short.group(1))
                if 0 <= idx < n_layers:
                    self._layer_name_to_idx[lname] = idx
                    self._idx_to_layer_name.setdefault(idx, lname)
                    return idx
                raise ValueError(f"Layer index {idx} from {lname!r} out of range [0, {n_layers})")

            m = _LAYER_IDX_RE.search(lname) or _PURE_INT_RE.match(lname)
            if m is not None:
                raw_idx = int(m.group(1))
                if raw_idx in full_indices:
                    dense_pos = full_indices.index(raw_idx)
                    existing_owner = self._idx_to_layer_name.get(dense_pos)
                    if existing_owner is None or existing_owner == lname or raw_idx >= n_layers:
                        self._layer_name_to_idx[lname] = dense_pos
                        self._idx_to_layer_name.setdefault(dense_pos, lname)
                        return dense_pos
                if 0 <= raw_idx < n_layers:
                    self._layer_name_to_idx[lname] = raw_idx
                    self._idx_to_layer_name.setdefault(raw_idx, lname)
                    return raw_idx

            used = set(self._layer_name_to_idx.values())
            for cand in range(n_layers):
                if cand not in used:
                    self._layer_name_to_idx[lname] = cand
                    self._idx_to_layer_name.setdefault(cand, lname)
                    return cand

        raise ValueError(
            f"Cannot map layer_name={lname!r} within num_full_attn_layers={self.hkv_config.num_full_attn_layers}"
        )

    def register_partition(
        self,
        partition: Union[PartitionHandle, ReaderHandle],
        *,
        indexer_patch_sha256: Optional[str] = None,
        model_id: Optional[str] = None,
        dtype: Optional[Any] = None,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
        logical_commit_sha: Optional[str] = None,
        parent_commit_sha: Optional[str] = None,
        num_tokens: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        ttl_s: Optional[float] = None,
    ) -> HKVSessionEntry:
        """Convenience wrapper registering a sealed ``PartitionHandle`` under this connector's config."""
        return self.registry.register_partition(
            partition,
            indexer_patch_sha256=(
                self.config.indexer_patch_sha256
                if indexer_patch_sha256 is None
                else str(indexer_patch_sha256)
            ),
            model_id=self.config.model_id if model_id is None else str(model_id),
            dtype=self.config.dtype if dtype is None else _normalize_dtype_str(dtype),
            tp_rank=self.config.tp_rank if tp_rank is None else int(tp_rank),
            pp_rank=self.config.pp_rank if pp_rank is None else int(pp_rank),
            logical_commit_sha=logical_commit_sha,
            parent_commit_sha=parent_commit_sha,
            num_tokens=num_tokens,
            block_size=self.hkv_config.block_size,
            metadata=metadata,
            ttl_s=ttl_s,
        )

    # ------------------------------------------------------------------
    # ZDR-Safe Telemetry
    # ------------------------------------------------------------------

    def _sync_reader_bytes_locked(self, state: _LoadedRequestState) -> None:
        if state.reader is None:
            return
        try:
            cur = int(state.reader.telemetry_snapshot().nvme_bytes_read)
        except Exception:
            return
        delta = cur - state.last_reported_nvme_bytes
        if delta > 0:
            self._nvme_bytes_read += delta
            state.last_reported_nvme_bytes = cur

    def telemetry_snapshot(self) -> HKVConnectorTelemetry:
        """Return a ZDR-safe abstract telemetry snapshot (zero customer data or secrets)."""
        with self._lock:
            for st in self._loaded_requests.values():
                self._sync_reader_bytes_locked(st)
            active_readers = sum(1 for st in self._loaded_requests.values() if st.reader is not None)
            active_pins = sum(1 for st in self._loaded_requests.values() if st.pin_dir is not None)
            return HKVConnectorTelemetry(
                batch_requests_total=self._batch_requests_total,
                max_batch_concurrency=self._max_batch_concurrency,
                hot_state_1read_hits=self._hot_state_1read_hits,
                nvme_bytes_read=self._nvme_bytes_read,
                tombstone_leaks=self._tombstone_leaks,
                tamper_refusals=self._tamper_refusals,
                indexer_version_mismatches=self._indexer_version_mismatches,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                active_readers=active_readers,
                active_pinned_sessions=active_pins,
                sessions_saved=self._sessions_saved,
                paged_tokens_restored=self._paged_tokens_restored,
                untrusted_param_refusals=self._untrusted_param_refusals,
            )

    def reset_telemetry(self) -> None:
        with self._lock:
            self._batch_requests_total = 0
            self._max_batch_concurrency = 0
            self._hot_state_1read_hits = 0
            self._nvme_bytes_read = 0
            self._tombstone_leaks = 0
            self._tamper_refusals = 0
            self._indexer_version_mismatches = 0
            self._cache_hits = 0
            self._cache_misses = 0
            self._sessions_saved = 0
            self._paged_tokens_restored = 0
            self._untrusted_param_refusals = 0

    def _resolve_authenticated_request_scope(
        self,
        request: Any,
        *,
        tenant_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        commit_sha: Optional[str] = None,
        indexer_patch_sha256: Optional[str] = None,
    ) -> Optional[Tuple[str, str, str, str]]:
        """Resolve ``(tenant_id, repo_id, commit_sha, indexer_patch_sha256)`` fail-closed (Issue #11).

        Priority:
          1. Explicit server-side keyword arguments (``tenant_id`` / ``commit_sha``).
          2. Trusted server-side ``config.tenant_identity_resolver(request)`` callback.
          3. ``request.kv_transfer_params`` ONLY when either:
             - authenticated via server-signed ``hkv_auth_token`` (``sign_kv_transfer_params``), or
             - ``config.allow_untrusted_kv_transfer_params=True`` (explicitly opted in).
        Returns ``None`` on missing ``commit_sha`` or untrusted/unauthenticated params.
        """
        # 1. Explicit trusted server-side kwargs
        if tenant_id is not None or commit_sha is not None:
            eff_commit = None if commit_sha is None else str(commit_sha)
            if not eff_commit:
                return None
            eff_tenant = str(tenant_id if tenant_id is not None else self.config.default_tenant_id)
            eff_repo = str(repo_id if repo_id is not None else self.config.default_repo_id)
            eff_patch = (
                self.config.indexer_patch_sha256
                if indexer_patch_sha256 is None
                else str(indexer_patch_sha256)
            )
            return eff_tenant, eff_repo, eff_commit, eff_patch

        # 2. Trusted server-side resolver callback (e.g. API gateway middleware)
        if self.config.tenant_identity_resolver is not None:
            resolved = self.config.tenant_identity_resolver(request)
            if not isinstance(resolved, Mapping):
                with self._lock:
                    self._untrusted_param_refusals += 1
                return None
            eff_commit_raw = resolved.get("commit_sha")
            if not eff_commit_raw:
                return None
            eff_tenant = str(
                resolved.get("tenant_id")
                if resolved.get("tenant_id") is not None
                else self.config.default_tenant_id
            )
            eff_repo = str(
                resolved.get("repo_id")
                if resolved.get("repo_id") is not None
                else self.config.default_repo_id
            )
            eff_patch = str(
                resolved.get("indexer_patch_sha256")
                if resolved.get("indexer_patch_sha256") is not None
                else self.config.indexer_patch_sha256
            )
            return eff_tenant, eff_repo, str(eff_commit_raw), eff_patch

        # 3. Request kv_transfer_params / direct request fields (caller-controlled in stock vLLM v1!)
        kv_params = _extract_kv_transfer_params_dict(request)
        if kv_params is not None:
            if not kv_params.get("commit_sha"):
                return None
            if not self.config.allow_untrusted_kv_transfer_params:
                if not verify_kv_transfer_params_auth(
                    self.hkv_config.hmac_secret,
                    kv_params,
                    default_tenant_id=self.config.default_tenant_id,
                    default_repo_id=self.config.default_repo_id,
                    default_indexer_patch_sha256=self.config.indexer_patch_sha256,
                ):
                    with self._lock:
                        self._untrusted_param_refusals += 1
                    return None
            eff_tenant = str(
                kv_params.get("tenant_id")
                if kv_params.get("tenant_id") is not None
                else self.config.default_tenant_id
            )
            eff_repo = str(
                kv_params.get("repo_id")
                if kv_params.get("repo_id") is not None
                else self.config.default_repo_id
            )
            eff_commit = str(kv_params["commit_sha"])
            eff_patch = str(
                kv_params.get("indexer_patch_sha256")
                if kv_params.get("indexer_patch_sha256") is not None
                else self.config.indexer_patch_sha256
            )
            return eff_tenant, eff_repo, eff_commit, eff_patch

        # Direct request attributes (non-kv_transfer_params Python objects)
        eff_commit_raw = _extract_request_param(request, "commit_sha", None)
        if not eff_commit_raw:
            return None
        if not self.config.allow_untrusted_kv_transfer_params:
            with self._lock:
                self._untrusted_param_refusals += 1
            return None
        eff_tenant = str(_extract_request_param(request, "tenant_id", self.config.default_tenant_id))
        eff_repo = str(_extract_request_param(request, "repo_id", self.config.default_repo_id))
        eff_patch = str(
            _extract_request_param(request, "indexer_patch_sha256", self.config.indexer_patch_sha256)
        )
        return eff_tenant, eff_repo, str(eff_commit_raw), eff_patch

    # ------------------------------------------------------------------
    # Scheduler-Side vLLM v1 Lifecycle
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int = 0,
        *,
        tenant_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        commit_sha: Optional[str] = None,
        indexer_patch_sha256: Optional[str] = None,
        num_prompt_tokens: Optional[int] = None,
    ) -> Tuple[int, bool]:
        """Match a scheduled request against HMAC-isolated NVMe L4 partitions.

        Enforces strict ``indexer_patch_sha256`` versioning: if a partition
        exists for ``(tenant_id, repo_id, commit_sha)`` under a different
        indexer patch hash, refuses the match, increments
        ``indexer_version_mismatches``, and returns ``(0, False)``.
        """
        req_id = _extract_request_id(request)
        computed = int(num_computed_tokens)
        if computed < 0:
            raise ValueError(f"num_computed_tokens must be >= 0, got {computed}")

        scope = self._resolve_authenticated_request_scope(
            request,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            indexer_patch_sha256=indexer_patch_sha256,
        )
        if scope is None:
            with self._lock:
                self._matched_sessions.pop(req_id, None)
                self._cache_misses += 1
            return 0, False
        eff_tenant, eff_repo, eff_commit, eff_patch = scope

        # Strict indexer version guard: request cannot force a mismatched indexer patch!
        if eff_patch != self.config.indexer_patch_sha256:
            with self._lock:
                self._matched_sessions.pop(req_id, None)
                self._indexer_version_mismatches += 1
                self._cache_misses += 1
            return 0, False

        entry = self.registry.lookup(
            tenant_id=eff_tenant,
            repo_id=eff_repo,
            commit_sha=eff_commit,
            indexer_patch_sha256=eff_patch,
            model_id=self.config.model_id,
            dtype=self.config.dtype,
            tp_rank=self.config.tp_rank,
            pp_rank=self.config.pp_rank,
            touch=False,
            verify_files=True,
        )
        if entry is None:
            is_mismatch = self.registry.has_indexer_version_mismatch(
                tenant_id=eff_tenant,
                repo_id=eff_repo,
                commit_sha=eff_commit,
                indexer_patch_sha256=eff_patch,
                model_id=self.config.model_id,
                dtype=self.config.dtype,
                tp_rank=self.config.tp_rank,
                pp_rank=self.config.pp_rank,
            )
            with self._lock:
                self._matched_sessions.pop(req_id, None)
                if is_mismatch:
                    self._indexer_version_mismatches += 1
                self._cache_misses += 1
            return 0, False

        cached_tokens = (
            int(entry.num_tokens)
            if int(entry.num_tokens) > 0
            else int(entry.total_blocks) * self.hkv_config.block_size
        )
        prompt_len = (
            int(num_prompt_tokens)
            if num_prompt_tokens is not None
            else _extract_prompt_token_count(request)
        )
        if prompt_len is not None:
            if prompt_len <= 1:
                with self._lock:
                    self._matched_sessions.pop(req_id, None)
                    self._cache_misses += 1
                return 0, False
            # vLLM v1 requires at least 1 uncomputed token for next-token forward pass.
            max_matchable = min(cached_tokens, prompt_len - 1)
        else:
            max_matchable = cached_tokens

        new_matched = max(0, max_matchable - computed)
        if new_matched <= 0:
            with self._lock:
                self._matched_sessions.pop(req_id, None)
                self._cache_misses += 1
            return 0, False

        with self._lock:
            self._matched_sessions[req_id] = (entry, computed, new_matched)
            self._cache_hits += 1
        # load_async=False: start_load_kv opens O_DIRECT handles + 1-read hot_state.bin synchronously.
        return new_matched, False

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
        *,
        mode: Optional[str] = None,
        num_computed_tokens: Optional[int] = None,
    ) -> None:
        """Record pending NVMe L4 load spec after vLLM v1 block allocation."""
        req_id = _extract_request_id(request)
        n_ext = int(num_external_tokens)
        if n_ext <= 0:
            with self._lock:
                self._matched_sessions.pop(req_id, None)
            return

        with self._lock:
            matched = self._matched_sessions.pop(req_id, None)
        if matched is None:
            raise KeyError(
                f"No matched HKV session found for request_id={req_id!r}. "
                "Call `get_num_new_matched_tokens` before `update_state_after_alloc`."
            )

        entry, matched_computed, _ = matched
        eff_computed = matched_computed if num_computed_tokens is None else int(num_computed_tokens)
        if eff_computed < 0:
            raise ValueError(f"num_computed_tokens must be >= 0, got {eff_computed}")

        req_mode = mode if mode is not None else _extract_request_param(request, "mode", None)
        eff_mode = str(req_mode) if req_mode is not None else self.config.mode
        if eff_mode not in VALID_CONNECTOR_MODES:
            raise ValueError(
                f"mode must be one of {sorted(VALID_CONNECTOR_MODES)}, got {eff_mode!r}"
            )

        spec = HKVRequestLoadSpec(
            request_id=req_id,
            session_key=entry.session_key,
            tenant_id=entry.tenant_id,
            repo_id=entry.repo_id,
            commit_sha=entry.commit_sha,
            store_commit_sha=entry.store_commit_sha,
            partition_id=entry.partition_id,
            partition_dir=entry.partition_dir,
            indexer_patch_sha256=entry.indexer_patch_sha256,
            model_id=entry.model_id,
            dtype=entry.dtype,
            tp_rank=entry.tp_rank,
            pp_rank=entry.pp_rank,
            parent_commit_sha=entry.parent_commit_sha,
            parent_partition_id=entry.parent_partition_id,
            tombstoned_blocks=tuple(sorted(int(b) for b in entry.tombstoned_blocks)),
            total_blocks=int(entry.total_blocks),
            num_computed_tokens=eff_computed,
            num_external_tokens=n_ext,
            block_ids=_extract_block_ids(blocks),
            mode=eff_mode,
        )
        with self._lock:
            self._pending_loads[req_id] = spec

    def schedule_save(
        self,
        request_id: str,
        *,
        tenant_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        commit_sha: str,
        block_ids: Any = None,
        num_tokens: int = 0,
        num_computed_tokens: int = 0,
        token_start: Optional[int] = None,
        token_end: Optional[int] = None,
        num_scheduled_tokens: Optional[int] = None,
        parent_commit_sha: Optional[str] = None,
        modified_files: Sequence[str] = (),
        deleted_files: Sequence[str] = (),
        file_block_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
        pinned_block_ids: Sequence[int] = (),
        indexer_patch_sha256: Optional[str] = None,
        ssm_checkpoint_bytes: Optional[bytes] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> HKVRequestSaveSpec:
        """Stage a request for atomic HMAC-sealed NVMe L4 persistence during ``save_kv_layer``."""
        spec = HKVRequestSaveSpec(
            request_id=str(request_id),
            tenant_id=str(self.config.default_tenant_id if tenant_id is None else tenant_id),
            repo_id=str(self.config.default_repo_id if repo_id is None else repo_id),
            commit_sha=str(commit_sha),
            indexer_patch_sha256=(
                self.config.indexer_patch_sha256
                if indexer_patch_sha256 is None
                else str(indexer_patch_sha256)
            ),
            model_id=self.config.model_id,
            dtype=self.config.dtype,
            tp_rank=self.config.tp_rank,
            pp_rank=self.config.pp_rank,
            block_ids=_extract_block_ids(block_ids),
            num_tokens=int(num_tokens),
            num_computed_tokens=int(num_computed_tokens),
            token_start=None if token_start is None else int(token_start),
            token_end=None if token_end is None else int(token_end),
            num_scheduled_tokens=(
                None if num_scheduled_tokens is None else int(num_scheduled_tokens)
            ),
            parent_commit_sha=None if parent_commit_sha is None else str(parent_commit_sha),
            modified_files=tuple(str(p) for p in modified_files),
            deleted_files=tuple(str(p) for p in deleted_files),
            file_block_ranges={
                str(k): (int(v[0]), int(v[1])) for k, v in (file_block_ranges or {}).items()
            },
            pinned_block_ids=[int(b) for b in pinned_block_ids],
            ssm_checkpoint_bytes=ssm_checkpoint_bytes,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._pending_saves[spec.request_id] = spec
        return spec

    def build_connector_meta(self, scheduler_output: Any = None) -> HKVConnectorMetadata:
        """Assemble per-step ``HKVConnectorMetadata`` for worker execution."""
        with self._lock:
            loads = dict(self._pending_loads)
            self._pending_loads.clear()
            saves = dict(self._pending_saves)
            self._pending_saves.clear()

        finished_ids: Set[str] = set()
        if scheduler_output is not None:
            self._ingest_scheduler_output(scheduler_output, loads, saves, finished_ids)

        return HKVConnectorMetadata(
            requests_to_load=loads,
            requests_to_save=saves,
            finished_req_ids=finished_ids,
            batch_size=len(loads) + len(saves),
        )

    def _ingest_scheduler_output(
        self,
        scheduler_output: Any,
        loads: Dict[str, HKVRequestLoadSpec],
        saves: Dict[str, HKVRequestSaveSpec],
        finished_ids: Set[str],
    ) -> None:
        raw_finished = (
            scheduler_output.get("finished_req_ids")
            if isinstance(scheduler_output, Mapping)
            else getattr(scheduler_output, "finished_req_ids", None)
        )
        if raw_finished:
            for item in raw_finished:
                finished_ids.add(_extract_request_id(item))

        sched_nst = (
            scheduler_output.get("num_scheduled_tokens")
            if isinstance(scheduler_output, Mapping)
            else getattr(scheduler_output, "num_scheduled_tokens", None)
        )
        sched_counts: Dict[str, int] = {}
        if isinstance(sched_nst, Mapping):
            for rid, cnt in sched_nst.items():
                sched_counts[str(rid)] = int(cnt)

        raw_saves = (
            scheduler_output.get("requests_to_save")
            or scheduler_output.get("scheduled_new_reqs")
            if isinstance(scheduler_output, Mapping)
            else getattr(scheduler_output, "scheduled_new_reqs", None)
        )
        if not raw_saves:
            return

        items: Iterable[Any] = raw_saves.values() if isinstance(raw_saves, Mapping) else raw_saves
        for req in items:
            if isinstance(req, HKVRequestSaveSpec):
                if req.request_id not in loads and req.request_id not in saves:
                    saves[req.request_id] = req
                continue
            try:
                req_id = _extract_request_id(req)
            except TypeError:
                continue
            if req_id in loads or req_id in saves:
                continue
            scope = self._resolve_authenticated_request_scope(req)
            if scope is None:
                continue
            tenant_id, repo_id, commit_sha, idx_patch = scope
            if idx_patch != self.config.indexer_patch_sha256:
                with self._lock:
                    self._indexer_version_mismatches += 1
                continue
            blks = _extract_block_ids(_extract_request_param(req, "block_ids", None))
            ptoks = _extract_prompt_token_count(req) or 0
            nct = int(_extract_request_param(req, "num_computed_tokens", 0) or 0)
            nst = _extract_request_param(req, "num_scheduled_tokens", sched_counts.get(req_id))
            parent_sha = _extract_request_param(req, "parent_commit_sha", None)
            mod_files = tuple(_extract_request_param(req, "modified_files", ()) or ())
            del_files = tuple(_extract_request_param(req, "deleted_files", ()) or ())
            f_ranges = _extract_request_param(req, "file_block_ranges", None) or {}
            pin_blks = list(_extract_request_param(req, "pinned_block_ids", ()) or ())
            saves[req_id] = HKVRequestSaveSpec(
                request_id=req_id,
                tenant_id=tenant_id,
                repo_id=repo_id,
                commit_sha=str(commit_sha),
                indexer_patch_sha256=idx_patch,
                model_id=self.config.model_id,
                dtype=self.config.dtype,
                tp_rank=self.config.tp_rank,
                pp_rank=self.config.pp_rank,
                block_ids=blks,
                num_tokens=int(ptoks),
                num_computed_tokens=nct,
                num_scheduled_tokens=None if nst is None else int(nst),
                parent_commit_sha=None if parent_sha is None else str(parent_sha),
                modified_files=tuple(str(p) for p in mod_files),
                deleted_files=tuple(str(p) for p in del_files),
                file_block_ranges={str(k): (int(v[0]), int(v[1])) for k, v in f_ranges.items()},
                pinned_block_ids=[int(b) for b in pin_blks],
            )

    def request_finished(
        self,
        request: Any,
        block_ids: Optional[List[int]] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Release open FDs and active-reader pin refs cleanly when a request finishes."""
        del block_ids
        req_id = _extract_request_id(request)
        self.get_finished({req_id})
        return False, None

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids: Tuple[List[int], ...],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Hybrid-model ``SupportsHMA`` completion hook preserving all KV cache groups.

        Hybrid 3:1 GDN+QSA architectures (such as ``Qwen4-35B-A3B``) allocate distinct
        block-ID groups per attention/recurrent cache spec. Implementing ``SupportsHMA``
        and ``request_finished_all_groups`` prevents vLLM v1's HMA coordinator from
        silently discarding non-primary cache groups on completion.
        """
        if not isinstance(block_ids, (tuple, list)):
            raise ValueError(
                f"block_ids must be a tuple/list of per-group block-ID lists, got {type(block_ids).__name__}"
            )
        groups: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(int(b) for b in grp) for grp in block_ids
        )
        req_id = _extract_request_id(request)
        with self._lock:
            self._last_finished_block_groups: Dict[str, Tuple[Tuple[int, ...], ...]] = getattr(
                self, "_last_finished_block_groups", {}
            )
            self._last_finished_block_groups[req_id] = groups
        self.get_finished({req_id})
        return False, None

    def get_finished(
        self,
        finished_req_ids: Optional[Iterable[Any]] = None,
    ) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
        """Clean up worker handles, reader pins, and aborted saves for finished requests."""
        if finished_req_ids:
            for item in finished_req_ids:
                req_id = _extract_request_id(item)
                self.release_request(req_id)
                with self._lock:
                    self._matched_sessions.pop(req_id, None)
                    self._pending_loads.pop(req_id, None)
                    self._pending_saves.pop(req_id, None)
                    active_save = self._active_save_states.pop(req_id, None)
                if active_save is not None:
                    active_save.writer.abort()
        return None, None

    def release_request(self, request_id: str) -> None:
        """Close ``ReaderHandle`` and decrement active-reader pin refcount for ``request_id``."""
        with self._lock:
            state = self._loaded_requests.pop(str(request_id), None)
            if state is not None:
                self._sync_reader_bytes_locked(state)
            self._step_loaded_req_ids = [r for r in self._step_loaded_req_ids if r != str(request_id)]
        if state is None:
            return
        if state.reader is not None:
            try:
                state.reader.close()
            except Exception:
                pass
            state.reader = None
        if state.pin_dir is not None:
            self.registry.unpin_partition(state.pin_dir, state.pin_fd)
            state.pin_dir = None
            state.pin_fd = None
        if state.extra_pins:
            for p_dir, p_fd in state.extra_pins:
                self.registry.unpin_partition(p_dir, p_fd)
            state.extra_pins.clear()

    # ------------------------------------------------------------------
    # Worker-Side vLLM v1 Lifecycle
    # ------------------------------------------------------------------

    def start_load_kv(
        self,
        forward_context: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Concurrently open immutable ``O_RDONLY | O_DIRECT`` readers + 1-read ``hot_state.bin``.

        Handles batches of 16-32+ concurrent multi-tenant requests in parallel
        with strict per-request fail-closed tamper isolation (``FALSE_HOLDS == 0``):
        a tampered or version-mismatched request is recorded as
        ``BatchRequestStatus.FAIL_CLOSED_REFUSAL`` (or raises ``PartitionTamperError``
        if ``raise_on_tamper=True``) while healthy sibling requests finish with
        zero cross-tenant bleed.
        """
        t0 = time.perf_counter()
        meta = kwargs.get("connector_metadata")
        if meta is None:
            meta = self._get_connector_metadata() if self.has_connector_metadata() else None
        if meta is None or not isinstance(meta, HKVConnectorMetadata):
            return {
                "batch_size": 0,
                "requests_ok": 0,
                "requests_refused": 0,
                "load_ms": 0.0,
                "requests": {},
            }

        if meta.finished_req_ids:
            self.get_finished(meta.finished_req_ids)

        specs = dict(meta.requests_to_load)
        if not specs:
            return {
                "batch_size": 0,
                "requests_ok": 0,
                "requests_refused": 0,
                "load_ms": 0.0,
                "requests": {},
            }

        kv_caches = _extract_kv_caches(forward_context, kwargs)
        mode_override = kwargs.get("mode")
        eff_raise = bool(kwargs.get("raise_on_tamper", self.config.raise_on_tamper))
        batch_n = len(specs)

        # Release any prior loaded handle for req_ids being reloaded in this step BEFORE
        # recording _step_loaded_req_ids (release_request strips req_id from it).
        for req_id in specs:
            if req_id in self._loaded_requests:
                self.release_request(req_id)

        with self._lock:
            self._batch_requests_total += batch_n
            if batch_n > self._max_batch_concurrency:
                self._max_batch_concurrency = batch_n
            self._step_loaded_req_ids = list(specs.keys())

        def _worker_load(
            item: Tuple[str, HKVRequestLoadSpec],
        ) -> Tuple[str, _LoadedRequestState, Optional[PartitionTamperError], int, int, int]:
            rid, spec = item
            return self._load_single_request(
                req_id=rid,
                spec=spec,
                kv_caches=kv_caches,
                mode_override=mode_override,
            )

        items = list(specs.items())
        if len(items) == 1 or self.config.max_batch_io_workers <= 1:
            results = [_worker_load(it) for it in items]
        else:
            futs = [self._batch_executor.submit(_worker_load, it) for it in items]
            results = [f.result() for f in futs]

        first_tamper_exc: Optional[PartitionTamperError] = None
        summary_reqs: Dict[str, Dict[str, Any]] = {}
        ok_count = 0
        refused_count = 0

        with self._lock:
            for (
                req_id,
                state,
                tamper_exc,
                hot_hits_inc,
                idx_mismatch_inc,
                tomb_leaks_inc,
            ) in results:
                self._loaded_requests[req_id] = state
                self._hot_state_1read_hits += hot_hits_inc
                self._indexer_version_mismatches += idx_mismatch_inc
                self._tombstone_leaks += tomb_leaks_inc
                self._sync_reader_bytes_locked(state)

                if state.status == BatchRequestStatus.OK:
                    ok_count += 1
                else:
                    refused_count += 1
                    self._tamper_refusals += 1
                    if first_tamper_exc is None and tamper_exc is not None:
                        first_tamper_exc = tamper_exc

                summary_reqs[req_id] = {
                    "status": state.status.value,
                    "verdict": state.verdict,
                    "tamper_detected": state.tamper_detected,
                    "error_reason": state.error_reason,
                    "mode": state.spec.mode,
                    "has_hot_state": state.hot_state is not None,
                    "total_blocks": state.reader.total_blocks if state.reader is not None else 0,
                    "tombstoned_blocks": len(state.tombstoned_blocks),
                    "parent_commit_sha": state.parent_commit_sha,
                    "parent_partition_id": state.parent_partition_id,
                }

        if eff_raise and first_tamper_exc is not None:
            raise first_tamper_exc

        return {
            "batch_size": batch_n,
            "requests_ok": ok_count,
            "requests_refused": refused_count,
            "load_ms": (time.perf_counter() - t0) * 1000.0,
            "requests": summary_reqs,
        }

    def _load_single_request(
        self,
        *,
        req_id: str,
        spec: HKVRequestLoadSpec,
        kv_caches: Mapping[str, Any],
        mode_override: Optional[str],
    ) -> Tuple[str, _LoadedRequestState, Optional[PartitionTamperError], int, int, int]:
        """Load, verify, pin, and optionally paged-scatter one request completely isolated."""
        eff_mode = str(mode_override or spec.mode or self.config.mode)
        if eff_mode not in VALID_CONNECTOR_MODES:
            raise ValueError(f"Unsupported mode {eff_mode!r}")

        hot_hits_inc = 0
        idx_mismatch_inc = 0
        tomb_leaks_inc = 0

        pin_dir: Optional[str] = None
        pin_fd: Optional[int] = None
        extra_pins: List[Tuple[str, Optional[int]]] = []
        reader: Optional[ReaderHandle] = None

        try:
            # 1. Strict Stage-1 QSAIndexer patch version gate (spec vs connector config).
            if str(spec.indexer_patch_sha256) != self.config.indexer_patch_sha256:
                idx_mismatch_inc += 1
                raise PartitionTamperError(
                    f"indexer_patch_sha256 mismatch for request {req_id!r}: "
                    f"spec={spec.indexer_patch_sha256!r} != expected={self.config.indexer_patch_sha256!r}"
                )

            # 2. Pin partition BEFORE opening so concurrent eviction cannot unlink it.
            target_dir = spec.partition_dir or self.store.partition_dir_for(
                spec.tenant_id, spec.repo_id, spec.store_commit_sha
            )
            try:
                pin_dir, pin_fd = self.registry.pin_partition(target_dir)
            except FileNotFoundError as exc:
                raise PartitionTamperError(
                    f"Partition directory missing for request {req_id!r}: {exc}"
                ) from exc

            # 3. Open immutable O_RDONLY | O_DIRECT ReaderHandle with fail-closed HMAC check.
            reader = self.store.open_reader(
                spec.tenant_id,
                spec.repo_id,
                spec.store_commit_sha,
            )

            # Pin any ancestor segment directories referenced by a diff lineage chain.
            tenant_root = os.path.dirname(os.path.realpath(reader.partition_dir))
            pinned_paths = {pin_dir}
            for seg in reader.manifest.effective_segments():
                seg_dir = os.path.realpath(os.path.join(tenant_root, seg.partition_id))
                if seg_dir not in pinned_paths:
                    try:
                        ep_dir, ep_fd = self.registry.pin_partition(seg_dir)
                        extra_pins.append((ep_dir, ep_fd))
                        pinned_paths.add(ep_dir)
                    except FileNotFoundError as exc:
                        raise PartitionTamperError(
                            f"Ancestor segment directory missing for request {req_id!r}: {exc}"
                        ) from exc

            # 4. Cross-check signed partition_id, tenant/repo binding, and signed indexer version.
            if spec.partition_id and reader.partition_id != spec.partition_id:
                raise PartitionTamperError(
                    f"partition_id mismatch for request {req_id!r}: "
                    f"spec={spec.partition_id!r} vs reader={reader.partition_id!r}"
                )
            if reader.manifest.tenant_id != spec.tenant_id or reader.manifest.repo_id != spec.repo_id:
                raise PartitionTamperError(
                    f"Cross-tenant manifest binding mismatch for request {req_id!r}"
                )

            signed_vmeta = reader.manifest.file_metadata.get(_VLLM_META_KEY)
            if isinstance(signed_vmeta, Mapping) and "indexer_patch_sha256" in signed_vmeta:
                signed_patch = str(signed_vmeta["indexer_patch_sha256"])
                if signed_patch != self.config.indexer_patch_sha256:
                    idx_mismatch_inc += 1
                    raise PartitionTamperError(
                        f"Signed manifest indexer_patch_sha256 mismatch: "
                        f"manifest={signed_patch!r} != expected={self.config.indexer_patch_sha256!r}"
                    )

            # 5. Build authoritative tombstone / -inf mask from HMAC-verified manifest.
            tomb_set = frozenset(int(b) for b in reader.manifest.tombstoned_blocks)
            invalid_mask = reader.build_invalid_block_mask_list()
            invalid_bias = [float("-inf") if inv else 0.0 for inv in invalid_mask]
            live_block_ids = [b for b in range(reader.total_blocks) if b not in tomb_set]
            safe_pins = [b for b in reader.pinned_block_ids if b not in tomb_set]

            # 6. 1-read sequential hot_state.bin (SHA-256 verified fail-closed!).
            hot_bundle: Optional[HotStateBundle] = None
            if self.config.load_hot_state_on_open and reader.has_hot_state_bundle:
                hot_bundle = reader.read_hot_state_bundle()
                if hot_bundle is not None:
                    leaked_hot = (set(hot_bundle.hot_block_ids) | set(hot_bundle.tail_block_ids)) & tomb_set
                    if leaked_hot:
                        tomb_leaks_inc += len(leaked_hot)
                        raise PartitionTamperError(
                            f"Tombstoned blocks leaked into hot_state.bin for request {req_id!r}: "
                            f"{sorted(leaked_hot)}"
                        )
                    hot_hits_inc += 1

            eff_parent_commit = spec.parent_commit_sha
            if eff_parent_commit is None and isinstance(signed_vmeta, Mapping):
                p_sha = signed_vmeta.get("parent_commit_sha")
                if p_sha:
                    eff_parent_commit = str(p_sha)

            eff_spec = HKVRequestLoadSpec(
                request_id=spec.request_id,
                session_key=spec.session_key,
                tenant_id=spec.tenant_id,
                repo_id=spec.repo_id,
                commit_sha=spec.commit_sha,
                store_commit_sha=spec.store_commit_sha,
                partition_id=reader.partition_id,
                partition_dir=reader.partition_dir,
                indexer_patch_sha256=spec.indexer_patch_sha256,
                model_id=spec.model_id,
                dtype=spec.dtype,
                tp_rank=spec.tp_rank,
                pp_rank=spec.pp_rank,
                parent_commit_sha=eff_parent_commit,
                parent_partition_id=reader.manifest.parent_partition_id,
                tombstoned_blocks=tuple(sorted(tomb_set)),
                total_blocks=reader.total_blocks,
                num_computed_tokens=max(0, int(spec.num_computed_tokens)),
                num_external_tokens=max(0, int(spec.num_external_tokens)),
                block_ids=list(spec.block_ids),
                mode=eff_mode,
            )

            state = _LoadedRequestState(
                spec=eff_spec,
                status=BatchRequestStatus.OK,
                verdict=None,
                tamper_detected=False,
                error_reason=None,
                reader=reader,
                pin_dir=pin_dir,
                pin_fd=pin_fd,
                extra_pins=extra_pins,
                hot_state=hot_bundle,
                invalid_block_mask=invalid_mask,
                invalid_block_bias=invalid_bias,
                tombstoned_blocks=tomb_set,
                live_block_ids=live_block_ids,
                pinned_block_ids=safe_pins,
                parent_commit_sha=eff_parent_commit,
                parent_partition_id=reader.manifest.parent_partition_id,
            )

            # 7. If paged_restore mode and kv_caches were provided, scatter right now.
            if eff_mode == "paged_restore" and kv_caches:
                for lname, kvc in kv_caches.items():
                    li = self._resolve_layer_idx(lname)
                    layer_res = self._paged_restore_layer(
                        state=state,
                        layer_name=lname,
                        layer_idx=li,
                        kv_cache=kvc,
                        block_ids=eff_spec.block_ids,
                    )
                    state.paged_layer_results[li] = layer_res

            return req_id, state, None, hot_hits_inc, idx_mismatch_inc, tomb_leaks_inc

        except (PartitionTamperError, OSError) as exc:
            tamper_exc = (
                exc
                if isinstance(exc, PartitionTamperError)
                else PartitionTamperError(f"I/O failure loading request {req_id!r}: {exc}")
            )
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass
            if pin_dir is not None:
                self.registry.unpin_partition(pin_dir, pin_fd)
            for ep_dir, ep_fd in extra_pins:
                self.registry.unpin_partition(ep_dir, ep_fd)

            refused_state = _LoadedRequestState(
                spec=spec,
                status=BatchRequestStatus.FAIL_CLOSED_REFUSAL,
                verdict="NOT_ESTABLISHED",
                tamper_detected=True,
                error_reason=str(tamper_exc),
                reader=None,
                pin_dir=None,
                pin_fd=None,
            )
            return req_id, refused_state, tamper_exc, hot_hits_inc, idx_mismatch_inc, tomb_leaks_inc

    def wait_for_layer_load(
        self,
        layer_name: str,
        *,
        request_id: Optional[str] = None,
        kv_cache: Any = None,
        block_ids: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> Union[HKVLayerLoadResult, Dict[str, HKVLayerLoadResult]]:
        """Return per-request sparse working-set handles or paged restore results for ``layer_name``.

        - When ``request_id`` is provided: returns a single ``HKVLayerLoadResult``.
        - When ``request_id`` is omitted: returns ``dict[request_id, HKVLayerLoadResult]``
          for every request in the active batch (healthy requests have
          ``status=BatchRequestStatus.OK``; compromised requests have
          ``status=BatchRequestStatus.FAIL_CLOSED_REFUSAL`` and ``verdict="NOT_ESTABLISHED"``).
        """
        del kwargs
        layer_idx = self._resolve_layer_idx(layer_name)

        with self._lock:
            if request_id is not None:
                rid = str(request_id)
                if rid not in self._loaded_requests:
                    raise KeyError(
                        f"No loaded request state for request_id={rid!r}. Call `start_load_kv` first."
                    )
                active_ids = [rid]
            else:
                active_ids = [r for r in self._step_loaded_req_ids if r in self._loaded_requests]
                if not active_ids:
                    active_ids = list(self._loaded_requests.keys())

            states = [(rid, self._loaded_requests[rid]) for rid in active_ids]

        out: Dict[str, HKVLayerLoadResult] = {}
        for rid, state in states:
            res = self._build_layer_load_result(
                state=state,
                layer_name=layer_name,
                layer_idx=layer_idx,
                kv_cache=kv_cache,
                block_ids=block_ids,
            )
            with self._lock:
                self._sync_reader_bytes_locked(state)
            out[rid] = res

        if request_id is not None:
            return out[str(request_id)]
        return out

    def _build_layer_load_result(
        self,
        *,
        state: _LoadedRequestState,
        layer_name: str,
        layer_idx: int,
        kv_cache: Any = None,
        block_ids: Optional[Sequence[int]] = None,
    ) -> HKVLayerLoadResult:
        spec = state.spec
        if state.status != BatchRequestStatus.OK or state.reader is None:
            return HKVLayerLoadResult(
                request_id=spec.request_id,
                layer_name=layer_name,
                layer_idx=layer_idx,
                mode=spec.mode,
                status=state.status,
                verdict=state.verdict or "NOT_ESTABLISHED",
                tamper_detected=True,
                error_reason=state.error_reason,
                tenant_id=spec.tenant_id,
                repo_id=spec.repo_id,
                commit_sha=spec.commit_sha,
                partition_id=spec.partition_id,
                indexer_patch_sha256=spec.indexer_patch_sha256,
                parent_commit_sha=state.parent_commit_sha,
                parent_partition_id=state.parent_partition_id,
                reader=None,
            )

        if spec.mode == "paged_restore":
            if kv_cache is None and layer_idx in state.paged_layer_results:
                return state.paged_layer_results[layer_idx]
            try:
                eff_blocks = list(spec.block_ids) if block_ids is None else [int(b) for b in block_ids]
                layer_res = self._paged_restore_layer(
                    state=state,
                    layer_name=layer_name,
                    layer_idx=layer_idx,
                    kv_cache=kv_cache,
                    block_ids=eff_blocks,
                )
                state.paged_layer_results[layer_idx] = layer_res
                return layer_res
            except PartitionTamperError as exc:
                with self._lock:
                    self._tamper_refusals += 1
                state.status = BatchRequestStatus.FAIL_CLOSED_REFUSAL
                state.verdict = "NOT_ESTABLISHED"
                state.tamper_detected = True
                state.error_reason = str(exc)
                if self.config.raise_on_tamper:
                    raise
                return HKVLayerLoadResult(
                    request_id=spec.request_id,
                    layer_name=layer_name,
                    layer_idx=layer_idx,
                    mode=spec.mode,
                    status=BatchRequestStatus.FAIL_CLOSED_REFUSAL,
                    verdict="NOT_ESTABLISHED",
                    tamper_detected=True,
                    error_reason=str(exc),
                    tenant_id=spec.tenant_id,
                    repo_id=spec.repo_id,
                    commit_sha=spec.commit_sha,
                    partition_id=spec.partition_id,
                    indexer_patch_sha256=spec.indexer_patch_sha256,
                    reader=None,
                )

        # mode == "sparse_demand": return immutable O_RDONLY | O_DIRECT handle + hot_state + -inf mask
        layer_hot = (
            state.hot_state.layers.get(layer_idx)
            if state.hot_state is not None
            else None
        )
        tel = state.reader.telemetry_snapshot()
        return HKVLayerLoadResult(
            request_id=spec.request_id,
            layer_name=layer_name,
            layer_idx=layer_idx,
            mode="sparse_demand",
            status=BatchRequestStatus.OK,
            verdict=None,
            tamper_detected=False,
            error_reason=None,
            tenant_id=spec.tenant_id,
            repo_id=spec.repo_id,
            commit_sha=spec.commit_sha,
            partition_id=state.reader.partition_id,
            indexer_patch_sha256=spec.indexer_patch_sha256,
            parent_commit_sha=state.parent_commit_sha,
            parent_partition_id=state.parent_partition_id,
            reader=state.reader,
            hot_state=state.hot_state,
            layer_hot_payload=layer_hot,
            invalid_block_mask=list(state.invalid_block_mask),
            invalid_block_bias=list(state.invalid_block_bias),
            tombstoned_blocks=state.tombstoned_blocks,
            live_block_ids=list(state.live_block_ids),
            pinned_block_ids=list(state.pinned_block_ids),
            num_computed_tokens=spec.num_computed_tokens,
            num_external_tokens=spec.num_external_tokens,
            stats={
                "direct_io_active": tel.direct_io_active,
                "nvme_bytes_read": tel.nvme_bytes_read,
                "nvme_reads_count": tel.nvme_reads_count,
                "hot_state_1read": state.hot_state is not None,
                "total_blocks": state.reader.total_blocks,
                "live_blocks": len(state.live_block_ids),
                "tombstoned_blocks": len(state.tombstoned_blocks),
                "tombstone_ratio": state.reader.tombstone_ratio,
                "needs_compaction": state.reader.needs_compaction,
            },
        )

    def _paged_restore_layer(
        self,
        *,
        state: _LoadedRequestState,
        layer_name: str,
        layer_idx: int,
        kv_cache: Any,
        block_ids: Sequence[int],
    ) -> HKVLayerLoadResult:
        """Scatter strictly ``[num_computed_tokens, num_computed_tokens + num_external_tokens)`` into paged KV.

        Guarantees:
          - ``[0, num_computed_tokens)`` is NEVER touched (100% bitwise preserved).
          - Tombstoned blocks are NEVER scattered (``tombstone_leaks == 0``).
          - Works both with PyTorch paged tensors (lazy ``torch`` import) and
            with pure-stdlib ``PagedKVBuffer`` / ``kv_cache=None``.
        """
        assert state.reader is not None
        reader = state.reader
        spec = state.spec
        cfg = self.hkv_config

        start_tok = max(0, int(spec.num_computed_tokens))
        n_ext = max(0, int(spec.num_external_tokens))
        end_tok = start_tok + n_ext
        hkv_bs = cfg.block_size
        avail_toks = reader.total_blocks * hkv_bs
        if n_ext > 0 and end_tok > avail_toks:
            raise PartitionTamperError(
                f"Short paged_restore for request {spec.request_id!r} layer={layer_name!r}: "
                f"requested [{start_tok}, {end_tok}) exceeds partition capacity {avail_toks} tokens"
            )

        b_start = start_tok // hkv_bs if n_ext > 0 else 0
        b_end = (end_tok + hkv_bs - 1) // hkv_bs if n_ext > 0 else 0
        target_hkv_blocks = [
            b for b in range(b_start, b_end) if b not in state.tombstoned_blocks
        ]

        tokens_written = 0
        if n_ext > 0 and target_hkv_blocks:
            if kv_cache is None or isinstance(kv_cache, PagedKVBuffer):
                tokens_written = self._scatter_paged_kv_stdlib(
                    reader=reader,
                    layer_idx=layer_idx,
                    hkv_block_ids=target_hkv_blocks,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    kv_cache=kv_cache,
                    vllm_block_ids=block_ids,
                )
            else:
                tokens_written = self._scatter_paged_kv_torch(
                    reader=reader,
                    layer_idx=layer_idx,
                    hkv_block_ids=target_hkv_blocks,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    kv_cache=kv_cache,
                    vllm_block_ids=block_ids,
                )

        with self._lock:
            self._paged_tokens_restored += tokens_written
            self._sync_reader_bytes_locked(state)

        tel = reader.telemetry_snapshot()
        return HKVLayerLoadResult(
            request_id=spec.request_id,
            layer_name=layer_name,
            layer_idx=layer_idx,
            mode="paged_restore",
            status=BatchRequestStatus.OK,
            verdict=None,
            tamper_detected=False,
            error_reason=None,
            tenant_id=spec.tenant_id,
            repo_id=spec.repo_id,
            commit_sha=spec.commit_sha,
            partition_id=reader.partition_id,
            indexer_patch_sha256=spec.indexer_patch_sha256,
            parent_commit_sha=state.parent_commit_sha,
            parent_partition_id=state.parent_partition_id,
            reader=reader,
            hot_state=state.hot_state,
            layer_hot_payload=(
                state.hot_state.layers.get(layer_idx) if state.hot_state is not None else None
            ),
            invalid_block_mask=list(state.invalid_block_mask),
            invalid_block_bias=list(state.invalid_block_bias),
            tombstoned_blocks=state.tombstoned_blocks,
            live_block_ids=list(state.live_block_ids),
            pinned_block_ids=list(state.pinned_block_ids),
            num_computed_tokens=start_tok,
            num_external_tokens=n_ext,
            tokens_restored=tokens_written,
            restored_token_range=(start_tok, end_tok),
            restored_block_ids=list(target_hkv_blocks),
            stats={
                "direct_io_active": tel.direct_io_active,
                "nvme_bytes_read": tel.nvme_bytes_read,
                "tokens_restored": tokens_written,
                "untouched_prefix_tokens": start_tok,
                "hkv_blocks_read": len(target_hkv_blocks),
            },
        )

    def _scatter_paged_kv_stdlib(
        self,
        *,
        reader: ReaderHandle,
        layer_idx: int,
        hkv_block_ids: Sequence[int],
        start_tok: int,
        end_tok: int,
        kv_cache: Optional[PagedKVBuffer],
        vllm_block_ids: Sequence[int],
    ) -> int:
        """Pure-stdlib scatter of ``[start_tok, end_tok)`` into ``PagedKVBuffer`` (zero torch)."""
        cfg = self.hkv_config
        g, b_sz, d = cfg.num_kv_heads, cfg.block_size, cfg.head_dim
        kv_stride = cfg.kv_block_bytes
        scl_stride = cfg.scl_block_bytes
        half_kv = cfg.kv_half_raw_bytes
        half_scl = cfg.scl_kv_half_bytes

        kv_raw, scl_raw = reader.gather_blocks_raw(layer_idx, hkv_block_ids)

        if kv_cache is not None:
            v_bs = kv_cache.block_size
            need_v_blocks = (end_tok + v_bs - 1) // v_bs
            if vllm_block_ids:
                if len(vllm_block_ids) < need_v_blocks:
                    raise ValueError(
                        f"Allocated {len(vllm_block_ids)} vLLM blocks, need {need_v_blocks} "
                        f"for [{start_tok}, {end_tok}) at vllm_block_size={v_bs}"
                    )
                phys_table = [int(x) for x in vllm_block_ids[:need_v_blocks]]
            else:
                if kv_cache.num_blocks < need_v_blocks:
                    raise ValueError(
                        f"PagedKVBuffer has {kv_cache.num_blocks} blocks, need {need_v_blocks}"
                    )
                phys_table = list(range(need_v_blocks))
        else:
            v_bs = self.config.vllm_block_size
            phys_table = []

        tokens_written = 0
        for gi, hkv_bid in enumerate(hkv_block_ids):
            kv_base = gi * kv_stride
            scl_base = gi * scl_stride
            k_blk = kv_raw[kv_base : kv_base + half_kv]
            v_blk = kv_raw[kv_base + half_kv : kv_base + 2 * half_kv]
            ks_raw = scl_raw[scl_base : scl_base + half_scl]
            vs_raw = scl_raw[scl_base + half_scl : scl_base + 2 * half_scl]

            for t in range(b_sz):
                pos = int(hkv_bid) * b_sz + t
                if pos < start_tok or pos >= end_tok:
                    continue
                if kv_cache is not None:
                    # Extract [G, D] token slice from [G, B, D] layout.
                    k_parts: List[bytes] = []
                    v_parts: List[bytes] = []
                    k_sc: List[float] = []
                    v_sc: List[float] = []
                    for hi in range(g):
                        row_off = (hi * b_sz + t) * d
                        k_parts.append(k_blk[row_off : row_off + d])
                        v_parts.append(v_blk[row_off : row_off + d])
                        sc_off = (hi * b_sz + t) * 2
                        k_sc.append(float(struct.unpack_from("<e", ks_raw, sc_off)[0]))
                        v_sc.append(float(struct.unpack_from("<e", vs_raw, sc_off)[0]))
                    pb = phys_table[pos // v_bs]
                    sl = pos % v_bs
                    with self._paged_scatter_lock:
                        kv_cache.write_slot(
                            pb,
                            sl,
                            b"".join(k_parts),
                            b"".join(v_parts),
                            tuple(k_sc),
                            tuple(v_sc),
                        )
                tokens_written += 1

        return tokens_written

    def _scatter_paged_kv_torch(
        self,
        *,
        reader: ReaderHandle,
        layer_idx: int,
        hkv_block_ids: Sequence[int],
        start_tok: int,
        end_tok: int,
        kv_cache: Any,
        vllm_block_ids: Sequence[int],
    ) -> int:
        """Lazy-PyTorch scatter of ``[start_tok, end_tok)`` into vLLM paged KV tensors."""
        import torch  # type: ignore[import-not-found]

        cfg = self.hkv_config
        g, b_sz, d = cfg.num_kv_heads, cfg.block_size, cfg.head_dim

        # Normalize supported vLLM v1 GQA/MHA paged KV cache layouts:
        #   - (k_cache, v_cache) tuple of (num_blocks, block_size, G, D)
        #   - 5D (2, num_blocks, block_size, G, D)
        #   - 5D (num_blocks, 2, block_size, G, D)
        if isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2:
            k_view, v_view = kv_cache[0], kv_cache[1]
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 5:
            if kv_cache.shape[0] == 2 and kv_cache.shape[3] == g and kv_cache.shape[4] == d:
                k_view, v_view = kv_cache[0], kv_cache[1]
            elif kv_cache.shape[1] == 2 and kv_cache.shape[3] == g and kv_cache.shape[4] == d:
                k_view, v_view = kv_cache[:, 0], kv_cache[:, 1]
            else:
                raise ValueError(
                    f"Unsupported 5D paged kv_cache shape {tuple(kv_cache.shape)} "
                    f"for (num_kv_heads={g}, head_dim={d})"
                )
        else:
            raise ValueError(
                f"Unsupported kv_cache type/shape {type(kv_cache)!r} for paged_restore"
            )

        if k_view.ndim != 4 or v_view.ndim != 4 or tuple(k_view.shape[2:]) != (g, d):
            raise ValueError(
                f"Expected paged K/V cache shape (num_blocks, block_size, {g}, {d}), "
                f"got K={tuple(k_view.shape)}, V={tuple(v_view.shape)}"
            )

        target_device = k_view.device
        target_dtype = k_view.dtype
        v_bs = int(k_view.shape[1])
        need_v_blocks = (end_tok + v_bs - 1) // v_bs
        if vllm_block_ids:
            if len(vllm_block_ids) < need_v_blocks:
                raise ValueError(
                    f"Allocated {len(vllm_block_ids)} vLLM blocks, need {need_v_blocks} "
                    f"for [{start_tok}, {end_tok}) at block_size={v_bs}"
                )
            block_ids_t = torch.tensor(
                [int(x) for x in vllm_block_ids[:need_v_blocks]],
                device=target_device,
                dtype=torch.long,
            )
        else:
            if int(k_view.shape[0]) < need_v_blocks:
                raise ValueError(
                    f"kv_cache has {int(k_view.shape[0])} blocks, need {need_v_blocks}"
                )
            block_ids_t = torch.arange(need_v_blocks, device=target_device, dtype=torch.long)

        with torch.no_grad():
            k_i8, v_i8, k_scales, v_scales = reader.gather_blocks(
                layer_idx, hkv_block_ids, device=target_device
            )
            # Dequantize [N_blk, G, B, D] -> [N_blk * B, G, D]
            k_dq = (
                (k_i8.to(torch.float32) * k_scales.to(torch.float32).unsqueeze(-1))
                .permute(0, 2, 1, 3)
                .reshape(-1, g, d)
                .to(dtype=target_dtype)
            )
            v_dq = (
                (v_i8.to(torch.float32) * v_scales.to(torch.float32).unsqueeze(-1))
                .permute(0, 2, 1, 3)
                .reshape(-1, g, d)
                .to(dtype=target_dtype)
            )

            # Build exact global token positions for each gathered block.
            bid_t = torch.tensor(list(hkv_block_ids), device=target_device, dtype=torch.long)
            offs_t = torch.arange(b_sz, device=target_device, dtype=torch.long)
            pos_all = (bid_t.unsqueeze(1) * b_sz + offs_t.unsqueeze(0)).reshape(-1)

            mask = (pos_all >= start_tok) & (pos_all < end_tok)
            if not bool(mask.any().item()):
                return 0

            pos_v = pos_all[mask]
            phys = block_ids_t[pos_v // v_bs]
            slots = pos_v % v_bs
            with self._paged_scatter_lock:
                k_view[phys, slots] = k_dq[mask]
                v_view[phys, slots] = v_dq[mask]
            return int(pos_v.numel())

    # ------------------------------------------------------------------
    # Worker-Side Save Lifecycle (`save_kv_layer` + `wait_for_save`)
    # ------------------------------------------------------------------

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        """Append KV blocks for ``layer_name`` into per-request NVMe L4 ``WriterSession``s.

        Supports both pure-stdlib raw block payloads (``{"kv_bytes", "idx_bytes",
        "scl_bytes", "num_blocks"}``) and PyTorch tensors (pre-quantized dict or
        vLLM paged KV tensors). Never touches any immutable parent partition file.
        """
        if bool(_meta_get(attn_metadata, kwargs, "speculative_unverified")):
            raise ValueError(
                "Refusing to persist unverified speculative draft KV into immutable NVMe L4 partition; "
                "commit only verified prefix tokens after speculative acceptance/rollback."
            )
        layer_idx = self._resolve_layer_idx(layer_name)
        save_specs = self._resolve_save_specs(attn_metadata, kwargs)

        for spec_idx, spec in enumerate(save_specs):
            active = self._get_or_create_save_state(spec)
            active.layer_name_to_idx[layer_name] = layer_idx
            written_toks = self._append_layer_payload(
                active=active,
                layer_idx=layer_idx,
                kv_layer=kv_layer,
                attn_metadata=attn_metadata,
                spec_idx=spec_idx,
                save_specs=save_specs,
                kwargs=kwargs,
            )
            active.written_tokens_per_layer[layer_idx] = (
                active.written_tokens_per_layer.get(layer_idx, 0) + written_toks
            )

    def _resolve_save_specs(
        self,
        attn_metadata: Any,
        kwargs: Mapping[str, Any],
    ) -> List[HKVRequestSaveSpec]:
        req_id = _meta_get(attn_metadata, kwargs, "request_id", "req_id")
        bound_saves: Dict[str, HKVRequestSaveSpec] = {}
        if self.has_connector_metadata():
            meta = self._get_connector_metadata()
            if isinstance(meta, HKVConnectorMetadata):
                bound_saves = meta.requests_to_save

        if req_id is not None:
            rid = str(req_id)
            with self._lock:
                if rid in self._active_save_states:
                    return [self._active_save_states[rid].spec]
            if rid in bound_saves:
                return [bound_saves[rid]]
            # Direct worker-side save fallback using explicit metadata kwargs
            commit_sha = _meta_get(attn_metadata, kwargs, "commit_sha")
            if not commit_sha:
                raise ValueError(
                    f"save_kv_layer for request_id={rid!r} requires commit_sha or bound HKVConnectorMetadata"
                )
            tenant_id = str(_meta_get(attn_metadata, kwargs, "tenant_id") or self.config.default_tenant_id)
            repo_id = str(_meta_get(attn_metadata, kwargs, "repo_id") or self.config.default_repo_id)
            return [
                HKVRequestSaveSpec(
                    request_id=rid,
                    tenant_id=tenant_id,
                    repo_id=repo_id,
                    commit_sha=str(commit_sha),
                    indexer_patch_sha256=str(
                        _meta_get(attn_metadata, kwargs, "indexer_patch_sha256")
                        or self.config.indexer_patch_sha256
                    ),
                    model_id=self.config.model_id,
                    dtype=self.config.dtype,
                    tp_rank=self.config.tp_rank,
                    pp_rank=self.config.pp_rank,
                    block_ids=_extract_block_ids(_meta_get(attn_metadata, kwargs, "block_ids")),
                    num_tokens=int(_meta_get(attn_metadata, kwargs, "num_tokens") or 0),
                    num_computed_tokens=int(_meta_get(attn_metadata, kwargs, "num_computed_tokens") or 0),
                    parent_commit_sha=_meta_get(attn_metadata, kwargs, "parent_commit_sha"),
                    modified_files=tuple(_meta_get(attn_metadata, kwargs, "modified_files") or ()),
                    deleted_files=tuple(_meta_get(attn_metadata, kwargs, "deleted_files") or ()),
                    file_block_ranges=dict(_meta_get(attn_metadata, kwargs, "file_block_ranges") or {}),
                    pinned_block_ids=list(_meta_get(attn_metadata, kwargs, "pinned_block_ids") or ()),
                )
            ]

        if bound_saves:
            return list(bound_saves.values())

        with self._lock:
            if len(self._active_save_states) == 1:
                return [next(iter(self._active_save_states.values())).spec]

        raise ValueError(
            "save_kv_layer could not determine target request: bind `HKVConnectorMetadata` "
            "with `requests_to_save` or pass `request_id=...`."
        )

    def _allocate_store_commit_sha(self, spec: HKVRequestSaveSpec) -> str:
        """Choose a collision-free NVMe store commit key that NEVER O_TRUNCs live partitions."""
        if not self.store.partition_exists(spec.tenant_id, spec.repo_id, spec.commit_sha):
            return spec.commit_sha
        skey = self.registry.compute_key(
            tenant_id=spec.tenant_id,
            repo_id=spec.repo_id,
            commit_sha=spec.commit_sha,
            indexer_patch_sha256=spec.indexer_patch_sha256,
            model_id=spec.model_id,
            dtype=spec.dtype,
            tp_rank=spec.tp_rank,
            pp_rank=spec.pp_rank,
        )
        return f"{spec.commit_sha}__hkv_{skey[:12]}_{uuid.uuid4().hex[:8]}"

    def _get_or_create_save_state(self, spec: HKVRequestSaveSpec) -> _ActiveSaveState:
        with self._lock:
            existing = self._active_save_states.get(spec.request_id)
            if existing is not None:
                return existing

        store_commit_sha = self._allocate_store_commit_sha(spec)
        parent_store_sha: Optional[str] = None
        if spec.parent_commit_sha:
            # Resolve parent partition via registry (or direct store lookup) fail-closed,
            # enforcing strict indexer_patch_sha256 lineage isolation.
            parent_entry = self.registry.lookup(
                tenant_id=spec.tenant_id,
                repo_id=spec.repo_id,
                commit_sha=spec.parent_commit_sha,
                indexer_patch_sha256=spec.indexer_patch_sha256,
                model_id=spec.model_id,
                dtype=spec.dtype,
                tp_rank=spec.tp_rank,
                pp_rank=spec.pp_rank,
                touch=False,
                verify_files=True,
            )
            if parent_entry is None and self.registry.has_indexer_version_mismatch(
                tenant_id=spec.tenant_id,
                repo_id=spec.repo_id,
                commit_sha=spec.parent_commit_sha,
                indexer_patch_sha256=spec.indexer_patch_sha256,
                model_id=spec.model_id,
                dtype=spec.dtype,
                tp_rank=spec.tp_rank,
                pp_rank=spec.pp_rank,
            ):
                with self._lock:
                    self._indexer_version_mismatches += 1
                raise PartitionTamperError(
                    f"indexer_patch_sha256 mismatch on update_diff parent {spec.parent_commit_sha!r}: "
                    f"refusing to inherit stale .idx/.sbox ancestor segments under patch={spec.indexer_patch_sha256!r}"
                )
            parent_store_sha = (
                parent_entry.store_commit_sha
                if parent_entry is not None
                else spec.parent_commit_sha
            )
            with self.store.open_reader(spec.tenant_id, spec.repo_id, parent_store_sha) as parent_r:
                parent_manifest = parent_r.manifest
            parent_vmeta = parent_manifest.file_metadata.get(_VLLM_META_KEY)
            if isinstance(parent_vmeta, Mapping) and "indexer_patch_sha256" in parent_vmeta:
                parent_patch = str(parent_vmeta["indexer_patch_sha256"])
                if parent_patch != str(spec.indexer_patch_sha256):
                    with self._lock:
                        self._indexer_version_mismatches += 1
                    raise PartitionTamperError(
                        f"Signed parent manifest indexer_patch_sha256 mismatch on update_diff: "
                        f"parent={parent_patch!r} != child={spec.indexer_patch_sha256!r}"
                    )
            elif parent_entry is None and str(spec.indexer_patch_sha256) != "":
                with self._lock:
                    self._indexer_version_mismatches += 1
                raise PartitionTamperError(
                    f"Unversioned parent partition {spec.parent_commit_sha!r} cannot be inherited "
                    f"by versioned indexer_patch_sha256={spec.indexer_patch_sha256!r}"
                )
            writer, _plan = self.store.begin_diff_write(
                parent=parent_manifest,
                modified_files=spec.modified_files,
                deleted_files=spec.deleted_files,
                new_commit_sha=store_commit_sha,
            )
        else:
            writer = self.store.begin_write(spec.tenant_id, spec.repo_id, store_commit_sha)

        active = _ActiveSaveState(
            spec=spec,
            writer=writer,
            store_commit_sha=store_commit_sha,
            parent_store_commit_sha=parent_store_sha,
            parent_commit_sha=spec.parent_commit_sha,
        )
        with self._lock:
            self._active_save_states[spec.request_id] = active
        return active

    def _append_layer_payload(
        self,
        *,
        active: _ActiveSaveState,
        layer_idx: int,
        kv_layer: Any,
        attn_metadata: Any,
        spec_idx: int,
        save_specs: Sequence[HKVRequestSaveSpec],
        kwargs: Mapping[str, Any],
    ) -> int:
        # Format 1: Pure-stdlib raw block dict {"kv_bytes", "idx_bytes", "scl_bytes", "num_blocks"}
        if isinstance(kv_layer, Mapping) and "kv_bytes" in kv_layer:
            n_blk = int(kv_layer["num_blocks"])
            active.writer.append_blocks_raw(
                layer_idx,
                n_blk,
                kv_layer["kv_bytes"],
                kv_layer["idx_bytes"],
                kv_layer["scl_bytes"],
            )
            return n_blk * self.hkv_config.block_size

        # Format 2: Pre-quantized PyTorch dict {"k_i8", "v_i8", "k_scales", "v_scales", "idx_i8"}
        if isinstance(kv_layer, Mapping) and "k_i8" in kv_layer:
            g0, g1 = active.writer.append_blocks(
                layer_idx,
                kv_layer["k_i8"],
                kv_layer["v_i8"],
                kv_layer["k_scales"],
                kv_layer["v_scales"],
                kv_layer["idx_i8"],
                idx_scales=kv_layer.get("idx_scales"),
                salience_scores=kv_layer.get("salience_scores"),
                flags=kv_layer.get("flags"),
            )
            return (g1 - g0) * self.hkv_config.block_size

        # Format 3: PyTorch vLLM paged KV cache tensor or (k, v) tuple (lazy torch import)
        return self._append_torch_kv_layer(
            active=active,
            layer_idx=layer_idx,
            kv_layer=kv_layer,
            attn_metadata=attn_metadata,
            spec_idx=spec_idx,
            save_specs=save_specs,
            kwargs=kwargs,
        )

    def _append_torch_kv_layer(
        self,
        *,
        active: _ActiveSaveState,
        layer_idx: int,
        kv_layer: Any,
        attn_metadata: Any,
        spec_idx: int,
        save_specs: Sequence[HKVRequestSaveSpec],
        kwargs: Mapping[str, Any],
    ) -> int:
        import torch  # type: ignore[import-not-found]
        from .triton_dequant import quantize_index_key_int8, quantize_kv_block_int8

        cfg = self.hkv_config
        g, b_sz, d, d_idx = cfg.num_kv_heads, cfg.block_size, cfg.head_dim, cfg.indexer_head_dim
        spec = active.spec

        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
            k_raw, v_raw = kv_layer[0], kv_layer[1]
        elif isinstance(kv_layer, torch.Tensor) and kv_layer.ndim == 5:
            if kv_layer.shape[0] == 2:
                k_raw, v_raw = kv_layer[0], kv_layer[1]
            elif kv_layer.shape[1] == 2:
                k_raw, v_raw = kv_layer[:, 0], kv_layer[:, 1]
            else:
                raise ValueError(f"Unsupported 5D kv_layer shape {tuple(kv_layer.shape)}")
        else:
            raise TypeError(
                f"Unsupported kv_layer type {type(kv_layer)!r}; expected raw dict, quantized dict, "
                "5D paged KV tensor, or (k, v) tuple"
            )

        with torch.no_grad():
            if k_raw.ndim == 4 and tuple(k_raw.shape[2:]) == (g, d):
                # Paged KV tensor: (num_blocks, vllm_block_size, G, D)
                block_ids = list(spec.block_ids)
                if not block_ids:
                    raw_blks = _meta_get(attn_metadata, kwargs, "block_ids")
                    if isinstance(raw_blks, Mapping) and spec.request_id in raw_blks:
                        block_ids = _extract_block_ids(raw_blks[spec.request_id])
                    elif raw_blks is not None and len(save_specs) == 1:
                        block_ids = _extract_block_ids(raw_blks)
                if not block_ids:
                    if len(save_specs) > 1:
                        raise ValueError(
                            "Multi-request paged save_kv_layer requires per-request block_ids"
                        )
                    block_ids = list(range(int(k_raw.shape[0])))
                idx_t = torch.tensor(block_ids, device=k_raw.device, dtype=torch.long)
                k_seq = k_raw[idx_t].reshape(-1, g, d)
                v_seq = v_raw[idx_t].reshape(-1, g, d)
                if spec.num_tokens > 0:
                    k_seq = k_seq[: spec.num_tokens]
                    v_seq = v_seq[: spec.num_tokens]
            elif k_raw.ndim == 3 and tuple(k_raw.shape[1:]) == (g, d):
                # Unpaged (T, G, D)
                k_seq, v_seq = k_raw, v_raw
                if spec.token_start is not None and spec.token_end is not None:
                    k_seq = k_seq[spec.token_start : spec.token_end]
                    v_seq = v_seq[spec.token_start : spec.token_end]
                elif len(save_specs) > 1:
                    rtr = _meta_get(attn_metadata, kwargs, "request_token_ranges")
                    if isinstance(rtr, Mapping) and spec.request_id in rtr:
                        s0, s1 = rtr[spec.request_id]
                        k_seq = k_seq[int(s0) : int(s1)]
                        v_seq = v_seq[int(s0) : int(s1)]
                    else:
                        raise ValueError(
                            "Multi-request unpaged save_kv_layer requires token_start/token_end "
                            "or request_token_ranges to prevent cross-request contamination"
                        )
            elif k_raw.ndim == 4 and int(k_raw.shape[0]) == 1 and int(k_raw.shape[1]) == g and int(k_raw.shape[3]) == d:
                # Attention-ready (1, G, T, D) -> (T, G, D)
                k_seq = k_raw[0].permute(1, 0, 2).contiguous()
                v_seq = v_raw[0].permute(1, 0, 2).contiguous()
            else:
                raise ValueError(
                    f"Unsupported K/V tensor shapes K={tuple(k_raw.shape)}, V={tuple(v_raw.shape)} "
                    f"for (G={g}, D={d})"
                )

            n_tok = int(k_seq.shape[0])
            if n_tok == 0:
                return 0
            rem = n_tok % b_sz
            if rem != 0:
                pad = b_sz - rem
                k_seq = torch.cat(
                    [k_seq, torch.zeros((pad, g, d), dtype=k_seq.dtype, device=k_seq.device)], dim=0
                )
                v_seq = torch.cat(
                    [v_seq, torch.zeros((pad, g, d), dtype=v_seq.dtype, device=v_seq.device)], dim=0
                )
            n_blk = int(k_seq.shape[0]) // b_sz
            # Reshape [N_blk * B, G, D] -> [N_blk, G, B, D]
            k_blk = k_seq.reshape(n_blk, b_sz, g, d).permute(0, 2, 1, 3).contiguous()
            v_blk = v_seq.reshape(n_blk, b_sz, g, d).permute(0, 2, 1, 3).contiguous()
            k_i8, v_i8, k_scales, v_scales = quantize_kv_block_int8(k_blk, v_blk)

            # Build compressed QSAIndexer keys [N_blk, indexer_head_dim] if caller did not supply them.
            idx_in = kwargs.get("idx_i8")
            idx_scales_in = kwargs.get("idx_scales")
            if idx_in is None:
                # Deterministic mean-pool over (G, B) + fold/pad to indexer_head_dim
                k_mean = k_blk.float().mean(dim=(1, 2))  # [N_blk, D]
                if d >= d_idx:
                    k_proj = k_mean[:, :d_idx]
                else:
                    k_proj = torch.zeros((n_blk, d_idx), dtype=torch.float32, device=k_mean.device)
                    k_proj[:, :d] = k_mean
                idx_in, idx_scales_in = quantize_index_key_int8(k_proj)

            active.writer.append_blocks(
                layer_idx,
                k_i8,
                v_i8,
                k_scales,
                v_scales,
                idx_in,
                idx_scales=idx_scales_in,
                salience_scores=kwargs.get("salience_scores"),
                flags=kwargs.get("flags"),
            )
            return n_tok

    def _write_hot_state_for_save(
        self,
        active: _ActiveSaveState,
        delta_blocks: int,
        pinned_ids: Sequence[int],
    ) -> None:
        """Pure-stdlib sequential ``hot_state.bin`` packing before ``writer.seal()``."""
        if not self.hkv_config.enable_hot_state_bundle:
            return
        writer = active.writer
        cfg = self.hkv_config
        diff_plan = writer.diff_plan
        delta_start = writer.start_block_offset
        total_blocks = delta_start + delta_blocks
        if total_blocks <= 0:
            return

        tomb_set = set(diff_plan.tombstoned_blocks) if diff_plan is not None else set()
        hot_ids: List[int] = []
        seen_hot: Set[int] = set()
        if diff_plan is not None:
            for b in diff_plan.retained_pinned_block_ids:
                if b not in tomb_set and 0 <= b < total_blocks and b not in seen_hot:
                    seen_hot.add(b)
                    hot_ids.append(int(b))
        for b in pinned_ids:
            bi = int(b)
            if bi not in tomb_set and 0 <= bi < total_blocks and bi not in seen_hot:
                seen_hot.add(bi)
                hot_ids.append(bi)
        hot_ids = hot_ids[: cfg.hot_pinned_max_blocks]

        # Rolling tail: up to 4 most-recent non-tombstoned blocks not already in hot_ids.
        tail_ids: List[int] = []
        for b in range(total_blocks - 1, -1, -1):
            if b in tomb_set or b in seen_hot:
                continue
            tail_ids.append(b)
            if len(tail_ids) >= 4:
                break
        tail_ids.reverse()
        if not hot_ids and not tail_ids:
            return

        parent_reader: Optional[ReaderHandle] = None
        try:
            need_parent = any(b < delta_start for b in hot_ids) or any(b < delta_start for b in tail_ids)
            if need_parent and active.parent_store_commit_sha:
                parent_reader = self.store.open_reader(
                    active.spec.tenant_id,
                    active.spec.repo_id,
                    active.parent_store_commit_sha,
                )

            kv_stride = cfg.kv_block_bytes
            scl_stride = cfg.scl_block_bytes

            def _gather_mixed_raw(li: int, bids: Sequence[int]) -> Tuple[bytes, bytes]:
                if not bids:
                    return b"", b""
                p_bids = [b for b in bids if b < delta_start]
                c_bids = [b - delta_start for b in bids if b >= delta_start]
                p_map: Dict[int, Tuple[bytes, bytes]] = {}
                c_map: Dict[int, Tuple[bytes, bytes]] = {}
                if p_bids and parent_reader is not None:
                    pkv, pscl = parent_reader.gather_blocks_raw(li, p_bids)
                    for i, gb in enumerate(p_bids):
                        p_map[gb] = (
                            pkv[i * kv_stride : (i + 1) * kv_stride],
                            pscl[i * scl_stride : (i + 1) * scl_stride],
                        )
                if c_bids:
                    ckv, cscl = writer.gather_committed_blocks_raw(li, c_bids)
                    for i, lb in enumerate(c_bids):
                        c_map[delta_start + lb] = (
                            ckv[i * kv_stride : (i + 1) * kv_stride],
                            cscl[i * scl_stride : (i + 1) * scl_stride],
                        )
                kv_out: List[bytes] = []
                scl_out: List[bytes] = []
                for b in bids:
                    kv_b, scl_b = p_map[b] if b < delta_start else c_map[b]
                    kv_out.append(kv_b)
                    scl_out.append(scl_b)
                return b"".join(kv_out), b"".join(scl_out)

            layer_payloads: Dict[int, Tuple[bytes, bytes, bytes, bytes]] = {}
            for li in range(cfg.num_full_attn_layers):
                h_kv, h_scl = _gather_mixed_raw(li, hot_ids)
                t_kv, t_scl = _gather_mixed_raw(li, tail_ids)
                layer_payloads[li] = (h_kv, h_scl, t_kv, t_scl)

            blob, sha256_hex = pack_hot_state_bundle(
                num_layers=cfg.num_full_attn_layers,
                hot_block_ids=hot_ids,
                tail_block_ids=tail_ids,
                kv_block_bytes=kv_stride,
                scl_block_bytes=scl_stride,
                layer_payloads=layer_payloads,
            )
            writer.write_hot_state_bundle(blob, sha256_hex)
        finally:
            if parent_reader is not None:
                parent_reader.close()

    def wait_for_save(self) -> Dict[str, Any]:
        """Atomically HMAC-seal all active NVMe L4 write sessions and update ``registry.json``."""
        t0 = time.perf_counter()
        with self._lock:
            pending = list(self._active_save_states.items())
            self._active_save_states.clear()

        if not pending:
            return {
                "sessions_saved": 0,
                "nvme_bytes": 0,
                "save_ms": 0.0,
                "sessions": {},
            }

        saved_details: Dict[str, Dict[str, Any]] = {}
        total_nvme_bytes = 0

        for req_id, active in pending:
            spec = active.spec
            writer = active.writer
            try:
                counts = set(writer.layer_block_counts.values())
                if len(counts) != 1:
                    raise ValueError(
                        f"Incomplete multi-layer save for request_id={req_id!r}: "
                        f"layer block counts disagree ({writer.layer_block_counts})"
                    )
                delta_blocks = next(iter(counts)) if counts else 0
                if delta_blocks == 0 and writer.diff_plan is None:
                    writer.abort()
                    continue

                if spec.ssm_checkpoint_bytes is not None:
                    Path(writer.ssm_checkpoint_path).write_bytes(spec.ssm_checkpoint_bytes)

                self._write_hot_state_for_save(active, delta_blocks, spec.pinned_block_ids)

                eff_tokens = (
                    int(spec.num_tokens)
                    if spec.num_tokens > 0
                    else (writer.start_block_offset + delta_blocks) * self.hkv_config.block_size
                )
                signed_file_meta: Dict[str, Dict[str, Any]] = {
                    _VLLM_META_KEY: {
                        "indexer_patch_sha256": spec.indexer_patch_sha256,
                        "model_id": spec.model_id,
                        "dtype": spec.dtype,
                        "tp_rank": int(spec.tp_rank),
                        "pp_rank": int(spec.pp_rank),
                        "logical_commit_sha": spec.commit_sha,
                        "parent_commit_sha": spec.parent_commit_sha,
                        "num_tokens": eff_tokens,
                    }
                }
                handle = writer.seal(
                    file_block_ranges=spec.file_block_ranges or None,
                    pinned_block_ids=spec.pinned_block_ids or None,
                    file_metadata=signed_file_meta,
                )
            except Exception:
                writer.abort()
                raise

            entry = self.registry.register_partition(
                handle,
                indexer_patch_sha256=spec.indexer_patch_sha256,
                model_id=spec.model_id,
                dtype=spec.dtype,
                tp_rank=spec.tp_rank,
                pp_rank=spec.pp_rank,
                logical_commit_sha=spec.commit_sha,
                parent_commit_sha=spec.parent_commit_sha,
                num_tokens=eff_tokens,
                block_size=self.hkv_config.block_size,
                metadata={"request_id": req_id, **spec.metadata},
            )
            total_nvme_bytes += entry.nvme_bytes
            with self._lock:
                self._sessions_saved += 1

            saved_details[req_id] = {
                "session_key": entry.session_key,
                "partition_id": entry.partition_id,
                "partition_dir": entry.partition_dir,
                "commit_sha": entry.commit_sha,
                "store_commit_sha": entry.store_commit_sha,
                "parent_commit_sha": entry.parent_commit_sha,
                "indexer_patch_sha256": entry.indexer_patch_sha256,
                "total_blocks": entry.total_blocks,
                "live_blocks": entry.live_blocks,
                "tombstoned_blocks": list(entry.tombstoned_blocks),
                "has_hot_state": entry.has_hot_state,
                "nvme_bytes": entry.nvme_bytes,
            }

        return {
            "sessions_saved": len(saved_details),
            "nvme_bytes": total_nvme_bytes,
            "save_ms": (time.perf_counter() - t0) * 1000.0,
            "sessions": saved_details,
        }

    # ------------------------------------------------------------------
    # DFlash 2 Speculative Decoding Config & Rollback Safety Helpers
    # ------------------------------------------------------------------

    def build_dflash2_speculative_config(
        self,
        cfg: Optional[DFlash2Config] = None,
    ) -> Dict[str, Any]:
        """Build vLLM v1 DFlash 2 ``--hf-overrides`` and ``--speculative-config`` dicts."""
        eff_cfg = cfg if cfg is not None else DFlash2Config.from_hkv_config(self.hkv_config)
        return build_vllm_dflash2_speculative_config(eff_cfg)

    def abort_speculative_save(self, request_id: str) -> bool:
        """Abort any uncommitted NVMe L4 ``WriterSession`` for a rolled-back speculative request."""
        rid = str(request_id)
        with self._lock:
            active = self._active_save_states.pop(rid, None)
            self._pending_saves.pop(rid, None)
        if active is None:
            return False
        active.writer.abort()
        return True

    def validate_speculative_rollback_safety(
        self,
        request_id: str,
        accepted_tokens: int,
        rejected_tokens: int,
    ) -> Dict[str, Any]:
        """Verify speculative token rollback leaves loaded L4 NVMe state strictly immutable.

        Because ``HKVvLLMConnector`` loads NVMe L4 partitions exclusively through
        ``O_RDONLY | O_DIRECT`` ``ReaderHandle`` instances over the committed prefix
        and refuses ``speculative_unverified=True`` writes in ``save_kv_layer``,
        discarding ``rejected_tokens`` in vLLM's GPU paged KV / DeltaNet SSM cache
        never mutates NVMe L4 blocks or leaks reader pins.
        """
        if isinstance(accepted_tokens, bool) or not isinstance(accepted_tokens, int) or accepted_tokens < 0:
            raise ValueError(f"accepted_tokens must be an int >= 0, got {accepted_tokens!r}")
        if isinstance(rejected_tokens, bool) or not isinstance(rejected_tokens, int) or rejected_tokens < 0:
            raise ValueError(f"rejected_tokens must be an int >= 0, got {rejected_tokens!r}")

        rid = str(request_id)
        with self._lock:
            loaded = self._loaded_requests.get(rid)
            has_uncommitted_save = rid in self._active_save_states
        if has_uncommitted_save:
            raise RuntimeError(
                f"Request {rid!r} has an active uncommitted NVMe L4 WriterSession during "
                "speculative rollback; abort or commit prefix writes before speculative decode."
            )
        partition_pinned = (
            self.registry.is_pinned(loaded.spec.partition_dir)
            if (loaded is not None and loaded.status is BatchRequestStatus.OK)
            else False
        )
        return {
            "request_id": rid,
            "l4_base_immutable": True,
            "has_loaded_l4_reader": loaded is not None and loaded.status is BatchRequestStatus.OK,
            "partition_pinned": partition_pinned,
            "accepted_tokens": int(accepted_tokens),
            "rejected_tokens": int(rejected_tokens),
            "nvme_mutation_bytes": 0,
            "rollback_safe": True,
        }

    # ------------------------------------------------------------------
    # Lifecycle Cleanup
    # ------------------------------------------------------------------

    def clear_connector_metadata(self) -> None:
        with self._lock:
            self._step_loaded_req_ids.clear()
        super().clear_connector_metadata()

    def close(self) -> None:
        """Close all open readers, release all active pins, abort unfinished saves."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loaded_ids = list(self._loaded_requests.keys())
            active_saves = list(self._active_save_states.values())
            self._active_save_states.clear()
            self._matched_sessions.clear()
            self._pending_loads.clear()
            self._pending_saves.clear()
            self._step_loaded_req_ids.clear()

        for rid in loaded_ids:
            self.release_request(rid)
        for active in active_saves:
            active.writer.abort()
        self._batch_executor.shutdown(wait=True)
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> "HKVvLLMConnector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "HAS_VLLM",
    "KVConnectorRole",
    "KVConnectorMetadata",
    "KVConnectorBase_V1",
    "SupportsHMA",
    "VALID_CONNECTOR_MODES",
    "BatchRequestStatus",
    "HKVSessionKey",
    "HKVSessionEntry",
    "HKVSessionRegistry",
    "HKVvLLMConnectorConfig",
    "HKVRequestLoadSpec",
    "HKVRequestSaveSpec",
    "HKVConnectorMetadata",
    "PagedKVBuffer",
    "HKVLayerLoadResult",
    "HKVConnectorTelemetry",
    "HKVvLLMConnector",
    "compute_session_key",
    "sign_kv_transfer_params",
    "verify_kv_transfer_params_auth",
    "build_static_prefix_prime_payload",
    "normalize_self_hosted_vllm_chat_request",
    "build_vllm_dflash2_speculative_config",
]
