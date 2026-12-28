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

"""Linux O_DIRECT 4 KiB-aligned NVMe L4 block store with HMAC-SHA256 isolation.

Architecture highlights:
- Split per-layer files: ``L{li}.kv`` (4 KiB-aligned int8 K+V blocks),
  ``L{li}.idx`` (int8 compressed QSAIndexer keys), ``L{li}.scl`` (fp16 KV scales,
  idx_scale, salience_score, flags).
- Zero-page-cache Direct I/O: ``O_DIRECT`` on Linux via page-aligned ``mmap``
  buffers + ``os.preadv`` / ``os.pwritev`` (avoiding Python's unaligned
  ``PyBytesObject`` buffer!), ``F_NOCACHE`` on macOS, with honest graceful
  fallback (``direct_io_active: bool``) on unsupported filesystems (e.g. tmpfs).
- Strict concurrency safety: ``WriterSession`` writes exclusively to fresh root
  or child-delta partition directories, fsyncs, HMAC-seals ``manifest.json``,
  and closes all writable fds. ``ReaderHandle`` opens immutable sealed files
  strictly ``O_RDONLY | O_DIRECT`` (zero ``pwrite`` hazards across concurrent
  reader threads!).
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import math
import mmap
import os
import shutil
import struct
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .config import DIRECT_IO_ALIGNMENT, HKVCudaL4Config, ceil_4096
from .crypto import (
    CRYPTO_METADATA_KEY,
    L4_ENCRYPTION_SCHEME,
    L4_TAG_RECORD_BYTES,
    L4IntegrityError,
    L4SessionCipher,
    L4ShreddedError,
)
from .diff_manifest import (
    DiffCommitPlan,
    FileBlockManifest,
    PartitionTamperError,
    SegmentRef,
    compute_partition_id,
    compute_tenant_bucket,
    prepare_diff_commit,
    sign_manifest,
    verify_manifest,
)
from .superbox import (
    HotStateBundle,
    compute_sound_superboxes_raw,
    sbox_record_bytes,
    unpack_hot_state_bundle,
)

_IS_LINUX: bool = sys.platform.startswith("linux")
_IS_DARWIN: bool = sys.platform == "darwin"
_O_DIRECT: int = getattr(os, "O_DIRECT", 0)
_F_NOCACHE: int = getattr(fcntl, "F_NOCACHE", 48)
_HAS_PREADV: bool = hasattr(os, "preadv") and hasattr(os, "pwritev")


def _open_file_direct(
    path: str,
    writable: bool,
    use_direct_io: bool,
    file_mode: int = 0o600,
) -> Tuple[int, bool]:
    """Open ``path`` with ``O_DIRECT`` (Linux) or ``F_NOCACHE`` (macOS) when requested.

    Returns ``(fd, direct_io_active)``. Read handles are opened strictly ``O_RDONLY``.
    """
    base_flags = (os.O_RDWR | os.O_CREAT | os.O_TRUNC) if writable else os.O_RDONLY
    direct_active = False

    if use_direct_io and _IS_LINUX and _O_DIRECT != 0:
        try:
            fd = os.open(path, base_flags | _O_DIRECT, file_mode) if writable else os.open(path, base_flags | _O_DIRECT)
            direct_active = True
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM):
                fd = os.open(path, base_flags, file_mode) if writable else os.open(path, base_flags)
                direct_active = False
            else:
                raise
    else:
        fd = os.open(path, base_flags, file_mode) if writable else os.open(path, base_flags)
        if use_direct_io and _IS_DARWIN:
            try:
                fcntl.fcntl(fd, _F_NOCACHE, 1)
                direct_active = True
            except OSError:
                direct_active = False

    if writable:
        try:
            os.fchmod(fd, file_mode)
        except OSError:
            pass

    return fd, direct_active


def _disable_linux_o_direct(fd: int) -> bool:
    """Strip ``O_DIRECT`` from an already-open Linux fd; returns True if it was set."""
    if _IS_LINUX and _O_DIRECT != 0:
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        if (flags & _O_DIRECT) != 0:
            fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~_O_DIRECT)
            return True
    return False


def _mkdir_secure(path: str, mode: int = 0o700) -> None:
    os.makedirs(path, mode=mode, exist_ok=True)
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _verify_manifest_crypto(
    manifest: FileBlockManifest,
    encrypt_l4: bool,
    session_cipher: Optional[L4SessionCipher],
) -> None:
    """Fail-closed verification of manifest encryption metadata against store cipher state."""
    enc_meta = manifest.file_metadata.get(CRYPTO_METADATA_KEY)
    if enc_meta is not None:
        if not isinstance(enc_meta, Mapping):
            raise L4IntegrityError(
                f"Corrupt {CRYPTO_METADATA_KEY!r} entry in manifest (expected mapping)."
            )
        scheme = enc_meta.get("encryption_scheme", enc_meta.get("scheme"))
        if scheme != L4_ENCRYPTION_SCHEME:
            raise L4IntegrityError(
                f"Unsupported L4 encryption scheme {scheme!r} in manifest "
                f"(expected {L4_ENCRYPTION_SCHEME!r})."
            )
        trb = enc_meta.get("tag_record_bytes")
        if trb is not None and int(trb) != L4_TAG_RECORD_BYTES:
            raise L4IntegrityError(
                f"Unsupported L4 tag_record_bytes {trb!r} in manifest "
                f"(expected {L4_TAG_RECORD_BYTES})."
            )
        if not encrypt_l4 or session_cipher is None:
            raise L4IntegrityError(
                f"Partition {manifest.partition_id!r} is encrypted ({L4_ENCRYPTION_SCHEME}) "
                "but opened without encrypt_l4=True and an L4SessionCipher."
            )
        if session_cipher.is_shredded:
            raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
        salt_hex = enc_meta.get("session_salt_hex")
        if not isinstance(salt_hex, str) or salt_hex.lower() != session_cipher.session_salt.hex():
            raise L4IntegrityError(
                "L4 session_salt_hex mismatch between manifest and L4SessionCipher "
                "(wrong session key/salt or tampered manifest)."
            )
        kc_hex = enc_meta.get("key_check_hex")
        session_cipher.verify_key_check(str(kc_hex) if kc_hex is not None else "")
    else:
        if encrypt_l4 or session_cipher is not None:
            if session_cipher is not None and session_cipher.is_shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            raise L4IntegrityError(
                f"Store expects encrypted partition ({L4_ENCRYPTION_SCHEME}) "
                f"but manifest for {manifest.partition_id!r} has no encryption metadata."
            )


class AlignedBuffer:
    """4 KiB page-aligned ``mmap`` bounce buffer for Linux ``O_DIRECT`` syscalls."""

    def __init__(self, size: int, alignment: int = DIRECT_IO_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        self.alignment = alignment
        self.size = ceil_4096(max(int(size), alignment))
        self._mm: Optional[mmap.mmap] = mmap.mmap(-1, self.size)
        # Capture page-aligned base address without holding a persistent exported view.
        c_ref = ctypes.c_char.from_buffer(self._mm)
        self._address = ctypes.addressof(c_ref)
        del c_ref
        if self._address % alignment != 0:
            self.close()
            raise RuntimeError(
                f"mmap buffer address {hex(self._address)} is not {alignment}-byte aligned"
            )

    @property
    def address(self) -> int:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        return self._address

    @property
    def closed(self) -> bool:
        return self._mm is None

    def write_bytes(self, data: Union[bytes, bytearray, memoryview], pad_to: Optional[int] = None) -> int:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        n = len(data)
        target = n if pad_to is None else int(pad_to)
        if target < n or target > self.size:
            raise ValueError(f"Invalid write_bytes target={target} for len={n}, buf.size={self.size}")
        self._mm[0:n] = data
        if target > n:
            self._mm[n:target] = b"\x00" * (target - n)
        return target

    def copy_from_ptr(self, src_ptr: int, nbytes: int, dst_offset: int = 0) -> None:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if dst_offset < 0 or nbytes < 0 or dst_offset + nbytes > self.size:
            raise ValueError(f"copy_from_ptr out of bounds: offset={dst_offset}, nbytes={nbytes}, size={self.size}")
        if nbytes > 0:
            ctypes.memmove(self._address + dst_offset, int(src_ptr), int(nbytes))

    def copy_to_ptr(self, dst_ptr: int, nbytes: int, src_offset: int = 0) -> None:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if src_offset < 0 or nbytes < 0 or src_offset + nbytes > self.size:
            raise ValueError(f"copy_to_ptr out of bounds: offset={src_offset}, nbytes={nbytes}, size={self.size}")
        if nbytes > 0:
            ctypes.memmove(int(dst_ptr), self._address + src_offset, int(nbytes))

    def zero_range(self, start: int, end: int) -> None:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if start < 0 or end < start or end > self.size:
            raise ValueError(f"zero_range out of bounds: [{start}, {end}) vs size={self.size}")
        if end > start:
            self._mm[start:end] = b"\x00" * (end - start)

    def read_bytes(self, nbytes: int, start: int = 0) -> bytes:
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if start < 0 or nbytes < 0 or start + nbytes > self.size:
            raise ValueError(f"read_bytes out of bounds: start={start}, nbytes={nbytes}, size={self.size}")
        return bytes(self._mm[start : start + nbytes])

    def pread_into(self, fd: int, offset: int, nbytes: int, require_aligned: bool = True) -> int:
        """Read ``nbytes`` at ``offset`` directly into this page-aligned buffer via ``preadv``."""
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if nbytes < 0 or nbytes > self.size:
            raise ValueError(f"pread_into nbytes={nbytes} exceeds buffer size={self.size}")
        if require_aligned:
            if offset % DIRECT_IO_ALIGNMENT != 0:
                raise ValueError(f"Unaligned O_DIRECT pread offset: {offset}")
            if nbytes % DIRECT_IO_ALIGNMENT != 0:
                raise ValueError(f"Unaligned O_DIRECT pread length: {nbytes}")
        if nbytes == 0:
            return 0

        if _HAS_PREADV:
            mv = memoryview(self._mm)
            try:
                done = 0
                while done < nbytes:
                    chunk = os.preadv(fd, [mv[done:nbytes]], offset + done)
                    if chunk == 0:
                        break
                    done += chunk
                return done
            finally:
                mv.release()
        else:
            raw = os.pread(fd, nbytes, offset)
            self._mm[0 : len(raw)] = raw
            return len(raw)

    def pwrite_from(self, fd: int, offset: int, nbytes: int, require_aligned: bool = True) -> int:
        """Write ``nbytes`` at ``offset`` directly from this page-aligned buffer via ``pwritev``."""
        if self._mm is None:
            raise RuntimeError("AlignedBuffer is closed")
        if nbytes < 0 or nbytes > self.size:
            raise ValueError(f"pwrite_from nbytes={nbytes} exceeds buffer size={self.size}")
        if require_aligned:
            if offset % DIRECT_IO_ALIGNMENT != 0:
                raise ValueError(f"Unaligned O_DIRECT pwrite offset: {offset}")
            if nbytes % DIRECT_IO_ALIGNMENT != 0:
                raise ValueError(f"Unaligned O_DIRECT pwrite length: {nbytes}")
        if nbytes == 0:
            return 0

        if _HAS_PREADV:
            mv = memoryview(self._mm)
            try:
                done = 0
                while done < nbytes:
                    written = os.pwritev(fd, [mv[done:nbytes]], offset + done)
                    if written == 0:
                        raise OSError(errno.EIO, "Short pwritev wrote 0 bytes")
                    done += written
                return done
            finally:
                mv.release()
        else:
            raw = bytes(self._mm[0:nbytes])
            done = 0
            while done < nbytes:
                written = os.pwrite(fd, raw[done:], offset + done)
                if written == 0:
                    raise OSError(errno.EIO, "Short pwrite wrote 0 bytes")
                done += written
            return done

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class AlignedBouncePool:
    """Thread-safe bounded pool of reusable 4 KiB-aligned ``mmap`` bounce buffers.

    Reusing page-aligned buffers avoids repeated ``mmap``/``munmap`` syscalls
    and guarantees strictly bounded host RAM (zero RSS drift across queries).
    """

    def __init__(
        self,
        default_size: int = DIRECT_IO_ALIGNMENT,
        max_pooled_per_bucket: int = 32,
        alignment: int = DIRECT_IO_ALIGNMENT,
    ) -> None:
        self.alignment = alignment
        self.default_size = ceil_4096(max(int(default_size), alignment))
        self.max_pooled_per_bucket = max(1, int(max_pooled_per_bucket))
        self._lock = threading.Lock()
        self._buckets: Dict[int, List[AlignedBuffer]] = {}
        self._closed = False

    def _bucket_size(self, min_bytes: int) -> int:
        return ceil_4096(max(int(min_bytes), self.default_size))

    @contextmanager
    def acquire(self, min_bytes: int = DIRECT_IO_ALIGNMENT) -> Iterator[AlignedBuffer]:
        size = self._bucket_size(min_bytes)
        buf: Optional[AlignedBuffer] = None
        with self._lock:
            if self._closed:
                raise RuntimeError("AlignedBouncePool is closed")
            bucket = self._buckets.get(size)
            if bucket:
                buf = bucket.pop()
        if buf is None:
            buf = AlignedBuffer(size, alignment=self.alignment)
        try:
            yield buf
        finally:
            keep = False
            with self._lock:
                if not self._closed:
                    bucket = self._buckets.setdefault(size, [])
                    if len(bucket) < self.max_pooled_per_bucket:
                        bucket.append(buf)
                        keep = True
            if not keep:
                buf.close()

    @property
    def pooled_bytes(self) -> int:
        with self._lock:
            return sum(size * len(bufs) for size, bufs in self._buckets.items())

    def close(self) -> None:
        with self._lock:
            self._closed = True
            all_bufs: List[AlignedBuffer] = []
            for bufs in self._buckets.values():
                all_bufs.extend(bufs)
            self._buckets.clear()
        for buf in all_bufs:
            buf.close()


class _IndexLRUCache:
    """Thread-safe bounded host RAM LRU for ``(partition_id, layer_idx)`` ``.idx`` + ``.scl``."""

    def __init__(self, max_bytes: int = 0) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[Tuple[str, int], Tuple[bytes, bytes]]" = OrderedDict()
        self._current_bytes: int = 0

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def get(self, partition_id: str, layer_idx: int) -> Optional[Tuple[bytes, bytes]]:
        if self.max_bytes <= 0:
            return None
        key = (partition_id, int(layer_idx))
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
            return val

    def put(self, partition_id: str, layer_idx: int, idx_bytes: bytes, scl_bytes: bytes) -> bool:
        if self.max_bytes <= 0:
            return False
        entry_bytes = len(idx_bytes) + len(scl_bytes)
        if entry_bytes > self.max_bytes:
            return False
        key = (partition_id, int(layer_idx))
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._current_bytes -= len(old[0]) + len(old[1])
            while self._entries and (self._current_bytes + entry_bytes > self.max_bytes):
                _, evicted = self._entries.popitem(last=False)
                self._current_bytes -= len(evicted[0]) + len(evicted[1])
            self._entries[key] = (idx_bytes, scl_bytes)
            self._current_bytes += entry_bytes
            return True

    def evict_partition(self, partition_id: str) -> None:
        with self._lock:
            keys = [k for k in self._entries if k[0] == partition_id]
            for k in keys:
                val = self._entries.pop(k)
                self._current_bytes -= len(val[0]) + len(val[1])

    def evict_partitions(self, partition_ids: Iterable[str]) -> None:
        pid_set = set(partition_ids)
        if not pid_set:
            return
        with self._lock:
            keys = [k for k in self._entries if k[0] in pid_set]
            for k in keys:
                val = self._entries.pop(k)
                self._current_bytes -= len(val[0]) + len(val[1])

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0


@dataclass(frozen=True)
class DirectIOTelemetry:
    """Honest runtime telemetry for NVMe Direct I/O and host index LRU."""

    direct_io_active: bool
    nvme_reads_count: int
    nvme_bytes_read: int
    nvme_read_ms: float
    lru_hits: int
    lru_misses: int
    host_ram_index_bytes: int
    nvme_disk_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direct_io_active": self.direct_io_active,
            "nvme_reads_count": self.nvme_reads_count,
            "nvme_bytes_read": self.nvme_bytes_read,
            "nvme_read_ms": round(self.nvme_read_ms, 4),
            "lru_hits": self.lru_hits,
            "lru_misses": self.lru_misses,
            "host_ram_index_bytes": self.host_ram_index_bytes,
            "nvme_disk_bytes": self.nvme_disk_bytes,
        }


@dataclass(frozen=True)
class PartitionHandle:
    """Immutable descriptor for a sealed, HMAC-verified NVMe L4 repo partition."""

    partition_id: str
    tenant_id: str
    repo_id: str
    commit_sha: str
    partition_dir: str
    manifest: FileBlockManifest
    direct_io_active: bool

    @property
    def total_blocks(self) -> int:
        return self.manifest.total_blocks

    @property
    def tombstone_ratio(self) -> float:
        return self.manifest.tombstone_ratio

    @property
    def needs_compaction(self) -> bool:
        return self.manifest.needs_compaction

    @property
    def ssm_checkpoint_path(self) -> str:
        return self.manifest.ssm_checkpoint_path

    @property
    def pinned_block_ids(self) -> List[int]:
        return list(self.manifest.pinned_block_ids)

    @property
    def file_block_ranges(self) -> Dict[str, Tuple[int, int]]:
        return dict(self.manifest.file_block_ranges)

    @property
    def parent_partition_id(self) -> Optional[str]:
        return self.manifest.parent_partition_id

    @property
    def is_encrypted(self) -> bool:
        return CRYPTO_METADATA_KEY in self.manifest.file_metadata


class _AlignedStreamWriter:
    """Coalesces sub-4 KiB writes into strictly 4 KiB-aligned ``O_DIRECT`` ``pwritev`` calls."""

    def __init__(
        self,
        path: str,
        use_direct_io: bool,
        file_mode: int,
        bounce_pool: AlignedBouncePool,
    ) -> None:
        self.path = path
        self._bounce_pool = bounce_pool
        self.fd, self.direct_io_active = _open_file_direct(
            path,
            writable=True,
            use_direct_io=use_direct_io,
            file_mode=file_mode,
        )
        self._disk_offset: int = 0
        self._tail = bytearray()
        self._closed = False

    def _pwrite_aligned_bytes(self, data: Union[bytes, bytearray, memoryview]) -> None:
        nbytes = len(data)
        if nbytes == 0:
            return
        if nbytes % DIRECT_IO_ALIGNMENT != 0:
            raise ValueError(f"_pwrite_aligned_bytes requires multiple of 4096, got {nbytes}")
        with self._bounce_pool.acquire(nbytes) as buf:
            buf.write_bytes(data)
            try:
                buf.pwrite_from(self.fd, self._disk_offset, nbytes, require_aligned=True)
            except OSError as exc:
                if exc.errno == errno.EINVAL and self.direct_io_active and _IS_LINUX:
                    _disable_linux_o_direct(self.fd)
                    self.direct_io_active = False
                    buf.pwrite_from(self.fd, self._disk_offset, nbytes, require_aligned=True)
                else:
                    raise
        self._disk_offset += nbytes

    def write(self, data: Union[bytes, bytearray, memoryview]) -> None:
        if self._closed:
            raise RuntimeError(f"Writer for {self.path!r} is already closed")
        if not data:
            return
        # Fast path when no tail is pending and payload is already 4 KiB-aligned.
        if not self._tail and (len(data) % DIRECT_IO_ALIGNMENT == 0):
            self._pwrite_aligned_bytes(data)
            return

        self._tail.extend(data)
        full_bytes = (len(self._tail) // DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT
        if full_bytes > 0:
            mv = memoryview(self._tail)
            try:
                self._pwrite_aligned_bytes(mv[:full_bytes])
            finally:
                mv.release()
            del self._tail[:full_bytes]

    def flush_pad_and_close(self) -> int:
        """Zero-pad any remaining ``< 4 KiB`` tail to 4 KiB, fsync, and close fd."""
        if self._closed:
            return self._disk_offset
        try:
            if self._tail:
                padded_len = ceil_4096(len(self._tail))
                with self._bounce_pool.acquire(padded_len) as buf:
                    buf.write_bytes(self._tail, pad_to=padded_len)
                    try:
                        buf.pwrite_from(self.fd, self._disk_offset, padded_len, require_aligned=True)
                    except OSError as exc:
                        if exc.errno == errno.EINVAL and self.direct_io_active and _IS_LINUX:
                            _disable_linux_o_direct(self.fd)
                            self.direct_io_active = False
                            buf.pwrite_from(self.fd, self._disk_offset, padded_len, require_aligned=True)
                        else:
                            raise
                self._disk_offset += padded_len
                self._tail.clear()
            os.fsync(self.fd)
        finally:
            os.close(self.fd)
            self._closed = True
        return self._disk_offset

    def read_range(self, offset: int, nbytes: int) -> bytes:
        """Read-only aligned ``O_DIRECT`` pread over already-written bytes + pending ``_tail``."""
        if self._closed:
            raise RuntimeError(f"Writer for {self.path!r} is already closed")
        if nbytes <= 0:
            return b""
        total_written = self._disk_offset + len(self._tail)
        if offset < 0 or offset + nbytes > total_written:
            raise IndexError(
                f"Writer read_range({offset}, {nbytes}) out of bounds (total_written={total_written})"
            )
        out = bytearray(nbytes)
        written_out = 0

        # Part 1: Bytes already flushed to NVMe (`< self._disk_offset`) via 4 KiB-aligned pread.
        disk_end = min(offset + nbytes, self._disk_offset)
        if offset < disk_end:
            disk_len = disk_end - offset
            aligned_off = (offset // DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT
            lead = offset - aligned_off
            aligned_len = ceil_4096(lead + disk_len)
            with self._bounce_pool.acquire(aligned_len) as buf:
                try:
                    got = buf.pread_into(self.fd, aligned_off, aligned_len, require_aligned=True)
                except OSError as exc:
                    if exc.errno == errno.EINVAL and self.direct_io_active and _IS_LINUX:
                        _disable_linux_o_direct(self.fd)
                        self.direct_io_active = False
                        got = buf.pread_into(self.fd, aligned_off, aligned_len, require_aligned=True)
                    else:
                        raise
                if got < lead + disk_len:
                    raise OSError(
                        f"Short pread on writer {self.path!r} at {aligned_off}: got {got} < {lead + disk_len}"
                    )
                out[0:disk_len] = buf.read_bytes(disk_len, start=lead)
            written_out = disk_len

        # Part 2: Bytes still buffered in `self._tail` (`>= self._disk_offset`).
        if written_out < nbytes:
            tail_start = max(0, offset - self._disk_offset)
            need = nbytes - written_out
            out[written_out : written_out + need] = self._tail[tail_start : tail_start + need]

        return bytes(out)

    def close_no_flush(self) -> None:
        if not self._closed:
            try:
                os.close(self.fd)
            finally:
                self._closed = True


class WriterSession:
    """Exclusive write session for repo prefill or immutable child-delta ``update_diff()``.

    Opens fresh ``L{li}.{kv,idx,scl}`` (root) or ``delta_L{li}.{kv,idx,scl}``
    (diff child) files strictly inside the new partition directory — NEVER
    opening or mutating any parent partition file! All fds are fsynced and
    closed during ``seal()`` before ``manifest.json`` is atomically written.
    """

    def __init__(
        self,
        store: "NVMeL4BlockStore",
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        partition_id: str,
        partition_dir: str,
        diff_plan: Optional[DiffCommitPlan] = None,
    ) -> None:
        self._store = store
        self.config = store.config
        self.tenant_id = tenant_id
        self.repo_id = repo_id
        self.commit_sha = commit_sha
        self.partition_id = partition_id
        self.partition_dir = partition_dir
        self.diff_plan = diff_plan
        self.is_delta = diff_plan is not None
        self.file_prefix = "delta_L" if self.is_delta else "L"
        self.start_block_offset = diff_plan.delta_start_block if diff_plan is not None else 0
        self.ssm_checkpoint_path = os.path.join(self.partition_dir, "ssm_checkpoint.bin")

        _mkdir_secure(self.partition_dir, mode=self.config.dir_mode)

        self._kv_writers: Dict[int, _AlignedStreamWriter] = {}
        self._idx_writers: Dict[int, _AlignedStreamWriter] = {}
        self._scl_writers: Dict[int, _AlignedStreamWriter] = {}
        self._kv_tag_writers: Dict[int, _AlignedStreamWriter] = {}
        self._idx_tag_writers: Dict[int, _AlignedStreamWriter] = {}
        self._scl_tag_writers: Dict[int, _AlignedStreamWriter] = {}
        self._encrypt_l4: bool = bool(self.config.encrypt_l4)
        self._session_cipher: Optional[L4SessionCipher] = store.session_cipher
        self._layer_local_blocks: Dict[int, int] = {}
        # v1.3.0 ephemeral build-only index cache (<= writer_index_cache_max_bytes; freed on seal/abort).
        # Stores only compact (idx_bytes + 2B idx_scale) per committed row to eliminate 32.97x
        # quadratic index re-reads during repo prefill with 0 B permanent serving overhead.
        self._ephemeral_idx_cache: Dict[int, bytearray] = {}
        self._ephemeral_idx_scale_cache: Dict[int, bytearray] = {}
        self._ephemeral_idx_cached_blocks: Dict[int, int] = {}
        self._ephemeral_idx_cache_bytes: int = 0
        self._file_block_ranges: Dict[str, Tuple[int, int]] = {}
        self._file_metadata: Dict[str, Dict[str, Any]] = {}
        self._hot_state_path: str = ""
        self._hot_state_sha256: str = ""
        self._hot_state_bytes: int = 0
        self._sealed = False
        self._aborted = False
        self._write_epoch: int = 0

        if self._encrypt_l4:
            if self._session_cipher is None:
                raise L4IntegrityError("encrypt_l4=True requires a non-None L4SessionCipher.")
            if self._session_cipher.is_shredded:
                raise L4ShreddedError("Cannot start WriterSession with a crypto-shredded L4SessionCipher.")
            # Inspect any pre-existing manifest or .tag headers BEFORE truncating files so
            # write_epoch strictly advances across rewrites and restarts (zero GCM nonce reuse; Issue #12).
            prev_epoch = 0
            existing_manifest_path = os.path.join(self.partition_dir, "manifest.json")
            if os.path.isfile(existing_manifest_path):
                try:
                    with open(existing_manifest_path, "r", encoding="utf-8") as mf:
                        raw_m = json.load(mf)
                    cmeta = (raw_m.get("file_metadata") or {}).get(CRYPTO_METADATA_KEY) or {}
                    prev_epoch = max(prev_epoch, int(cmeta.get("write_epoch", 0) or 0))
                except Exception:
                    pass
            try:
                for entry_name in os.listdir(self.partition_dir):
                    if entry_name.endswith(".tag"):
                        tp = os.path.join(self.partition_dir, entry_name)
                        try:
                            with open(tp, "rb") as tf:
                                hdr4 = tf.read(4)
                            if len(hdr4) == 4:
                                (ep_disk,) = struct.unpack(">I", hdr4)
                                prev_epoch = max(prev_epoch, int(ep_disk))
                        except OSError:
                            pass
            except OSError:
                pass
            self._write_epoch = self._session_cipher.allocate_write_epoch(
                self.partition_id, min_epoch=prev_epoch + 1
            )

        try:
            for li in range(self.config.num_full_attn_layers):
                kv_path = os.path.join(self.partition_dir, f"{self.file_prefix}{li}.kv")
                idx_path = os.path.join(self.partition_dir, f"{self.file_prefix}{li}.idx")
                scl_path = os.path.join(self.partition_dir, f"{self.file_prefix}{li}.scl")
                self._kv_writers[li] = _AlignedStreamWriter(
                    kv_path, self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                )
                self._idx_writers[li] = _AlignedStreamWriter(
                    idx_path, self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                )
                self._scl_writers[li] = _AlignedStreamWriter(
                    scl_path, self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                )
                if self._encrypt_l4:
                    self._kv_tag_writers[li] = _AlignedStreamWriter(
                        f"{kv_path}.tag", self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                    )
                    self._idx_tag_writers[li] = _AlignedStreamWriter(
                        f"{idx_path}.tag", self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                    )
                    self._scl_tag_writers[li] = _AlignedStreamWriter(
                        f"{scl_path}.tag", self.config.use_direct_io, self.config.file_mode, store._bounce_pool
                    )
                self._layer_local_blocks[li] = 0
                self._ephemeral_idx_cache[li] = bytearray()
                self._ephemeral_idx_scale_cache[li] = bytearray()
                self._ephemeral_idx_cached_blocks[li] = 0
        except Exception:
            self.abort()
            raise

    def _require_active_cipher(self) -> Optional[L4SessionCipher]:
        if not self._encrypt_l4:
            return None
        if self._session_cipher is None:
            raise L4IntegrityError("encrypt_l4=True requires a non-None L4SessionCipher.")
        if self._session_cipher.is_shredded:
            raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
        return self._session_cipher

    @property
    def direct_io_active(self) -> bool:
        if not self._kv_writers:
            return False
        return all(w.direct_io_active for w in self._kv_writers.values())

    @property
    def layer_block_counts(self) -> Dict[int, int]:
        return dict(self._layer_local_blocks)

    @property
    def ephemeral_index_cache_bytes(self) -> int:
        """Current bytes held in the build-only index cache (guaranteed 0 after seal/abort)."""
        return int(self._ephemeral_idx_cache_bytes)

    def _release_ephemeral_index_cache(self) -> None:
        self._ephemeral_idx_cache.clear()
        self._ephemeral_idx_scale_cache.clear()
        self._ephemeral_idx_cached_blocks.clear()
        self._ephemeral_idx_cache_bytes = 0

    def _cache_committed_index_tail(
        self,
        layer_idx: int,
        local_start: int,
        num_blocks: int,
        idx_bytes: Union[bytes, bytearray, memoryview],
        scl_bytes: Union[bytes, bytearray, memoryview],
    ) -> None:
        """Append committed (idx, 2B idx_scale) rows to the bounded build-only cache.

        Called strictly AFTER disk writes succeed and ``_layer_local_blocks`` advances.
        Never caches across gaps or beyond ``config.writer_index_cache_max_bytes``.
        """
        cap = int(self.config.writer_index_cache_max_bytes)
        if cap <= 0 or num_blocks <= 0:
            return
        if self._ephemeral_idx_cached_blocks.get(layer_idx, -1) != local_start:
            return
        idx_stride = self.config.idx_block_bytes
        scl_stride = self.config.scl_block_bytes
        idx_off = self.config.scl_idx_scale_offset
        per_blk_bytes = idx_stride + 2
        remaining = cap - self._ephemeral_idx_cache_bytes
        fit_blocks = min(num_blocks, remaining // per_blk_bytes)
        if fit_blocks <= 0:
            return
        idx_mv = memoryview(idx_bytes)
        scl_mv = memoryview(scl_bytes)
        self._ephemeral_idx_cache[layer_idx].extend(idx_mv[: fit_blocks * idx_stride])
        scale_buf = self._ephemeral_idx_scale_cache[layer_idx]
        for i in range(fit_blocks):
            off = i * scl_stride + idx_off
            scale_buf.extend(scl_mv[off : off + 2])
        self._ephemeral_idx_cached_blocks[layer_idx] = local_start + fit_blocks
        self._ephemeral_idx_cache_bytes += fit_blocks * per_blk_bytes

    def _validate_layer_idx(self, layer_idx: int) -> int:
        li = int(layer_idx)
        if li < 0 or li >= self.config.num_full_attn_layers:
            raise ValueError(
                f"layer_idx must be dense 0-based full-attn index in [0, {self.config.num_full_attn_layers}), got {li}"
            )
        return li

    def register_file_range(
        self,
        file_path: str,
        start_block: int,
        end_block: int,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self._sealed or self._aborted:
            raise RuntimeError("Cannot register_file_range on closed WriterSession")
        b0, b1 = int(start_block), int(end_block)
        if b0 < self.start_block_offset or b1 < b0:
            raise ValueError(
                f"Invalid file block range ({b0}, {b1}) for {file_path!r} (start_block_offset={self.start_block_offset})"
            )
        self._file_block_ranges[str(file_path)] = (b0, b1)
        if metadata is not None:
            self._file_metadata[str(file_path)] = dict(metadata)

    def append_blocks_raw(
        self,
        layer_idx: int,
        num_blocks: int,
        kv_bytes: Union[bytes, bytearray, memoryview],
        idx_bytes: Union[bytes, bytearray, memoryview],
        scl_bytes: Union[bytes, bytearray, memoryview],
    ) -> Tuple[int, int]:
        """Pure-stdlib raw block append (exact aligned strides); returns ``(global_start, global_end)``."""
        if self._sealed or self._aborted:
            raise RuntimeError("Cannot append to closed WriterSession")
        li = self._validate_layer_idx(layer_idx)
        n = int(num_blocks)
        if n < 0:
            raise ValueError(f"num_blocks must be >= 0, got {n}")
        exp_kv = n * self.config.kv_block_bytes
        exp_idx = n * self.config.idx_block_bytes
        exp_scl = n * self.config.scl_block_bytes
        if len(kv_bytes) != exp_kv:
            raise ValueError(f"kv_bytes length {len(kv_bytes)} != expected {exp_kv}")
        if len(idx_bytes) != exp_idx:
            raise ValueError(f"idx_bytes length {len(idx_bytes)} != expected {exp_idx}")
        if len(scl_bytes) != exp_scl:
            raise ValueError(f"scl_bytes length {len(scl_bytes)} != expected {exp_scl}")

        cipher = self._require_active_cipher()
        local_start = self._layer_local_blocks[li]
        if n > 0:
            if cipher is not None:
                kv_ct, kv_tags = cipher.encrypt_records(
                    self.partition_id,
                    li,
                    "kv",
                    local_start,
                    kv_bytes,
                    self.config.kv_block_bytes,
                    write_epoch=self._write_epoch,
                )
                idx_ct, idx_tags = cipher.encrypt_records(
                    self.partition_id,
                    li,
                    "idx",
                    local_start,
                    idx_bytes,
                    self.config.idx_block_bytes,
                    write_epoch=self._write_epoch,
                )
                scl_ct, scl_tags = cipher.encrypt_records(
                    self.partition_id,
                    li,
                    "scl",
                    local_start,
                    scl_bytes,
                    self.config.scl_block_bytes,
                    write_epoch=self._write_epoch,
                )
                self._kv_writers[li].write(kv_ct)
                self._idx_writers[li].write(idx_ct)
                self._scl_writers[li].write(scl_ct)
                self._kv_tag_writers[li].write(kv_tags)
                self._idx_tag_writers[li].write(idx_tags)
                self._scl_tag_writers[li].write(scl_tags)
            else:
                self._kv_writers[li].write(kv_bytes)
                self._idx_writers[li].write(idx_bytes)
                self._scl_writers[li].write(scl_bytes)
            self._layer_local_blocks[li] = local_start + n
            self._cache_committed_index_tail(li, local_start, n, idx_bytes, scl_bytes)
        g_start = self.start_block_offset + local_start
        return g_start, g_start + n

    def append_blocks(
        self,
        layer_idx: int,
        k_i8: Any,
        v_i8: Any,
        k_scales: Any,
        v_scales: Any,
        idx_i8: Any,
        idx_scales: Any = None,
        salience_scores: Any = None,
        flags: Any = None,
    ) -> Tuple[int, int]:
        """Pack PyTorch block tensors into exact 4 KiB-aligned split files and append.

        Expected tensor shapes:
        - ``k_i8``: ``[N, G, B, D]`` ``torch.int8``
        - ``v_i8``: ``[N, G, B, D]`` ``torch.int8``
        - ``k_scales``: ``[N, G, B]`` ``torch.float16`` (cast from fp32/bf16 if needed)
        - ``v_scales``: ``[N, G, B]`` ``torch.float16``
        - ``idx_i8``: ``[N, indexer_head_dim]`` ``torch.int8``
        - ``idx_scales``: optional ``[N]`` ``torch.float16`` (default ``1.0``)
        - ``salience_scores``: optional ``[N]`` ``torch.float16`` (default ``0.0``)
        - ``flags``: optional ``[N]`` ``torch.int32`` (default ``0``)

        Returns ``(global_start_block, global_end_block)``.
        """
        import torch  # Lazy import so pure-stdlib tests work without PyTorch.

        if self._sealed or self._aborted:
            raise RuntimeError("Cannot append to closed WriterSession")
        li = self._validate_layer_idx(layer_idx)
        cfg = self.config
        g, b, d, d_idx = cfg.num_kv_heads, cfg.block_size, cfg.head_dim, cfg.indexer_head_dim

        k_cpu = k_i8.detach().to(device="cpu", dtype=torch.int8).contiguous()
        v_cpu = v_i8.detach().to(device="cpu", dtype=torch.int8).contiguous()
        ks_cpu = k_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        vs_cpu = v_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        idx_cpu = idx_i8.detach().to(device="cpu", dtype=torch.int8).contiguous()

        if k_cpu.ndim != 4 or tuple(k_cpu.shape[1:]) != (g, b, d):
            raise ValueError(f"k_i8 must have shape [N, {g}, {b}, {d}], got {tuple(k_cpu.shape)}")
        n = int(k_cpu.shape[0])
        if tuple(v_cpu.shape) != (n, g, b, d):
            raise ValueError(f"v_i8 must have shape {(n, g, b, d)}, got {tuple(v_cpu.shape)}")
        if tuple(ks_cpu.shape) != (n, g, b):
            raise ValueError(f"k_scales must have shape {(n, g, b)}, got {tuple(ks_cpu.shape)}")
        if tuple(vs_cpu.shape) != (n, g, b):
            raise ValueError(f"v_scales must have shape {(n, g, b)}, got {tuple(vs_cpu.shape)}")
        if tuple(idx_cpu.shape) != (n, d_idx):
            raise ValueError(f"idx_i8 must have shape {(n, d_idx)}, got {tuple(idx_cpu.shape)}")

        if n == 0:
            g_start = self.start_block_offset + self._layer_local_blocks[li]
            return g_start, g_start

        if idx_scales is None:
            idx_s_cpu = torch.ones((n,), dtype=torch.float16, device="cpu")
        else:
            idx_s_cpu = idx_scales.detach().to(device="cpu", dtype=torch.float16).reshape(n).contiguous()

        if salience_scores is None:
            sal_cpu = torch.zeros((n,), dtype=torch.float16, device="cpu")
        else:
            sal_cpu = salience_scores.detach().to(device="cpu", dtype=torch.float16).reshape(n).contiguous()

        if flags is None:
            flg_cpu = torch.zeros((n,), dtype=torch.int32, device="cpu")
        else:
            flg_cpu = flags.detach().to(device="cpu", dtype=torch.int32).reshape(n).contiguous()

        # Vectorized KV packing into exact 4 KiB-aligned block stride.
        half_kv = cfg.kv_half_raw_bytes
        kv_stride = cfg.kv_block_bytes
        if kv_stride == 2 * half_kv:
            kv_packed = torch.cat([k_cpu.reshape(n, half_kv), v_cpu.reshape(n, half_kv)], dim=1).contiguous()
        else:
            kv_packed = torch.zeros((n, kv_stride), dtype=torch.int8, device="cpu")
            kv_packed[:, :half_kv] = k_cpu.reshape(n, half_kv)
            kv_packed[:, half_kv : 2 * half_kv] = v_cpu.reshape(n, half_kv)

        # Vectorized .scl packing: [ks fp16 | vs fp16 | idx_scale fp16 | salience fp16 | flags u32 | zero pad].
        scl_packed = torch.zeros((n, cfg.scl_block_bytes), dtype=torch.uint8, device="cpu")
        half_scl = cfg.scl_kv_half_bytes
        scl_packed[:, 0:half_scl] = ks_cpu.view(torch.uint8).reshape(n, half_scl)
        scl_packed[:, half_scl : 2 * half_scl] = vs_cpu.view(torch.uint8).reshape(n, half_scl)
        idx_off = cfg.scl_idx_scale_offset
        sal_off = cfg.scl_salience_offset
        flg_off = cfg.scl_flags_offset
        scl_packed[:, idx_off : idx_off + 2] = idx_s_cpu.view(torch.uint8).reshape(n, 2)
        scl_packed[:, sal_off : sal_off + 2] = sal_cpu.view(torch.uint8).reshape(n, 2)
        scl_packed[:, flg_off : flg_off + 4] = flg_cpu.view(torch.uint8).reshape(n, 4)

        kv_bytes = ctypes.string_at(kv_packed.data_ptr(), n * kv_stride)
        idx_bytes = ctypes.string_at(idx_cpu.data_ptr(), n * d_idx)
        scl_bytes = ctypes.string_at(scl_packed.data_ptr(), n * cfg.scl_block_bytes)
        return self.append_blocks_raw(li, n, kv_bytes, idx_bytes, scl_bytes)

    def stream_committed_index_keys_raw(
        self,
        layer_idx: int,
        chunk_blocks: Optional[int] = None,
    ) -> Iterator[Tuple[int, int, bytes, bytes]]:
        """Pure-stdlib stream of committed ``(start_blk, n, idx_bytes, idx_scale_2b_bytes)``.

        Serves committed rows within the bounded build-only cache directly from memory
        (eliminating 32.97x quadratic index rereads during repo prefill) and spills
        transparently to authenticated disk reads beyond ``writer_index_cache_max_bytes``.
        """
        if self._sealed or self._aborted:
            raise RuntimeError("Cannot read committed blocks from closed WriterSession")
        li = self._validate_layer_idx(layer_idx)
        total = self._layer_local_blocks[li]
        cipher = self._require_active_cipher()
        if total <= 0:
            return
        cfg = self.config
        c_blks = cfg.idx_stream_chunk_blocks if chunk_blocks is None else max(1, int(chunk_blocks))
        idx_stride = cfg.idx_block_bytes
        scl_stride = cfg.scl_block_bytes
        idx_off = cfg.scl_idx_scale_offset
        idx_w = self._idx_writers[li]
        scl_w = self._scl_writers[li]

        cached_n = min(total, self._ephemeral_idx_cached_blocks.get(li, 0))
        cached_idx = self._ephemeral_idx_cache.get(li)
        cached_scl = self._ephemeral_idx_scale_cache.get(li)

        start = 0
        while start < total:
            n = min(c_blks, total - start)
            if cached_idx is not None and cached_scl is not None and start < cached_n:
                hit_n = min(n, cached_n - start)
                idx_part = bytes(cached_idx[start * idx_stride : (start + hit_n) * idx_stride])
                scl2_part = bytes(cached_scl[start * 2 : (start + hit_n) * 2])
                if hit_n == n:
                    yield start, n, idx_part, scl2_part
                    start += n
                    continue
                # Boundary chunk straddling cache cap: seamlessly fetch spilled tail from disk.
                tail_start = start + hit_n
                tail_n = n - hit_n
                tail_idx = idx_w.read_range(tail_start * idx_stride, tail_n * idx_stride)
                tail_scl = scl_w.read_range(tail_start * scl_stride, tail_n * scl_stride)
                if cipher is not None:
                    idx_tags = self._idx_tag_writers[li].read_range(
                        tail_start * L4_TAG_RECORD_BYTES, tail_n * L4_TAG_RECORD_BYTES
                    )
                    scl_tags = self._scl_tag_writers[li].read_range(
                        tail_start * L4_TAG_RECORD_BYTES, tail_n * L4_TAG_RECORD_BYTES
                    )
                    tail_idx = cipher.decrypt_records(
                        self.partition_id, li, "idx", tail_start, tail_idx, idx_tags, idx_stride
                    )
                    tail_scl = cipher.decrypt_records(
                        self.partition_id, li, "scl", tail_start, tail_scl, scl_tags, scl_stride
                    )
                tail_scl2 = bytearray(tail_n * 2)
                for i in range(tail_n):
                    off = i * scl_stride + idx_off
                    tail_scl2[i * 2 : i * 2 + 2] = tail_scl[off : off + 2]
                yield start, n, idx_part + tail_idx, scl2_part + bytes(tail_scl2)
                start += n
                continue

            idx_raw = idx_w.read_range(start * idx_stride, n * idx_stride)
            scl_raw = scl_w.read_range(start * scl_stride, n * scl_stride)
            if cipher is not None:
                idx_tags = self._idx_tag_writers[li].read_range(
                    start * L4_TAG_RECORD_BYTES, n * L4_TAG_RECORD_BYTES
                )
                scl_tags = self._scl_tag_writers[li].read_range(
                    start * L4_TAG_RECORD_BYTES, n * L4_TAG_RECORD_BYTES
                )
                idx_raw = cipher.decrypt_records(
                    self.partition_id, li, "idx", start, idx_raw, idx_tags, idx_stride
                )
                scl_raw = cipher.decrypt_records(
                    self.partition_id, li, "scl", start, scl_raw, scl_tags, scl_stride
                )
            scl2_buf = bytearray(n * 2)
            for i in range(n):
                off = i * scl_stride + idx_off
                scl2_buf[i * 2 : i * 2 + 2] = scl_raw[off : off + 2]
            yield start, n, idx_raw, bytes(scl2_buf)
            start += n

    def stream_committed_index_keys(
        self,
        layer_idx: int,
        chunk_blocks: Optional[int] = None,
        device: Any = None,
    ) -> Iterator[Tuple[int, Any, Any]]:
        """Stream already-appended local `.idx` + `.scl` blocks during `repo_prefill` (O(1) RAM)."""
        import torch

        d_idx = self.config.indexer_head_dim
        for start, n, idx_raw, scl2_raw in self.stream_committed_index_keys_raw(
            layer_idx, chunk_blocks=chunk_blocks
        ):
            idx_t = torch.frombuffer(bytearray(idx_raw), dtype=torch.int8).reshape(n, d_idx)
            idx_scales_t = torch.frombuffer(bytearray(scl2_raw), dtype=torch.float16).reshape(n)
            if device is not None:
                idx_t = idx_t.to(device=device)
                idx_scales_t = idx_scales_t.to(device=device)
            yield start, idx_t, idx_scales_t

    def gather_committed_blocks(
        self,
        layer_idx: int,
        local_block_ids: Sequence[int],
        device: Any = None,
    ) -> Tuple[Any, Any, Any, Any]:
        """Gather already-appended local KV+scale blocks via coalesced QD=16 O_DIRECT pread."""
        import torch

        if self._sealed or self._aborted:
            raise RuntimeError("Cannot gather committed blocks from closed WriterSession")
        li = self._validate_layer_idx(layer_idx)
        cfg = self.config
        g, b, d = cfg.num_kv_heads, cfg.block_size, cfg.head_dim
        n = len(local_block_ids)
        if n == 0:
            empty_kv = torch.empty((0, g, b, d), dtype=torch.int8, device=device)
            empty_s = torch.empty((0, g, b), dtype=torch.float16, device=device)
            return empty_kv, empty_kv, empty_s, empty_s

        total = self._layer_local_blocks[li]
        bids = [int(x) for x in local_block_ids]
        for bid in bids:
            if bid < 0 or bid >= total:
                raise IndexError(f"Committed block {bid} out of range [0, {total}) for layer {li}")

        kv_stride = cfg.kv_block_bytes
        scl_stride = cfg.scl_block_bytes
        kv_w = self._kv_writers[li]
        scl_w = self._scl_writers[li]
        cipher = self._require_active_cipher()

        # Coalesce contiguous runs for blazing-fast QD=16 NVMe pread during repo_prefill!
        runs: List[Tuple[int, int, int, int]] = []  # (out_s0, out_s1, blk_lo, blk_hi)
        s0 = 0
        for i in range(1, n):
            if bids[i] != bids[i - 1] + 1:
                runs.append((s0, i, bids[s0], bids[i - 1] + 1))
                s0 = i
        runs.append((s0, n, bids[s0], bids[n - 1] + 1))

        kv_chunks: List[bytes] = [b""] * len(runs)
        scl_chunks: List[bytes] = [b""] * len(runs)

        def _read_run(run_idx: int, blk_lo: int, blk_hi: int) -> None:
            cnt = blk_hi - blk_lo
            kv_raw = kv_w.read_range(blk_lo * kv_stride, cnt * kv_stride)
            scl_raw = scl_w.read_range(blk_lo * scl_stride, cnt * scl_stride)
            if cipher is not None:
                kv_tags = self._kv_tag_writers[li].read_range(
                    blk_lo * L4_TAG_RECORD_BYTES, cnt * L4_TAG_RECORD_BYTES
                )
                scl_tags = self._scl_tag_writers[li].read_range(
                    blk_lo * L4_TAG_RECORD_BYTES, cnt * L4_TAG_RECORD_BYTES
                )
                kv_raw = cipher.decrypt_records(
                    self.partition_id, li, "kv", blk_lo, kv_raw, kv_tags, kv_stride
                )
                scl_raw = cipher.decrypt_records(
                    self.partition_id, li, "scl", blk_lo, scl_raw, scl_tags, scl_stride
                )
            kv_chunks[run_idx] = kv_raw
            scl_chunks[run_idx] = scl_raw

        if len(runs) <= 2 or cfg.io_workers <= 1:
            for ri, (_, _, bl, bh) in enumerate(runs):
                _read_run(ri, bl, bh)
        else:
            futs = [
                self._store._executor.submit(_read_run, ri, bl, bh)
                for ri, (_, _, bl, bh) in enumerate(runs)
            ]
            for fut in futs:
                fut.result()

        kv_all = bytearray(b"".join(kv_chunks))
        scl_all = bytearray(b"".join(scl_chunks))

        kv_t = torch.frombuffer(kv_all, dtype=torch.int8).reshape(n, kv_stride)
        half_kv = cfg.kv_half_raw_bytes
        k_i8 = kv_t[:, :half_kv].contiguous().reshape(n, g, b, d)
        v_i8 = kv_t[:, half_kv : 2 * half_kv].contiguous().reshape(n, g, b, d)

        scl_u8 = torch.frombuffer(scl_all, dtype=torch.uint8).reshape(n, scl_stride)
        half_scl = cfg.scl_kv_half_bytes
        k_scales = scl_u8[:, :half_scl].contiguous().view(torch.float16).reshape(n, g, b)
        v_scales = scl_u8[:, half_scl : 2 * half_scl].contiguous().view(torch.float16).reshape(n, g, b)

        if device is not None:
            k_i8 = k_i8.to(device=device)
            v_i8 = v_i8.to(device=device)
            k_scales = k_scales.to(device=device)
            v_scales = v_scales.to(device=device)
        return k_i8, v_i8, k_scales, v_scales

    def gather_committed_blocks_raw(
        self,
        layer_idx: int,
        local_block_ids: Sequence[int],
    ) -> Tuple[bytes, bytes]:
        """Pure-stdlib raw gather of already-appended local KV+scale blocks."""
        if self._sealed or self._aborted:
            raise RuntimeError("Cannot gather committed blocks from closed WriterSession")
        li = self._validate_layer_idx(layer_idx)
        cfg = self.config
        n = len(local_block_ids)
        if n == 0:
            return b"", b""
        total = self._layer_local_blocks[li]
        bids = [int(x) for x in local_block_ids]
        for bid in bids:
            if bid < 0 or bid >= total:
                raise IndexError(f"Committed block {bid} out of range [0, {total}) for layer {li}")
        kv_stride = cfg.kv_block_bytes
        scl_stride = cfg.scl_block_bytes
        kv_w = self._kv_writers[li]
        scl_w = self._scl_writers[li]
        cipher = self._require_active_cipher()

        runs: List[Tuple[int, int]] = []
        s0 = 0
        for i in range(1, n):
            if bids[i] != bids[i - 1] + 1:
                runs.append((bids[s0], bids[i - 1] + 1))
                s0 = i
        runs.append((bids[s0], bids[n - 1] + 1))

        kv_parts: List[bytes] = []
        scl_parts: List[bytes] = []
        for blk_lo, blk_hi in runs:
            cnt = blk_hi - blk_lo
            kv_raw = kv_w.read_range(blk_lo * kv_stride, cnt * kv_stride)
            scl_raw = scl_w.read_range(blk_lo * scl_stride, cnt * scl_stride)
            if cipher is not None:
                kv_tags = self._kv_tag_writers[li].read_range(
                    blk_lo * L4_TAG_RECORD_BYTES, cnt * L4_TAG_RECORD_BYTES
                )
                scl_tags = self._scl_tag_writers[li].read_range(
                    blk_lo * L4_TAG_RECORD_BYTES, cnt * L4_TAG_RECORD_BYTES
                )
                kv_raw = cipher.decrypt_records(
                    self.partition_id, li, "kv", blk_lo, kv_raw, kv_tags, kv_stride
                )
                scl_raw = cipher.decrypt_records(
                    self.partition_id, li, "scl", blk_lo, scl_raw, scl_tags, scl_stride
                )
            kv_parts.append(kv_raw)
            scl_parts.append(scl_raw)
        return b"".join(kv_parts), b"".join(scl_parts)

    def write_hot_state_bundle(self, blob: bytes, sha256_hex: str) -> Tuple[str, str, int]:
        """Write sequential 4 KiB-aligned ``hot_state.bin`` for 1-read cold session open."""
        if self._sealed or self._aborted:
            raise RuntimeError("Cannot write hot_state.bin on closed WriterSession")
        cipher = self._require_active_cipher()
        payload = cipher.encrypt_blob(self.partition_id, "hot_state", blob) if cipher is not None else blob
        hot_path = os.path.join(self.partition_dir, "hot_state.bin")
        writer = _AlignedStreamWriter(
            hot_path, self.config.use_direct_io, self.config.file_mode, self._store._bounce_pool
        )
        try:
            if payload:
                writer.write(payload)
            writer.flush_pad_and_close()
        except Exception:
            writer.close_no_flush()
            raise
        self._hot_state_path = hot_path
        self._hot_state_sha256 = str(sha256_hex)
        self._hot_state_bytes = len(payload)
        return hot_path, self._hot_state_sha256, self._hot_state_bytes

    def seal(
        self,
        file_block_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
        pinned_block_ids: Optional[Sequence[int]] = None,
        ssm_checkpoint_path: Optional[str] = None,
        file_metadata: Optional[Mapping[str, Dict[str, Any]]] = None,
    ) -> PartitionHandle:
        """Flush/pad tails, fsync & close all writer fds, and atomically write HMAC-signed manifest."""
        if self._sealed:
            raise RuntimeError("WriterSession has already been sealed")
        if self._aborted:
            raise RuntimeError("Cannot seal an aborted WriterSession")

        counts = set(self._layer_local_blocks.values())
        if len(counts) != 1:
            raise RuntimeError(
                f"Inconsistent block counts across full-attention layers before seal(): {self._layer_local_blocks}"
            )
        delta_blocks = next(iter(counts)) if counts else 0

        cipher = self._require_active_cipher()

        # Write per-layer Level-2 Super-Boxes (DC-Box) in O(1) host RAM before closing writers.
        sb_group = int(self.config.sbox_group_size)
        n_sboxes_delta = delta_blocks // sb_group if sb_group > 0 else 0
        if n_sboxes_delta > 0:
            idx_stride = self.config.idx_block_bytes
            scl_stride = self.config.scl_block_bytes
            d_idx = self.config.indexer_head_dim
            scl_idx_off = self.config.scl_idx_scale_offset
            sb_rec_sz = sbox_record_bytes(d_idx)
            # Process up to 256 super-boxes (16,384 blocks) per chunk to keep host RAM bounded.
            chunk_sboxes = 256
            for li in range(self.config.num_full_attn_layers):
                sbox_path = os.path.join(self.partition_dir, f"{self.file_prefix}{li}.sbox")
                sb_writer = _AlignedStreamWriter(
                    sbox_path, self.config.use_direct_io, self.config.file_mode, self._store._bounce_pool
                )
                sb_tag_writer: Optional[_AlignedStreamWriter] = (
                    _AlignedStreamWriter(
                        f"{sbox_path}.tag",
                        self.config.use_direct_io,
                        self.config.file_mode,
                        self._store._bounce_pool,
                    )
                    if cipher is not None
                    else None
                )
                try:
                    cached_n = self._ephemeral_idx_cached_blocks.get(li, 0)
                    cached_idx = self._ephemeral_idx_cache.get(li)
                    cached_scl2 = self._ephemeral_idx_scale_cache.get(li)
                    sb_done = 0
                    while sb_done < n_sboxes_delta:
                        sb_n = min(chunk_sboxes, n_sboxes_delta - sb_done)
                        blk_start = sb_done * sb_group
                        blk_n = sb_n * sb_group
                        if (
                            cached_idx is not None
                            and cached_scl2 is not None
                            and blk_start + blk_n <= cached_n
                        ):
                            idx_raw = memoryview(cached_idx)[
                                blk_start * idx_stride : (blk_start + blk_n) * idx_stride
                            ]
                            scl_raw = memoryview(cached_scl2)[
                                blk_start * 2 : (blk_start + blk_n) * 2
                            ]
                            cur_scl_stride = 2
                            cur_scl_off = 0
                        else:
                            idx_raw = self._idx_writers[li].read_range(
                                blk_start * idx_stride, blk_n * idx_stride
                            )
                            scl_raw = self._scl_writers[li].read_range(
                                blk_start * scl_stride, blk_n * scl_stride
                            )
                            if cipher is not None:
                                idx_tags = self._idx_tag_writers[li].read_range(
                                    blk_start * L4_TAG_RECORD_BYTES, blk_n * L4_TAG_RECORD_BYTES
                                )
                                scl_tags = self._scl_tag_writers[li].read_range(
                                    blk_start * L4_TAG_RECORD_BYTES, blk_n * L4_TAG_RECORD_BYTES
                                )
                                idx_raw = cipher.decrypt_records(
                                    self.partition_id, li, "idx", blk_start, idx_raw, idx_tags, idx_stride
                                )
                                scl_raw = cipher.decrypt_records(
                                    self.partition_id, li, "scl", blk_start, scl_raw, scl_tags, scl_stride
                                )
                            cur_scl_stride = scl_stride
                            cur_scl_off = scl_idx_off
                        sb_bytes, built = compute_sound_superboxes_raw(
                            idx_bytes=idx_raw,
                            scl_bytes=scl_raw,
                            num_blocks=blk_n,
                            idx_dim=d_idx,
                            scl_stride=cur_scl_stride,
                            scl_idx_scale_offset=cur_scl_off,
                            group_size=sb_group,
                        )
                        if built != sb_n:
                            raise RuntimeError(
                                f"SuperBox count mismatch on layer {li}: built={built} != expected={sb_n}"
                            )
                        if cipher is not None and sb_tag_writer is not None:
                            sb_ct, sb_tags = cipher.encrypt_records(
                                self.partition_id,
                                li,
                                "sbox",
                                sb_done,
                                sb_bytes,
                                sb_rec_sz,
                                write_epoch=self._write_epoch,
                            )
                            sb_writer.write(sb_ct)
                            sb_tag_writer.write(sb_tags)
                        else:
                            sb_writer.write(sb_bytes)
                        sb_done += sb_n
                    sb_writer.flush_pad_and_close()
                    if sb_tag_writer is not None:
                        sb_tag_writer.flush_pad_and_close()
                except Exception:
                    sb_writer.close_no_flush()
                    if sb_tag_writer is not None:
                        sb_tag_writer.close_no_flush()
                    raise

        # Capture direct_io_active after flushing tails (in case a late flush triggers Linux fallback).
        for li in range(self.config.num_full_attn_layers):
            self._kv_writers[li].flush_pad_and_close()
            self._idx_writers[li].flush_pad_and_close()
            self._scl_writers[li].flush_pad_and_close()
            if self._encrypt_l4:
                self._kv_tag_writers[li].flush_pad_and_close()
                self._idx_tag_writers[li].flush_pad_and_close()
                self._scl_tag_writers[li].flush_pad_and_close()
        direct_active = self.direct_io_active

        merged_added_ranges = dict(self._file_block_ranges)
        if file_block_ranges is not None:
            for path, (b0, b1) in file_block_ranges.items():
                merged_added_ranges[str(path)] = (int(b0), int(b1))

        merged_added_meta = dict(self._file_metadata)
        if file_metadata is not None:
            for path, meta in file_metadata.items():
                merged_added_meta[str(path)] = dict(meta)
        if cipher is not None:
            cmeta = cipher.make_metadata()
            cmeta["write_epoch"] = int(self._write_epoch)
            merged_added_meta[CRYPTO_METADATA_KEY] = cmeta

        resolved_ssm = self.ssm_checkpoint_path if ssm_checkpoint_path is None else str(ssm_checkpoint_path)
        layout = self.config.layout_signature()

        if self.diff_plan is not None:
            manifest = self.diff_plan.finalize_manifest(
                added_file_block_ranges=merged_added_ranges,
                delta_num_blocks=delta_blocks,
                ssm_checkpoint_path=resolved_ssm,
                layout=layout,
                new_pinned_block_ids=pinned_block_ids,
                max_pinned_blocks=self.config.hot_pinned_max_blocks,
                added_file_metadata=merged_added_meta,
                secret=self.config.hmac_secret,
                hot_state_path=self._hot_state_path,
                hot_state_sha256=self._hot_state_sha256,
                hot_state_bytes=self._hot_state_bytes,
                sbox_group_size=sb_group,
            )
        else:
            pins: List[int] = []
            if pinned_block_ids:
                seen = set()
                for b_raw in pinned_block_ids:
                    b = int(b_raw)
                    if 0 <= b < delta_blocks and b not in seen:
                        seen.add(b)
                        pins.append(b)
                pins = pins[: self.config.hot_pinned_max_blocks]
            segments = (
                [SegmentRef(self.partition_id, 0, delta_blocks, "L")] if delta_blocks > 0 else []
            )
            manifest = FileBlockManifest(
                partition_id=self.partition_id,
                tenant_id=self.tenant_id,
                repo_id=self.repo_id,
                commit_sha=self.commit_sha,
                file_block_ranges=merged_added_ranges,
                total_blocks=delta_blocks,
                tombstoned_blocks=set(),
                pinned_block_ids=pins,
                parent_partition_id=None,
                ssm_checkpoint_path=resolved_ssm,
                compaction_tombstone_threshold=self.config.compaction_tombstone_threshold,
                segments=segments,
                layout=layout,
                file_metadata=merged_added_meta,
                hot_state_path=self._hot_state_path,
                hot_state_sha256=self._hot_state_sha256,
                hot_state_bytes=self._hot_state_bytes,
                sbox_group_size=sb_group,
            )
            sign_manifest(manifest, self.config.hmac_secret)

        # Atomic manifest commit (tmp + fsync + os.replace) with 0o600 permissions.
        manifest_path = os.path.join(self.partition_dir, "manifest.json")
        tmp_path = os.path.join(self.partition_dir, f".manifest.json.tmp.{os.getpid()}.{threading.get_ident()}")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, self.config.file_mode)
        try:
            os.fchmod(fd, self.config.file_mode)
        except OSError:
            pass
        try:
            payload = manifest.to_json(include_hmac=True).encode("utf-8")
            written = 0
            while written < len(payload):
                written += os.write(fd, payload[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, manifest_path)

        # Evict any stale LRU entries if this partition ID was previously invalidated & recreated.
        self._store._index_lru.evict_partition(self.partition_id)
        # Release ephemeral build-only index cache unconditionally so serving overhead is 0 B.
        self._release_ephemeral_index_cache()
        self._sealed = True

        return PartitionHandle(
            partition_id=self.partition_id,
            tenant_id=self.tenant_id,
            repo_id=self.repo_id,
            commit_sha=self.commit_sha,
            partition_dir=self.partition_dir,
            manifest=manifest,
            direct_io_active=direct_active,
        )

    def abort(self) -> None:
        if self._sealed or self._aborted:
            return
        self._aborted = True
        self._release_ephemeral_index_cache()
        for group in (
            self._kv_writers,
            self._idx_writers,
            self._scl_writers,
            self._kv_tag_writers,
            self._idx_tag_writers,
            self._scl_tag_writers,
        ):
            for w in group.values():
                try:
                    w.close_no_flush()
                except Exception:
                    pass
            group.clear()
        if os.path.isdir(self.partition_dir):
            shutil.rmtree(self.partition_dir, ignore_errors=True)

    def __enter__(self) -> "WriterSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._sealed:
            self.abort()


class _SegmentReadFDs:
    """Strictly read-only (``O_RDONLY | O_DIRECT``) file descriptors for one segment."""

    def __init__(
        self,
        segment: SegmentRef,
        seg_dir: str,
        config: HKVCudaL4Config,
        sbox_group_size: int = 0,
        encrypted: bool = False,
    ) -> None:
        self.segment = segment
        self.seg_dir = seg_dir
        self.encrypted = bool(encrypted)
        self.kv_fds: Dict[int, int] = {}
        self.idx_fds: Dict[int, int] = {}
        self.scl_fds: Dict[int, int] = {}
        self.sbox_fds: Dict[int, int] = {}
        self.kv_tag_fds: Dict[int, int] = {}
        self.idx_tag_fds: Dict[int, int] = {}
        self.scl_tag_fds: Dict[int, int] = {}
        self.sbox_tag_fds: Dict[int, int] = {}
        self.sbox_group_size: int = max(0, int(sbox_group_size))
        self.num_sboxes: int = (
            segment.num_blocks // self.sbox_group_size if self.sbox_group_size > 0 else 0
        )
        self.direct_io_active: bool = True
        self.disk_bytes: int = 0
        self._closed = False

        exp_kv_size = segment.num_blocks * config.kv_block_bytes
        exp_idx_size = ceil_4096(segment.num_blocks * config.idx_block_bytes)
        exp_scl_size = ceil_4096(segment.num_blocks * config.scl_block_bytes)
        exp_blk_tag_size = (
            ceil_4096(segment.num_blocks * L4_TAG_RECORD_BYTES) if segment.num_blocks > 0 else 0
        )
        exp_sbox_size = (
            ceil_4096(self.num_sboxes * sbox_record_bytes(config.indexer_head_dim))
            if self.num_sboxes > 0
            else 0
        )
        exp_sbox_tag_size = (
            ceil_4096(self.num_sboxes * L4_TAG_RECORD_BYTES) if self.num_sboxes > 0 else 0
        )

        try:
            for li in range(config.num_full_attn_layers):
                for kind, target_map, tag_map, exp_size in (
                    ("kv", self.kv_fds, self.kv_tag_fds, exp_kv_size),
                    ("idx", self.idx_fds, self.idx_tag_fds, exp_idx_size),
                    ("scl", self.scl_fds, self.scl_tag_fds, exp_scl_size),
                ):
                    fpath = os.path.join(seg_dir, f"{segment.file_prefix}{li}.{kind}")
                    if not os.path.isfile(fpath):
                        raise PartitionTamperError(
                            f"Missing sealed segment file {fpath!r} for partition {segment.partition_id}"
                        )
                    st_size = os.path.getsize(fpath)
                    if st_size < exp_size:
                        raise PartitionTamperError(
                            f"Truncated segment file {fpath!r}: size={st_size} < expected={exp_size}"
                        )
                    if segment.num_blocks > 0 and (st_size % DIRECT_IO_ALIGNMENT != 0):
                        raise PartitionTamperError(
                            f"Unaligned segment file {fpath!r}: size={st_size} not multiple of 4096"
                        )
                    fd, active = _open_file_direct(fpath, writable=False, use_direct_io=config.use_direct_io)
                    target_map[li] = fd
                    self.direct_io_active = self.direct_io_active and active
                    self.disk_bytes += st_size

                    if self.encrypted:
                        tpath = f"{fpath}.tag"
                        if not os.path.isfile(tpath):
                            raise L4IntegrityError(
                                f"Missing companion GCM tag file {tpath!r} for encrypted partition {segment.partition_id}"
                            )
                        t_size = os.path.getsize(tpath)
                        if t_size < exp_blk_tag_size:
                            raise L4IntegrityError(
                                f"Truncated companion tag file {tpath!r}: size={t_size} < expected={exp_blk_tag_size}"
                            )
                        if segment.num_blocks > 0 and (t_size % DIRECT_IO_ALIGNMENT != 0):
                            raise L4IntegrityError(
                                f"Unaligned companion tag file {tpath!r}: size={t_size} not multiple of 4096"
                            )
                        tfd, t_active = _open_file_direct(
                            tpath, writable=False, use_direct_io=config.use_direct_io
                        )
                        tag_map[li] = tfd
                        self.direct_io_active = self.direct_io_active and t_active
                        self.disk_bytes += t_size

                if self.num_sboxes > 0:
                    sb_path = os.path.join(seg_dir, f"{segment.file_prefix}{li}.sbox")
                    if os.path.isfile(sb_path):
                        st_size = os.path.getsize(sb_path)
                        if st_size < exp_sbox_size:
                            raise PartitionTamperError(
                                f"Truncated sbox file {sb_path!r}: size={st_size} < expected={exp_sbox_size}"
                            )
                        fd, active = _open_file_direct(
                            sb_path, writable=False, use_direct_io=config.use_direct_io
                        )
                        self.sbox_fds[li] = fd
                        self.direct_io_active = self.direct_io_active and active
                        self.disk_bytes += st_size
                        if self.encrypted:
                            sb_tpath = f"{sb_path}.tag"
                            if not os.path.isfile(sb_tpath):
                                raise L4IntegrityError(
                                    f"Missing companion sbox tag file {sb_tpath!r} for encrypted partition {segment.partition_id}"
                                )
                            sb_tsize = os.path.getsize(sb_tpath)
                            if sb_tsize < exp_sbox_tag_size:
                                raise L4IntegrityError(
                                    f"Truncated sbox tag file {sb_tpath!r}: size={sb_tsize} < expected={exp_sbox_tag_size}"
                                )
                            tfd, t_active = _open_file_direct(
                                sb_tpath, writable=False, use_direct_io=config.use_direct_io
                            )
                            self.sbox_tag_fds[li] = tfd
                            self.direct_io_active = self.direct_io_active and t_active
                            self.disk_bytes += sb_tsize
        except Exception:
            self.close()
            raise

    @property
    def has_sbox(self) -> bool:
        return self.num_sboxes == 0 or (len(self.sbox_fds) > 0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for group in (
            self.kv_fds,
            self.idx_fds,
            self.scl_fds,
            self.sbox_fds,
            self.kv_tag_fds,
            self.idx_tag_fds,
            self.scl_tag_fds,
            self.sbox_tag_fds,
        ):
            for fd in group.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            group.clear()


class ReaderHandle:
    """Immutable, concurrency-safe ``O_RDONLY | O_DIRECT`` reader for a sealed partition.

    Safe to share across arbitrary concurrent query threads: holds ONLY
    read-only fds and NEVER issues any write syscall.
    """

    def __init__(
        self,
        store: "NVMeL4BlockStore",
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
        partition_id: str,
        partition_dir: str,
        manifest: FileBlockManifest,
    ) -> None:
        self._store = store
        self.config = store.config
        self.tenant_id = tenant_id
        self.repo_id = repo_id
        self.commit_sha = commit_sha
        self.partition_id = partition_id
        self.partition_dir = partition_dir
        self.manifest = manifest

        self._segments: List[_SegmentReadFDs] = []
        self._encrypt_l4: bool = bool(self.config.encrypt_l4)
        self._session_cipher: Optional[L4SessionCipher] = store.session_cipher
        self._telemetry_lock = threading.Lock()
        self._direct_io_lock = threading.Lock()
        self._nvme_reads_count: int = 0
        self._nvme_bytes_read: int = 0
        self._nvme_read_ms: float = 0.0
        self._lru_hits: int = 0
        self._lru_misses: int = 0
        self._closed = False

        # Verify manifest encryption scheme + session salt + key_check_hex fail-closed.
        _verify_manifest_crypto(manifest, self._encrypt_l4, self._session_cipher)

        # Verify layout compatibility fail-closed.
        expected_layout = self.config.layout_signature()
        for key, expected_val in expected_layout.items():
            actual_val = manifest.layout.get(key)
            if actual_val != expected_val:
                raise PartitionTamperError(
                    f"Manifest layout mismatch for {key!r}: manifest={actual_val} vs config={expected_val}"
                )

        # Open all referenced immutable segments strictly O_RDONLY | O_DIRECT.
        tenant_dir = os.path.dirname(partition_dir)
        sbox_gs = int(manifest.sbox_group_size or 0)
        try:
            for seg in manifest.effective_segments():
                seg_dir = os.path.join(tenant_dir, seg.partition_id)
                seg_fds = _SegmentReadFDs(
                    seg, seg_dir, self.config, sbox_group_size=sbox_gs, encrypted=self._encrypt_l4
                )
                self._segments.append(seg_fds)
        except Exception:
            self.close()
            raise

        self._direct_io_active = (
            all(s.direct_io_active for s in self._segments)
            if self._segments
            else bool(self.config.use_direct_io and (_IS_LINUX or _IS_DARWIN))
        )

        # Precompute total on-disk bytes for this partition (segments + manifest + ssm + hot_state).
        extra_bytes = 0
        for extra_path in (
            os.path.join(partition_dir, "manifest.json"),
            manifest.ssm_checkpoint_path,
            manifest.hot_state_path,
        ):
            if extra_path and os.path.isfile(extra_path):
                try:
                    extra_bytes += os.path.getsize(extra_path)
                except OSError:
                    pass
        self._nvme_disk_bytes = sum(s.disk_bytes for s in self._segments) + extra_bytes

    @property
    def total_blocks(self) -> int:
        return self.manifest.total_blocks

    @property
    def direct_io_active(self) -> bool:
        return self._direct_io_active

    @property
    def ssm_checkpoint_path(self) -> str:
        return self.manifest.ssm_checkpoint_path

    @property
    def pinned_block_ids(self) -> List[int]:
        return list(self.manifest.pinned_block_ids)

    @property
    def tombstone_ratio(self) -> float:
        return self.manifest.tombstone_ratio

    @property
    def needs_compaction(self) -> bool:
        return self.manifest.needs_compaction

    def nvme_disk_bytes(self) -> int:
        return self._nvme_disk_bytes

    @property
    def has_hot_state_bundle(self) -> bool:
        return bool(
            self.manifest.hot_state_path
            and self.manifest.hot_state_sha256
            and self.manifest.hot_state_bytes > 0
        )

    @property
    def sbox_group_size(self) -> int:
        return int(self.manifest.sbox_group_size or 0)

    @property
    def total_superboxes(self) -> int:
        return sum(s.num_sboxes for s in self._segments)

    @property
    def has_superboxes(self) -> bool:
        return (
            self.sbox_group_size > 0
            and self.total_superboxes > 0
            and all(s.has_sbox for s in self._segments)
        )

    @property
    def is_encrypted(self) -> bool:
        return self._encrypt_l4

    def _require_active_cipher(self) -> Optional[L4SessionCipher]:
        if not self._encrypt_l4:
            return None
        if self._session_cipher is None:
            raise L4IntegrityError("Encrypted ReaderHandle is missing its L4SessionCipher.")
        if self._session_cipher.is_shredded:
            raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
        return self._session_cipher

    def _gather_tag_headers(
        self,
        tag_fd_attr: str,
        layer_idx: int,
        located: Sequence[Tuple[int, int, int]],
    ) -> List[bytes]:
        """Gather 20 B GCM tag headers via deduplicated 4 KiB-aligned O_DIRECT reads (straddle-safe)."""
        n = len(located)
        tags: List[bytes] = [b""] * n
        if n == 0:
            return tags

        # Bucket by (seg_idx, start_4k_page) — handles 20 B records that straddle 4,096 B page edges!
        buckets: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for out_idx, (_, seg_idx, local_bid) in enumerate(located):
            tag_off = local_bid * L4_TAG_RECORD_BYTES
            page_idx = tag_off // DIRECT_IO_ALIGNMENT
            buckets.setdefault((seg_idx, page_idx), []).append((out_idx, tag_off))

        total_reads = 0
        total_bytes = 0
        t0 = time.perf_counter()
        for (seg_idx, page_idx), targets in buckets.items():
            fd = getattr(self._segments[seg_idx], tag_fd_attr)[layer_idx]
            read_off = page_idx * DIRECT_IO_ALIGNMENT
            max_end = max(off + L4_TAG_RECORD_BYTES for _, off in targets)
            read_len = ceil_4096(max_end - read_off)
            with self._store._bounce_pool.acquire(read_len) as buf:
                got = self._pread_aligned_with_fallback(buf, fd, read_off, read_len)
                if got < max_end - read_off:
                    raise L4IntegrityError(
                        f"Short O_DIRECT read on {tag_fd_attr} offset={read_off}: "
                        f"got {got} < {max_end - read_off}"
                    )
                for out_idx, tag_off in targets:
                    tags[out_idx] = buf.read_bytes(L4_TAG_RECORD_BYTES, start=tag_off - read_off)
            total_reads += 1
            total_bytes += read_len
        self._record_io(total_reads, total_bytes, (time.perf_counter() - t0) * 1000.0)
        return tags

    def _read_aligned_slice(self, fd: int, byte_offset: int, byte_len: int) -> Tuple[bytes, int]:
        """Read arbitrary ``[byte_offset, byte_offset + byte_len)`` via 4 KiB-aligned O_DIRECT."""
        if byte_len <= 0:
            return b"", 0
        aligned_off = (byte_offset // DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT
        aligned_end = ceil_4096(byte_offset + byte_len)
        aligned_len = aligned_end - aligned_off
        lead = byte_offset - aligned_off
        with self._store._bounce_pool.acquire(aligned_len) as buf:
            got = self._pread_aligned_with_fallback(buf, fd, aligned_off, aligned_len)
            if got < lead + byte_len:
                raise PartitionTamperError(
                    f"Short O_DIRECT aligned read: got={got} < needed={lead + byte_len}"
                )
            return buf.read_bytes(byte_len, start=lead), aligned_len

    def read_hot_state_bundle(self) -> Optional[HotStateBundle]:
        """Read sequential ``hot_state.bin`` in 1 O_DIRECT read and verify SHA-256/GCM fail-closed."""
        if self._closed:
            raise RuntimeError("ReaderHandle is closed")
        cipher = self._require_active_cipher()
        if not self.has_hot_state_bundle:
            return None
        path = self.manifest.hot_state_path
        logical_len = int(self.manifest.hot_state_bytes)
        if not os.path.isfile(path):
            raise PartitionTamperError(f"Missing sealed hot_state.bin at {path!r}")
        aligned_len = ceil_4096(logical_len)
        st_size = os.path.getsize(path)
        if st_size < logical_len:
            raise PartitionTamperError(
                f"Truncated hot_state.bin at {path!r}: size={st_size} < expected={logical_len}"
            )
        t0 = time.perf_counter()
        fd, _active = _open_file_direct(path, writable=False, use_direct_io=self.config.use_direct_io)
        try:
            with self._store._bounce_pool.acquire(aligned_len) as buf:
                got = self._pread_aligned_with_fallback(buf, fd, 0, aligned_len)
                if got < logical_len:
                    raise PartitionTamperError(
                        f"Short read on hot_state.bin: got={got} < {logical_len}"
                    )
                raw = buf.read_bytes(logical_len)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_io(1, aligned_len, elapsed_ms)
        if cipher is not None:
            raw = cipher.decrypt_blob(self.partition_id, "hot_state", raw)
        return unpack_hot_state_bundle(
            raw,
            expected_sha256=self.manifest.hot_state_sha256,
            expected_num_layers=self.config.num_full_attn_layers,
            expected_kv_block_bytes=self.config.kv_block_bytes,
            expected_scl_block_bytes=self.config.scl_block_bytes,
        )

    def read_superboxes_raw(
        self, layer_idx: int
    ) -> Tuple[bytes, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
        """Read all Level-2 Super-Boxes for ``layer_idx`` across all segments.

        Returns ``(sbox_bytes, sbox_spans, tail_spans)`` where each span is
        ``(seg_idx, global_start_block, count_blocks)``.
        """
        li = self._validate_open_and_layer(layer_idx)
        cipher = self._require_active_cipher()
        if not self.has_superboxes:
            return b"", [], []
        rec_sz = sbox_record_bytes(self.config.indexer_head_dim)
        sb_parts: List[bytes] = []
        sbox_spans: List[Tuple[int, int, int]] = []
        tail_spans: List[Tuple[int, int, int]] = []
        gs = self.sbox_group_size

        for seg_idx, seg_fds in enumerate(self._segments):
            seg = seg_fds.segment
            n_sb = seg_fds.num_sboxes
            if n_sb > 0:
                fd = seg_fds.sbox_fds[li]
                logical_len = n_sb * rec_sz
                t0 = time.perf_counter()
                raw, aligned_bytes = self._read_aligned_slice(fd, 0, logical_len)
                reads = 1
                if cipher is not None:
                    tag_raw, tag_aligned = self._read_aligned_slice(
                        seg_fds.sbox_tag_fds[li], 0, n_sb * L4_TAG_RECORD_BYTES
                    )
                    aligned_bytes += tag_aligned
                    reads += 1
                    raw = cipher.decrypt_records(seg.partition_id, li, "sbox", 0, raw, tag_raw, rec_sz)
                self._record_io(reads, aligned_bytes, (time.perf_counter() - t0) * 1000.0)
                sb_parts.append(raw)
                for sb_i in range(n_sb):
                    sbox_spans.append((seg_idx, seg.start_block + sb_i * gs, gs))
            tail_local = n_sb * gs
            tail_n = seg.num_blocks - tail_local
            if tail_n > 0:
                tail_spans.append((seg_idx, seg.start_block + tail_local, tail_n))

        return b"".join(sb_parts), sbox_spans, tail_spans

    def stream_index_keys_for_ranges_raw(
        self,
        layer_idx: int,
        spans: Sequence[Tuple[int, int, int]],
    ) -> Iterator[Tuple[int, int, bytes, bytes]]:
        """Read coalesced ``(seg_idx, global_start, count)`` `.idx`/`.scl` spans via O_DIRECT."""
        li = self._validate_open_and_layer(layer_idx)
        cipher = self._require_active_cipher()
        if not spans:
            return
        ordered = sorted(spans, key=lambda x: (x[0], x[1]))
        merged: List[Tuple[int, int, int]] = []
        for seg_idx, g_start, count in ordered:
            if count <= 0:
                continue
            if merged and merged[-1][0] == seg_idx and merged[-1][1] + merged[-1][2] >= g_start:
                p_seg, p_start, p_cnt = merged[-1]
                new_end = max(p_start + p_cnt, g_start + count)
                merged[-1] = (p_seg, p_start, new_end - p_start)
            else:
                merged.append((seg_idx, g_start, count))

        lru_hit = self._maybe_load_layer_lru(li)
        idx_stride = self.config.idx_block_bytes
        scl_stride = self.config.scl_block_bytes

        if lru_hit is not None:
            full_idx, full_scl = lru_hit
            for _seg_idx, g_start, count in merged:
                yield (
                    g_start,
                    count,
                    full_idx[g_start * idx_stride : (g_start + count) * idx_stride],
                    full_scl[g_start * scl_stride : (g_start + count) * scl_stride],
                )
            return

        def _read_span(span: Tuple[int, int, int]) -> Tuple[int, int, bytes, bytes, int, int]:
            seg_idx, g_start, count = span
            seg_fds = self._segments[seg_idx]
            local_start = g_start - seg_fds.segment.start_block
            idx_raw, idx_aligned = self._read_aligned_slice(
                seg_fds.idx_fds[li], local_start * idx_stride, count * idx_stride
            )
            scl_raw, scl_aligned = self._read_aligned_slice(
                seg_fds.scl_fds[li], local_start * scl_stride, count * scl_stride
            )
            reads = 2
            total_aligned = idx_aligned + scl_aligned
            if cipher is not None:
                idx_tags, it_aligned = self._read_aligned_slice(
                    seg_fds.idx_tag_fds[li], local_start * L4_TAG_RECORD_BYTES, count * L4_TAG_RECORD_BYTES
                )
                scl_tags, st_aligned = self._read_aligned_slice(
                    seg_fds.scl_tag_fds[li], local_start * L4_TAG_RECORD_BYTES, count * L4_TAG_RECORD_BYTES
                )
                reads += 2
                total_aligned += it_aligned + st_aligned
                idx_raw = cipher.decrypt_records(
                    seg_fds.segment.partition_id, li, "idx", local_start, idx_raw, idx_tags, idx_stride
                )
                scl_raw = cipher.decrypt_records(
                    seg_fds.segment.partition_id, li, "scl", local_start, scl_raw, scl_tags, scl_stride
                )
            return g_start, count, idx_raw, scl_raw, reads, total_aligned

        if len(merged) <= 2 or self.config.io_workers <= 1:
            for span in merged:
                t0 = time.perf_counter()
                g_start, count, idx_raw, scl_raw, reads, total_aligned = _read_span(span)
                self._record_io(reads, total_aligned, (time.perf_counter() - t0) * 1000.0)
                yield g_start, count, idx_raw, scl_raw
        else:
            t0 = time.perf_counter()
            futs = [self._store._executor.submit(_read_span, span) for span in merged]
            results = [fut.result() for fut in futs]
            total_reads = sum(r[4] for r in results)
            total_aligned = sum(r[5] for r in results)
            self._record_io(total_reads, total_aligned, (time.perf_counter() - t0) * 1000.0)
            for g_start, count, idx_raw, scl_raw, _, _ in results:
                yield g_start, count, idx_raw, scl_raw

    def stream_index_keys_for_ranges(
        self,
        layer_idx: int,
        spans: Sequence[Tuple[int, int, int]],
        device: Any = None,
    ) -> Iterator[Tuple[int, Any, Any]]:
        """PyTorch tensor stream over coalesced Super-Box candidate spans."""
        import torch  # Lazy import so pure-stdlib tests work without PyTorch.

        cfg = self.config
        idx_off = cfg.scl_idx_scale_offset
        scl_stride = cfg.scl_block_bytes
        d_idx = cfg.indexer_head_dim

        for start_blk, count, idx_raw, scl_raw in self.stream_index_keys_for_ranges_raw(
            layer_idx, spans
        ):
            idx_t = torch.frombuffer(bytearray(idx_raw), dtype=torch.int8).reshape(count, d_idx)
            scl_u8 = torch.frombuffer(bytearray(scl_raw), dtype=torch.uint8).reshape(count, scl_stride)
            idx_scales_t = (
                scl_u8[:, idx_off : idx_off + 2].contiguous().view(torch.float16).reshape(count)
            )
            if device is not None:
                idx_t = idx_t.to(device=device)
                idx_scales_t = idx_scales_t.to(device=device)
            yield start_blk, idx_t, idx_scales_t

    def build_invalid_block_mask(self, num_blocks: Optional[int] = None, device: Any = None) -> Any:
        return self.manifest.build_invalid_block_mask(num_blocks=num_blocks, device=device)

    def build_invalid_block_mask_list(self, num_blocks: Optional[int] = None) -> List[bool]:
        return self.manifest.build_invalid_block_mask_list(num_blocks=num_blocks)

    def reset_telemetry(self) -> None:
        with self._telemetry_lock:
            self._nvme_reads_count = 0
            self._nvme_bytes_read = 0
            self._nvme_read_ms = 0.0
            self._lru_hits = 0
            self._lru_misses = 0

    def telemetry_snapshot(self) -> DirectIOTelemetry:
        with self._telemetry_lock:
            return DirectIOTelemetry(
                direct_io_active=self._direct_io_active,
                nvme_reads_count=self._nvme_reads_count,
                nvme_bytes_read=self._nvme_bytes_read,
                nvme_read_ms=self._nvme_read_ms,
                lru_hits=self._lru_hits,
                lru_misses=self._lru_misses,
                host_ram_index_bytes=self._store.host_ram_index_bytes,
                nvme_disk_bytes=self._nvme_disk_bytes,
            )

    def _record_io(self, reads: int, nbytes: int, elapsed_ms: float) -> None:
        with self._telemetry_lock:
            self._nvme_reads_count += reads
            self._nvme_bytes_read += nbytes
            self._nvme_read_ms += elapsed_ms

    def _validate_open_and_layer(self, layer_idx: int) -> int:
        if self._closed:
            raise RuntimeError("ReaderHandle is closed")
        li = int(layer_idx)
        if li < 0 or li >= self.config.num_full_attn_layers:
            raise ValueError(
                f"layer_idx must be in [0, {self.config.num_full_attn_layers}), got {li}"
            )
        return li

    def _locate_block(self, block_id: int) -> Tuple[int, int]:
        bid = int(block_id)
        if bid < 0 or bid >= self.manifest.total_blocks:
            raise IndexError(f"block_id {bid} out of range [0, {self.manifest.total_blocks})")
        for seg_idx, seg_fds in enumerate(self._segments):
            seg = seg_fds.segment
            if seg.start_block <= bid < seg.end_block:
                return seg_idx, bid - seg.start_block
        raise PartitionTamperError(f"block_id {bid} not mapped in open segments")

    def _disable_all_segment_o_direct_locked(self) -> None:
        """Strip Linux ``O_DIRECT`` from all open segment fds (caller holds ``_direct_io_lock``)."""
        for seg_fds in self._segments:
            seg_fds.direct_io_active = False
            for group in (
                seg_fds.kv_fds,
                seg_fds.idx_fds,
                seg_fds.scl_fds,
                seg_fds.sbox_fds,
                seg_fds.kv_tag_fds,
                seg_fds.idx_tag_fds,
                seg_fds.scl_tag_fds,
                seg_fds.sbox_tag_fds,
            ):
                for seg_fd in group.values():
                    try:
                        _disable_linux_o_direct(seg_fd)
                    except OSError:
                        pass

    def _pread_aligned_with_fallback(
        self,
        buf: AlignedBuffer,
        fd: int,
        offset: int,
        nbytes: int,
    ) -> int:
        was_direct = self._direct_io_active
        try:
            return buf.pread_into(fd, offset, nbytes, require_aligned=True)
        except OSError as exc:
            if exc.errno == errno.EINVAL and self.config.use_direct_io and _IS_LINUX and _O_DIRECT != 0:
                should_retry = False
                with self._direct_io_lock:
                    fd_had_direct = _disable_linux_o_direct(fd)
                    if fd_had_direct:
                        self._disable_all_segment_o_direct_locked()
                        self._direct_io_active = False
                        should_retry = True
                    elif was_direct:
                        # A peer QD worker stripped O_DIRECT while our preadv was in flight.
                        self._direct_io_active = False
                        should_retry = True
                if should_retry:
                    return buf.pread_into(fd, offset, nbytes, require_aligned=True)
            raise

    def _maybe_load_layer_lru(self, layer_idx: int) -> Optional[Tuple[bytes, bytes]]:
        """Return cached full-layer ``(idx_bytes, scl_bytes)`` if LRU enabled."""
        self._require_active_cipher()
        if self.config.idx_host_lru_bytes <= 0:
            return None
        cached = self._store._index_lru.get(self.partition_id, layer_idx)
        if cached is not None:
            with self._telemetry_lock:
                self._lru_hits += 1
            return cached

        total_n = self.manifest.total_blocks
        idx_total = total_n * self.config.idx_block_bytes
        scl_total = total_n * self.config.scl_block_bytes
        if idx_total + scl_total > self.config.idx_host_lru_bytes:
            return None

        with self._telemetry_lock:
            self._lru_misses += 1

        idx_parts: List[bytes] = []
        scl_parts: List[bytes] = []
        for _, _, idx_chunk, scl_chunk in self._stream_index_from_nvme(
            layer_idx, chunk_blocks=self.config.idx_stream_chunk_blocks
        ):
            idx_parts.append(idx_chunk)
            scl_parts.append(scl_chunk)
        full_idx = b"".join(idx_parts)
        full_scl = b"".join(scl_parts)
        self._store._index_lru.put(self.partition_id, layer_idx, full_idx, full_scl)
        return full_idx, full_scl

    def _stream_index_from_nvme(
        self,
        layer_idx: int,
        chunk_blocks: int,
    ) -> Iterator[Tuple[int, int, bytes, bytes]]:
        """Stream ``.idx`` and ``.scl`` from NVMe in strictly 4 KiB-aligned O(1)-RAM chunks."""
        cipher = self._require_active_cipher()
        cfg = self.config
        idx_stride = cfg.idx_block_bytes
        scl_stride = cfg.scl_block_bytes

        # Ensure every chunk start offset is 4 KiB-aligned in BOTH .idx and .scl.
        idx_align_blks = DIRECT_IO_ALIGNMENT // math.gcd(DIRECT_IO_ALIGNMENT, idx_stride)
        scl_align_blks = DIRECT_IO_ALIGNMENT // math.gcd(DIRECT_IO_ALIGNMENT, scl_stride)
        step_align = math.lcm(idx_align_blks, scl_align_blks)
        eff_chunk = max(step_align, (max(1, int(chunk_blocks)) // step_align) * step_align)

        for seg_fds in self._segments:
            seg = seg_fds.segment
            if seg.num_blocks == 0:
                continue
            idx_fd = seg_fds.idx_fds[layer_idx]
            scl_fd = seg_fds.scl_fds[layer_idx]

            local_start = 0
            while local_start < seg.num_blocks:
                n = min(eff_chunk, seg.num_blocks - local_start)
                idx_off = local_start * idx_stride
                idx_logical = n * idx_stride
                idx_aligned = ceil_4096(idx_logical)

                scl_off = local_start * scl_stride
                scl_logical = n * scl_stride
                scl_aligned = ceil_4096(scl_logical)

                t0 = time.perf_counter()
                with self._store._bounce_pool.acquire(idx_aligned) as idx_buf:
                    got_idx = self._pread_aligned_with_fallback(idx_buf, idx_fd, idx_off, idx_aligned)
                    if got_idx < idx_logical:
                        raise PartitionTamperError(
                            f"Short O_DIRECT read on .idx: got {got_idx} < {idx_logical}"
                        )
                    idx_raw = idx_buf.read_bytes(idx_logical)

                with self._store._bounce_pool.acquire(scl_aligned) as scl_buf:
                    got_scl = self._pread_aligned_with_fallback(scl_buf, scl_fd, scl_off, scl_aligned)
                    if got_scl < scl_logical:
                        raise PartitionTamperError(
                            f"Short O_DIRECT read on .scl: got {got_scl} < {scl_logical}"
                        )
                    scl_raw = scl_buf.read_bytes(scl_logical)

                reads = 2
                total_aligned = idx_aligned + scl_aligned
                if cipher is not None:
                    idx_tags, it_aligned = self._read_aligned_slice(
                        seg_fds.idx_tag_fds[layer_idx],
                        local_start * L4_TAG_RECORD_BYTES,
                        n * L4_TAG_RECORD_BYTES,
                    )
                    scl_tags, st_aligned = self._read_aligned_slice(
                        seg_fds.scl_tag_fds[layer_idx],
                        local_start * L4_TAG_RECORD_BYTES,
                        n * L4_TAG_RECORD_BYTES,
                    )
                    reads += 2
                    total_aligned += it_aligned + st_aligned
                    idx_raw = cipher.decrypt_records(
                        seg.partition_id, layer_idx, "idx", local_start, idx_raw, idx_tags, idx_stride
                    )
                    scl_raw = cipher.decrypt_records(
                        seg.partition_id, layer_idx, "scl", local_start, scl_raw, scl_tags, scl_stride
                    )

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._record_io(reads, total_aligned, elapsed_ms)

                yield seg.start_block + local_start, n, idx_raw, scl_raw
                local_start += n

    def stream_index_keys_raw(
        self,
        layer_idx: int,
        chunk_blocks: Optional[int] = None,
    ) -> Iterator[Tuple[int, int, bytes, bytes]]:
        """Pure-stdlib index stream yielding ``(global_start_block, count, idx_bytes, scl_bytes)``."""
        li = self._validate_open_and_layer(layer_idx)
        self._require_active_cipher()
        c_blks = self.config.idx_stream_chunk_blocks if chunk_blocks is None else max(1, int(chunk_blocks))

        lru_hit = self._maybe_load_layer_lru(li)
        if lru_hit is not None:
            full_idx, full_scl = lru_hit
            idx_stride = self.config.idx_block_bytes
            scl_stride = self.config.scl_block_bytes
            total = self.manifest.total_blocks
            start = 0
            while start < total:
                n = min(c_blks, total - start)
                yield (
                    start,
                    n,
                    full_idx[start * idx_stride : (start + n) * idx_stride],
                    full_scl[start * scl_stride : (start + n) * scl_stride],
                )
                start += n
            return

        yield from self._stream_index_from_nvme(li, chunk_blocks=c_blks)

    def stream_index_keys(
        self,
        layer_idx: int,
        chunk_blocks: Optional[int] = None,
        device: Any = None,
    ) -> Iterator[Tuple[int, Any, Any]]:
        """Stream ``(start_block_id, idx_keys_i8 [M, D_idx], idx_scales_f16 [M])``.

        Strictly O(1) permanent host RAM when ``config.idx_host_lru_bytes == 0``,
        or served from bounded LRU when ``idx_host_lru_bytes > 0``.
        """
        import torch  # Lazy import so pure-stdlib tests work without PyTorch.

        cfg = self.config
        idx_off = cfg.scl_idx_scale_offset
        scl_stride = cfg.scl_block_bytes
        d_idx = cfg.indexer_head_dim

        for start_blk, count, idx_raw, scl_raw in self.stream_index_keys_raw(
            layer_idx, chunk_blocks=chunk_blocks
        ):
            idx_t = torch.frombuffer(bytearray(idx_raw), dtype=torch.int8).reshape(count, d_idx)
            scl_u8 = torch.frombuffer(bytearray(scl_raw), dtype=torch.uint8).reshape(count, scl_stride)
            idx_scales_t = scl_u8[:, idx_off : idx_off + 2].contiguous().view(torch.float16).reshape(count)
            if device is not None:
                idx_t = idx_t.to(device=device)
                idx_scales_t = idx_scales_t.to(device=device)
            yield start_blk, idx_t, idx_scales_t

    def read_salience_scores(self, layer_idx: int) -> List[float]:
        """Pure-stdlib helper returning per-block fp16 salience scores across ``[0, total_blocks)``."""
        li = self._validate_open_and_layer(layer_idx)
        sal_off = self.config.scl_salience_offset
        scl_stride = self.config.scl_block_bytes
        scores: List[float] = []
        for _, count, _, scl_raw in self.stream_index_keys_raw(li):
            for i in range(count):
                base = i * scl_stride + sal_off
                (val,) = struct.unpack_from("<e", scl_raw, base)
                scores.append(float(val))
        return scores

    def _gather_scl_records_raw(
        self,
        layer_idx: int,
        located: Sequence[Tuple[int, int, int]],
    ) -> List[bytes]:
        """Gather per-block ``.scl`` records with deduplicated 4 KiB-aligned ``O_DIRECT`` reads."""
        cipher = self._require_active_cipher()
        cfg = self.config
        scl_stride = cfg.scl_block_bytes
        n = len(located)
        results: List[bytes] = [b""] * n
        if n == 0:
            return results

        # Fast path: full-layer .scl already in host LRU.
        lru_hit = self._maybe_load_layer_lru(layer_idx)
        if lru_hit is not None:
            _, full_scl = lru_hit
            for out_idx, (global_bid, _, _) in enumerate(located):
                off = global_bid * scl_stride
                results[out_idx] = full_scl[off : off + scl_stride]
            return results

        # Group requested blocks by unique 4 KiB-aligned page (seg_idx, page_offset).
        page_span = ceil_4096(scl_stride)
        pages: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for out_idx, (_, seg_idx, local_bid) in enumerate(located):
            byte_off = local_bid * scl_stride
            page_off = (byte_off // DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT
            in_page_off = byte_off - page_off
            pages.setdefault((seg_idx, page_off), []).append((out_idx, in_page_off))

        def _read_scl_page(item: Tuple[Tuple[int, int], List[Tuple[int, int]]]) -> Tuple[int, int, float]:
            (seg_idx, page_off), targets = item
            fd = self._segments[seg_idx].scl_fds[layer_idx]
            t0 = time.perf_counter()
            with self._store._bounce_pool.acquire(page_span) as buf:
                got = self._pread_aligned_with_fallback(buf, fd, page_off, page_span)
                if got < page_span:
                    raise PartitionTamperError(
                        f"Short O_DIRECT read on .scl page offset={page_off}: got {got} < {page_span}"
                    )
                for out_idx, in_page_off in targets:
                    results[out_idx] = buf.read_bytes(scl_stride, start=in_page_off)
            return 1, page_span, (time.perf_counter() - t0) * 1000.0

        page_items = list(pages.items())
        if len(page_items) <= 2 or self.config.io_workers <= 1:
            total_reads, total_bytes, total_ms = 0, 0, 0.0
            for item in page_items:
                r, b, ms = _read_scl_page(item)
                total_reads += r
                total_bytes += b
                total_ms += ms
            self._record_io(total_reads, total_bytes, total_ms)
        else:
            t0 = time.perf_counter()
            futs = [self._store._executor.submit(_read_scl_page, item) for item in page_items]
            total_reads, total_bytes = 0, 0
            for fut in futs:
                r, b, _ = fut.result()
                total_reads += r
                total_bytes += b
            self._record_io(total_reads, total_bytes, (time.perf_counter() - t0) * 1000.0)

        if cipher is not None:
            scl_tags = self._gather_tag_headers("scl_tag_fds", layer_idx, located)
            for out_idx, (_, seg_idx, local_bid) in enumerate(located):
                seg_pid = self._segments[seg_idx].segment.partition_id
                results[out_idx] = cipher.decrypt_record(
                    seg_pid,
                    layer_idx,
                    "scl",
                    local_bid,
                    results[out_idx],
                    scl_tags[out_idx],
                    expected_len=scl_stride,
                )

        return results

    @staticmethod
    def _coalesce_located_extents(
        located: Sequence[Tuple[int, int, int]],
        max_extent_blocks: int,
    ) -> List[Tuple[int, int, int, int]]:
        """Coalesce consecutive contiguous blocks within one segment into bounded O(1) extents.

        Returns ``[(out_start, seg_idx, local_start, count), ...]`` preserving exact caller
        order and stopping at every hole, segment boundary, duplicate, out-of-order jump,
        or ``max_extent_blocks`` bound (default 64 blocks = 256 KiB scratch).
        """
        limit = max(1, int(max_extent_blocks))
        extents: List[Tuple[int, int, int, int]] = []
        for out_idx, (_, seg_idx, local_bid) in enumerate(located):
            if extents:
                p_out, p_seg, p_local, p_cnt = extents[-1]
                if p_seg == seg_idx and p_local + p_cnt == local_bid and p_cnt < limit:
                    extents[-1] = (p_out, p_seg, p_local, p_cnt + 1)
                    continue
            extents.append((out_idx, seg_idx, local_bid, 1))
        return extents

    def gather_blocks_raw(
        self,
        layer_idx: int,
        block_ids: Sequence[int],
    ) -> Tuple[bytes, bytes]:
        """Pure-stdlib concurrent ``QD=io_workers`` extent-coalesced gather returning ``(kv_bytes, scl_bytes)``."""
        li = self._validate_open_and_layer(layer_idx)
        cipher = self._require_active_cipher()
        n = len(block_ids)
        if n == 0:
            return b"", b""

        located: List[Tuple[int, int, int]] = []
        for bid_raw in block_ids:
            bid = int(bid_raw)
            seg_idx, local_bid = self._locate_block(bid)
            located.append((bid, seg_idx, local_bid))

        kv_tags: Optional[List[bytes]] = (
            self._gather_tag_headers("kv_tag_fds", li, located) if cipher is not None else None
        )

        kv_stride = self.config.kv_block_bytes
        extents = self._coalesce_located_extents(located, self.config.max_extent_blocks)
        extent_results: List[bytes] = [b""] * len(extents)

        def _read_kv_extent(ext_idx: int, extent: Tuple[int, int, int, int]) -> None:
            out_start, seg_idx, local_start, cnt = extent
            seg_fds = self._segments[seg_idx]
            fd = seg_fds.kv_fds[li]
            offset = local_start * kv_stride
            nbytes = cnt * kv_stride
            with self._store._bounce_pool.acquire(nbytes) as buf:
                got = self._pread_aligned_with_fallback(buf, fd, offset, nbytes)
                if got < nbytes:
                    raise PartitionTamperError(
                        f"Short O_DIRECT read on .kv extent block={local_start} count={cnt}: got {got} < {nbytes}"
                    )
                raw_ext = buf.read_bytes(nbytes)
            if cipher is not None and kv_tags is not None:
                if cnt == 1:
                    raw_ext = cipher.decrypt_record(
                        seg_fds.segment.partition_id,
                        li,
                        "kv",
                        local_start,
                        raw_ext,
                        kv_tags[out_start],
                        expected_len=kv_stride,
                    )
                else:
                    tag_blob = b"".join(kv_tags[out_start : out_start + cnt])
                    raw_ext = cipher.decrypt_records(
                        seg_fds.segment.partition_id,
                        li,
                        "kv",
                        local_start,
                        raw_ext,
                        tag_blob,
                        kv_stride,
                    )
            extent_results[ext_idx] = raw_ext

        t0 = time.perf_counter()
        if len(extents) <= 2 or self.config.io_workers <= 1:
            for ei, ext in enumerate(extents):
                _read_kv_extent(ei, ext)
        else:
            futs = [self._store._executor.submit(_read_kv_extent, ei, ext) for ei, ext in enumerate(extents)]
            for fut in futs:
                fut.result()
        self._record_io(len(extents), n * kv_stride, (time.perf_counter() - t0) * 1000.0)

        scl_records = self._gather_scl_records_raw(li, located)
        self._require_active_cipher()
        return b"".join(extent_results), b"".join(scl_records)

    def gather_blocks(
        self,
        layer_idx: int,
        block_ids: Sequence[int],
        device: Any = None,
        h2d_stream: Any = None,
    ) -> Tuple[Any, Any, Any, Any]:
        """Gather selected 4-token KV blocks via parallel ``QD=io_workers`` extent-coalesced ``O_DIRECT`` ``preadv``.

        Returns ``(k_i8, v_i8, k_scales, v_scales)``:
        - ``k_i8``: ``int8`` tensor ``[N, G, B, D]``
        - ``v_i8``: ``int8`` tensor ``[N, G, B, D]``
        - ``k_scales``: ``float16`` tensor ``[N, G, B]``
        - ``v_scales``: ``float16`` tensor ``[N, G, B]``
        """
        import torch  # Lazy import so pure-stdlib tests work without PyTorch.

        li = self._validate_open_and_layer(layer_idx)
        cipher = self._require_active_cipher()
        cfg = self.config
        g, b, d = cfg.num_kv_heads, cfg.block_size, cfg.head_dim
        n = len(block_ids)

        target_device = torch.device(device) if device is not None else None
        is_cuda = target_device is not None and target_device.type == "cuda"

        if n == 0:
            dev = target_device if target_device is not None else torch.device("cpu")
            return (
                torch.empty((0, g, b, d), dtype=torch.int8, device=dev),
                torch.empty((0, g, b, d), dtype=torch.int8, device=dev),
                torch.empty((0, g, b), dtype=torch.float16, device=dev),
                torch.empty((0, g, b), dtype=torch.float16, device=dev),
            )

        located: List[Tuple[int, int, int]] = []
        for bid_raw in block_ids:
            bid = int(bid_raw)
            seg_idx, local_bid = self._locate_block(bid)
            located.append((bid, seg_idx, local_bid))

        kv_tags: Optional[List[bytes]] = (
            self._gather_tag_headers("kv_tag_fds", li, located) if cipher is not None else None
        )

        use_pin = bool(is_cuda and cfg.pin_bounce_memory and torch.cuda.is_available())
        k_host = torch.empty((n, g, b, d), dtype=torch.int8, device="cpu", pin_memory=use_pin)
        v_host = torch.empty((n, g, b, d), dtype=torch.int8, device="cpu", pin_memory=use_pin)
        ks_host = torch.empty((n, g, b), dtype=torch.float16, device="cpu", pin_memory=use_pin)
        vs_host = torch.empty((n, g, b), dtype=torch.float16, device="cpu", pin_memory=use_pin)

        kv_stride = cfg.kv_block_bytes
        half_kv = cfg.kv_half_raw_bytes
        k_base_ptr = k_host.data_ptr()
        v_base_ptr = v_host.data_ptr()
        extents = self._coalesce_located_extents(located, cfg.max_extent_blocks)

        def _read_kv_extent_into_host(extent: Tuple[int, int, int, int]) -> None:
            out_start, seg_idx, local_start, cnt = extent
            seg_fds = self._segments[seg_idx]
            fd = seg_fds.kv_fds[li]
            offset = local_start * kv_stride
            nbytes = cnt * kv_stride
            with self._store._bounce_pool.acquire(nbytes) as buf:
                got = self._pread_aligned_with_fallback(buf, fd, offset, nbytes)
                if got < nbytes:
                    raise PartitionTamperError(
                        f"Short O_DIRECT read on .kv extent block={local_start} count={cnt}: got {got} < {nbytes}"
                    )
                if cipher is not None and kv_tags is not None:
                    if cnt == 1:
                        pt = cipher.decrypt_record(
                            seg_fds.segment.partition_id,
                            li,
                            "kv",
                            local_start,
                            buf.read_bytes(kv_stride),
                            kv_tags[out_start],
                            expected_len=kv_stride,
                        )
                    else:
                        tag_blob = b"".join(kv_tags[out_start : out_start + cnt])
                        pt = cipher.decrypt_records(
                            seg_fds.segment.partition_id,
                            li,
                            "kv",
                            local_start,
                            buf.read_bytes(nbytes),
                            tag_blob,
                            kv_stride,
                        )
                    pt_mv = memoryview(pt)
                    for j in range(cnt):
                        row = out_start + j
                        rec_off = j * kv_stride
                        ctypes.memmove(k_base_ptr + row * half_kv, bytes(pt_mv[rec_off : rec_off + half_kv]), half_kv)
                        ctypes.memmove(
                            v_base_ptr + row * half_kv,
                            bytes(pt_mv[rec_off + half_kv : rec_off + 2 * half_kv]),
                            half_kv,
                        )
                else:
                    # Each worker writes to strictly disjoint rows in k_host / v_host.
                    for j in range(cnt):
                        row = out_start + j
                        rec_off = j * kv_stride
                        buf.copy_to_ptr(k_base_ptr + row * half_kv, half_kv, src_offset=rec_off)
                        buf.copy_to_ptr(v_base_ptr + row * half_kv, half_kv, src_offset=rec_off + half_kv)

        t0 = time.perf_counter()
        if len(extents) <= 2 or cfg.io_workers <= 1:
            for ext in extents:
                _read_kv_extent_into_host(ext)
        else:
            futs = [self._store._executor.submit(_read_kv_extent_into_host, ext) for ext in extents]
            for fut in futs:
                fut.result()
        self._record_io(len(extents), n * kv_stride, (time.perf_counter() - t0) * 1000.0)

        # Populate scale tensors from deduplicated 4 KiB-aligned .scl reads (or LRU).
        scl_records = self._gather_scl_records_raw(li, located)
        self._require_active_cipher()
        half_scl = cfg.scl_kv_half_bytes
        ks_base_ptr = ks_host.data_ptr()
        vs_base_ptr = vs_host.data_ptr()
        for out_idx, rec in enumerate(scl_records):
            ctypes.memmove(ks_base_ptr + out_idx * half_scl, rec, half_scl)
            ctypes.memmove(vs_base_ptr + out_idx * half_scl, rec[half_scl : 2 * half_scl], half_scl)

        if is_cuda and target_device is not None:
            if h2d_stream is not None:
                with torch.cuda.stream(h2d_stream):
                    k_dev = k_host.to(device=target_device, non_blocking=use_pin)
                    v_dev = v_host.to(device=target_device, non_blocking=use_pin)
                    ks_dev = ks_host.to(device=target_device, non_blocking=use_pin)
                    vs_dev = vs_host.to(device=target_device, non_blocking=use_pin)
            else:
                k_dev = k_host.to(device=target_device, non_blocking=use_pin)
                v_dev = v_host.to(device=target_device, non_blocking=use_pin)
                ks_dev = ks_host.to(device=target_device, non_blocking=use_pin)
                vs_dev = vs_host.to(device=target_device, non_blocking=use_pin)
            return k_dev, v_dev, ks_dev, vs_dev

        if target_device is not None and target_device.type != "cpu":
            return (
                k_host.to(device=target_device),
                v_host.to(device=target_device),
                ks_host.to(device=target_device),
                vs_host.to(device=target_device),
            )
        return k_host, v_host, ks_host, vs_host

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for seg_fds in self._segments:
            seg_fds.close()
        self._segments.clear()

    def __enter__(self) -> "ReaderHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NVMeL4BlockStore:
    """Per-tenant / per-repo HMAC-SHA256 isolated Linux ``O_DIRECT`` NVMe L4 store."""

    def __init__(
        self,
        config: HKVCudaL4Config,
        root_dir: Optional[str] = None,
        session_cipher: Optional[L4SessionCipher] = None,
    ) -> None:
        self.config = config
        if config.encrypt_l4:
            if session_cipher is None:
                raise ValueError(
                    "HKVCudaL4Config.encrypt_l4=True requires a non-None L4SessionCipher."
                )
            if not isinstance(session_cipher, L4SessionCipher):
                raise TypeError(
                    f"session_cipher must be an L4SessionCipher, got {type(session_cipher).__name__}"
                )
            if session_cipher.is_shredded:
                raise L4ShreddedError(
                    "Cannot initialize NVMeL4BlockStore with a crypto-shredded L4SessionCipher."
                )
            session_cipher.retain()
            self._session_cipher: Optional[L4SessionCipher] = session_cipher
        else:
            if session_cipher is not None:
                raise ValueError(
                    "session_cipher provided while config.encrypt_l4=False; "
                    "set encrypt_l4=True to enable AES-256-GCM L4 encryption."
                )
            self._session_cipher = None

        self.root_dir = os.path.abspath(root_dir if root_dir is not None else config.nvme_root)
        self._tenants_dir = os.path.join(self.root_dir, "tenants")
        _mkdir_secure(self.root_dir, mode=config.dir_mode)
        _mkdir_secure(self._tenants_dir, mode=config.dir_mode)

        self._bounce_pool = AlignedBouncePool(
            default_size=config.kv_block_bytes,
            max_pooled_per_bucket=max(32, config.io_workers * 2),
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.io_workers,
            thread_name_prefix="hkv-nvme-io",
        )
        self._index_lru = _IndexLRUCache(max_bytes=config.idx_host_lru_bytes)
        self._closed = False

    @property
    def session_cipher(self) -> Optional[L4SessionCipher]:
        """Active per-session ``L4SessionCipher`` when ``config.encrypt_l4=True``, else ``None``."""
        return self._session_cipher

    @property
    def host_ram_index_bytes(self) -> int:
        """Exact permanent host RAM held in the optional ``.idx``/``.scl`` LRU (0 when disabled)."""
        return self._index_lru.current_bytes

    @property
    def bounce_pool_bytes(self) -> int:
        """Bytes currently pooled in reusable 4 KiB-aligned ``mmap`` bounce buffers."""
        return self._bounce_pool.pooled_bytes

    def partition_id_for(self, tenant_id: str, repo_id: str, commit_sha: str) -> str:
        return compute_partition_id(self.config.hmac_secret, tenant_id, repo_id, commit_sha)

    def _tenant_dir_for(self, tenant_id: str) -> str:
        bucket = compute_tenant_bucket(self.config.hmac_secret, tenant_id)
        return os.path.join(self._tenants_dir, bucket)

    def partition_dir_for(self, tenant_id: str, repo_id: str, commit_sha: str) -> str:
        pid = self.partition_id_for(tenant_id, repo_id, commit_sha)
        return os.path.join(self._tenant_dir_for(tenant_id), pid)

    def partition_exists(self, tenant_id: str, repo_id: str, commit_sha: str) -> bool:
        pdir = self.partition_dir_for(tenant_id, repo_id, commit_sha)
        return os.path.isfile(os.path.join(pdir, "manifest.json"))

    def begin_write(
        self,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
    ) -> WriterSession:
        """Start an exclusive ``WriterSession`` for a fresh root repo prefill."""
        if self._closed:
            raise RuntimeError("NVMeL4BlockStore is closed")
        tenant_dir = self._tenant_dir_for(tenant_id)
        _mkdir_secure(tenant_dir, mode=self.config.dir_mode)
        pid = self.partition_id_for(tenant_id, repo_id, commit_sha)
        pdir = os.path.join(tenant_dir, pid)
        return WriterSession(
            store=self,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            partition_id=pid,
            partition_dir=pdir,
            diff_plan=None,
        )

    def begin_diff_write(
        self,
        parent: Union[PartitionHandle, FileBlockManifest],
        modified_files: Sequence[Any],
        deleted_files: Sequence[str],
        new_commit_sha: str,
    ) -> Tuple[WriterSession, DiffCommitPlan]:
        """Start an exclusive child-delta ``WriterSession`` without mutating immutable parent files."""
        if self._closed:
            raise RuntimeError("NVMeL4BlockStore is closed")
        parent_manifest = parent.manifest if isinstance(parent, PartitionHandle) else parent
        verify_manifest(parent_manifest, self.config.hmac_secret)
        _verify_manifest_crypto(parent_manifest, self.config.encrypt_l4, self._session_cipher)

        plan = prepare_diff_commit(
            parent_manifest=parent_manifest,
            modified_files=modified_files,
            deleted_files=deleted_files,
            new_commit_sha=new_commit_sha,
            secret=self.config.hmac_secret,
            compaction_tombstone_threshold=self.config.compaction_tombstone_threshold,
        )
        tenant_dir = self._tenant_dir_for(parent_manifest.tenant_id)
        _mkdir_secure(tenant_dir, mode=self.config.dir_mode)
        child_dir = os.path.join(tenant_dir, plan.child_partition_id)
        session = WriterSession(
            store=self,
            tenant_id=parent_manifest.tenant_id,
            repo_id=parent_manifest.repo_id,
            commit_sha=new_commit_sha,
            partition_id=plan.child_partition_id,
            partition_dir=child_dir,
            diff_plan=plan,
        )
        return session, plan

    def open_reader(
        self,
        tenant_id: str,
        repo_id: str,
        commit_sha: str,
    ) -> ReaderHandle:
        """Open a sealed partition strictly ``O_RDONLY | O_DIRECT`` after fail-closed HMAC check."""
        if self._closed:
            raise RuntimeError("NVMeL4BlockStore is closed")
        pid = self.partition_id_for(tenant_id, repo_id, commit_sha)
        pdir = os.path.join(self._tenant_dir_for(tenant_id), pid)
        manifest_path = os.path.join(pdir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise PartitionTamperError(
                f"Partition manifest missing for tenant={tenant_id!r}, repo={repo_id!r}, commit={commit_sha!r}"
            )
        manifest = FileBlockManifest.load_and_verify(
            manifest_path,
            secret=self.config.hmac_secret,
            expected_tenant_id=tenant_id,
            expected_repo_id=repo_id,
            expected_commit_sha=commit_sha,
        )
        return ReaderHandle(
            store=self,
            tenant_id=tenant_id,
            repo_id=repo_id,
            commit_sha=commit_sha,
            partition_id=pid,
            partition_dir=pdir,
            manifest=manifest,
        )

    def open_reader_from_handle(self, handle: PartitionHandle) -> ReaderHandle:
        """Convenience wrapper verifying & opening ``handle`` strictly ``O_RDONLY | O_DIRECT``."""
        return self.open_reader(handle.tenant_id, handle.repo_id, handle.commit_sha)

    def invalidate_partition(self, tenant_id: str, repo_id: str, commit_sha: str) -> bool:
        """Evict LRU entries and remove a sealed partition cleanly from NVMe."""
        pid = self.partition_id_for(tenant_id, repo_id, commit_sha)
        self._index_lru.evict_partition(pid)
        tenant_dir = self._tenant_dir_for(tenant_id)
        pdir = os.path.join(tenant_dir, pid)
        if not os.path.exists(pdir):
            return False
        shutil.rmtree(pdir)
        try:
            if os.path.isdir(tenant_dir) and not os.listdir(tenant_dir):
                os.rmdir(tenant_dir)
        except OSError:
            pass
        return True

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Evict all LRU entries and unlink every partition belonging to ``tenant_id``."""
        tenant_dir = self._tenant_dir_for(tenant_id)
        if not os.path.isdir(tenant_dir):
            return 0
        pids = [
            entry
            for entry in os.listdir(tenant_dir)
            if os.path.isdir(os.path.join(tenant_dir, entry))
        ]
        self._index_lru.evict_partitions(pids)
        shutil.rmtree(tenant_dir)
        return len(pids)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        self._index_lru.clear()
        self._bounce_pool.close()
        if self._session_cipher is not None:
            sc = self._session_cipher
            self._session_cipher = None
            sc.release()

    def __enter__(self) -> "NVMeL4BlockStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
