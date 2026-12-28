# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Portions derived from HorizonKV v0.3.0 L4 Authenticated Encryption & Instant
# Crypto-Shredding (`horizonkv/crypto.py`):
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

"""Per-session AES-256-GCM AEAD encryption & instant crypto-shredding for HKV-CUDA-L4.

Integrates HorizonKV v0.3.0 (Ash Hart, MIT) L4 authenticated encryption into
HKV-CUDA-L4's 4 KiB-aligned ``O_DIRECT`` NVMe split-file store with zero ``O_DIRECT``
bloat:

  1. **Dual hardware backend (zero custom crypto primitives, zero pip requirement):**
     Prefers ``cryptography.hazmat.primitives.ciphers.aead.AESGCM`` when installed
     and otherwise calls OpenSSL ``libcrypto`` ``EVP_aes_256_gcm`` directly via
     ``ctypes`` (AES-NI / ARMv8 Crypto hardware acceleration). Fails closed with
     ``L4CryptoUnavailableError`` if neither backend is present.
  2. **Zero ``O_DIRECT`` bloat split-tag layout (~0.49% overhead on ``.kv``):**
     Encrypted ``L{li}.{kv,idx,scl,sbox}`` records keep exact plaintext byte lengths
     (preserving 4,096 B ``O_DIRECT`` alignment on ``.kv``), while companion
     ``L{li}.{kv,idx,scl,sbox}.tag`` files store 20 B headers per record:
     ``[4-byte big-endian uint32 write_epoch | 16-byte GCM tag]``.
  3. **All 5 tamper defenses (fail-closed ``L4IntegrityError(PartitionTamperError)``):**
     Subkeys are derived per ``(partition_id, layer_idx, kind)`` via RFC 5869
     HKDF-SHA256 from ``(master_key, 16-byte session_salt)``. Every record uses a
     strictly unique 96-bit nonce ``struct.pack(">IQ", write_epoch, record_idx)``
     and AAD binding ``(partition_id, session_salt, layer_idx, kind, record_idx,
     write_epoch)`` — rejecting any bit-flip, truncation, cross-record swap,
     cross-layer swap, cross-kind swap, cross-partition swap, or wrong key.
  4. **Instant crypto-shredding (``< 1 us``):**
     ``L4SessionCipher`` is reference-counted (``retain()`` / ``release()``) and
     exposes ``shred()`` which immediately zeroes ``_master_key`` and every derived
     subkey ``bytearray`` via ``ctypes.memset``. All subsequent operations fail
     closed with ``L4ShreddedError``.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.util
import hashlib
import hmac
import os
import re
import struct
import sys
import threading
from typing import Any, Dict, Optional, Tuple, Union

from .diff_manifest import PartitionTamperError

L4_ENCRYPTION_SCHEME: str = "aes-256-gcm-v1"
L4_TAG_RECORD_BYTES: int = 20  # 4-byte uint32 write_epoch + 16-byte GCM auth tag
L4_KEY_BYTES: int = 32         # 256-bit AES key
L4_SALT_BYTES: int = 16        # 128-bit per-session random salt
L4_NONCE_BYTES: int = 12       # 96-bit GCM nonce
L4_GCM_TAG_BYTES: int = 16     # 128-bit GCM authentication tag
L4_BLOB_MAGIC: bytes = b"HKVE1\x00\x00\x00"
CRYPTO_METADATA_KEY: str = "__hkv_crypto__"

_KEY_CHECK_PARTITION: str = "__keycheck__"
_KEY_CHECK_NONCE: bytes = b"\xff" * L4_NONCE_BYTES
_KEY_CHECK_AAD: bytes = b"hkv-cuda-l4-v1|key-check"
_B64_STRICT_RE = re.compile(r"^[A-Za-z0-9+/_-]+={0,2}$")

# OpenSSL EVP GCM control codes (stable across OpenSSL 1.1 / 3.x / 4.x)
_EVP_CTRL_GCM_SET_IVLEN: int = 0x9
_EVP_CTRL_GCM_GET_TAG: int = 0x10
_EVP_CTRL_GCM_SET_TAG: int = 0x11
_EVP_MAX_CHUNK: int = 1 << 30  # 1 GiB safe signed-int chunk size


class L4CryptoUnavailableError(ImportError):
    """Raised fail-closed when neither ``cryptography`` nor OpenSSL ``libcrypto`` is available."""


class L4IntegrityError(PartitionTamperError):
    """Raised fail-closed on GCM authentication failure, tampering, swapping, or wrong key.

    Subclasses ``PartitionTamperError`` so existing tamper handlers automatically
    catch AES-256-GCM integrity failures.
    """


class L4ShreddedError(RuntimeError):
    """Raised fail-closed when attempting to use an ``L4SessionCipher`` after crypto-shredding."""


def _zero_bytearray(buf: bytearray) -> None:
    """Best-effort in-place zeroization of a mutable ``bytearray`` via ``ctypes.memset``."""
    n = len(buf)
    if n == 0:
        return
    try:
        raw = (ctypes.c_char * n).from_buffer(buf)
        ctypes.memset(ctypes.addressof(raw), 0, n)
    except Exception:
        for i in range(n):
            buf[i] = 0


def _hkdf_sha256(
    ikm: Union[bytes, bytearray],
    salt: bytes,
    info: bytes,
    length: int = L4_KEY_BYTES,
) -> bytearray:
    """RFC 5869 HKDF-SHA256 using stdlib ``hmac``/``hashlib`` (returns zeroizable ``bytearray``)."""
    if length <= 0 or length > 255 * 32:
        raise ValueError(f"Invalid HKDF-SHA256 output length: {length}")
    prk = bytearray(hmac.new(salt, ikm, hashlib.sha256).digest())
    okm = bytearray()
    try:
        t = b""
        counter = 1
        while len(okm) < length:
            t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
            okm.extend(t)
            counter += 1
        return bytearray(okm[:length])
    finally:
        _zero_bytearray(okm)
        _zero_bytearray(prk)


def _strict_b64decode(s: str) -> bytes:
    """Decode standard or urlsafe base64 strictly (rejects non-base64 garbage characters)."""
    if not s or not _B64_STRICT_RE.match(s):
        raise ValueError("Invalid base64 characters in L4 encryption key.")
    norm = s.replace("-", "+").replace("_", "/")
    pad = (-len(norm)) % 4
    if pad == 3:
        raise ValueError("Invalid base64 length in L4 encryption key.")
    return base64.b64decode(norm + ("=" * pad), validate=True)


def generate_l4_key() -> bytearray:
    """Generate a cryptographically secure 256-bit (32-byte) L4 master key in a zeroizable bytearray."""
    return bytearray(os.urandom(L4_KEY_BYTES))


def normalize_l4_key(key: Union[bytes, bytearray, memoryview, str]) -> bytearray:
    """Validate and normalize a 32-byte L4 master key (raw bytes, 64-char hex, or strict base64)."""
    if isinstance(key, str):
        s = key.strip()
        if s.startswith("hex:"):
            try:
                raw = bytes.fromhex(s[4:])
            except ValueError as exc:
                raise ValueError("Invalid hex L4 encryption key.") from exc
        elif s.startswith("base64:") or s.startswith("b64:"):
            raw = _strict_b64decode(s.split(":", 1)[1])
        elif len(s) == 64:
            try:
                raw = bytes.fromhex(s)
            except ValueError:
                raw = _strict_b64decode(s)
        else:
            try:
                raw = _strict_b64decode(s)
            except Exception as exc:
                raise ValueError(
                    "Invalid L4 encryption key string: expected 32 raw bytes, 64 hex chars, "
                    "`hex:<64hex>`, or `base64:<b64>`."
                ) from exc
    elif isinstance(key, (bytearray, memoryview)):
        raw_ba = bytearray(key)
        if len(raw_ba) != L4_KEY_BYTES:
            _zero_bytearray(raw_ba)
            raise ValueError(
                f"AES-256-GCM requires an exact {L4_KEY_BYTES}-byte (256-bit) key, got {len(raw_ba)} bytes."
            )
        return raw_ba
    elif isinstance(key, bytes):
        raw = key
    else:
        raise TypeError(
            f"Expected bytes, bytearray, memoryview, or str for master_key, got {type(key).__name__}"
        )

    if len(raw) != L4_KEY_BYTES:
        raise ValueError(
            f"AES-256-GCM requires an exact {L4_KEY_BYTES}-byte (256-bit) key, got {len(raw)} bytes."
        )
    return bytearray(raw)


def key_from_env(var_name: str = "HKV_L4_KEY") -> bytearray:
    """Load and validate a 256-bit L4 key from an environment variable (hex or base64)."""
    val = os.environ.get(var_name, "").strip()
    if not val:
        raise ValueError(f"Environment variable {var_name!r} is not set or empty.")
    return normalize_l4_key(val)


# ---------------------------------------------------------------------------
# Dual Hardware AES-256-GCM Backend (cryptography -> OpenSSL libcrypto ctypes)
# ---------------------------------------------------------------------------


class _OpenSSLInvalidTag(Exception):
    """Internal tag-mismatch sentinel raised by the OpenSSL EVP ctypes backend."""


_OPENSSL_LIB_LOCK = threading.Lock()
_OPENSSL_LIB_CACHED: Optional[Any] = None
_OPENSSL_LIB_LOADED: bool = False


def _candidate_libcrypto_paths() -> Tuple[str, ...]:
    candidates = []
    if sys.platform == "darwin":
        # Prefer Homebrew / MacPorts OpenSSL over Apple's deprecated system stub.
        candidates.extend(
            [
                "/opt/homebrew/lib/libcrypto.dylib",
                "/opt/homebrew/lib/libcrypto.3.dylib",
                "/opt/homebrew/lib/libcrypto.4.dylib",
                "/usr/local/lib/libcrypto.dylib",
                "/usr/local/lib/libcrypto.3.dylib",
            ]
        )
    else:
        candidates.extend(
            [
                "libcrypto.so.3",
                "libcrypto.so.1.1",
                "libcrypto.so",
                "/usr/lib/x86_64-linux-gnu/libcrypto.so.3",
                "/usr/lib/aarch64-linux-gnu/libcrypto.so.3",
                "/usr/lib64/libcrypto.so.3",
                "/lib/x86_64-linux-gnu/libcrypto.so.3",
            ]
        )
    found = ctypes.util.find_library("crypto")
    if found and found not in candidates:
        # Avoid macOS /usr/lib/libcrypto.dylib stub if Homebrew wasn't found unless no choice.
        candidates.append(found)
    return tuple(candidates)


def _configure_libcrypto(lib: Any) -> Any:
    lib.EVP_aes_256_gcm.argtypes = []
    lib.EVP_aes_256_gcm.restype = ctypes.c_void_p

    lib.EVP_CIPHER_CTX_new.argtypes = []
    lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p

    lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
    lib.EVP_CIPHER_CTX_free.restype = None

    lib.EVP_CIPHER_CTX_ctrl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.EVP_CIPHER_CTX_ctrl.restype = ctypes.c_int

    lib.EVP_EncryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.EVP_EncryptInit_ex.restype = ctypes.c_int

    lib.EVP_EncryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.EVP_EncryptUpdate.restype = ctypes.c_int

    lib.EVP_EncryptFinal_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.EVP_EncryptFinal_ex.restype = ctypes.c_int

    lib.EVP_DecryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.EVP_DecryptInit_ex.restype = ctypes.c_int

    lib.EVP_DecryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.EVP_DecryptUpdate.restype = ctypes.c_int

    lib.EVP_DecryptFinal_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.EVP_DecryptFinal_ex.restype = ctypes.c_int

    # Verify the EVP_aes_256_gcm() cipher handle resolves cleanly.
    cipher_ptr = lib.EVP_aes_256_gcm()
    if not cipher_ptr:
        raise OSError("EVP_aes_256_gcm() returned NULL")
    return lib


def _load_openssl_libcrypto() -> Optional[Any]:
    global _OPENSSL_LIB_CACHED, _OPENSSL_LIB_LOADED
    with _OPENSSL_LIB_LOCK:
        if _OPENSSL_LIB_LOADED:
            return _OPENSSL_LIB_CACHED
        _OPENSSL_LIB_LOADED = True
        for path in _candidate_libcrypto_paths():
            if os.path.isabs(path) and not os.path.exists(path):
                continue
            try:
                lib = ctypes.CDLL(path)
                _OPENSSL_LIB_CACHED = _configure_libcrypto(lib)
                return _OPENSSL_LIB_CACHED
            except Exception:
                continue
        return None


class _OpenSSLAESGCM:
    """Thread-safe hardware AES-256-GCM AEAD wrapper over OpenSSL ``libcrypto`` EVP API."""

    def __init__(self, key: Union[bytes, bytearray, memoryview]) -> None:
        lib = _load_openssl_libcrypto()
        if lib is None:
            raise L4CryptoUnavailableError("OpenSSL libcrypto is unavailable.")
        key_ba = bytearray(key)
        if len(key_ba) != L4_KEY_BYTES:
            _zero_bytearray(key_ba)
            raise ValueError(f"AES-256-GCM requires a 32-byte key, got {len(key_ba)} bytes.")
        self._lib = lib
        self._cipher = lib.EVP_aes_256_gcm()
        self._key = key_ba
        self._shredded = False

    def shred(self) -> None:
        self._shredded = True
        _zero_bytearray(self._key)

    def _key_cptr(self) -> Any:
        if self._shredded:
            raise L4ShreddedError("AES-256-GCM subkey has been crypto-shredded.")
        return (ctypes.c_ubyte * L4_KEY_BYTES).from_buffer(self._key)

    def encrypt(
        self,
        nonce: Union[bytes, bytearray, memoryview],
        data: Union[bytes, bytearray, memoryview],
        associated_data: Optional[Union[bytes, bytearray, memoryview]],
    ) -> bytes:
        nonce_b = bytes(nonce)
        if not (1 <= len(nonce_b) <= 128):
            raise ValueError(f"Invalid GCM nonce length: {len(nonce_b)}")
        pt_b = data if isinstance(data, bytes) else bytes(data)
        aad_b = (
            b""
            if associated_data is None
            else (associated_data if isinstance(associated_data, bytes) else bytes(associated_data))
        )
        key_buf = self._key_cptr()
        lib = self._lib

        ctx = lib.EVP_CIPHER_CTX_new()
        if not ctx:
            raise RuntimeError("OpenSSL EVP_CIPHER_CTX_new() returned NULL")
        try:
            if lib.EVP_EncryptInit_ex(ctx, self._cipher, None, None, None) != 1:
                raise RuntimeError("OpenSSL EVP_EncryptInit_ex(cipher) failed")
            if lib.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, len(nonce_b), None) != 1:
                raise RuntimeError("OpenSSL EVP_CTRL_GCM_SET_IVLEN failed")
            if lib.EVP_EncryptInit_ex(ctx, None, None, key_buf, nonce_b) != 1:
                raise RuntimeError("OpenSSL EVP_EncryptInit_ex(key, iv) failed")

            outlen = ctypes.c_int(0)
            if aad_b:
                pos = 0
                aad_len = len(aad_b)
                while pos < aad_len:
                    chunk = aad_b[pos : pos + _EVP_MAX_CHUNK]
                    if lib.EVP_EncryptUpdate(ctx, None, ctypes.byref(outlen), chunk, len(chunk)) != 1:
                        raise RuntimeError("OpenSSL EVP_EncryptUpdate(AAD) failed")
                    pos += len(chunk)

            pt_len = len(pt_b)
            ct_buf = ctypes.create_string_buffer(pt_len + 16)
            total_out = 0
            if pt_len > 0:
                pos = 0
                base_addr = ctypes.addressof(ct_buf)
                while pos < pt_len:
                    chunk = pt_b[pos : pos + _EVP_MAX_CHUNK]
                    outlen.value = 0
                    if (
                        lib.EVP_EncryptUpdate(
                            ctx, ctypes.c_void_p(base_addr + total_out), ctypes.byref(outlen), chunk, len(chunk)
                        )
                        != 1
                    ):
                        raise RuntimeError("OpenSSL EVP_EncryptUpdate(data) failed")
                    total_out += int(outlen.value)
                    pos += len(chunk)

            final_len = ctypes.c_int(0)
            final_ptr = ctypes.c_void_p(ctypes.addressof(ct_buf) + total_out)
            if lib.EVP_EncryptFinal_ex(ctx, final_ptr, ctypes.byref(final_len)) != 1:
                raise RuntimeError("OpenSSL EVP_EncryptFinal_ex() failed")
            total_out += int(final_len.value)
            if total_out != pt_len:
                raise RuntimeError(f"OpenSSL GCM ciphertext length mismatch: {total_out} != {pt_len}")

            tag_buf = ctypes.create_string_buffer(L4_GCM_TAG_BYTES)
            if lib.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_GET_TAG, L4_GCM_TAG_BYTES, tag_buf) != 1:
                raise RuntimeError("OpenSSL EVP_CTRL_GCM_GET_TAG failed")

            return ct_buf.raw[:pt_len] + tag_buf.raw
        finally:
            lib.EVP_CIPHER_CTX_free(ctx)

    def decrypt(
        self,
        nonce: Union[bytes, bytearray, memoryview],
        data: Union[bytes, bytearray, memoryview],
        associated_data: Optional[Union[bytes, bytearray, memoryview]],
    ) -> bytes:
        nonce_b = bytes(nonce)
        if not (1 <= len(nonce_b) <= 128):
            raise _OpenSSLInvalidTag(f"Invalid GCM nonce length: {len(nonce_b)}")
        raw_b = data if isinstance(data, bytes) else bytes(data)
        if len(raw_b) < L4_GCM_TAG_BYTES:
            raise _OpenSSLInvalidTag("Ciphertext shorter than 16-byte GCM authentication tag.")
        ct_len = len(raw_b) - L4_GCM_TAG_BYTES
        ct_b = raw_b[:ct_len]
        tag_b = raw_b[ct_len:]
        aad_b = (
            b""
            if associated_data is None
            else (associated_data if isinstance(associated_data, bytes) else bytes(associated_data))
        )
        key_buf = self._key_cptr()
        lib = self._lib

        ctx = lib.EVP_CIPHER_CTX_new()
        if not ctx:
            raise RuntimeError("OpenSSL EVP_CIPHER_CTX_new() returned NULL")
        pt_buf = ctypes.create_string_buffer(ct_len + 16)
        try:
            if lib.EVP_DecryptInit_ex(ctx, self._cipher, None, None, None) != 1:
                raise RuntimeError("OpenSSL EVP_DecryptInit_ex(cipher) failed")
            if lib.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, len(nonce_b), None) != 1:
                raise RuntimeError("OpenSSL EVP_CTRL_GCM_SET_IVLEN failed")
            if lib.EVP_DecryptInit_ex(ctx, None, None, key_buf, nonce_b) != 1:
                raise RuntimeError("OpenSSL EVP_DecryptInit_ex(key, iv) failed")

            outlen = ctypes.c_int(0)
            if aad_b:
                pos = 0
                aad_len = len(aad_b)
                while pos < aad_len:
                    chunk = aad_b[pos : pos + _EVP_MAX_CHUNK]
                    if lib.EVP_DecryptUpdate(ctx, None, ctypes.byref(outlen), chunk, len(chunk)) != 1:
                        raise RuntimeError("OpenSSL EVP_DecryptUpdate(AAD) failed")
                    pos += len(chunk)

            total_out = 0
            if ct_len > 0:
                pos = 0
                base_addr = ctypes.addressof(pt_buf)
                while pos < ct_len:
                    chunk = ct_b[pos : pos + _EVP_MAX_CHUNK]
                    outlen.value = 0
                    if (
                        lib.EVP_DecryptUpdate(
                            ctx, ctypes.c_void_p(base_addr + total_out), ctypes.byref(outlen), chunk, len(chunk)
                        )
                        != 1
                    ):
                        ctypes.memset(pt_buf, 0, len(pt_buf))
                        raise _OpenSSLInvalidTag("OpenSSL EVP_DecryptUpdate(data) failed")
                    total_out += int(outlen.value)
                    pos += len(chunk)

            # Set expected 16-byte GCM tag BEFORE EVP_DecryptFinal_ex (fail-closed verification).
            tag_buf = ctypes.create_string_buffer(tag_b, L4_GCM_TAG_BYTES)
            if lib.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_TAG, L4_GCM_TAG_BYTES, tag_buf) != 1:
                ctypes.memset(pt_buf, 0, len(pt_buf))
                raise _OpenSSLInvalidTag("OpenSSL EVP_CTRL_GCM_SET_TAG failed")

            final_len = ctypes.c_int(0)
            final_ptr = ctypes.c_void_p(ctypes.addressof(pt_buf) + total_out)
            ret = lib.EVP_DecryptFinal_ex(ctx, final_ptr, ctypes.byref(final_len))
            if ret != 1:
                # Never leak unauthenticated plaintext on tag failure.
                ctypes.memset(pt_buf, 0, len(pt_buf))
                raise _OpenSSLInvalidTag("OpenSSL AES-256-GCM authentication tag mismatch.")
            total_out += int(final_len.value)
            if total_out != ct_len:
                ctypes.memset(pt_buf, 0, len(pt_buf))
                raise _OpenSSLInvalidTag(f"OpenSSL GCM plaintext length mismatch: {total_out} != {ct_len}")
            return pt_buf.raw[:ct_len]
        finally:
            lib.EVP_CIPHER_CTX_free(ctx)


def _resolve_aead_backend() -> Tuple[Any, type, str]:
    """Return ``(AESGCMClass, InvalidTagClass, backend_name)`` or fail closed."""
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM, InvalidTag, "cryptography"
    except ImportError:
        pass

    lib = _load_openssl_libcrypto()
    if lib is not None:
        return _OpenSSLAESGCM, _OpenSSLInvalidTag, "openssl-ctypes"

    raise L4CryptoUnavailableError(
        "HKV-CUDA-L4 encryption requires either the `cryptography` package or OpenSSL `libcrypto` "
        "(hardware AES-NI / ARMv8 AES-256-GCM). Neither backend was found."
    )


def crypto_backend_name() -> str:
    """Return the active hardware AES-256-GCM backend name (``'cryptography'`` or ``'openssl-ctypes'``)."""
    _, _, name = _resolve_aead_backend()
    return name


# ---------------------------------------------------------------------------
# Per-Session Key Hierarchy, Split-Tag Record AEAD & Instant Crypto-Shredding
# ---------------------------------------------------------------------------


def _build_record_aad(
    session_salt: bytes,
    partition_id: str,
    layer_idx: int,
    kind: str,
    nonce: bytes,
) -> bytes:
    pid_b = partition_id.encode("utf-8")
    kind_b = kind.encode("ascii")
    return (
        b"hkv-cuda-l4-v1|rec|"
        + session_salt
        + b"|"
        + struct.pack(">I", len(pid_b))
        + pid_b
        + struct.pack(">i", int(layer_idx))
        + struct.pack(">I", len(kind_b))
        + kind_b
        + nonce
    )


def _build_blob_aad(
    session_salt: bytes,
    partition_id: str,
    kind: str,
) -> bytes:
    pid_b = partition_id.encode("utf-8")
    kind_b = kind.encode("ascii")
    return (
        b"hkv-cuda-l4-v1|blob|"
        + session_salt
        + b"|"
        + struct.pack(">I", len(pid_b))
        + pid_b
        + struct.pack(">I", len(kind_b))
        + kind_b
    )


class L4SessionCipher:
    """Per-session AES-256-GCM key hierarchy with refcounted lifecycle & instant crypto-shredding.

    - Ephemeral mode (default when ``master_key=None``): generates a fresh 256-bit
      CSPRNG key in a mutable ``bytearray`` and random 16-byte ``session_salt``.
    - Persistent mode (``master_key`` supplied): normalizes caller's 256-bit key
      with a random (or explicitly restored) 16-byte ``session_salt`` so sealed
      NVMe partitions can be cold-resumed without ever writing the key to disk.
    """

    def __init__(
        self,
        master_key: Optional[Union[bytes, bytearray, memoryview, str]] = None,
        *,
        session_salt: Optional[bytes] = None,
        ephemeral: Optional[bool] = None,
    ) -> None:
        self._aesgcm_cls, self._invalid_tag_cls, self._backend_name = _resolve_aead_backend()
        if master_key is None:
            self._master_key = generate_l4_key()
            self.ephemeral = True if ephemeral is None else bool(ephemeral)
        else:
            self._master_key = normalize_l4_key(master_key)
            self.ephemeral = False if ephemeral is None else bool(ephemeral)

        if session_salt is None:
            self.session_salt: bytes = os.urandom(L4_SALT_BYTES)
        else:
            salt_b = bytes(session_salt)
            if len(salt_b) != L4_SALT_BYTES:
                _zero_bytearray(self._master_key)
                raise ValueError(f"session_salt must be {L4_SALT_BYTES} bytes, got {len(salt_b)}")
            self.session_salt = salt_b

        self._lock = threading.RLock()
        self._shredded: bool = False
        self._refcount: int = 1
        self._subkeys: Dict[Tuple[str, int, str], Tuple[bytearray, Any]] = {}
        self._key_check_hex: Optional[str] = None
        self._write_epochs: Dict[str, int] = {}

    def allocate_write_epoch(self, partition_id: str, *, min_epoch: int = 1) -> int:
        """Allocate a strictly monotonic uint32 ``write_epoch`` for ``partition_id``.

        Prevents AES-256-GCM ``(key, nonce)`` reuse across partition rewrites, retries,
        and reopened stores sharing the same ``session_salt`` (fixes Issue #12).
        """
        pid = str(partition_id)
        floor = int(min_epoch)
        if floor < 0:
            raise ValueError(f"min_epoch must be >= 0, got {floor}")
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("Cannot allocate write_epoch on a crypto-shredded L4SessionCipher.")
            prev = self._write_epochs.get(pid, 0)
            nxt = max(prev + 1, floor)
            if nxt >= (1 << 32):
                raise L4IntegrityError(
                    f"AES-256-GCM write_epoch exhausted for partition {pid!r}; rotate session_salt."
                )
            self._write_epochs[pid] = nxt
            return nxt

    @property
    def is_shredded(self) -> bool:
        return self._shredded

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def retain(self) -> "L4SessionCipher":
        """Increment reference count (fail-closed if already crypto-shredded)."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("Cannot retain a crypto-shredded L4SessionCipher.")
            self._refcount += 1
            return self

    def release(self) -> None:
        """Decrement reference count; crypto-shred immediately when refcount reaches 0."""
        with self._lock:
            if self._shredded:
                return
            self._refcount -= 1
            if self._refcount <= 0:
                self._shred_locked()

    def shred(self) -> None:
        """Immediately zeroize the master key and every derived subkey in RAM (``< 1 us``)."""
        with self._lock:
            self._shred_locked()

    def _shred_locked(self) -> None:
        if self._shredded:
            return
        self._shredded = True
        self._refcount = 0
        _zero_bytearray(self._master_key)
        for sub_buf, aead in self._subkeys.values():
            _zero_bytearray(sub_buf)
            shred_fn = getattr(aead, "shred", None)
            if callable(shred_fn):
                try:
                    shred_fn()
                except Exception:
                    pass
        self._subkeys.clear()
        self._key_check_hex = None

    def __del__(self) -> None:
        try:
            self.shred()
        except Exception:
            pass

    def _get_aead(self, partition_id: str, layer_idx: int, kind: str) -> Any:
        pid = str(partition_id)
        li = int(layer_idx)
        k = str(kind)
        key_id = (pid, li, k)
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            entry = self._subkeys.get(key_id)
            if entry is not None:
                return entry[1]
            pid_b = pid.encode("utf-8")
            kind_b = k.encode("ascii")
            info = (
                b"hkv-cuda-l4-v1|subkey|"
                + struct.pack(">I", len(pid_b))
                + pid_b
                + struct.pack(">i", li)
                + struct.pack(">I", len(kind_b))
                + kind_b
            )
            sub_buf = _hkdf_sha256(self._master_key, self.session_salt, info, length=L4_KEY_BYTES)
            aead = self._aesgcm_cls(bytes(sub_buf))
            self._subkeys[key_id] = (sub_buf, aead)
            return aead

    def spawn_resalted(self) -> "L4SessionCipher":
        """Create a new persistent cipher sharing this master key with a fresh 128-bit random salt."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self.ephemeral:
                raise ValueError(
                    "Refusing to persist an ephemeral-key L4SessionCipher without an explicit master_key."
                )
            return L4SessionCipher(master_key=self._master_key, ephemeral=False)

    def spawn_fork(self) -> "L4SessionCipher":
        """Create an independent cipher for a writable fork with a fresh random salt (zero nonce reuse)."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self.ephemeral:
                return L4SessionCipher(master_key=None, ephemeral=True)
            return L4SessionCipher(master_key=self._master_key, ephemeral=False)

    def key_check_token(self) -> str:
        """Compute a public hex authentication token verifying key + salt without exposing the key."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self._key_check_hex is None:
                aead = self._get_aead(_KEY_CHECK_PARTITION, -1, "keycheck")
                tag = aead.encrypt(_KEY_CHECK_NONCE, b"", _KEY_CHECK_AAD + b"|" + self.session_salt)
                self._key_check_hex = tag.hex()
            return self._key_check_hex

    def verify_key_check(self, token_hex: str) -> None:
        """Verify ``token_hex`` against this cipher's key + salt (fail-closed ``L4IntegrityError``)."""
        aead = self._get_aead(_KEY_CHECK_PARTITION, -1, "keycheck")
        if not isinstance(token_hex, str) or not token_hex:
            raise L4IntegrityError("Missing or non-string L4 key_check_hex token.")
        try:
            tag_bytes = bytes.fromhex(token_hex)
        except ValueError as exc:
            raise L4IntegrityError(f"Malformed hex in L4 key_check_hex: {exc}") from exc
        if len(tag_bytes) != L4_GCM_TAG_BYTES:
            raise L4IntegrityError(
                f"Invalid L4 key_check_hex length {len(tag_bytes)} (expected {L4_GCM_TAG_BYTES})."
            )
        try:
            pt = aead.decrypt(_KEY_CHECK_NONCE, tag_bytes, _KEY_CHECK_AAD + b"|" + self.session_salt)
        except self._invalid_tag_cls as exc:
            raise L4IntegrityError(
                "L4 session key verification failed (wrong encryption key, salt mismatch, or tampered manifest)."
            ) from exc
        if pt != b"":
            raise L4IntegrityError("Corrupt L4 key_check payload.")

    def make_metadata(self) -> Dict[str, Any]:
        """Return public JSON-serializable encryption metadata (salt + key check; NEVER the key)."""
        return {
            "encryption_scheme": L4_ENCRYPTION_SCHEME,
            "session_salt_hex": self.session_salt.hex(),
            "key_check_hex": self.key_check_token(),
            "tag_record_bytes": L4_TAG_RECORD_BYTES,
        }

    @classmethod
    def from_metadata(
        cls,
        enc_meta: Dict[str, Any],
        master_key: Union[bytes, bytearray, memoryview, str],
    ) -> "L4SessionCipher":
        """Reconstruct a session cipher from persisted manifest metadata and verify key fail-closed."""
        if not isinstance(enc_meta, dict):
            raise L4IntegrityError(
                f"Corrupt encryption metadata (expected dict, got {type(enc_meta).__name__})."
            )
        scheme = enc_meta.get("encryption_scheme", enc_meta.get("scheme"))
        if scheme != L4_ENCRYPTION_SCHEME:
            raise L4IntegrityError(
                f"Unsupported L4 encryption scheme: {scheme!r} (expected {L4_ENCRYPTION_SCHEME!r})."
            )
        trb = enc_meta.get("tag_record_bytes")
        if trb is not None and int(trb) != L4_TAG_RECORD_BYTES:
            raise L4IntegrityError(
                f"Unsupported L4 tag_record_bytes {trb!r} (expected {L4_TAG_RECORD_BYTES})."
            )
        try:
            salt = bytes.fromhex(str(enc_meta["session_salt_hex"]))
            kc_hex = str(enc_meta["key_check_hex"])
        except Exception as exc:
            raise L4IntegrityError(f"Corrupt encryption metadata in manifest: {exc}") from exc
        if len(salt) != L4_SALT_BYTES:
            raise L4IntegrityError(
                f"Corrupt L4 session_salt length {len(salt)} (expected {L4_SALT_BYTES})."
            )
        cipher = cls(master_key=master_key, session_salt=salt, ephemeral=False)
        try:
            cipher.verify_key_check(kc_hex)
        except Exception:
            cipher.shred()
            raise
        return cipher

    def encrypt_record(
        self,
        partition_id: str,
        layer_idx: int,
        kind: str,
        record_idx: int,
        plaintext: Union[bytes, bytearray, memoryview],
        write_epoch: int = 0,
    ) -> Tuple[bytes, bytes]:
        """Encrypt one fixed record; returns ``(ciphertext_same_len, tag_header_20b)``.

        ``tag_header_20b`` is ``struct.pack(">I", write_epoch) + gcm_tag_16b``.
        """
        ep = int(write_epoch)
        rec_i = int(record_idx)
        if ep < 0 or ep >= (1 << 32):
            raise ValueError(f"write_epoch must be uint32 in [0, 2^32), got {ep}")
        if rec_i < 0 or rec_i >= (1 << 64):
            raise ValueError(f"record_idx must be uint64 in [0, 2^64), got {rec_i}")

        aead = self._get_aead(partition_id, layer_idx, kind)
        pt_b = plaintext if isinstance(plaintext, bytes) else bytes(plaintext)
        nonce = struct.pack(">IQ", ep, rec_i)
        aad = _build_record_aad(self.session_salt, str(partition_id), int(layer_idx), str(kind), nonce)
        ct_and_tag = aead.encrypt(nonce, pt_b, aad)
        ct = ct_and_tag[:-L4_GCM_TAG_BYTES]
        tag = ct_and_tag[-L4_GCM_TAG_BYTES:]
        if len(ct) != len(pt_b) or len(tag) != L4_GCM_TAG_BYTES:
            raise RuntimeError("Unexpected AES-256-GCM output length.")
        tag_header = struct.pack(">I", ep) + tag
        return ct, tag_header

    def decrypt_record(
        self,
        partition_id: str,
        layer_idx: int,
        kind: str,
        record_idx: int,
        ciphertext: Union[bytes, bytearray, memoryview],
        tag_header_20b: Union[bytes, bytearray, memoryview],
        *,
        expected_len: Optional[int] = None,
    ) -> bytes:
        """Authenticate and decrypt one record fail-closed (raises ``L4IntegrityError`` on tamper)."""
        # Fail-closed shredded check FIRST before inspecting untrusted ciphertext/tag bytes.
        aead = self._get_aead(partition_id, layer_idx, kind)
        rec_i = int(record_idx)
        if rec_i < 0 or rec_i >= (1 << 64):
            raise L4IntegrityError(f"Invalid record_idx {rec_i} for layer {layer_idx} {kind!r}.")
        tag_hdr = tag_header_20b if isinstance(tag_header_20b, bytes) else bytes(tag_header_20b)
        if len(tag_hdr) != L4_TAG_RECORD_BYTES:
            raise L4IntegrityError(
                f"Invalid tag header length {len(tag_hdr)} (expected {L4_TAG_RECORD_BYTES}) "
                f"on partition {partition_id!r} layer {layer_idx} {kind!r} record {rec_i}."
            )
        ct_b = ciphertext if isinstance(ciphertext, bytes) else bytes(ciphertext)
        if expected_len is not None and len(ct_b) != int(expected_len):
            raise L4IntegrityError(
                f"Ciphertext length {len(ct_b)} != expected {int(expected_len)} "
                f"on partition {partition_id!r} layer {layer_idx} {kind!r} record {rec_i}."
            )
        (ep,) = struct.unpack_from(">I", tag_hdr, 0)
        tag = tag_hdr[4:L4_TAG_RECORD_BYTES]
        nonce = struct.pack(">IQ", ep, rec_i)
        aad = _build_record_aad(self.session_salt, str(partition_id), int(layer_idx), str(kind), nonce)
        try:
            pt = aead.decrypt(nonce, ct_b + tag, aad)
        except self._invalid_tag_cls as exc:
            raise L4IntegrityError(
                f"AES-256-GCM authentication failed on partition {partition_id!r} "
                f"layer {layer_idx} {kind!r} record {rec_i} "
                "(tampering, truncation, cross-record/layer/kind/partition swap, or wrong key)."
            ) from exc
        if len(pt) != len(ct_b):
            raise L4IntegrityError(
                f"Decrypted length mismatch ({len(pt)} != {len(ct_b)}) "
                f"on partition {partition_id!r} layer {layer_idx} {kind!r} record {rec_i}."
            )
        return pt

    def encrypt_records(
        self,
        partition_id: str,
        layer_idx: int,
        kind: str,
        start_record_idx: int,
        plain_bytes: Union[bytes, bytearray, memoryview],
        record_bytes: int,
        write_epoch: int = 0,
    ) -> Tuple[bytes, bytes]:
        """Batch-encrypt ``cnt`` contiguous fixed-size records; returns ``(ciphertext_bytes, tag_headers_bytes)``."""
        rec_sz = int(record_bytes)
        if rec_sz <= 0:
            raise ValueError(f"record_bytes must be > 0, got {rec_sz}")
        n_bytes = len(plain_bytes)
        if n_bytes == 0:
            # Still verify cipher is not shredded.
            self._get_aead(partition_id, layer_idx, kind)
            return b"", b""
        if n_bytes % rec_sz != 0:
            raise ValueError(f"plain_bytes length {n_bytes} is not a multiple of record_bytes {rec_sz}")
        start_i = int(start_record_idx)
        ep = int(write_epoch)
        if start_i < 0:
            raise ValueError(f"start_record_idx must be >= 0, got {start_i}")
        if ep < 0 or ep >= (1 << 32):
            raise ValueError(f"write_epoch must be uint32 in [0, 2^32), got {ep}")

        cnt = n_bytes // rec_sz
        if start_i + cnt > (1 << 64):
            raise ValueError("record_idx range exceeds uint64")

        aead = self._get_aead(partition_id, layer_idx, kind)
        pid = str(partition_id)
        li = int(layer_idx)
        k = str(kind)
        pid_b = pid.encode("utf-8")
        kind_b = k.encode("ascii")
        aad_prefix = (
            b"hkv-cuda-l4-v1|rec|"
            + self.session_salt
            + b"|"
            + struct.pack(">I", len(pid_b))
            + pid_b
            + struct.pack(">i", li)
            + struct.pack(">I", len(kind_b))
            + kind_b
        )
        ep_be = struct.pack(">I", ep)
        pack_nonce = struct.Struct(">IQ").pack

        ct_out = bytearray(n_bytes)
        tag_out = bytearray(cnt * L4_TAG_RECORD_BYTES)
        mv = memoryview(plain_bytes)
        try:
            for i in range(cnt):
                rec_id = start_i + i
                nonce = pack_nonce(ep, rec_id)
                pt_slice = bytes(mv[i * rec_sz : (i + 1) * rec_sz])
                ct_and_tag = aead.encrypt(nonce, pt_slice, aad_prefix + nonce)
                ct_out[i * rec_sz : (i + 1) * rec_sz] = ct_and_tag[:-L4_GCM_TAG_BYTES]
                t_off = i * L4_TAG_RECORD_BYTES
                tag_out[t_off : t_off + 4] = ep_be
                tag_out[t_off + 4 : t_off + L4_TAG_RECORD_BYTES] = ct_and_tag[-L4_GCM_TAG_BYTES:]
        finally:
            mv.release()
        return bytes(ct_out), bytes(tag_out)

    def decrypt_records(
        self,
        partition_id: str,
        layer_idx: int,
        kind: str,
        start_record_idx: int,
        cipher_bytes: Union[bytes, bytearray, memoryview],
        tag_headers_bytes: Union[bytes, bytearray, memoryview],
        record_bytes: int,
    ) -> bytes:
        """Batch-authenticate and decrypt ``cnt`` contiguous fixed-size records fail-closed."""
        aead = self._get_aead(partition_id, layer_idx, kind)
        rec_sz = int(record_bytes)
        if rec_sz <= 0:
            raise ValueError(f"record_bytes must be > 0, got {rec_sz}")
        c_len = len(cipher_bytes)
        t_len = len(tag_headers_bytes)
        if c_len == 0 and t_len == 0:
            return b""
        if c_len % rec_sz != 0:
            raise L4IntegrityError(
                f"Ciphertext buffer length {c_len} is not a multiple of record_bytes {rec_sz} "
                f"for partition {partition_id!r} layer {layer_idx} {kind!r}."
            )
        cnt = c_len // rec_sz
        if t_len != cnt * L4_TAG_RECORD_BYTES:
            raise L4IntegrityError(
                f"Tag header buffer length {t_len} != expected {cnt * L4_TAG_RECORD_BYTES} "
                f"for partition {partition_id!r} layer {layer_idx} {kind!r}."
            )
        start_i = int(start_record_idx)
        if start_i < 0 or start_i + cnt > (1 << 64):
            raise L4IntegrityError(f"Invalid start_record_idx {start_i} for count {cnt}.")

        pid = str(partition_id)
        li = int(layer_idx)
        k = str(kind)
        pid_b = pid.encode("utf-8")
        kind_b = k.encode("ascii")
        aad_prefix = (
            b"hkv-cuda-l4-v1|rec|"
            + self.session_salt
            + b"|"
            + struct.pack(">I", len(pid_b))
            + pid_b
            + struct.pack(">i", li)
            + struct.pack(">I", len(kind_b))
            + kind_b
        )
        unpack_epoch = struct.Struct(">I").unpack_from
        pack_nonce = struct.Struct(">IQ").pack
        invalid_tag = self._invalid_tag_cls

        pt_out = bytearray(c_len)
        c_mv = memoryview(cipher_bytes)
        t_mv = memoryview(tag_headers_bytes)
        try:
            for i in range(cnt):
                rec_id = start_i + i
                t_off = i * L4_TAG_RECORD_BYTES
                (ep,) = unpack_epoch(t_mv, t_off)
                nonce = pack_nonce(ep, rec_id)
                ct_plus_tag = bytes(c_mv[i * rec_sz : (i + 1) * rec_sz]) + bytes(
                    t_mv[t_off + 4 : t_off + L4_TAG_RECORD_BYTES]
                )
                try:
                    pt = aead.decrypt(nonce, ct_plus_tag, aad_prefix + nonce)
                except invalid_tag as exc:
                    _zero_bytearray(pt_out)
                    raise L4IntegrityError(
                        f"AES-256-GCM authentication failed on partition {pid!r} "
                        f"layer {li} {k!r} record {rec_id} "
                        "(tampering, truncation, swap, or wrong key)."
                    ) from exc
                if len(pt) != rec_sz:
                    _zero_bytearray(pt_out)
                    raise L4IntegrityError(
                        f"Decrypted record length mismatch on partition {pid!r} layer {li} {k!r} record {rec_id}."
                    )
                pt_out[i * rec_sz : (i + 1) * rec_sz] = pt
        finally:
            c_mv.release()
            t_mv.release()
        return bytes(pt_out)

    def encrypt_blob(
        self,
        partition_id: str,
        kind: str,
        plaintext: Union[bytes, bytearray, memoryview],
    ) -> bytes:
        """Encrypt a single persisted state blob (``hot_state.bin``, ``ssm_checkpoint.bin``).

        Wire format: ``L4_BLOB_MAGIC (8 B) || nonce (12 B CSPRNG) || ciphertext || gcm_tag (16 B)``.
        """
        aead = self._get_aead(partition_id, -1, f"blob:{kind}")
        nonce = os.urandom(L4_NONCE_BYTES)
        aad = _build_blob_aad(self.session_salt, str(partition_id), str(kind))
        pt_b = plaintext if isinstance(plaintext, bytes) else bytes(plaintext)
        ct_and_tag = aead.encrypt(nonce, pt_b, aad)
        return L4_BLOB_MAGIC + nonce + ct_and_tag

    def decrypt_blob(
        self,
        partition_id: str,
        kind: str,
        blob: Union[bytes, bytearray, memoryview],
    ) -> bytes:
        """Authenticate and decrypt a persisted state blob fail-closed (raises ``L4IntegrityError``)."""
        aead = self._get_aead(partition_id, -1, f"blob:{kind}")
        raw = blob if isinstance(blob, bytes) else bytes(blob)
        min_len = len(L4_BLOB_MAGIC) + L4_NONCE_BYTES + L4_GCM_TAG_BYTES
        if len(raw) < min_len or raw[: len(L4_BLOB_MAGIC)] != L4_BLOB_MAGIC:
            raise L4IntegrityError(
                f"Corrupt or unencrypted L4 state blob for partition {partition_id!r} kind {kind!r}."
            )
        n_start = len(L4_BLOB_MAGIC)
        nonce = raw[n_start : n_start + L4_NONCE_BYTES]
        ct_and_tag = raw[n_start + L4_NONCE_BYTES :]
        aad = _build_blob_aad(self.session_salt, str(partition_id), str(kind))
        try:
            return aead.decrypt(nonce, ct_and_tag, aad)
        except self._invalid_tag_cls as exc:
            raise L4IntegrityError(
                f"AES-256-GCM authentication failed on L4 state blob {kind!r} for partition {partition_id!r} "
                "(tampered, cross-partition/kind swap, or wrong key)."
            ) from exc
