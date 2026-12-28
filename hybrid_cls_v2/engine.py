# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Unified Hybrid CLS-v2 Engine: O(1) Constant-Memory Prefill, Session Materialization & Query.

Wires all 4 stages cleanly:
  - Stage 1: `AmbientSurprisalRouter` + `SiteTableExtractor` (O(L) 3-regime noise shedding + window-integral spans)
  - Stage 2: `NeocortexFastWeights` (>= 90% of B INT8/FP8 Delta W across 7 hybrid targets + FP32 router guard)
  - Stage 3: `HippocampusEpisodicStore` (<= 10% of B episodic store + once-per-session INT4/INT8 KV cache)
  - Stage 4: `WholeSymbolSpillBoundary` (>= 64 B whole-symbol Bloom + excess_dropped_bits + saturation fuse)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import CLSV2Config, LEGACY_INSECURE_DEFAULT_HMAC_KEY, _default_isolation_hmac_key
from .hippocampus import HippocampusEpisodicStore, PackedHippocampus, SessionKVCache
from .model_compat import infer_vocab_size, model_forward
from .neocortex import NeocortexFastWeights, PackedNeocortex, enforce_fp32_routers
from .router import AmbientSurprisalRouter
from .spill_boundary import SpillDecision

_SER_MAGIC = b"CLSV2REG"
_SER_VERSION = 2


def _hash_repo_id(repo_id: Optional[str]) -> bytes:
    raw = (repo_id or "").encode("utf-8")
    return hashlib.sha256(raw).digest()


def _canonical_repo_blob(repo_id: Optional[str]) -> bytes:
    return (repo_id or "").encode("utf-8")[:256]


def _canonical_config_blob(config: CLSV2Config) -> bytes:
    cfg_dict = {
        "budget_bytes": config.budget_bytes,
        "hippocampus_max_fraction": config.hippocampus_max_fraction,
        "tau_noise_bpb": config.tau_noise_bpb,
        "bloom_bytes": config.bloom_bytes,
        "bloom_saturation_threshold": config.bloom_saturation_threshold,
        "lora_targets": list(config.lora_targets),
        "fp32_router_guard": config.fp32_router_guard,
        "ttt_steps": config.ttt_steps,
        "window_span_bytes": config.window_span_bytes,
        "session_cache_kv": config.session_cache_kv,
        "kv_quant_bits": config.kv_quant_bits,
        "max_hippocampus_tokens": config.max_hippocampus_tokens,
        "max_episodic_spans": config.max_episodic_spans,
        "bloom_num_hashes": config.bloom_num_hashes,
        "excess_bits_spill_threshold": config.excess_bits_spill_threshold,
        "noise_dominant_threshold": config.noise_dominant_threshold,
        "salience_mode": config.salience_mode,
    }
    return json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_meta_blob(meta: Dict[str, Any]) -> bytes:
    return json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_isolation_tag(
    repo_id_hash: bytes,
    repo_blob: bytes,
    cfg_blob: bytes,
    meta_blob: bytes,
    neocortex_blob: bytes,
    hippocampus_blob: bytes,
    hmac_key: bytes,
    *,
    version: int = _SER_VERSION,
) -> bytes:
    """Compute HMAC-SHA256 over the full header (magic, version, repo_id_hash, all 5 lengths) and all 5 blobs (Issue #14 fix)."""
    mac = hmac.new(hmac_key, digestmod=hashlib.sha256)
    mac.update(_SER_MAGIC)
    mac.update(struct.pack("<I", int(version)))
    mac.update(repo_id_hash)
    mac.update(
        struct.pack(
            "<IIIII",
            len(repo_blob),
            len(cfg_blob),
            len(meta_blob),
            len(neocortex_blob),
            len(hippocampus_blob),
        )
    )
    mac.update(repo_blob)
    mac.update(cfg_blob)
    mac.update(meta_blob)
    mac.update(neocortex_blob)
    mac.update(hippocampus_blob)
    return mac.digest()


def measure_physical_tensor_bytes(obj: Any) -> int:
    """Recursively measure deduplicated physical `untyped_storage().nbytes()` of all tensors in `obj`."""
    seen_objs: set[int] = set()
    seen_storages: set[Tuple[int, int]] = set()
    total = 0

    def _walk(x: Any) -> None:
        nonlocal total
        oid = id(x)
        if oid in seen_objs:
            return
        seen_objs.add(oid)

        if isinstance(x, torch.Tensor):
            st = x.untyped_storage()
            key = (st.data_ptr(), int(st.nbytes()))
            if key not in seen_storages:
                seen_storages.add(key)
                total += int(st.nbytes())
            return
        if isinstance(x, dict):
            for k, v in x.items():
                _walk(k)
                _walk(v)
            return
        if isinstance(x, (list, tuple, set)):
            for item in x:
                _walk(item)
            return
        if hasattr(x, "__dict__"):
            for v in vars(x).values():
                _walk(v)

    _walk(obj)
    return total


@dataclass
class CLSV2Register:
    """Strictly O(1) cold register representing a prefilled repository / context window.

    Holds ONLY fixed-budget detached tensors (Neocortex >= 90% of B, Hippocampus + SpillBoundary <= 10% of B),
    O(1) scalar telemetry, and cryptographic per-repo HMAC isolation tags.
    NEVER holds O(L) tokens, source text, surprisal profiles, or autograd graphs.
    """

    config: CLSV2Config
    neocortex: PackedNeocortex
    hippocampus: PackedHippocampus
    repo_id: Optional[str]
    repo_id_hash: bytes
    isolation_tag: bytes
    meta: Dict[str, float] = field(default_factory=dict)

    def neocortex_bytes(self) -> int:
        return self.neocortex.exact_bytes()

    def hippocampus_bytes(self) -> int:
        """Exact physical bytes of Hippocampus tokens + metadata + WholeSymbolSpillBoundary."""
        return self.hippocampus.exact_bytes()

    def exact_bytes(self) -> int:
        """Exact deduplicated physical storage bytes across the entire register (strictly <= B)."""
        return self.neocortex_bytes() + self.hippocampus_bytes()

    def spill_summary(
        self, query_symbols: Optional[Sequence[str]] = None
    ) -> SpillDecision:
        """Evaluate Stage-4 WholeSymbolSpillBoundary against optional query symbols."""
        return self.hippocampus.spill_boundary.evaluate(query_symbols=query_symbols)

    def hippocampus_token_ids(self) -> torch.Tensor:
        """Return active bounded Hippocampus token IDs (strictly <= token_capacity)."""
        return self.hippocampus.active_tokens()

    def contains_text_span(self, needle: str, tokenizer: Any = None) -> bool:
        """Check whether `needle` is retained inside the bounded O(1) Hippocampus token buffer."""
        if not needle:
            return False
        toks = self.hippocampus_token_ids().tolist()
        if not toks:
            return False
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            decoded = tokenizer.decode(toks)
            return needle in decoded
        # Byte-level decoding when vocab_byte_width == 1 or all tokens < 256
        if self.hippocampus.vocab_byte_width == 1 or max(toks) < 256:
            decoded = bytes(t & 0xFF for t in toks).decode("utf-8", errors="ignore")
            return needle in decoded
        return False

    def verify_isolation(
        self,
        expected_repo_id: Optional[str],
        hmac_key: Optional[bytes] = None,
    ) -> bool:
        """Verify strict per-repo HMAC-SHA256 isolation tag and repo identity over all register blobs."""
        key = hmac_key if hmac_key is not None else self.config.isolation_hmac_key
        exp_hash = _hash_repo_id(expected_repo_id)
        if not hmac.compare_digest(self.repo_id_hash, exp_hash):
            return False
        if (self.repo_id or "") != (expected_repo_id or ""):
            return False
        repo_blob = _canonical_repo_blob(self.repo_id)
        cfg_blob = _canonical_config_blob(self.config)
        meta_blob = _canonical_meta_blob(self.meta)
        neo_blob = self.neocortex.to_bytes()
        hip_blob = self.hippocampus.to_bytes()
        expected_tag = _compute_isolation_tag(
            exp_hash, repo_blob, cfg_blob, meta_blob, neo_blob, hip_blob, key
        )
        return hmac.compare_digest(self.isolation_tag, expected_tag)

    def serialize(self, hmac_key: Optional[bytes] = None) -> bytes:
        """Serialize register with strict per-repo HMAC-SHA256 authentication tag over all blobs & lengths."""
        key = hmac_key if hmac_key is not None else self.config.isolation_hmac_key
        cfg_blob = _canonical_config_blob(self.config)
        meta_blob = _canonical_meta_blob(self.meta)
        repo_blob = _canonical_repo_blob(self.repo_id)
        neo_blob = self.neocortex.to_bytes()
        hip_blob = self.hippocampus.to_bytes()

        tag = _compute_isolation_tag(
            self.repo_id_hash, repo_blob, cfg_blob, meta_blob, neo_blob, hip_blob, key
        )
        header = struct.pack(
            "<8sI32s32sIIIII",
            _SER_MAGIC,
            _SER_VERSION,
            self.repo_id_hash,
            tag,
            len(repo_blob),
            len(cfg_blob),
            len(meta_blob),
            len(neo_blob),
            len(hip_blob),
        )
        return header + repo_blob + cfg_blob + meta_blob + neo_blob + hip_blob

    @classmethod
    def deserialize(
        cls,
        data: bytes,
        expected_repo_id: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
        *,
        allow_insecure_dev_hmac_key: bool = False,
    ) -> "CLSV2Register":
        """Deserialize register and strictly enforce HMAC-SHA256 BEFORE parsing any untrusted JSON (Issue #14 fix)."""
        hdr_size = struct.calcsize("<8sI32s32sIIIII")
        if len(data) < hdr_size:
            raise ValueError("Truncated CLSV2Register payload")

        (
            magic,
            version,
            repo_id_hash,
            tag,
            repo_len,
            cfg_len,
            meta_len,
            neo_len,
            hip_len,
        ) = struct.unpack_from("<8sI32s32sIIIII", data, 0)

        if magic != _SER_MAGIC or version != _SER_VERSION:
            raise ValueError(f"Invalid CLSV2Register header: magic={magic!r}, version={version}")

        pos = hdr_size
        repo_blob = data[pos : pos + repo_len]
        pos += repo_len
        cfg_blob = data[pos : pos + cfg_len]
        pos += cfg_len
        meta_blob = data[pos : pos + meta_len]
        pos += meta_len
        neo_blob = data[pos : pos + neo_len]
        pos += neo_len
        hip_blob = data[pos : pos + hip_len]
        pos += hip_len

        if pos != len(data):
            raise ValueError("Corrupt CLSV2Register byte length")

        key = bytes(hmac_key) if hmac_key is not None else _default_isolation_hmac_key()
        if not allow_insecure_dev_hmac_key and key == LEGACY_INSECURE_DEFAULT_HMAC_KEY:
            raise ValueError("Refusing public hardcoded legacy default HMAC key during deserialize")

        # 1. Verify HMAC integrity STRICTLY FIRST — covering full header + all 5 blobs — BEFORE JSON parsing!
        expected_tag = _compute_isolation_tag(
            repo_id_hash, repo_blob, cfg_blob, meta_blob, neo_blob, hip_blob, key, version=version
        )
        if not hmac.compare_digest(tag, expected_tag):
            raise ValueError("CLSV2Register HMAC integrity/isolation verification failed")

        # 2. Decode repo_id and enforce BOTH hash AND exact string identity!
        repo_id = repo_blob.decode("utf-8") if repo_len > 0 else None
        if not hmac.compare_digest(repo_id_hash, _hash_repo_id(repo_id)):
            raise ValueError("CLSV2Register repo_blob does not match authenticated repo_id_hash")
        if expected_repo_id is not None:
            exp_hash = _hash_repo_id(expected_repo_id)
            if not hmac.compare_digest(repo_id_hash, exp_hash) or (repo_id or "") != expected_repo_id:
                raise ValueError("CLSV2Register cross-repo isolation mismatch")

        # 3. Only parse authenticated JSON/tensor blobs after HMAC succeeds!
        cfg_dict = json.loads(cfg_blob.decode("utf-8"))
        cfg_dict["lora_targets"] = tuple(cfg_dict["lora_targets"])
        cfg_dict["isolation_hmac_key"] = key
        cfg_dict["allow_insecure_dev_hmac_key"] = bool(allow_insecure_dev_hmac_key)
        config = CLSV2Config(**cfg_dict)
        meta = json.loads(meta_blob.decode("utf-8"))
        neo = PackedNeocortex.from_bytes(neo_blob)
        hip = PackedHippocampus.from_bytes(hip_blob)

        return cls(
            config=config,
            neocortex=neo,
            hippocampus=hip,
            repo_id=repo_id,
            repo_id_hash=repo_id_hash,
            isolation_tag=tag,
            meta=meta,
        )


@dataclass
class CLSV2Session:
    """Active materialized session holding unpacked Neocortex Delta W & once-materialized INT4/INT8 KV.

    Eliminates per-query Hippocampus raw-token replay: `hippocampus_prefill_calls` stays 1
    across all queries in the session!
    """

    register: CLSV2Register
    neocortex_adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    hippocampus_kv: SessionKVCache
    hippocampus_token_count: int
    device: torch.device
    materialization_ms: float
    materialization_count: int = 1
    hippocampus_prefill_calls: int = 1
    query_count: int = 0

    @property
    def repo_id(self) -> Optional[str]:
        return self.register.repo_id

    @property
    def isolation_tag(self) -> bytes:
        return self.register.isolation_tag

    def session_kv_bytes(self) -> int:
        return self.hippocampus_kv.exact_bytes()

    def query_stats(self) -> Dict[str, Any]:
        return {
            "materialization_count": self.materialization_count,
            "hippocampus_prefill_calls": self.hippocampus_prefill_calls,
            "query_count": self.query_count,
            "hippocampus_token_count": self.hippocampus_token_count,
            "materialization_ms": self.materialization_ms,
            "session_kv_bytes": self.session_kv_bytes(),
        }


@dataclass
class CLSV2QueryResult:
    """Result returned by `CLSV2Engine.query()`."""

    logits: torch.Tensor
    spill: SpillDecision
    query_ms: float
    used_session_kv_cache: bool
    hippocampus_tokens_attended: int
    session_hit_index: int
    repo_id: Optional[str]

    @property
    def should_escalate_to_ol(self) -> bool:
        return self.spill.should_escalate_to_ol


class CLSV2Engine:
    """Production Hybrid CLS-v2 O(1) Constant-Memory Serving Engine."""

    def __init__(self, config: Optional[CLSV2Config] = None) -> None:
        self.config = config or CLSV2Config()
        self.router = AmbientSurprisalRouter(self.config)
        self.neocortex = NeocortexFastWeights(self.config)
        self.hippocampus = HippocampusEpisodicStore(self.config)

    def prefill(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        source_text: Optional[str] = None,
        site_table: Optional[Sequence[Any]] = None,
        repo_id: Optional[str] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> CLSV2Register:
        """Compress an arbitrarily long context x_{1:L} into a strictly O(1) CLSV2Register in O(L) time."""
        t0 = time.perf_counter()

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        if token_ids.ndim != 2 or token_ids.shape[0] != 1:
            raise ValueError(f"Expected token_ids shape [1, L] or [L], got {tuple(token_ids.shape)}")

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        L = int(token_ids.shape[1])
        vocab_size = infer_vocab_size(model)

        # Stage 1: O(L) 3-Regime Ambient Surprisal + Window-Integral + AST SiteTable routing
        profile = self.router.route(
            model=model,
            token_ids=token_ids,
            source_text=source_text,
            site_table=site_table,
            collect_hidden_summary=self.config.use_hypernet_init,
            offset_mapping=offset_mapping,
        )

        # Stage 2: >= 90% Neocortex Fast Weights (Hypernet Delta W_0 + 1-step Online-TTT, noise-gated)
        packed_neo, neo_stats = self.neocortex.prefill(
            model=model,
            token_ids=token_ids,
            neo_gate=profile.neo_gate,
            hidden_summary=profile.chunk_hidden_summary,
        )

        # Stage 3 + Stage 4: <= 10% Hippocampus Episodic Store + WholeSymbolSpillBoundary
        packed_hip, hip_stats = self.hippocampus.select_and_pack(
            token_ids=token_ids,
            profile=profile,
            vocab_size=vocab_size,
        )

        # Cryptographic per-repo isolation binding
        repo_hash = _hash_repo_id(repo_id)
        neo_blob = packed_neo.to_bytes()
        hip_blob = packed_hip.to_bytes()

        prefill_ms = (time.perf_counter() - t0) * 1000.0
        total_flops = float(profile.flops + neo_stats.get("neocortex_flops", 0.0))

        # Strictly O(1) scalar-only telemetry (zero raw secrets, zero O(L) buffers!)
        meta: Dict[str, float] = {
            "prefix_len": float(L),
            "prefill_ms": float(prefill_ms),
            "prefill_flops": total_flops,
            "prefill_flops_per_tok": total_flops / max(L, 1),
            "noise_shed_ratio": float(profile.noise_shed_ratio),
            "regime1_frac": float(profile.regime_fracs["regime1_structured"]),
            "regime2_frac": float(profile.regime_fracs["regime2_episodic_spike"]),
            "regime3_frac": float(profile.regime_fracs["regime3_noise_shed"]),
            "retained_spans": float(hip_stats["retained_spans"]),
            "evicted_candidates": float(hip_stats["evicted_candidates"]),
            "hippocampus_valid_tokens": float(packed_hip.num_valid_tokens),
            "ttt_steps_run": float(neo_stats.get("ttt_steps_run", 0.0)),
            "ttt_chunks_skipped_noise": float(neo_stats.get("ttt_chunks_skipped_noise", 0.0)),
            "ttt_chunks_habituated": float(neo_stats.get("ttt_chunks_habituated", 0.0)),
            "ttt_eff_lr": float(neo_stats.get("ttt_eff_lr", 0.0)),
            "ttt_trust_region_clamps": float(neo_stats.get("ttt_trust_region_clamps", 0.0)),
            "ttt_max_delta_fro_norm": float(neo_stats.get("ttt_max_delta_fro_norm", 0.0)),
            "lora_rank": float(neo_stats.get("lora_rank", 0.0)),
            "lora_target_count": float(neo_stats.get("lora_target_count", 0.0)),
        }
        iso_tag = _compute_isolation_tag(
            repo_hash,
            _canonical_repo_blob(repo_id),
            _canonical_config_blob(self.config),
            _canonical_meta_blob(meta),
            neo_blob,
            hip_blob,
            self.config.isolation_hmac_key,
        )

        register = CLSV2Register(
            config=self.config,
            neocortex=packed_neo,
            hippocampus=packed_hip,
            repo_id=repo_id,
            repo_id_hash=repo_hash,
            isolation_tag=iso_tag,
            meta=meta,
        )

        # Hard O(1) memory budget enforcement
        if register.hippocampus_bytes() > self.config.hippocampus_budget_bytes:
            raise RuntimeError(
                f"Hippocampus bytes ({register.hippocampus_bytes()}) > 10% budget "
                f"({self.config.hippocampus_budget_bytes})"
            )
        if register.exact_bytes() > self.config.budget_bytes:
            raise RuntimeError(
                f"Register bytes ({register.exact_bytes()}) > budget ({self.config.budget_bytes})"
            )

        return register

    def update_diff(
        self,
        model: nn.Module,
        base_register: CLSV2Register,
        diff_token_ids: torch.Tensor,
        diff_text: Optional[str] = None,
        diff_site_table: Optional[Sequence[Any]] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        retention_decay: float = 0.96,
    ) -> CLSV2Register:
        """Incrementally update an existing O(1) CLSV2Register on a git diff in O(|diff|) time.

        Avoids full-repository re-prefill on every commit while preserving strict O(1) register
        bytes (<= B, Hippocampus <= 10% B), per-repo HMAC isolation, Regime-3 noise immunity,
        and fail-closed WholeSymbolSpillBoundary semantics.
        """
        t0 = time.perf_counter()

        if diff_token_ids.ndim == 1:
            diff_token_ids = diff_token_ids.unsqueeze(0)
        if diff_token_ids.ndim != 2 or diff_token_ids.shape[0] != 1:
            raise ValueError(
                f"Expected diff_token_ids shape [1, D] or [D], got {tuple(diff_token_ids.shape)}"
            )

        if not base_register.verify_isolation(
            base_register.repo_id, hmac_key=self.config.isolation_hmac_key
        ):
            raise ValueError("base_register failed HMAC-SHA256 isolation check before update_diff()")

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        D = int(diff_token_ids.shape[1])
        vocab_size = infer_vocab_size(model)

        # Stage 1: O(|diff|) 3-Regime routing + SiteTable extraction on diff only
        diff_profile = self.router.route(
            model=model,
            token_ids=diff_token_ids,
            source_text=diff_text,
            site_table=diff_site_table,
            collect_hidden_summary=False,
            offset_mapping=offset_mapping,
        )

        # Stage 2: Warm-started O(|diff|) Neocortex update with retention decay
        packed_neo, neo_stats = self.neocortex.prefill(
            model=model,
            token_ids=diff_token_ids,
            neo_gate=diff_profile.neo_gate,
            hidden_summary=None,
            base_packed=base_register.neocortex,
            retention_decay=retention_decay,
        )

        # Stage 3 + Stage 4: Incremental Hippocampus span merge + conservative SpillBoundary merge
        packed_hip, hip_stats = self.hippocampus.merge_diff_pack(
            base_packed=base_register.hippocampus,
            diff_token_ids=diff_token_ids,
            diff_profile=diff_profile,
            vocab_size=vocab_size,
        )

        repo_id = base_register.repo_id
        repo_hash = base_register.repo_id_hash
        neo_blob = packed_neo.to_bytes()
        hip_blob = packed_hip.to_bytes()

        update_ms = (time.perf_counter() - t0) * 1000.0
        diff_flops = float(diff_profile.flops + neo_stats.get("neocortex_flops", 0.0))

        prev_meta = dict(base_register.meta)
        meta: Dict[str, float] = {
            "prefix_len": float(prev_meta.get("prefix_len", 0.0)) + float(D),
            "last_diff_len": float(D),
            "last_diff_update_ms": float(update_ms),
            "last_diff_flops": diff_flops,
            "diff_updates_applied": float(prev_meta.get("diff_updates_applied", 0.0)) + 1.0,
            "prefill_ms": float(prev_meta.get("prefill_ms", 0.0)),
            "prefill_flops": float(prev_meta.get("prefill_flops", 0.0)) + diff_flops,
            "noise_shed_ratio": float(diff_profile.noise_shed_ratio),
            "retained_spans": float(hip_stats.get("retained_spans", 0)),
            "evicted_candidates": float(hip_stats.get("evicted_candidates", 0)),
            "hippocampus_valid_tokens": float(packed_hip.num_valid_tokens),
            "ttt_steps_run": float(neo_stats.get("ttt_steps_run", 0.0)),
            "ttt_chunks_skipped_noise": float(neo_stats.get("ttt_chunks_skipped_noise", 0.0)),
            "lora_rank": float(neo_stats.get("lora_rank", prev_meta.get("lora_rank", 0.0))),
            "lora_target_count": float(
                neo_stats.get("lora_target_count", prev_meta.get("lora_target_count", 0.0))
            ),
        }
        iso_tag = _compute_isolation_tag(
            repo_hash,
            _canonical_repo_blob(repo_id),
            _canonical_config_blob(self.config),
            _canonical_meta_blob(meta),
            neo_blob,
            hip_blob,
            self.config.isolation_hmac_key,
        )

        updated = CLSV2Register(
            config=self.config,
            neocortex=packed_neo,
            hippocampus=packed_hip,
            repo_id=repo_id,
            repo_id_hash=repo_hash,
            isolation_tag=iso_tag,
            meta=meta,
        )

        if updated.hippocampus_bytes() > self.config.hippocampus_budget_bytes:
            raise RuntimeError(
                f"Updated Hippocampus bytes ({updated.hippocampus_bytes()}) > 10% budget "
                f"({self.config.hippocampus_budget_bytes})"
            )
        if updated.exact_bytes() > self.config.budget_bytes:
            raise RuntimeError(
                f"Updated Register bytes ({updated.exact_bytes()}) > budget ({self.config.budget_bytes})"
            )
        return updated

    @torch.no_grad()
    def materialize_session(
        self,
        model: nn.Module,
        register: CLSV2Register,
        device: Optional[torch.device] = None,
    ) -> CLSV2Session:
        """Materialize unpacked Neocortex Delta W & INT4/INT8 Hippocampus KV ONCE per session."""
        t0 = time.perf_counter()

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        # Unpack Neocortex Delta W once (match CUDA bf16 compute dtype to avoid per-hook casts)
        adapter_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        adapters = register.neocortex.unpack(device=device, dtype=adapter_dtype)

        # Run ONE forward pass over bounded Hippocampus tokens with Delta W applied -> INT4/INT8 KV
        with self.neocortex.apply_adapters(model, adapters, scale=1.0):
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    session_kv = self.hippocampus.materialize_session_kv(
                        model=model,
                        packed=register.hippocampus,
                        device=device,
                    )
            else:
                session_kv = self.hippocampus.materialize_session_kv(
                    model=model,
                    packed=register.hippocampus,
                    device=device,
                )

        mat_ms = (time.perf_counter() - t0) * 1000.0
        prefill_calls = 1 if (register.hippocampus.num_valid_tokens > 0 and self.config.session_cache_kv) else 0

        return CLSV2Session(
            register=register,
            neocortex_adapters=adapters,
            hippocampus_kv=session_kv,
            hippocampus_token_count=register.hippocampus.num_valid_tokens,
            device=device,
            materialization_ms=mat_ms,
            materialization_count=1,
            hippocampus_prefill_calls=prefill_calls,
            query_count=0,
        )

    @torch.no_grad()
    def query(
        self,
        model: nn.Module,
        session: CLSV2Session,
        query_ids: torch.Tensor,
        query_symbols: Optional[Sequence[str]] = None,
    ) -> CLSV2QueryResult:
        """Serve a query from a materialized CLSV2Session with ZERO Hippocampus raw-token replay."""
        t0 = time.perf_counter()

        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        if query_ids.ndim != 2 or query_ids.shape[0] != 1:
            raise ValueError(f"Expected query_ids shape [1, Q] or [Q], got {tuple(query_ids.shape)}")

        device = query_ids.device
        spill = session.register.spill_summary(query_symbols=query_symbols)

        used_kv_cache = False
        past_kv = None
        pos_offset = 0
        if self.config.session_cache_kv and session.hippocampus_token_count > 0:
            past_kv = session.hippocampus_kv.materialize_for_query(device=device)
            if past_kv is not None:
                used_kv_cache = True
                pos_offset = session.hippocampus_token_count

        with self.neocortex.apply_adapters(model, session.neocortex_adapters, scale=1.0):
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _ = model_forward(
                        model,
                        query_ids,
                        past_kv=past_kv,
                        pos_offset=pos_offset,
                        use_cache=used_kv_cache,
                        return_hidden=False,
                    )
            else:
                logits, _, _ = model_forward(
                    model,
                    query_ids,
                    past_kv=past_kv,
                    pos_offset=pos_offset,
                    use_cache=False,
                    return_hidden=False,
                )

        session.query_count += 1
        query_ms = (time.perf_counter() - t0) * 1000.0

        return CLSV2QueryResult(
            logits=logits,
            spill=spill,
            query_ms=query_ms,
            used_session_kv_cache=used_kv_cache,
            hippocampus_tokens_attended=session.hippocampus_token_count if used_kv_cache else 0,
            session_hit_index=session.query_count,
            repo_id=session.repo_id,
        )
