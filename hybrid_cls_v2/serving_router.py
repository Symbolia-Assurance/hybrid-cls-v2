# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Smart Length & Reuse Serving Router for Hybrid CLS-v2.

Automatically selects the strictly fastest, lowest-memory path per request:
  - Short single-shot prompts (`L < min_cls_tokens` AND `expected_queries < min_reuse_queries`
    AND no cached register) -> `"standard_kv"` (zero TTT prefill overhead).
  - Long contexts (`L >= min_cls_tokens`) OR multi-query / persistent sessions
    (`expected_queries >= min_reuse_queries` or warm cached register) -> `"cls_v2"`
    (amortizing O(L) prefill across queries + O(|diff|) incremental updates via `update_diff()`).
  - Fail-closed escalation: whenever Stage-4 `SPILL` triggers (`should_escalate_to_ol`) or
    an unexpected error occurs, transparently falls back to `"standard_kv"`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import CLSV2Config
from .engine import CLSV2Engine, CLSV2QueryResult, CLSV2Register, CLSV2Session
from .model_compat import model_forward


@dataclass(frozen=True)
class ServingRouterConfig:
    """Policy thresholds for routing between standard KV and Hybrid CLS-v2."""

    min_cls_tokens: int = 8192
    min_reuse_queries: int = 2
    max_cached_sessions: int = 64
    force_mode: str = "auto"  # "auto" | "cls_v2" | "standard_kv"

    def __post_init__(self) -> None:
        if self.force_mode not in ("auto", "cls_v2", "standard_kv"):
            raise ValueError(
                f"force_mode must be 'auto', 'cls_v2', or 'standard_kv', got {self.force_mode!r}"
            )
        if self.min_cls_tokens < 1:
            raise ValueError("min_cls_tokens must be >= 1")
        if self.min_reuse_queries < 1:
            raise ValueError("min_reuse_queries must be >= 1")
        if self.max_cached_sessions < 1:
            raise ValueError("max_cached_sessions must be >= 1")


@dataclass(frozen=True)
class ServingRouteDecision:
    """Explicit routing decision with human-readable reason."""

    backend: str  # "cls_v2" | "standard_kv"
    reason: str
    cache_hit: bool
    context_tokens: int
    expected_queries: int


@dataclass
class RoutedQueryOutput:
    """Unified output from `HybridServingRouter.query_context()`."""

    logits: torch.Tensor
    backend_used: str  # "cls_v2" | "standard_kv"
    route: ServingRouteDecision
    escalated_from_spill: bool
    cls_result: Optional[CLSV2QueryResult] = None


class HybridServingRouter:
    """Drop-in serving router combining bounded LRU CLS-v2 sessions with standard KV fallback."""

    def __init__(
        self,
        cls_config: Optional[CLSV2Config] = None,
        router_config: Optional[ServingRouterConfig] = None,
    ) -> None:
        self.cls_config = cls_config or CLSV2Config()
        self.router_config = router_config or ServingRouterConfig()
        self.engine = CLSV2Engine(self.cls_config)
        self._sessions: "OrderedDict[str, CLSV2Session]" = OrderedDict()

    @property
    def cached_session_count(self) -> int:
        return len(self._sessions)

    def has_cached_session(self, session_key: Optional[str]) -> bool:
        return bool(session_key and session_key in self._sessions)

    def evict_session(self, session_key: str) -> bool:
        return self._sessions.pop(session_key, None) is not None

    def clear_sessions(self) -> None:
        self._sessions.clear()

    def decide_route(
        self,
        context_tokens: int,
        expected_queries: int = 1,
        session_key: Optional[str] = None,
    ) -> ServingRouteDecision:
        """Pure O(1) routing decision between `"cls_v2"` and `"standard_kv"`."""
        cache_hit = self.has_cached_session(session_key)
        mode = self.router_config.force_mode

        if mode == "standard_kv":
            return ServingRouteDecision(
                backend="standard_kv",
                reason="forced_standard_kv",
                cache_hit=False,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if mode == "cls_v2":
            return ServingRouteDecision(
                backend="cls_v2",
                reason="forced_cls_v2",
                cache_hit=cache_hit,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )

        if cache_hit:
            return ServingRouteDecision(
                backend="cls_v2",
                reason="warm_session_cache_hit",
                cache_hit=True,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if int(context_tokens) >= self.router_config.min_cls_tokens:
            return ServingRouteDecision(
                backend="cls_v2",
                reason="long_context_threshold",
                cache_hit=False,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        if int(expected_queries) >= self.router_config.min_reuse_queries:
            return ServingRouteDecision(
                backend="cls_v2",
                reason="multi_query_session_amortization",
                cache_hit=False,
                context_tokens=int(context_tokens),
                expected_queries=int(expected_queries),
            )
        return ServingRouteDecision(
            backend="standard_kv",
            reason="short_single_shot_zero_ttt_overhead",
            cache_hit=False,
            context_tokens=int(context_tokens),
            expected_queries=int(expected_queries),
        )

    def _put_session(self, session_key: str, session: CLSV2Session) -> None:
        self._sessions[session_key] = session
        self._sessions.move_to_end(session_key)
        while len(self._sessions) > self.router_config.max_cached_sessions:
            self._sessions.popitem(last=False)

    def get_or_create_session(
        self,
        model: nn.Module,
        session_key: str,
        context_ids: torch.Tensor,
        source_text: Optional[str] = None,
        site_table: Optional[Sequence[Any]] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> CLSV2Session:
        """Retrieve a warm materialized CLSV2Session or prefill + materialize once."""
        existing = self._sessions.get(session_key)
        if existing is not None:
            self._sessions.move_to_end(session_key)
            return existing

        reg = self.engine.prefill(
            model=model,
            token_ids=context_ids,
            source_text=source_text,
            site_table=site_table,
            repo_id=session_key,
            offset_mapping=offset_mapping,
        )
        sess = self.engine.materialize_session(model, reg, device=context_ids.device)
        self._put_session(session_key, sess)
        return sess

    def apply_diff(
        self,
        model: nn.Module,
        session_key: str,
        diff_token_ids: torch.Tensor,
        diff_text: Optional[str] = None,
        diff_site_table: Optional[Sequence[Any]] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        retention_decay: float = 0.96,
    ) -> CLSV2Session:
        """Incrementally update a cached session's O(1) register in O(|diff|) time."""
        existing = self._sessions.get(session_key)
        if existing is None:
            raise KeyError(f"No cached CLSV2Session found for session_key={session_key!r}")

        updated_reg = self.engine.update_diff(
            model=model,
            base_register=existing.register,
            diff_token_ids=diff_token_ids,
            diff_text=diff_text,
            diff_site_table=diff_site_table,
            offset_mapping=offset_mapping,
            retention_decay=retention_decay,
        )
        new_sess = self.engine.materialize_session(model, updated_reg, device=diff_token_ids.device)
        self._put_session(session_key, new_sess)
        return new_sess

    @torch.no_grad()
    def _run_standard_kv(
        self,
        model: nn.Module,
        context_ids: torch.Tensor,
        query_ids: torch.Tensor,
    ) -> torch.Tensor:
        if context_ids.ndim == 1:
            context_ids = context_ids.unsqueeze(0)
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        full_ids = torch.cat([context_ids, query_ids], dim=1)
        device = full_ids.device
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model_forward(model, full_ids, past_kv=None, pos_offset=0, use_cache=False)
        else:
            logits, _, _ = model_forward(model, full_ids, past_kv=None, pos_offset=0, use_cache=False)
        return logits[:, -int(query_ids.shape[1]) :, :]

    @torch.no_grad()
    def query_context(
        self,
        model: nn.Module,
        context_ids: torch.Tensor,
        query_ids: torch.Tensor,
        session_key: Optional[str] = None,
        expected_queries: int = 1,
        query_symbols: Optional[Sequence[str]] = None,
        source_text: Optional[str] = None,
        site_table: Optional[Sequence[Any]] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> RoutedQueryOutput:
        """Route and execute a query with automatic fail-closed SPILL fallback to standard KV."""
        if context_ids.ndim == 1:
            context_ids = context_ids.unsqueeze(0)
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)

        ctx_len = int(context_ids.shape[1])
        route = self.decide_route(
            context_tokens=ctx_len,
            expected_queries=expected_queries,
            session_key=session_key,
        )

        if route.backend == "standard_kv":
            logits = self._run_standard_kv(model, context_ids, query_ids)
            return RoutedQueryOutput(
                logits=logits,
                backend_used="standard_kv",
                route=route,
                escalated_from_spill=False,
                cls_result=None,
            )

        if session_key:
            session = self.get_or_create_session(
                model=model,
                session_key=session_key,
                context_ids=context_ids,
                source_text=source_text,
                site_table=site_table,
                offset_mapping=offset_mapping,
            )
        else:
            reg = self.engine.prefill(
                model=model,
                token_ids=context_ids,
                source_text=source_text,
                site_table=site_table,
                repo_id=None,
                offset_mapping=offset_mapping,
            )
            session = self.engine.materialize_session(model, reg, device=context_ids.device)

        q_res = self.engine.query(model, session, query_ids, query_symbols=query_symbols)
        if q_res.should_escalate_to_ol:
            # Fail-closed SPILL escalation -> exact O(L) standard KV!
            exact_logits = self._run_standard_kv(model, context_ids, query_ids)
            return RoutedQueryOutput(
                logits=exact_logits,
                backend_used="standard_kv",
                route=route,
                escalated_from_spill=True,
                cls_result=q_res,
            )

        return RoutedQueryOutput(
            logits=q_res.logits,
            backend_used="cls_v2",
            route=route,
            escalated_from_spill=False,
            cls_result=q_res,
        )
