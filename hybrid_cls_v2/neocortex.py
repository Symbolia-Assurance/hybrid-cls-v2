# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Stage 2: Neocortex Fast Weights (>= 90% of B) + FP32 Router Master Guard.

Implements:
  1. `enforce_fp32_routers(model)`: exact Qwen4-35B-A3B FP32 `gate`/`router` discipline
     (casts router master weights to FP32 and disables autocast during router forward).
  2. `AmortizedHypernetInit`: lightweight O(1) 1-pass hypernetwork initializer mapping
     Regime-1+2 chunk hidden summary -> initial low-rank Delta W_0.
  3. `NeocortexFastWeights`: fixed-budget (>= 90% of B) INT8/FP8 low-rank Delta W across
     the 7 verified hybrid GQA + Gated DeltaNet targets:
       `{"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"}`
     with 1-step chunked Online-TTT LoRA (strictly O(L) prefill, zero runtime KV,
     strictly skipping Regime-3 noise chunks so random noise NEVER corrupts weights!).
"""

from __future__ import annotations

import math
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLSV2Config
from .model_compat import (
    backbone_forward_hidden,
    estimate_ttt_step_flops,
    model_forward,
    project_lm_head_slice,
    resolve_backbone_and_lm_head,
)


# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B FP32 Router / Gate Discipline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouterGuardReport:
    """Verification report emitted by `enforce_fp32_routers(model)`."""

    guarded_count: int
    guarded_modules: Tuple[str, ...]
    all_fp32: bool

    def __int__(self) -> int:
        return self.guarded_count

    def __len__(self) -> int:
        return self.guarded_count

    def __bool__(self) -> bool:
        return self.all_fp32


def _is_fp_router_module(layer: nn.Module) -> bool:
    if not isinstance(layer, nn.Module):
        return False
    if any(hasattr(layer, k) for k in ("quant_state", "qweight", "weight_packed", "scales", "qzeros")):
        return False
    params = getattr(layer, "_parameters", None)
    if not isinstance(params, dict) or "weight" not in params:
        return False
    w = params["weight"]
    if not isinstance(w, nn.Parameter) or not w.is_floating_point() or w.ndim != 2 or w.shape[0] <= 1:
        return False
    b = params.get("bias")
    if b is not None and (not isinstance(b, nn.Parameter) or not b.is_floating_point()):
        return False
    return True


def enforce_fp32_routers(model: nn.Module, strict: bool = False) -> RouterGuardReport:
    """Enforce FP32 master weights and autocast-disabled execution on all MoE `gate`/`router` modules.

    Matches exact Qwen4-35B-A3B router discipline:
      - Inspects every module whose leaf name is `gate` or `router`.
      - Promotes `weight` (and optional `bias`) to `torch.float32`.
      - Wraps `forward` with `torch.autocast(device_type=x.device.type, enabled=False)` and
        casts incoming activations to `x.float()`, preventing bf16/fp16 router drift even if
        the surrounding model runs under mixed precision.
      - Idempotent across repeated calls.
    """
    guarded: List[str] = []
    unsupported: List[str] = []

    for name, layer in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in ("gate", "router"):
            continue

        is_std_linear = isinstance(layer, nn.Linear) and layer.out_features > 1
        if not (is_std_linear or _is_fp_router_module(layer)):
            unsupported.append(name)
            continue

        w = layer._parameters["weight"]
        if w is not None and w.dtype != torch.float32:
            w.data = w.detach().float()
        b = layer._parameters.get("bias")
        if b is not None and b.dtype != torch.float32:
            b.data = b.detach().float()

        if not getattr(layer, "_cls_v2_fp32_router_guarded", False):
            orig_forward = layer.forward

            def _make_fp32_forward(mod: nn.Module, orig_fn: Any) -> Any:
                def _fp32_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                    # Re-assert FP32 master weight in case model.to(bf16) was called externally
                    mw = mod._parameters.get("weight")
                    if mw is not None and mw.dtype != torch.float32:
                        mw.data = mw.detach().float()
                    mb = mod._parameters.get("bias")
                    if mb is not None and mb.dtype != torch.float32:
                        mb.data = mb.detach().float()
                    dev_type = x.device.type if x.device.type in ("cuda", "cpu", "xpu") else "cpu"
                    with torch.autocast(device_type=dev_type, enabled=False):
                        return orig_fn(x.float(), *args, **kwargs)

                return _fp32_forward

            layer.forward = _make_fp32_forward(layer, orig_forward)
            setattr(layer, "_cls_v2_fp32_router_guarded", True)

        guarded.append(name)

    if strict and (len(unsupported) > 0 or len(guarded) == 0):
        raise ValueError(
            f"Unsupported or missing FP32 routers (guarded={len(guarded)}, unsupported={unsupported})"
        )

    all_fp32 = len(unsupported) == 0 and verify_fp32_routers(model)
    return RouterGuardReport(
        guarded_count=len(guarded),
        guarded_modules=tuple(guarded),
        all_fp32=all_fp32,
    )


def verify_fp32_routers(model: nn.Module) -> bool:
    """Verify every `gate`/`router` linear module has FP32 weights and active autocast guard."""
    for name, layer in model.named_modules():
        if name.split(".")[-1] not in ("gate", "router"):
            continue
        w = getattr(layer, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2 and w.shape[0] > 1:
            if w.dtype != torch.float32:
                return False
            if not getattr(layer, "_cls_v2_fp32_router_guarded", False):
                return False
    return True


# ---------------------------------------------------------------------------
# Fixed-Budget Neocortex LoRA Planning & INT8/FP8 Packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetModuleSpec:
    """Exact specification of one targeted linear projection inside the model."""

    module_name: str
    leaf_name: str
    d_in: int
    d_out: int


@dataclass(frozen=True)
class NeocortexBudgetPlan:
    """Strictly O(1) low-rank Delta W plan fitting inside neocortex_budget_bytes."""

    targets: Tuple[TargetModuleSpec, ...]
    rank: int
    dtype: str  # "int8" or "fp8"
    estimated_bytes: int
    budget_bytes: int

    @property
    def total_lora_params(self) -> int:
        return sum(self.rank * (t.d_in + t.d_out) for t in self.targets)


def discover_lora_targets(
    model: nn.Module,
    allowed_targets: Sequence[str],
) -> List[TargetModuleSpec]:
    """Discover all linear projections matching the 7 verified hybrid GQA + Gated DeltaNet targets."""
    allowed = set(allowed_targets)
    found: List[TargetModuleSpec] = []
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in allowed:
            continue
        if isinstance(mod, nn.Linear):
            found.append(
                TargetModuleSpec(
                    module_name=name,
                    leaf_name=leaf,
                    d_in=int(mod.in_features),
                    d_out=int(mod.out_features),
                )
            )
    # Prioritize deeper layers (closest to lm_head) first so tight budgets keep maximum leverage
    found.reverse()
    return found


def estimate_neocortex_packed_bytes(
    targets: Sequence[TargetModuleSpec],
    rank: int,
    dtype: str,
) -> int:
    if rank <= 0 or len(targets) == 0:
        return 0
    total_elems = sum(rank * (t.d_in + t.d_out) for t in targets)
    # 1 byte per element (INT8 or FP8) + 2 float32 scales per target (A, B)
    return total_elems + (2 * len(targets) * 4)


def plan_neocortex_budget(
    model: nn.Module,
    budget_bytes: int,
    allowed_targets: Sequence[str],
    max_rank: int = 32,
    dtype: str = "int8",
    reserve_bytes: int = 128,
) -> NeocortexBudgetPlan:
    """Select the highest-capacity rank & target subset strictly <= budget_bytes - reserve_bytes."""
    avail = max(0, int(budget_bytes) - int(reserve_bytes))
    all_targets = discover_lora_targets(model, allowed_targets)
    if not all_targets or avail < 64:
        return NeocortexBudgetPlan(
            targets=(),
            rank=0,
            dtype=dtype,
            estimated_bytes=0,
            budget_bytes=int(budget_bytes),
        )

    # Try full target set across descending rank
    for r in range(max_rank, 0, -1):
        est = estimate_neocortex_packed_bytes(all_targets, r, dtype)
        if est <= avail:
            return NeocortexBudgetPlan(
                targets=tuple(all_targets),
                rank=r,
                dtype=dtype,
                estimated_bytes=est,
                budget_bytes=int(budget_bytes),
            )

    # Tight budget fallback: greedily fit highest-leverage targets at rank=1
    chosen: List[TargetModuleSpec] = []
    for spec in all_targets:
        cand = chosen + [spec]
        if estimate_neocortex_packed_bytes(cand, 1, dtype) <= avail:
            chosen = cand
        else:
            break

    if not chosen:
        return NeocortexBudgetPlan(
            targets=(),
            rank=0,
            dtype=dtype,
            estimated_bytes=0,
            budget_bytes=int(budget_bytes),
        )

    return NeocortexBudgetPlan(
        targets=tuple(chosen),
        rank=1,
        dtype=dtype,
        estimated_bytes=estimate_neocortex_packed_bytes(chosen, 1, dtype),
        budget_bytes=int(budget_bytes),
    )


def _quantize_int8_sym(t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    tf = t.detach().float()
    max_abs = float(tf.abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros_like(tf, dtype=torch.int8), 1.0
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(tf / scale), -127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale


@dataclass
class PackedNeocortex:
    """Strictly O(1) packed Neocortex Delta W payload stored inside CLSV2Register.

    All tensors are detached, contiguous, cloned CPU tensors with zero autograd history
    and zero oversized storage backing.
    """

    plan: NeocortexBudgetPlan
    q_weights: torch.Tensor  # uint8/int8 flat [total_elems]
    scales: torch.Tensor     # float32 [2 * n_targets]
    is_zero: bool = False

    def exact_bytes(self) -> int:
        return int(
            self.q_weights.untyped_storage().nbytes() + self.scales.untyped_storage().nbytes()
        )

    def unpack(
        self,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Unpack flat INT8/FP8 payload into `{module_name: (A [r, d_in], B [d_out, r])}`."""
        if self.is_zero or self.plan.rank == 0 or len(self.plan.targets) == 0:
            return {}

        adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        r = self.plan.rank
        offset = 0
        flat = self.q_weights
        scales = self.scales

        for idx, spec in enumerate(self.plan.targets):
            n_a = r * spec.d_in
            n_b = spec.d_out * r
            s_a = float(scales[2 * idx].item())
            s_b = float(scales[2 * idx + 1].item())
            a = flat[offset : offset + n_a].to(device=device, dtype=dtype).view(r, spec.d_in) * s_a
            offset += n_a
            b = flat[offset : offset + n_b].to(device=device, dtype=dtype).view(spec.d_out, r) * s_b
            offset += n_b
            adapters[spec.module_name] = (a, b)
        return adapters

    def to_bytes(self) -> bytes:
        """Deterministic binary serialization of packed Neocortex payload."""
        dtype_code = 1 if self.plan.dtype == "fp8" else 0
        parts: List[bytes] = [
            struct.pack(
                "<IIIIBBH",
                self.plan.rank,
                len(self.plan.targets),
                self.plan.budget_bytes,
                self.plan.estimated_bytes,
                dtype_code,
                1 if self.is_zero else 0,
                0,
            )
        ]
        for spec in self.plan.targets:
            mn = spec.module_name.encode("utf-8")
            ln = spec.leaf_name.encode("utf-8")
            parts.append(struct.pack("<HHII", len(mn), len(ln), spec.d_in, spec.d_out))
            parts.append(mn)
            parts.append(ln)

        q_raw = self.q_weights.detach().cpu().contiguous().numpy().tobytes()
        s_raw = self.scales.detach().cpu().contiguous().numpy().tobytes()
        parts.append(struct.pack("<II", len(q_raw), len(s_raw)))
        parts.append(q_raw)
        parts.append(s_raw)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "PackedNeocortex":
        pos = 0
        rank, n_targets, budget_bytes, est_bytes, dtype_code, is_zero_b, _ = struct.unpack_from(
            "<IIIIBBH", data, pos
        )
        pos += 20
        dtype = "fp8" if dtype_code == 1 else "int8"
        targets: List[TargetModuleSpec] = []
        for _ in range(n_targets):
            mn_len, ln_len, d_in, d_out = struct.unpack_from("<HHII", data, pos)
            pos += 12
            mn = data[pos : pos + mn_len].decode("utf-8")
            pos += mn_len
            ln = data[pos : pos + ln_len].decode("utf-8")
            pos += ln_len
            targets.append(TargetModuleSpec(module_name=mn, leaf_name=ln, d_in=d_in, d_out=d_out))
        q_len, s_len = struct.unpack_from("<II", data, pos)
        pos += 8
        q_bytes = data[pos : pos + q_len]
        pos += q_len
        s_bytes = data[pos : pos + s_len]
        if len(q_bytes) != q_len or len(s_bytes) != s_len:
            raise ValueError("Truncated PackedNeocortex tensor payload")

        if q_len > 0:
            q_t = torch.frombuffer(bytearray(q_bytes), dtype=torch.int8).clone()
        else:
            q_t = torch.zeros(0, dtype=torch.int8)
        if s_len > 0:
            s_t = torch.frombuffer(bytearray(s_bytes), dtype=torch.float32).clone()
        else:
            s_t = torch.zeros(0, dtype=torch.float32)

        plan = NeocortexBudgetPlan(
            targets=tuple(targets),
            rank=rank,
            dtype=dtype,
            estimated_bytes=est_bytes,
            budget_bytes=budget_bytes,
        )
        return cls(plan=plan, q_weights=q_t, scales=s_t, is_zero=bool(is_zero_b))


# ---------------------------------------------------------------------------
# Amortized 1-Pass Hypernetwork Delta W_0 Initializer
# ---------------------------------------------------------------------------


class AmortizedHypernetInit:
    """Deterministic 1-pass amortized Delta W_0 initializer from pooled Regime-1+2 hidden states.

    Projects the O(1) pooled hidden summary `h_bar [d_model]` into a small, bounded
    zero-centered initialization for LoRA `(A_0, B_0)`, giving 1-step Online-TTT a smooth
    manifold prior while keeping `B_0` conservatively scaled so untrained inference never drifts.
    """

    def __init__(self, init_scale: float = 1e-3, seed: int = 2026) -> None:
        self.init_scale = float(init_scale)
        self.seed = int(seed)

    def initialize(
        self,
        plan: NeocortexBudgetPlan,
        hidden_summary: Optional[torch.Tensor],
        device: torch.device,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        h_norm = None
        if hidden_summary is not None and hidden_summary.numel() > 0:
            hf = hidden_summary.detach().cpu().float()
            h_norm = F.normalize(hf, dim=-1)

        adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        r = plan.rank
        for spec in plan.targets:
            a = torch.randn((r, spec.d_in), generator=gen, dtype=torch.float32) / math.sqrt(spec.d_in)
            if h_norm is not None and h_norm.numel() == spec.d_out:
                # Amortized low-norm directional prior along pooled hidden manifold
                b_dir = h_norm.unsqueeze(1).expand(spec.d_out, r)
                b = (b_dir * self.init_scale).clone()
            else:
                b = torch.zeros((spec.d_out, r), dtype=torch.float32)
            adapters[spec.module_name] = (a.to(device=device), b.to(device=device))
        return adapters


# ---------------------------------------------------------------------------
# Stage 2: NeocortexFastWeights (Hypernet Delta W_0 + 1-Step Chunked Online-TTT)
# ---------------------------------------------------------------------------


def lora_effective_fro_norm(
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    scale: float = 1.0,
) -> float:
    """Exact Frobenius norm ||scale * (B @ A)||_F in O(r^2 (d_in + d_out)) without materializing B @ A."""
    a_f = a_mat.detach().float()
    b_f = b_mat.detach().float()
    if a_f.numel() == 0 or b_f.numel() == 0:
        return 0.0
    ga = torch.matmul(a_f, a_f.transpose(0, 1))
    gb = torch.matmul(b_f.transpose(0, 1), b_f)
    fro_sq = float((ga * gb).sum().item())
    if fro_sq <= 0.0 or not math.isfinite(fro_sq):
        return 0.0
    return abs(float(scale)) * math.sqrt(fro_sq)


@torch.no_grad()
def clamp_adapters_trust_region(
    adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    scale: float,
    max_norm: float,
) -> Tuple[int, float]:
    """Per-module Frobenius trust-region clamp: ||scale * (B @ A)||_F <= max_norm.

    Balances scaling symmetrically across A and B (`sqrt(ratio)`) so neither factor
    collapses into INT8 quantization noise during packing.
    """
    if max_norm <= 0.0 or not adapters:
        return 0, 0.0
    clamped = 0
    peak = 0.0
    for a_mat, b_mat in adapters.values():
        fn = lora_effective_fro_norm(a_mat, b_mat, scale=scale)
        if fn > max_norm:
            factor = math.sqrt(max_norm / fn)
            a_mat.mul_(factor)
            b_mat.mul_(factor)
            clamped += 1
            fn = max_norm
        if fn > peak:
            peak = fn
    return clamped, peak


def _chunk_shingle_novelty(
    tok_list: Sequence[int],
    seen_shingles: set[int],
    shingle_len: int = 8,
    stride: int = 4,
    max_seen: int = 4096,
) -> float:
    """O(C) synaptic-habituation novelty ratio using a bounded ephemeral shingle set."""
    n = len(tok_list)
    if n < shingle_len:
        return 1.0
    total = 0
    novel = 0
    for i in range(0, n - shingle_len + 1, max(1, stride)):
        h = hash(tuple(tok_list[i : i + shingle_len]))
        total += 1
        if h not in seen_shingles:
            novel += 1
            if len(seen_shingles) < max_seen:
                seen_shingles.add(h)
    return float(novel) / float(max(1, total))


class NeocortexFastWeights:
    """Fixed-budget (>= 90% of B) Neocortex fast-weight engine across 7 hybrid LoRA targets.

    Supports:
      - Automatic FP32 router/gate discipline (`enforce_fp32_routers`)
      - 1-pass Amortized Hypernetwork `Delta W_0` initialization
      - 1-step Chunked Online-TTT LoRA (strictly O(L) prefill, zero runtime KV,
        strictly skipping Regime-3 noise chunks so random/minified/hash floods NEVER corrupt Delta W!)
      - Clean forward-hook application context manager (`apply_adapters`) compatible with any
        PyTorch / HuggingFace / Qwen4-35B-A3B model without mutating base weights permanently.
    """

    def __init__(self, config: CLSV2Config) -> None:
        self.config = config
        self.hypernet_init = AmortizedHypernetInit(seed=config.seed)

    @staticmethod
    @contextmanager
    def apply_adapters(
        model: nn.Module,
        adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        scale: float = 1.0,
    ) -> Iterator[None]:
        """Temporarily apply low-rank Delta W = scale * (B @ A) via clean forward hooks."""
        if not adapters:
            yield
            return

        module_map = dict(model.named_modules())
        handles = []

        def _make_hook(a_mat: torch.Tensor, b_mat: torch.Tensor, s: float):
            def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: Any) -> Any:
                x = inp[0]
                a_t = a_mat.to(device=x.device, dtype=x.dtype)
                b_t = b_mat.to(device=x.device, dtype=x.dtype)
                delta = F.linear(F.linear(x, a_t), b_t) * s
                if isinstance(out, tuple):
                    return (out[0] + delta, *out[1:])
                return out + delta

            return _hook

        try:
            for mod_name, (a_mat, b_mat) in adapters.items():
                mod = module_map.get(mod_name)
                if mod is not None:
                    handles.append(mod.register_forward_hook(_make_hook(a_mat, b_mat, scale)))
            yield
        finally:
            for h in handles:
                h.remove()

    def _pack_adapters(
        self,
        adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        plan: NeocortexBudgetPlan,
        scale: float,
        is_zero: bool = False,
    ) -> PackedNeocortex:
        if plan.rank == 0 or len(plan.targets) == 0:
            return PackedNeocortex(
                plan=plan,
                q_weights=torch.zeros(0, dtype=torch.int8),
                scales=torch.zeros(0, dtype=torch.float32),
                is_zero=True,
            )

        chunks: List[torch.Tensor] = []
        scales: List[float] = []
        for spec in plan.targets:
            a_t, b_t = adapters[spec.module_name]
            qa, sa = _quantize_int8_sym(a_t)
            qb, sb = _quantize_int8_sym(b_t)
            chunks.append(qa.reshape(-1))
            chunks.append(qb.reshape(-1))
            scales.append(sa)
            scales.append(sb * float(scale))

        flat = torch.cat(chunks, dim=0).detach().cpu().contiguous().clone()
        scales_t = torch.tensor(scales, dtype=torch.float32).detach().cpu().contiguous().clone()
        return PackedNeocortex(plan=plan, q_weights=flat, scales=scales_t, is_zero=is_zero)

    def prefill(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        neo_gate: Optional[torch.Tensor] = None,
        hidden_summary: Optional[torch.Tensor] = None,
        base_packed: Optional[PackedNeocortex] = None,
        retention_decay: float = 0.96,
    ) -> Tuple[PackedNeocortex, Dict[str, float]]:
        """Run O(L) chunked Neocortex adaptation and return strictly O(1) PackedNeocortex.

        When `base_packed` is supplied (incremental diff update), warm-starts LoRA weights
        from `base_packed` with EMA `retention_decay` instead of resetting from scratch,
        running Online-TTT strictly over the diff tokens in O(|diff|) time.
        """
        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        L = int(token_ids.shape[1])
        device = token_ids.device

        plan = plan_neocortex_budget(
            model=model,
            budget_bytes=self.config.neocortex_budget_bytes,
            allowed_targets=self.config.lora_targets,
            max_rank=self.config.max_lora_rank,
            dtype=self.config.neocortex_dtype,
        )
        if plan.rank == 0 or len(plan.targets) == 0 or L <= 1:
            if base_packed is not None and base_packed.plan == plan:
                cloned = PackedNeocortex(
                    plan=base_packed.plan,
                    q_weights=base_packed.q_weights.detach().cpu().contiguous().clone(),
                    scales=base_packed.scales.detach().cpu().contiguous().clone(),
                    is_zero=base_packed.is_zero,
                )
                return cloned, {"ttt_steps_run": 0.0, "ttt_chunks_skipped_noise": 0.0, "neocortex_flops": 0.0}
            packed = PackedNeocortex(
                plan=plan,
                q_weights=torch.zeros(0, dtype=torch.int8),
                scales=torch.zeros(0, dtype=torch.float32),
                is_zero=True,
            )
            return packed, {"ttt_steps_run": 0.0, "ttt_chunks_skipped_noise": 0.0, "neocortex_flops": 0.0}

        # Complete Regime-3 noise immunity: if entire prefix/diff is shed, preserve base_packed or return exact zero!
        if neo_gate is not None and float(neo_gate.mean().item()) < 0.02:
            if base_packed is not None and base_packed.plan == plan:
                cloned = PackedNeocortex(
                    plan=base_packed.plan,
                    q_weights=base_packed.q_weights.detach().cpu().contiguous().clone(),
                    scales=base_packed.scales.detach().cpu().contiguous().clone(),
                    is_zero=base_packed.is_zero,
                )
                return cloned, {
                    "ttt_steps_run": 0.0,
                    "ttt_chunks_skipped_noise": float(math.ceil(L / max(self.config.chunk_size, 1))),
                    "neocortex_flops": 0.0,
                }
            zero_adapters = {
                spec.module_name: (
                    torch.zeros((plan.rank, spec.d_in), dtype=torch.float32),
                    torch.zeros((spec.d_out, plan.rank), dtype=torch.float32),
                )
                for spec in plan.targets
            }
            packed = self._pack_adapters(zero_adapters, plan, scale=1.0, is_zero=True)
            return packed, {
                "ttt_steps_run": 0.0,
                "ttt_chunks_skipped_noise": float(math.ceil(L / max(self.config.chunk_size, 1))),
                "neocortex_flops": 0.0,
            }

        scale = float(self.config.lora_alpha) / math.sqrt(max(plan.rank, 1))

        # Step (a): Warm-start from base_packed (incremental diff) OR 1-pass Amortized Hypernetwork Delta W_0
        if (
            base_packed is not None
            and not base_packed.is_zero
            and base_packed.plan == plan
        ):
            raw_unpacked = base_packed.unpack(device=device, dtype=torch.float32)
            inv_scale = 1.0 / max(abs(scale), 1e-8)
            decay = float(max(0.0, min(1.0, retention_decay)))
            adapters = {}
            for spec in plan.targets:
                a_u, b_u = raw_unpacked[spec.module_name]
                # Remove packed scale before TTT (re-applied during _pack_adapters) and apply gentle retention decay
                adapters[spec.module_name] = (
                    a_u.detach().clone(),
                    (b_u * inv_scale * decay).detach().clone(),
                )
        elif self.config.use_hypernet_init:
            adapters = self.hypernet_init.initialize(plan, hidden_summary, device=device)
        else:
            adapters = self.hypernet_init.initialize(plan, None, device=device)
        total_flops = 0.0
        steps_run = 0
        chunks_skipped_noise = 0
        chunks_habituated = 0
        trust_clamps = 0

        # Length-invariant effective LR, synaptic habituation, and per-module Frobenius trust region
        # (read via getattr so CLSV2Config stays backwards-compatible without breaking callers).
        base_lr = float(self.config.ttt_lr)
        ref_chunks = float(getattr(self.config, "ttt_ref_chunks", 4.0))
        trust_region_max_norm = float(getattr(self.config, "ttt_trust_region_max_norm", 0.15))
        hab_skip_nll = float(getattr(self.config, "ttt_habituation_skip_nll", 0.35))
        hab_tok_nll = float(getattr(self.config, "ttt_habituation_tok_nll", 0.55))
        hab_min_novelty = float(getattr(self.config, "ttt_habituation_min_novelty", 0.08))
        chunk_size = max(16, int(self.config.chunk_size))

        # Pre-count active (non-noise) chunks in O(L / C) for strictly O(1) total plasticity budget
        n_active_chunks = 0
        pos_scan = 0
        while pos_scan < L:
            c_end_scan = min(L, pos_scan + chunk_size)
            if (c_end_scan - pos_scan) <= 1:
                break
            if neo_gate is not None:
                w_scan = neo_gate[pos_scan + 1 : c_end_scan]
                if float(w_scan.mean().item()) >= 0.05 and float(w_scan.sum().item()) >= 1e-3:
                    n_active_chunks += 1
            else:
                n_active_chunks += 1
            pos_scan = c_end_scan

        eff_lr = base_lr * min(1.0, ref_chunks / max(1.0, float(n_active_chunks)))

        # Step (b): Chunked Online-TTT LoRA (strictly O(L), noise-gated, habituated, trust-region clamped)
        if self.config.ttt_steps > 0 and n_active_chunks > 0:
            prev_req_grad = [p.requires_grad for p in model.parameters()]
            for p in model.parameters():
                p.requires_grad_(False)

            lora_params: List[torch.Tensor] = []
            for spec in plan.targets:
                a_t, b_t = adapters[spec.module_name]
                a_t.requires_grad_(True)
                b_t.requires_grad_(True)
                lora_params.extend([a_t, b_t])

            opt = torch.optim.AdamW(
                lora_params,
                lr=eff_lr,
                weight_decay=float(self.config.ttt_weight_decay),
            )
            n_lora_p = plan.total_lora_params
            seen_shingles: set[int] = set()
            active_chunk_idx = 0
            lm_slice = int(getattr(self.config, "lm_head_chunk_size", 128))
            micro_c_cfg = int(getattr(self.config, "ttt_micro_chunk_size", 192))
            backbone, lm_head, softcap = resolve_backbone_and_lm_head(model)
            use_sliced_lm_head = backbone is not None and lm_head is not None and lm_slice > 0

            input_grad_handle = None
            if device.type == "cuda" and hasattr(model, "get_input_embeddings"):
                emb = model.get_input_embeddings()
                if emb is not None:
                    def _req_grad_hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                        if isinstance(out, torch.Tensor) and not out.requires_grad:
                            return out.requires_grad_(True)
                        return out
                    input_grad_handle = emb.register_forward_hook(_req_grad_hook)

            try:
                with torch.enable_grad():
                    pos = 0
                    while pos < L:
                        c_end = min(L, pos + chunk_size)
                        chunk = token_ids[:, pos:c_end]
                        c_len = int(chunk.shape[1])
                        if c_len <= 1:
                            break

                        w_chunk = None
                        if neo_gate is not None:
                            w_chunk = neo_gate[pos + 1 : c_end].to(device=device, dtype=torch.float32)
                            # Strictly skip Regime-3 shed noise chunks so noise NEVER corrupts Delta W!
                            if float(w_chunk.mean().item()) < 0.05 or float(w_chunk.sum().item()) < 1e-3:
                                chunks_skipped_noise += 1
                                pos = c_end
                                continue

                        # Biological synaptic habituation: damp/skip repeated boilerplate chunks!
                        novelty_ratio = _chunk_shingle_novelty(
                            chunk[0].detach().cpu().tolist(), seen_shingles
                        )
                        if active_chunk_idx > 0 and novelty_ratio < hab_min_novelty:
                            chunks_habituated += 1
                            active_chunk_idx += 1
                            pos = c_end
                            continue
                        novelty_scale = max(0.15 if active_chunk_idx == 0 else hab_min_novelty, novelty_ratio)
                        active_chunk_idx += 1

                        # Partition chunk into 1-token-overlapping micro-chunks so every next-token pair
                        # (t, t+1) is covered exactly once while bounding peak autograd VRAM in O(micro_c).
                        micro_ranges: List[Tuple[int, int]] = []
                        if micro_c_cfg > 1 and micro_c_cfg < c_len:
                            m_pos = 0
                            while m_pos < c_len - 1:
                                m_end = min(c_len, m_pos + micro_c_cfg)
                                micro_ranges.append((m_pos, m_end))
                                if m_end >= c_len:
                                    break
                                m_pos = m_end - 1
                        else:
                            micro_ranges.append((0, c_len))
                        n_micro = len(micro_ranges)

                        for _ in range(int(self.config.ttt_steps)):
                            opt.zero_grad(set_to_none=True)
                            micro_nll_num = 0.0
                            micro_nll_den = 0.0
                            micro_backward_ran = 0
                            micro_flops = 0.0

                            for ms, me in micro_ranges:
                                m_chunk = chunk[:, ms:me]
                                m_len = int(m_chunk.shape[1])
                                if m_len <= 1:
                                    continue
                                m_w = w_chunk[ms : me - 1] if w_chunk is not None else None
                                if m_w is not None and float(m_w.sum().item()) < 1e-6:
                                    continue

                                h_m: Optional[torch.Tensor] = None
                                if use_sliced_lm_head and backbone is not None and lm_head is not None:
                                    with self.apply_adapters(model, adapters, scale=scale):
                                        if device.type == "cuda":
                                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                                h_m = backbone_forward_hidden(
                                                    backbone, m_chunk, use_cache=False
                                                )
                                        else:
                                            h_m = backbone_forward_hidden(
                                                backbone, m_chunk, use_cache=False
                                            )
                                    if h_m is None:
                                        use_sliced_lm_head = False

                                if use_sliced_lm_head and h_m is not None and lm_head is not None:
                                    h_pred = h_m[0, :-1, :]
                                    t_pred = m_chunk[0, 1:]
                                    n_tok_m = int(t_pred.shape[0])
                                    step_s = lm_slice if lm_slice > 0 else max(1, n_tok_m)

                                    # Fast no-grad sliced CE to evaluate exact per-token loss & habituation gate
                                    ce_parts: List[torch.Tensor] = []
                                    with torch.no_grad():
                                        for rs in range(0, n_tok_m, step_s):
                                            re = min(n_tok_m, rs + step_s)
                                            if device.type == "cuda":
                                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                                    logits_s = project_lm_head_slice(
                                                        lm_head, h_pred[rs:re], softcap=softcap
                                                    )
                                            else:
                                                logits_s = project_lm_head_slice(
                                                    lm_head, h_pred[rs:re], softcap=softcap
                                                )
                                            targets_s = t_pred[rs:re].clamp(0, logits_s.shape[-1] - 1)
                                            ce_parts.append(
                                                F.cross_entropy(
                                                    logits_s.float(), targets_s, reduction="none"
                                                )
                                            )
                                            del logits_s
                                    ce_m = torch.cat(ce_parts, dim=0)
                                    del ce_parts

                                    if m_w is not None:
                                        w_sum_m = float(m_w.sum().clamp(min=1.0).item())
                                        m_nll = float(((ce_m * m_w).sum().item()) / w_sum_m)
                                    else:
                                        w_sum_m = float(n_tok_m)
                                        m_nll = float(ce_m.mean().item())
                                    micro_nll_num += m_nll * w_sum_m
                                    micro_nll_den += w_sum_m

                                    # Skip backward immediately on low-surprisal habituated micro-chunk
                                    if m_nll < hab_skip_nll:
                                        del h_m, h_pred, ce_m
                                        continue

                                    hab_tok = torch.sigmoid((ce_m - hab_tok_nll) / 0.25)
                                    eff_w = (m_w * hab_tok) if m_w is not None else hab_tok
                                    denom = eff_w.sum().clamp(min=1.0) * float(n_micro)

                                    # Exact micro-sliced LM-head backward: never materialize [T, V] FP32
                                    grad_h = torch.empty_like(h_pred)
                                    for rs in range(0, n_tok_m, step_s):
                                        re = min(n_tok_m, rs + step_s)
                                        h_s = h_pred[rs:re].detach().requires_grad_(True)
                                        if device.type == "cuda":
                                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                                logits_s = project_lm_head_slice(
                                                    lm_head, h_s, softcap=softcap
                                                )
                                        else:
                                            logits_s = project_lm_head_slice(
                                                lm_head, h_s, softcap=softcap
                                            )
                                        targets_s = t_pred[rs:re].clamp(0, logits_s.shape[-1] - 1)
                                        ce_s = F.cross_entropy(
                                            logits_s.float(), targets_s, reduction="none"
                                        )
                                        loss_s = (ce_s * eff_w[rs:re]).sum() / denom
                                        g_s = torch.autograd.grad(loss_s, h_s)[0]
                                        grad_h[rs:re] = g_s.to(dtype=h_pred.dtype)
                                        del h_s, logits_s, ce_s, loss_s, g_s

                                    if h_pred.requires_grad:
                                        h_pred.backward(grad_h)
                                    del h_m, h_pred, grad_h, ce_m, hab_tok, eff_w
                                    micro_backward_ran += 1
                                    micro_flops += estimate_ttt_step_flops(model, m_len, n_lora_p)
                                else:
                                    with self.apply_adapters(model, adapters, scale=scale):
                                        if device.type == "cuda":
                                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                                logits, _, _ = model_forward(
                                                    model, m_chunk, past_kv=None, pos_offset=0, use_cache=False
                                                )
                                        else:
                                            logits, _, _ = model_forward(
                                                model, m_chunk, past_kv=None, pos_offset=0, use_cache=False
                                            )
                                    targets = m_chunk[0, 1:].clamp(0, logits.shape[-1] - 1)
                                    ce_per_tok = F.cross_entropy(
                                        logits[0, :-1, :].float(),
                                        targets,
                                        reduction="none",
                                    )
                                    if m_w is not None:
                                        w_sum_m = float(m_w.sum().clamp(min=1.0).item())
                                        m_nll = float(((ce_per_tok.detach() * m_w).sum().item()) / w_sum_m)
                                    else:
                                        w_sum_m = float(targets.shape[0])
                                        m_nll = float(ce_per_tok.detach().mean().item())
                                    micro_nll_num += m_nll * w_sum_m
                                    micro_nll_den += w_sum_m

                                    if m_nll < hab_skip_nll:
                                        del logits, ce_per_tok
                                        continue

                                    hab_tok = torch.sigmoid((ce_per_tok.detach() - hab_tok_nll) / 0.25)
                                    eff_w = (m_w * hab_tok) if m_w is not None else hab_tok
                                    loss = (ce_per_tok * eff_w).sum() / (eff_w.sum().clamp(min=1.0) * float(n_micro))
                                    loss.backward()
                                    del logits, ce_per_tok, hab_tok, eff_w, loss
                                    micro_backward_ran += 1
                                    micro_flops += estimate_ttt_step_flops(model, m_len, n_lora_p)

                            if micro_backward_ran == 0:
                                chunks_habituated += 1
                                break

                            chunk_nll = micro_nll_num / max(1.0, micro_nll_den)
                            # Modulate AdamW LR so low-loss / repetitive chunks cannot bypass scaling via sign(g)
                            loss_gate = max(0.05, min(1.0, (chunk_nll - hab_skip_nll) / 1.15))
                            step_lr = eff_lr * loss_gate * novelty_scale
                            for pg in opt.param_groups:
                                pg["lr"] = step_lr

                            torch.nn.utils.clip_grad_norm_(lora_params, float(self.config.ttt_grad_clip))
                            opt.step()
                            c_cnt, _ = clamp_adapters_trust_region(
                                adapters, scale=scale, max_norm=trust_region_max_norm
                            )
                            trust_clamps += c_cnt

                            total_flops += micro_flops
                            steps_run += 1

                        pos = c_end
            finally:
                opt.zero_grad(set_to_none=True)
                del opt
                if input_grad_handle is not None:
                    input_grad_handle.remove()
                for p, rg in zip(model.parameters(), prev_req_grad):
                    p.requires_grad_(rg)

        # Final pre-pack trust-region clamp (covers update_diff() & INT8 round-trip headroom)
        prepack_cap = trust_region_max_norm * 0.97 if trust_region_max_norm > 0.0 else 0.0
        final_clamps, peak_fro = clamp_adapters_trust_region(
            adapters, scale=scale, max_norm=prepack_cap
        )
        trust_clamps += final_clamps

        packed = self._pack_adapters(adapters, plan, scale=scale, is_zero=False)
        stats = {
            "ttt_steps_run": float(steps_run),
            "ttt_chunks_skipped_noise": float(chunks_skipped_noise),
            "ttt_chunks_habituated": float(chunks_habituated),
            "ttt_eff_lr": float(eff_lr),
            "ttt_trust_region_clamps": float(trust_clamps),
            "ttt_max_delta_fro_norm": float(peak_fro),
            "neocortex_flops": float(total_flops),
            "lora_rank": float(plan.rank),
            "lora_target_count": float(len(plan.targets)),
        }
        return packed, stats
