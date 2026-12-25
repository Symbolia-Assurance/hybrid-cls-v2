# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Hybrid CLS-v2: O(1) Constant-Memory KV-Cache & Fast-Weight Prefill Engine.

Public API exports:
  - Config:      `CLSV2Config`, `DEFAULT_LORA_TARGETS`
  - Stage 1:     `AmbientSurprisalRouter`, `SiteTableExtractor`, `SiteRecord`, `RoutingProfile`
  - Stage 2:     `NeocortexFastWeights`, `PackedNeocortex`, `AmortizedHypernetInit`,
                 `enforce_fp32_routers`, `verify_fp32_routers`, `RouterGuardReport`
  - Stage 3:     `HippocampusEpisodicStore`, `PackedHippocampus`, `SessionKVCache`,
                 `QuantizedKVTensor`, `quantize_kv_cache`
  - Stage 4:     `WholeSymbolSpillBoundary`, `SpillDecision`, `normalize_symbol`
  - Engine:      `CLSV2Engine`, `CLSV2Register`, `CLSV2Session`, `CLSV2QueryResult`,
                 `measure_physical_tensor_bytes`
  - Test Model:  `Qwen4HybridMiniConfig`, `Qwen4HybridMiniModel`
"""

from .config import CLSV2Config, DEFAULT_LORA_TARGETS
from .engine import (
    CLSV2Engine,
    CLSV2QueryResult,
    CLSV2Register,
    CLSV2Session,
    measure_physical_tensor_bytes,
)
from .hippocampus import (
    HippocampusEpisodicStore,
    PackedHippocampus,
    QuantizedKVTensor,
    SessionKVCache,
    quantize_kv_cache,
)
from .model_compat import Qwen4HybridMiniConfig, Qwen4HybridMiniModel, model_forward
from .neocortex import (
    AmortizedHypernetInit,
    NeocortexBudgetPlan,
    NeocortexFastWeights,
    PackedNeocortex,
    RouterGuardReport,
    TargetModuleSpec,
    discover_lora_targets,
    enforce_fp32_routers,
    plan_neocortex_budget,
    verify_fp32_routers,
)
from .router import (
    AmbientSurprisalRouter,
    CandidateSpan,
    DocumentSalienceExtractor,
    RoutingProfile,
    SiteRecord,
    SiteTableExtractor,
    StructuralSalienceExtractor,
    coerce_site_records,
)
from .serving_router import (
    HybridServingRouter,
    RoutedQueryOutput,
    ServingRouteDecision,
    ServingRouterConfig,
)
from .semantic_salience import (
    MinimalSemanticSalienceExtractor,
    SemanticSalienceConfig,
    TokenSalienceSignals,
    compute_distribution_salience,
    merge_intrinsic_and_plugin_candidates,
)
from .spill_boundary import (
    SpillDecision,
    WholeSymbolSpillBoundary,
    normalize_symbol,
)

IntrinsicSalienceConfig = SemanticSalienceConfig
IntrinsicSalienceProfile = TokenSalienceSignals

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "DEFAULT_LORA_TARGETS",
    "CLSV2Config",
    "AmbientSurprisalRouter",
    "DocumentSalienceExtractor",
    "SiteTableExtractor",
    "StructuralSalienceExtractor",
    "MinimalSemanticSalienceExtractor",
    "SemanticSalienceConfig",
    "TokenSalienceSignals",
    "IntrinsicSalienceConfig",
    "IntrinsicSalienceProfile",
    "compute_distribution_salience",
    "merge_intrinsic_and_plugin_candidates",
    "SiteRecord",
    "CandidateSpan",
    "RoutingProfile",
    "coerce_site_records",
    "enforce_fp32_routers",
    "verify_fp32_routers",
    "RouterGuardReport",
    "TargetModuleSpec",
    "NeocortexBudgetPlan",
    "discover_lora_targets",
    "plan_neocortex_budget",
    "AmortizedHypernetInit",
    "NeocortexFastWeights",
    "PackedNeocortex",
    "HippocampusEpisodicStore",
    "PackedHippocampus",
    "QuantizedKVTensor",
    "SessionKVCache",
    "quantize_kv_cache",
    "WholeSymbolSpillBoundary",
    "SpillDecision",
    "normalize_symbol",
    "CLSV2Engine",
    "CLSV2Register",
    "CLSV2Session",
    "CLSV2QueryResult",
    "measure_physical_tensor_bytes",
    "HybridServingRouter",
    "ServingRouterConfig",
    "ServingRouteDecision",
    "RoutedQueryOutput",
    "Qwen4HybridMiniConfig",
    "Qwen4HybridMiniModel",
    "model_forward",
]
