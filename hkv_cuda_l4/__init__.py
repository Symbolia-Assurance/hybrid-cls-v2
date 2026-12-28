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

"""HKV-CUDA-L4: Linux O_DIRECT NVMe L4 KV store & Qwen4-35B-A3B sparse engine."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

from .compactor import (
    AmbientNoiseCompactor,
    CallableCompactor,
    CompactionStats,
    CompositeCompactor,
    IdentityCompactor,
    PrePrefillCompactor,
    PythonLockfileASTCompactor,
    apply_pre_prefill_compactor,
    build_default_noise_and_ast_compactor,
    shannon_entropy_bpb,
    zlib_compressed_bpb,
)
from .config import (
    DEFAULT_HMAC_DEV_SECRET,
    DIRECT_IO_ALIGNMENT,
    QWEN4_35B_FULL_ATTN_LAYERS,
    HKVCudaL4Config,
    ceil_4096,
    ceil_align,
    compute_staggered_refresh_phases,
    count_merged_spans,
    plan_exact_cold_block_tiles,
)
from .crypto import (
    CRYPTO_METADATA_KEY,
    L4_BLOB_MAGIC,
    L4_ENCRYPTION_SCHEME,
    L4_GCM_TAG_BYTES,
    L4_KEY_BYTES,
    L4_NONCE_BYTES,
    L4_SALT_BYTES,
    L4_TAG_RECORD_BYTES,
    L4CryptoUnavailableError,
    L4IntegrityError,
    L4SessionCipher,
    L4ShreddedError,
    crypto_backend_name,
    generate_l4_key,
    key_from_env,
    normalize_l4_key,
)
from .diff_manifest import (
    MANIFEST_SCHEMA_VERSION,
    DiffCommitPlan,
    FileBlockManifest,
    PartitionTamperError,
    SegmentRef,
    build_invalid_block_mask,
    canonical_manifest_bytes,
    compute_partition_id,
    compute_tenant_bucket,
    prepare_diff_commit,
    sign_manifest,
    verify_manifest,
)
from .nvme_store import (
    AlignedBouncePool,
    AlignedBuffer,
    DirectIOTelemetry,
    NVMeL4BlockStore,
    PartitionHandle,
    ReaderHandle,
    WriterSession,
)
from .superbox import (
    HIGHAM_FP32_EPS,
    HOT_STATE_MAGIC,
    HOT_STATE_VERSION,
    SUPERBOX_DEFAULT_GROUP_SIZE,
    HotStateBundle,
    compute_sound_superboxes_raw,
    fp16_scale_ceil,
    higham_margin_coeff,
    pack_hot_state_bundle,
    sbox_record_bytes,
    score_superbox_dc_box_pure,
    select_superboxes_dc_box_torch,
    unpack_hot_state_bundle,
    unpack_superboxes_raw,
)

# Lazy re-exports for CUDA/PyTorch/Triton engine & router modules (owned by qwen4-cuda-dev).
_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # triton_dequant (incl. v1.2.0 fused Split-K INT8 GQA FlashDecode, HorizonKV v0.4.1 MIT)
    "TORCH_AVAILABLE": (".triton_dequant", "TORCH_AVAILABLE"),
    "TRITON_AVAILABLE": (".triton_dequant", "TRITON_AVAILABLE"),
    "compute_splitk_partitions": (".triton_dequant", "compute_splitk_partitions"),
    "dequant_kv_blocks_triton": (".triton_dequant", "dequant_kv_blocks_triton"),
    "dequant_kv_blocks_torch": (".triton_dequant", "dequant_kv_blocks_torch"),
    "flash_decode_int8_gqa": (".triton_dequant", "flash_decode_int8_gqa"),
    "flash_decode_int8_gqa_torch": (".triton_dequant", "flash_decode_int8_gqa_torch"),
    "flash_decode_int8_gqa_triton": (".triton_dequant", "flash_decode_int8_gqa_triton"),
    "quantize_kv_block_int8": (".triton_dequant", "quantize_kv_block_int8"),
    "quantize_index_key_int8": (".triton_dequant", "quantize_index_key_int8"),
    # qwen4_hkv_cuda
    "VALID_PHASES": (".qwen4_hkv_cuda", "VALID_PHASES"),
    "locate_decoder_layers": (".qwen4_hkv_cuda", "locate_decoder_layers"),
    "discover_hybrid_layers": (".qwen4_hkv_cuda", "discover_hybrid_layers"),
    "SSMCheckpoint": (".qwen4_hkv_cuda", "SSMCheckpoint"),
    "extract_ssm_checkpoint": (".qwen4_hkv_cuda", "extract_ssm_checkpoint"),
    "save_ssm_checkpoint": (".qwen4_hkv_cuda", "save_ssm_checkpoint"),
    "load_ssm_checkpoint": (".qwen4_hkv_cuda", "load_ssm_checkpoint"),
    "restore_ssm_into_cache": (".qwen4_hkv_cuda", "restore_ssm_into_cache"),
    "HKVMemoryBreakdown": (".qwen4_hkv_cuda", "HKVMemoryBreakdown"),
    "HKVGenerationResult": (".qwen4_hkv_cuda", "HKVGenerationResult"),
    "QueryDeltaCache": (".qwen4_hkv_cuda", "QueryDeltaCache"),
    "Qwen4HKVCudaEngine": (".qwen4_hkv_cuda", "Qwen4HKVCudaEngine"),
    "ToyQwen4Config": (".qwen4_hkv_cuda", "ToyQwen4Config"),
    "ToyByteTokenizer": (".qwen4_hkv_cuda", "ToyByteTokenizer"),
    "ToyHybridCache": (".qwen4_hkv_cuda", "ToyHybridCache"),
    "ToyQSAIndexer": (".qwen4_hkv_cuda", "ToyQSAIndexer"),
    "ToyQwen4HybridLM": (".qwen4_hkv_cuda", "ToyQwen4HybridLM"),
    # router_bridge
    "VALID_ROUTER_MODES": (".router_bridge", "VALID_ROUTER_MODES"),
    "HKVRouterConfig": (".router_bridge", "HKVRouterConfig"),
    "HKVRouteDecision": (".router_bridge", "HKVRouteDecision"),
    "HKVRouterQueryResult": (".router_bridge", "HKVRouterQueryResult"),
    "HKVAssureBridge": (".router_bridge", "HKVAssureBridge"),
    # vllm_v1_connector (v1.1.0 continuous multi-tenant batching)
    "HAS_VLLM": (".vllm_v1_connector", "HAS_VLLM"),
    "KVConnectorRole": (".vllm_v1_connector", "KVConnectorRole"),
    "KVConnectorMetadata": (".vllm_v1_connector", "KVConnectorMetadata"),
    "KVConnectorBase_V1": (".vllm_v1_connector", "KVConnectorBase_V1"),
    "SupportsHMA": (".vllm_v1_connector", "SupportsHMA"),
    "VALID_CONNECTOR_MODES": (".vllm_v1_connector", "VALID_CONNECTOR_MODES"),
    "BatchRequestStatus": (".vllm_v1_connector", "BatchRequestStatus"),
    "HKVSessionKey": (".vllm_v1_connector", "HKVSessionKey"),
    "HKVSessionEntry": (".vllm_v1_connector", "HKVSessionEntry"),
    "HKVSessionRegistry": (".vllm_v1_connector", "HKVSessionRegistry"),
    "HKVvLLMConnectorConfig": (".vllm_v1_connector", "HKVvLLMConnectorConfig"),
    "HKVRequestLoadSpec": (".vllm_v1_connector", "HKVRequestLoadSpec"),
    "HKVRequestSaveSpec": (".vllm_v1_connector", "HKVRequestSaveSpec"),
    "HKVConnectorMetadata": (".vllm_v1_connector", "HKVConnectorMetadata"),
    "PagedKVBuffer": (".vllm_v1_connector", "PagedKVBuffer"),
    "HKVLayerLoadResult": (".vllm_v1_connector", "HKVLayerLoadResult"),
    "HKVConnectorTelemetry": (".vllm_v1_connector", "HKVConnectorTelemetry"),
    "HKVvLLMConnector": (".vllm_v1_connector", "HKVvLLMConnector"),
    "compute_session_key": (".vllm_v1_connector", "compute_session_key"),
    "sign_kv_transfer_params": (".vllm_v1_connector", "sign_kv_transfer_params"),
    "verify_kv_transfer_params_auth": (".vllm_v1_connector", "verify_kv_transfer_params_auth"),
    "build_static_prefix_prime_payload": (
        ".vllm_v1_connector",
        "build_static_prefix_prime_payload",
    ),
    "normalize_self_hosted_vllm_chat_request": (
        ".vllm_v1_connector",
        "normalize_self_hosted_vllm_chat_request",
    ),
    # shared_page_cache (v1.2.0 MFlashKV-inspired HMAC-isolated shared GPU page cache)
    "CachedPageKey": (".shared_page_cache", "CachedPageKey"),
    "PageCacheBudgetError": (".shared_page_cache", "PageCacheBudgetError"),
    "SharedPageCacheStats": (".shared_page_cache", "SharedPageCacheStats"),
    "SharedGPUPageCache": (".shared_page_cache", "SharedGPUPageCache"),
    "estimate_page_bytes": (".shared_page_cache", "estimate_page_bytes"),
    # async_prefetch (v1.2.0 MFlashKV-inspired 3-layer-ahead async NVMe prefetch + reselection)
    "LookaheadSchedule": (".async_prefetch", "LookaheadSchedule"),
    "PrefetchPlan": (".async_prefetch", "PrefetchPlan"),
    "ReselectionResult": (".async_prefetch", "ReselectionResult"),
    "PrefetchTelemetry": (".async_prefetch", "PrefetchTelemetry"),
    "AsyncLookaheadPrefetcher": (".async_prefetch", "AsyncLookaheadPrefetcher"),
    "build_lookahead_schedule": (".async_prefetch", "build_lookahead_schedule"),
    "compute_lookahead_patch_sha256": (".async_prefetch", "compute_lookahead_patch_sha256"),
    "select_topk_with_tombstone_mask": (".async_prefetch", "select_topk_with_tombstone_mask"),
    "select_adaptive_topk_with_tombstone_mask": (
        ".async_prefetch",
        "select_adaptive_topk_with_tombstone_mask",
    ),
    # speculative_dflash (v1.4.0 Apache-2.0 DFlash 2 parallel block-diffusion speculative decoding)
    "DFLASH2_DEFAULT_MODEL_ID": (".speculative_dflash", "DFLASH2_DEFAULT_MODEL_ID"),
    "DFLASH2_ALT_MODEL_ID": (".speculative_dflash", "DFLASH2_ALT_MODEL_ID"),
    "DFLASH2_QWEN4_TARGET_LAYERS": (".speculative_dflash", "DFLASH2_QWEN4_TARGET_LAYERS"),
    "DFLASH2_DEFAULT_BLOCK_SIZE": (".speculative_dflash", "DFLASH2_DEFAULT_BLOCK_SIZE"),
    "VALID_DRAFT_SAMPLE_METHODS": (".speculative_dflash", "VALID_DRAFT_SAMPLE_METHODS"),
    "DFlash2Config": (".speculative_dflash", "DFlash2Config"),
    "SpeculativeVerifyResult": (".speculative_dflash", "SpeculativeVerifyResult"),
    "SpeculativeStats": (".speculative_dflash", "SpeculativeStats"),
    "DFlash2DecodeResult": (".speculative_dflash", "DFlash2DecodeResult"),
    "DFlash2DraftAdapter": (".speculative_dflash", "DFlash2DraftAdapter"),
    "ExactPrefixMockDrafter": (".speculative_dflash", "ExactPrefixMockDrafter"),
    "HiddenStateTapBank": (".speculative_dflash", "HiddenStateTapBank"),
    "SimulatedHybridState": (".speculative_dflash", "SimulatedHybridState"),
    "DFlash2DrafterLoadError": (".speculative_dflash", "DFlash2DrafterLoadError"),
    "DFlash2HFBlockDrafter": (".speculative_dflash", "DFlash2HFBlockDrafter"),
    "DFlash2SpeculativeDecoder": (".speculative_dflash", "DFlash2SpeculativeDecoder"),
    "verify_speculative_block_greedy": (".speculative_dflash", "verify_speculative_block_greedy"),
    "build_vllm_dflash2_speculative_config": (
        ".speculative_dflash",
        "build_vllm_dflash2_speculative_config",
    ),
    "build_bounded_dflash2_draft_overlay": (
        ".speculative_dflash",
        "build_bounded_dflash2_draft_overlay",
    ),
    "load_dflash2_drafter": (".speculative_dflash", "load_dflash2_drafter"),
}

__all__ = [
    # compactor
    "CompactionStats",
    "PrePrefillCompactor",
    "IdentityCompactor",
    "CallableCompactor",
    "AmbientNoiseCompactor",
    "CompositeCompactor",
    "PythonLockfileASTCompactor",
    "build_default_noise_and_ast_compactor",
    "shannon_entropy_bpb",
    "zlib_compressed_bpb",
    "apply_pre_prefill_compactor",
    # config
    "DIRECT_IO_ALIGNMENT",
    "DEFAULT_HMAC_DEV_SECRET",
    "QWEN4_35B_FULL_ATTN_LAYERS",
    "HKVCudaL4Config",
    "ceil_align",
    "ceil_4096",
    "compute_staggered_refresh_phases",
    "count_merged_spans",
    "plan_exact_cold_block_tiles",
    # crypto (HorizonKV v0.3.0 MIT AES-256-GCM AEAD + instant crypto-shredding)
    "CRYPTO_METADATA_KEY",
    "L4_BLOB_MAGIC",
    "L4_ENCRYPTION_SCHEME",
    "L4_GCM_TAG_BYTES",
    "L4_KEY_BYTES",
    "L4_NONCE_BYTES",
    "L4_SALT_BYTES",
    "L4_TAG_RECORD_BYTES",
    "L4CryptoUnavailableError",
    "L4IntegrityError",
    "L4SessionCipher",
    "L4ShreddedError",
    "crypto_backend_name",
    "generate_l4_key",
    "key_from_env",
    "normalize_l4_key",
    # diff_manifest
    "MANIFEST_SCHEMA_VERSION",
    "PartitionTamperError",
    "SegmentRef",
    "FileBlockManifest",
    "DiffCommitPlan",
    "compute_partition_id",
    "compute_tenant_bucket",
    "canonical_manifest_bytes",
    "sign_manifest",
    "verify_manifest",
    "build_invalid_block_mask",
    "prepare_diff_commit",
    # nvme_store
    "AlignedBuffer",
    "AlignedBouncePool",
    "DirectIOTelemetry",
    "PartitionHandle",
    "WriterSession",
    "ReaderHandle",
    "NVMeL4BlockStore",
    # superbox (v1.1.0 DC-Box + hot_state.bin)
    "SUPERBOX_DEFAULT_GROUP_SIZE",
    "HIGHAM_FP32_EPS",
    "HOT_STATE_MAGIC",
    "HOT_STATE_VERSION",
    "HotStateBundle",
    "fp16_scale_ceil",
    "sbox_record_bytes",
    "higham_margin_coeff",
    "compute_sound_superboxes_raw",
    "unpack_superboxes_raw",
    "score_superbox_dc_box_pure",
    "select_superboxes_dc_box_torch",
    "pack_hot_state_bundle",
    "unpack_hot_state_bundle",
    # lazy CUDA/engine/router exports
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    return getattr(mod, attr_name)
