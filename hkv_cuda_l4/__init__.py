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
    # triton_dequant
    "TRITON_AVAILABLE": (".triton_dequant", "TRITON_AVAILABLE"),
    "dequant_kv_blocks_triton": (".triton_dequant", "dequant_kv_blocks_triton"),
    "dequant_kv_blocks_torch": (".triton_dequant", "dequant_kv_blocks_torch"),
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
