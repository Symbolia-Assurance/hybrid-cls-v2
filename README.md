# HKV-CUDA-L4

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Triton 3.x](https://img.shields.io/badge/Triton-3.x-76B900.svg)](hkv_cuda_l4/triton_dequant.py)

Long-context inference breaks down on a simple physical constraint: attention memory grows with every token a model reads, until a 48 GB GPU runs out of room after a handful of repositories.

`hkv_cuda_l4` holds a 35B hybrid model (`Qwen4-35B-A3B-TableFree`) flat in memory and serves it fast on a single 48 GB NVIDIA L40S:

- **Constant-VRAM NVMe L4 storage (`O_DIRECT`):** `0 B` of GPU memory per idle repository, `~109 MiB` flat active GPU state from `16K` to `133K` tokens, `0 B` permanent host RAM, and `O(|diff|)` file-aligned commit updates (`116×–220×` faster, `0%` stale ghosting).
- **Single-L40S `128K` serving helpers (`vLLM v1`):** Bounded `128K` DFlash 2 RoPE overlays, `SupportsHMA` HMAC-signed multi-tenant routing, zero-thinking wire normalization, and zero-fork 1-token static-prefix priming reaching **`1,371.65 tok/s` (`B=32`)** and **`202.8 ms` `B=1` p50** with **`0.0 MiB`** cycle-2 VRAM drift.

Built on the NVMe L4 paging design introduced in Ash Hart's MIT-licensed [HorizonKV (HKV)](https://github.com/ashhart/HKV). The earlier `hybrid_cls_v2/` package remains in the repository for backwards compatibility.

---

## How it works

Think of the engine as a four-part office:

- **The desk (VRAM).** Holds only what the model needs for the active step. In standalone NVMe mode that is `~109 MiB` flat across `16K → 133K` tokens (the `61.88 MiB` linear DeltaNet state, pinned anchors, recent tail, and fetched query blocks); idle repositories take `0 B`. In compiled `vLLM v1` serving on one L40S, Online `MXFP4` Marlin routed experts + `FP8` linears (`21.09 GiB`), bounded `128K` DFlash 2 RoPE (`256 MiB`), Triton `ReplaySSM` (`2.38 GiB`), and 1-token static-prefix priming leave `18.19 GiB` of live KV cache (`444,188` tokens) with full CUDA graphs.
- **The filing cabinet (NVMe L4, `O_DIRECT`).** Stores exact `int8` K/V pages on local SSD (`4 KiB`-aligned, extent-coalesced up to `256 KiB`), indexed by Qwen4's native `QSAIndexer` with single-pass contiguous scanning, signed-weight hardened Level-2 `DC-Box` Super-Boxes, and 1-read `hot_state.bin` cold open (`1,480 → 1` read). On edits, `update_diff()` masks old file blocks to `-inf`, restores the linear state and live rolling window, and appends only changed files into child segments while parent files stay immutable. Partitions isolate tenants via CSPRNG/env HMAC secrets, fail-closed signed `kv_transfer_params`, and monotonic AES-256-GCM AEAD with `< 1 µs` crypto-shredding.
- **The back room (optional cold store).** High-entropy noise (base64 blobs, hex walls, minified bundles) can be shed upfront (`AmbientNoiseCompactor`, `PythonLockfileASTCompactor`) into `# L<line>: [noise_shed:... sha256=...]` pointers so raw bytes stay fetchable on demand without `~2,700×` KV expansion.
- **The prefetcher.** Frozen, unmodified `Qwen4-35B-A3B` already reaches `KL = 0.0498` at `top_k = 64` (`8×` less NVMe traffic) through zero-retraining adaptive tail-mass widening (`64 → 128 → 256 → 512`). One optional `13 s` post-training step freezes the base model (`0` base grads) and trains a `0.054%` (`20.97 MiB` fp16) projection to prefetch pages three layers ahead (`53.4% → 99.5%` witness coverage). Any miss falls back to exact synchronous `O_DIRECT` fetch or widens up to `512`.

---

## Single-L40S `128K` serving (`vLLM 0.36.0rc1`)

Measured live on one 48 GB NVIDIA L40S (`Qwen4-35B-A3B-TableFree`, `131,072` context, `enable_thinking=False`, structured JSON outputs, `496/496` OK, `100%` schema-valid, `0` false holds, `0` errors).
Receipt: [`benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json`](benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json).

| Concurrency | FP8 baseline | `MXFP4` + `DFlash 2` + `ReplaySSM` | `+ 1-tok static prime` | Speedup vs. FP8 | Cached prompt tokens |
|---|---:|---:|---:|---:|---|
| **`B=1` p50** | `391.1 ms` | `238.9 ms` | **`202.8 ms`** | **`1.93×`** | `5,632` (`89.0%–92.7%`) |
| **`B=8`** | `248 tok/s` | `423.0 tok/s` | **`631.9 tok/s`** (`337.1 ms` p50) | **`2.55×`** | `11,264` (`89.5%–92.6%`) |
| **`B=16`** | `341 tok/s` | `661.1 tok/s` | **`985.6 tok/s`** (`430.3 ms` p50) | **`2.89×`** | `22,528` (`89.4%–92.6%`) |
| **`B=32` peak** | `391.7 tok/s` | `817.5 tok/s` | **`1,371.65 tok/s`** (`662.0 ms` p50) | **`3.50×`** | **`45,056 / 45,056` (`100%` oracle)** |
| **`B=64`** | — | `771.7 tok/s` | **`1,071.6 tok/s`** | — | `58,496` |

On hybrid DeltaNet models, stock vLLM records a recurrent prefix checkpoint only at `floor((prompt_tokens - 1) / 64) * 64`. When a dynamic query suffix crosses the next 64-token boundary, sibling queries over the same static document miss that checkpoint. Sending one `max_tokens=1` prime over the static prefix (`build_static_prefix_prime_payload()`, `~125 ms` one-time cost) aligns the checkpoint cleanly on stock vLLM — raising `B=32` throughput `1.64×` in the same run's matched `c1` primed (`1,371.65 tok/s`) vs. `c2` unprimed (`836.98 tok/s`) check. Across all `248` Cycle-2 requests (`B=1..64`), device memory stayed flat at **`42,001.0 → 42,001.0 MiB` (`0.0 MiB` drift)**.

---

## Constant-VRAM NVMe L4 memory & benchmarks (35B, single L40S)

| Memory tier | Measured size | Notes |
|---|---:|---|
| **Idle GPU VRAM (per stored repo)** | **`0 B`** | Linear SSM (`61.88 MiB`) and KV blocks live on NVMe when idle. |
| **Active GPU session (full sum)** | **`108.9–109.7 MiB`** | Flat `16k → 133k`: `hot=5.00` + `tail=5.00` + `dec=37.0–37.8` + `ssm=61.88 MiB`. |
| **Query peak VRAM (`16k → 133k`)** | **`20.86 GiB`** | Constant across `8×` context growth (`23.69 GiB` peak during prefill vs. `24.39 GiB` stock at `8k`). |
| **Host RAM (`0 MiB` LRU mode)** | **`0 B` index** | `0 B–16 KiB` RSS drift across `32k → 133k`. Optional `64 MiB` `.idx` LRU cuts TTFT. |
| **NVMe L4 disk (`O_DIRECT`)** | **`~10.5 KiB / tok`** | `int8`: `231.5 MiB` (`16k`) → `402.1 MiB` (`32k`) → `743.3 MiB` (`66k`) → `1,424.5 MiB` (`133k`). |

All standalone suites below run on one 48 GB NVIDIA L40S + local NVMe (`O_DIRECT=True`, `transformers 5.27.1`, `Triton 3.9.0`, `fla 0.5.1`, `enable_thinking=False`, without compiled `causal_conv1d`/`flash_attn`).
CI-verified receipt (`scripts/verify_receipts.py`, `73/73` cells): [`benchmarks/results/l40s_hkv_cuda_v100_results.json`](benchmarks/results/l40s_hkv_cuda_v100_results.json).

### 1. Parity vs. Stock Full KV (`8,300` Tokens, Suite 1)

| Metric | Stock `Qwen4-35B-A3B` | `HKV-CUDA-L4` | Notes |
|---|---:|---:|---|
| **Generated tokens (`24` tok)** | baseline | **`100%` (`24 / 24`)** | Bit-for-bit identical output |
| **Top-1 match / Top-5 overlap** | baseline | **`True` / `0.80`** | `5 / 5` (`100%`) top-1 match across `8k`, `32k`, `64k` |
| **Logit cosine / Next-token KL** | `1.000` / `0.000` | **`0.9760` / `0.1009`** | `0.9815` (`0.031` KL) @ `32k`; `0.9807` (`0.028` KL) @ `64k` |
| **Repo prefill (`8,300` tok)** | `25,024 ms` | **`3,292 ms` (`7.6×`)** | Native `QSAIndexer` (`10 / 10` layers) |
| **Peak VRAM** | `24.39 GiB` | **`23.69 GiB`** | Active session state: `109.46 MiB` |

### 2. `16k → 133k` Memory & Decode Scaling (Suite 2)

| Context `L` | Active GPU State | Query Peak VRAM | NVMe Disk | RSS Drift (`0 MiB` LRU) | `0 MiB` LRU *(Uncached / Amort-16)* | `64 MiB` LRU *(Uncached / Amort-16)* |
|---:|---:|---:|---:|---:|---:|---:|
| `16,588` | `108.92 MiB` | `20.86 GiB` | `231.5 MiB` | `+4.0 MiB` | `2.13` / **`8.92 tok/s`** | `2.51` / **`9.08 tok/s`** |
| `33,272` | `109.07 MiB` | `20.86 GiB` | `402.1 MiB` | `0 B` | `2.08` / **`7.59 tok/s`** | `2.31` / **`9.02 tok/s`** |
| `66,636` | `109.66 MiB` | `20.86 GiB` | `743.3 MiB` | `+8 KiB` | `2.08` / **`8.67 tok/s`** | `2.24` / **`7.84 tok/s`** |
| `133,256` | **`109.70 MiB`** | **`20.86 GiB`** | `1,424.5 MiB` | `+16 KiB` | `1.89` / **`8.66 tok/s`** | `2.31` / **`8.99 tok/s`** |

### 3. Multi-File Codebase + `update_diff()` Zero-Ghosting (Suite 3)

Modifies 2 buried files (`src/auth/policy.py`: `80 → 95`, `Cargo.lock`: `rsa → ml-kem-768`) via `engine.update_diff()`:

| Context `L` | Full Prefill → `update_diff()` | Speedup | Tombstoned Selected | Day-0 → Post-Diff Outputs | Recall / Ghost / False Holds |
|---:|---:|---:|---:|---|---|
| `33,280` | `16,703 ms` → **`443 ms`** | **`37.7×`** | **`0`** (`69` masked) | `80`, `rsa` (`DISPROVEN`) → `95`, `ml-kem-768` (`HOLDS`) | **`1.00` / `0.00` / `0`** |
| `66,520` | `40,078 ms` → **`345 ms`** | **`116.1×`** | **`0`** (`69` masked) | `80`, `rsa` (`DISPROVEN`) → `95`, `ml-kem-768` (`HOLDS`) | **`1.00` / `0.00` / `0`** |

### 4. 4-Way Concurrent Multi-Tenant Isolation (Suite 4, `8,192` Tokens)

Four concurrent threads query two distinct tenant partitions over shared `O_RDONLY | O_DIRECT` `ReaderHandle`s:
- `io_errors = 0`, `cross_tenant_bleeds = 0`, **`logit_cosine = 1.000000`** (`max_abs_diff = 0.0` vs. sequential ground truth across all 4 workers).
- Wrong HMAC key raises `PartitionTamperError` and fails closed (`verdict = "NOT_ESTABLISHED"`).

*Latest standalone `v1.3.1` L40S receipt ([`l40s_hkv_cuda_v131_results.json`](benchmarks/results/l40s_hkv_cuda_v131_results.json)):* extent-coalesced `O_DIRECT` reads, contiguous `.idx` scans, and zero-truncation BF16 Tensor-Core disjoint online-softmax prefill reach **`2.2–3.0 tok/s` (`0 MiB` `ri=1`) / `9.0–9.2 tok/s` (`64 MiB` `ri=16`)**, cut `33K–133K` prefill **`18%–23%`**, and hold **`109.1–109.8 MiB`** flat active VRAM with `0` tombstoned selections and `0` cross-tenant bleeds (`124/124` tests passing, including regressions for Issues `#10–#14`).

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
python3 -B scripts/verify_receipts.py \
  --readme README.md \
  --receipt benchmarks/results/l40s_hkv_cuda_v100_results.json
```

### Persistent `O(1)` NVMe L4 + `update_diff()`

```python
from hkv_cuda_l4 import HKVCudaL4Config, NVMeL4BlockStore, Qwen4HKVCudaEngine

cfg = HKVCudaL4Config.for_qwen4_35b(
    nvme_root="/mnt/nvme/hkv_store",
    idx_host_lru_bytes=64 * 1024 * 1024,  # 0 for strict zero host RAM
    decode_refresh_interval=16,           # 1 for every-step NVMe refresh
)
engine = Qwen4HKVCudaEngine(cfg, store=NVMeL4BlockStore(cfg))

handle = engine.prefill_files(
    model, tokenizer,
    files=[("src/auth/policy.py", policy_v0), ("Cargo.lock", lock_v0)],
    tenant_id="org", repo_id="repo", commit_sha="sha-0",
)
res = engine.generate(model, handle, query_ids, max_new_tokens=32)

child = engine.update_diff(
    model, tokenizer,
    parent_handle=handle,
    modified_files=[("src/auth/policy.py", policy_v1)],
    deleted_files=[],
    new_commit_sha="sha-1",
)
```

### `vLLM v1` Connector & Compatibility Helpers

```python
import os
from hkv_cuda_l4 import (
    build_bounded_dflash2_draft_overlay,
    build_static_prefix_prime_payload,
    normalize_self_hosted_vllm_chat_request,
    sign_kv_transfer_params,
)

# 1. Bound stock 1M DFlash 2 draft MRoPE table to serving max_model_len (4,096 -> 128 MiB at 128K)
overlay = build_bounded_dflash2_draft_overlay(
    "/models/RedHatAI--Qwen4-35B-A3B-speculator.dflash2",
    "/tmp/dflash2_overlay_131072",
    max_position_embeddings=131072,
)

# 2. Protect self-hosted vLLM 0.36.0rc1 against silent HIGH-thinking fallback
safe_req = normalize_self_hosted_vllm_chat_request(chat_completion_payload)
prime_req = build_static_prefix_prime_payload(safe_req)

# 3. Signed NVMe L4 multi-tenant routing (SupportsHMA preserves all hybrid KV groups)
kv_params = sign_kv_transfer_params(
    os.environ["HKV_HMAC_SECRET"].encode("utf-8"),
    tenant_id="org", repo_id="repo", commit_sha="sha-1",
)
```

---

## Constraints

- **Standalone PyTorch decode vs. `vLLM v1`:** Eager `transformers` decode with `decode_refresh_interval=1` is NVMe I/O bound (`2.2–3.3 tok/s`; `9.0–9.3 tok/s` at `ri=16`). Production interactive serving runs on compiled `vLLM v1` (`1,371.65 tok/s` `B=32`, `202.8 ms` `B=1`) paired with `HKV-CUDA-L4` for persistent `0 B`-idle-VRAM storage. Note: pinned `vLLM 0.36.0rc1` rejects `--use-replayssm` simultaneously with `--kv-transfer-config`, so keep ReplaySSM and `HKVvLLMConnector` (`SupportsHMA`) on separate worker pools.
- **Self-hosted `vLLM 0.36.0rc1` thinking flag gotcha:** vLLM's Rust OpenAI frontend ignores OpenRouter's nested `{"reasoning": {"effort": "none"}}` and falls back to Qwen4's default high thinking effort unless top-level `"reasoning_effort": "none"` and/or `"chat_template_kwargs": {"enable_thinking": false}` is sent (`normalize_self_hosted_vllm_chat_request()` sets both and fails closed on conflicts).
- **Online `MXFP4` qualification:** Online `MXFP4` Marlin routed experts free `14.06 GiB` of HBM on a 48 GB L40S, forming a distinct numerical baseline that should pass your task's blind evaluation suite before cutover; `FP8` Hybrid APC (`--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`) stays available as a zero-quant-change fallback.
- **MoE routing sensitivity:** On a 40-layer 256-expert NF4 MoE, symmetric `int8` KV quantization shifts occasional top-8 expert boundaries (`0.976–0.981` full-vocab cosine, `0.028–0.101` nats KL) while preserving `24/24` (`100%`) generated token parity. Dense non-MoE models reach `0.999995` cosine (`KL = 1e-6`).
- **Model scope:** `hkv_cuda_l4` targets hybrid linear + sparse full-attention architectures (`Qwen4-35B-A3B` native `QSAIndexer`; JL fallback otherwise). The legacy `hybrid_cls_v2/` package, `paper.pdf`, and earlier receipts remain in the repository.

---

## Receipts & Acknowledgments

- [`l40s_vllm_mxfp4_dflash2_prime_v131_results.json`](benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json) — `128K` single-L40S `vLLM v1` (`MXFP4` + `DFlash 2` + `ReplaySSM` + static-prefix prime + 2-cycle VRAM soak)
- [`l40s_hkv_cuda_v131_results.json`](benchmarks/results/l40s_hkv_cuda_v131_results.json) · [`l40s_hkv_cuda_v130_results.json`](benchmarks/results/l40s_hkv_cuda_v130_results.json) · [`l40s_hkv_cuda_v120_results.json`](benchmarks/results/l40s_hkv_cuda_v120_results.json) · [`l40s_hkv_cuda_v100_results.json`](benchmarks/results/l40s_hkv_cuda_v100_results.json) — standalone 35B `O_DIRECT` NVMe receipts
- [`l40s_hkv_bw_v120_train_receipt.json`](benchmarks/results/l40s_hkv_bw_v120_train_receipt.json) — `13 s` frozen-base 3-layer-ahead lookahead receipt
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md)

Released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Symbolia`). Credits **[HorizonKV (HKV)](https://github.com/ashhart/HKV)** (`Copyright (c) 2026 Ash Hart`, MIT), **MFlashKV** (`saladday1/Qwen4-35B-A3B-MFlashKV`, Apache-2.0), and **DFlash 2** (`RedHatAI/Qwen4-35B-A3B-speculator.dflash2`, Apache-2.0).
