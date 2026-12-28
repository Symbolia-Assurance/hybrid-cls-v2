# HKV-CUDA-L4 + Hybrid CLS-v2: Constant-VRAM NVMe L4 KV-Cache & Single-L40S `128K` Serving Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Triton 3.x](https://img.shields.io/badge/Triton-3.x-76B900.svg)](hkv_cuda_l4/triton_dequant.py)

`hkv_cuda_l4` is a PyTorch + Triton + Linux `O_DIRECT` NVMe L4 KV-cache and high-throughput `vLLM v1` serving toolkit for hybrid linear/full-attention LLMs (`Qwen4-35B-A3B-TableFree`). It pairs a **constant-VRAM `O(1)` NVMe L4 persistence layer** (`0 B` idle GPU VRAM, `~109 MiB` flat active GPU state from `16K` to `133K`, `0 B` permanent host RAM, `O(|diff|)` file-aligned updates) with **zero-fork single-GPU L40S serving primitives** (`build_bounded_dflash2_draft_overlay()`, `build_static_prefix_prime_payload()`, and HMAC-signed `HKVvLLMConnector`) reaching **`1,371.65 tok/s` (`B=32`) and `169.2 ms` reading / `202.8 ms` blended `B=1` p50 at full `128K` context on one 48 GB NVIDIA L40S**.

It builds on the NVMe L4 paging architecture pioneered in Ash Hart's MIT-licensed [HorizonKV (HKV)](https://github.com/ashhart/HKV), adding Linux `O_DIRECT` + Triton CUDA kernels, file-aligned `O(|diff|)` `update_diff()` tombstoning, multi-tenant HMAC + monotonic AES-256-GCM isolation, bounded-RoPE DFlash 2 + ReplaySSM serving helpers, and pluggable pre-prefill compaction. The earlier `v0.6.x` `hybrid_cls_v2/` package remains in the repository for backwards compatibility.

---

## Converged Architecture: The 4-Tier Office

Rather than asking lossy fast weights to *replace* exact context, our converged architecture separates **hot execution**, **lossless `O(1)` NVMe storage**, **cold noise pointers**, and **fail-closed prefetching** — with **zero base-model retraining** and **zero backpropagation during prefill**:

- **The Desk (VRAM — Hot Execution):**
  - *Standalone NVMe `O(1)` mode:* Holds only **`~109 MiB` flat active GPU state** (`16K → 133K`) — the `61.88 MiB` linear Gated DeltaNet SSM state, hot-pinned lines, recent tail, and current query pages. Idle stored repos take **`0 B`** of GPU memory.
  - *Compiled `vLLM v1` `128K` serving mode (1× 48 GB L40S):* Combines Online `MXFP4` Marlin routed experts + `FP8` linears (`35.15 → 21.09 GiB` weights), **bounded `128K` DFlash 2 (`K=7`) RoPE** (`4,096 → 256 MiB` via `build_bounded_dflash2_draft_overlay()`), **Triton `ReplaySSM`** (`16.17 → 2.38 GiB` speculative DeltaNet state), and **zero-fork 1-token static-prefix priming** (`build_static_prefix_prime_payload()`) — leaving **`18.19 GiB` of live KV cache** (`444,188` tokens) with FULL CUDA graphs and **`0.0 MiB` cycle-2 VRAM drift**.
- **The Filing Cabinet (NVMe L4 — `O_DIRECT`, `0 B` Host RAM):** Stores exact `int8` KV blocks on local NVMe (`4 KiB`-aligned, extent-coalesced up to `256 KiB`), indexed by Qwen4's native `QSAIndexer` + exact contiguous scan / signed-weight Level-2 `DC-Box` Super-Boxes and 1-read `hot_state.bin` cold open (`1,480 → 1` read). Codebase edits use Git-style `update_diff()` — old file blocks are masked to `-inf` before `topk` and only changed files append into child delta segments (`116×–220×` faster, `0%` stale ghosting, immutable parent files), protected by HMAC-signed `kv_transfer_params` and monotonic AES-256-GCM AEAD with `< 1 µs` crypto-shredding.
- **The Back Room (Optional Cold DB):** High-entropy noise (base64 blobs, hex walls, minified bundles) can be shed upfront (`AmbientNoiseCompactor`, `PythonLockfileASTCompactor`) into compact `# L<line>: [noise_shed:... sha256=...]` pointers so raw bytes stay fetchable on demand without `~2,700×` text-to-KV bloat.
- **The Prefetcher (Zero-Retraining Adaptive Widening + Optional 13s Lookahead):** Frozen, unmodified 35B `Qwen4-35B-A3B` already achieves **`KL = 0.0498` at `top_k = 64`** (`8×` less NVMe transfer) via zero-retraining adaptive tail-mass widening (`64 → 128 → 256 → 512`) — so no indexer sharpener or fast-weight residual is needed. The only optional post-training freezes the base model (`0` base grads) and trains a tiny `0.054%` (`20.97 MiB` fp16) 3-layer-ahead lookahead projection for `13 s` (`53.4% → 99.5%` witness block coverage). Crucially, the engine stays **fail-closed**: any lookahead miss or dense query falls back cleanly to exact synchronous `O_DIRECT` fetch, adaptive widening up to `512`, or a back-room lookup rather than guessing.

---

## Live 35B Single-L40S `128K` Serving Benchmarks (`v1.3.1`, Stock `vLLM 0.36.0rc1`)

Measured live on **one 48 GB NVIDIA L40S** (`Qwen4-35B-A3B-TableFree`, `131,072` max context, `enable_thinking=False`, structured JSON schema outputs, `496/496` OK, `100%` schema-valid, **`0` false holds**, **`0` errors**).
Raw sanitized receipt: [`benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json`](benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json).

| Concurrency | FP8 Baseline (`16K`/`128K`) | Online `MXFP4` + `DFlash 2` + `ReplaySSM` (`128K`) | **`+ 1-Tok Static-Prefix Prime` (`128K`, Stock vLLM)** | Speedup vs. FP8 | Cache Hits (`Reading` / `Proof`) |
|---|---:|---:|---:|---:|---|
| **`B=1` p50** | `391.1 ms` | `238.9 ms` | **`202.8 ms`** *(Reading: **`169.2 ms`**)* | **`1.93×`** *(Reading `2.31×`)* | `5,632` (`89.0%` / `92.7%`) |
| **`B=8`** | `248 tok/s` | `423.0 tok/s` | **`631.9 tok/s`** (`337.1 ms` p50) | **`2.55×`** | `11,264` (`89.5%` / `92.6%`) |
| **`B=16`** | `341 tok/s` | `661.1 tok/s` | **`985.6 tok/s`** (`430.3 ms` p50) | **`2.89×`** | `22,528` (`89.4%` / `92.6%`) |
| **`B=32` Peak** | `391.7 tok/s` | `817.5 tok/s` | **`1,371.65 tok/s`** (`662.0 ms` p50) | **`3.50×`** | **`45,056 / 45,056` (`100.0%` oracle)** |
| **`B=64`** | — | `771.7 tok/s` | **`1,071.6 tok/s`** | — | `58,496` |

- **Why the 1-token static-prefix prime gives `+67.8%` live `B=32` throughput with zero vLLM patches:** On hybrid DeltaNet/Mamba models, stock vLLM publishes a recurrent prefix checkpoint only at `floor((total_prompt_tokens - 1) / 64) * 64`. When a dynamic per-query suffix crosses the next 64-token boundary, sibling queries over the same static document/repo get `0%` recurrent hits. Sending one `max_tokens=1` prime via `build_static_prefix_prime_payload()` (`~125 ms` one-time cost) aligns stock vLLM's recurrent checkpoint to the exact end of the static prefix — verified in the same run's matched `c1` primed (`1,371.65 tok/s`) vs. `c2` post-eviction unprimed (`836.98 tok/s`) comparison (**`1.64×`** same-server A/B gain).
- **Zero-leak 2-cycle VRAM soak:** `40,909 MiB` (cold) → `41,485` (warmup) → `42,001` (one-time `+512 MiB` `B=32` workspace) → **`42,001.0 → 42,001.0 MiB` (`0.0 MiB` drift)** across `c1 B=64` and all `248` requests of Cycle 2 (`B=1..64`).

---

## Standalone `HKV-CUDA-L4` NVMe L4 Architecture & Memory Breakdown

Stock `Qwen4-35B-A3B` has 30 constant-memory linear layers (Gated DeltaNet) and 10 full-attention layers equipped with a built-in `QSAIndexer` (top `512` 4-token blocks per query). `hkv_cuda_l4` wraps only those 10 full-attention layers in four parts:

1. **4 KiB-aligned `O_DIRECT` NVMe L4 store, extent coalescing & 1-read `hot_state.bin` (`nvme_store.py`, `superbox.py`, `triton_dequant.py`):** Quantizes each 4-token K/V block to symmetric `int8` (`L{li}.kv`, `4,096 B/block`), compressed `QSAIndexer` keys (`L{li}.idx`, `128 B/block`), and scales + salience (`L{li}.scl`, `64 B/block`). Reads bypass the OS page cache (`O_DIRECT`) via extent-coalesced `QD=16` concurrent `os.pread` (up to `256 KiB` spans) and dequantize directly in a fused Triton Split-K INT8 GQA FlashDecode kernel. `hot_state.bin` packs all layers' hot-pinned + rolling-tail blocks into one HMAC-sealed sequential read (`1,480 → 1` cold-open reads).
2. **Native `QSAIndexer`, exact contiguous scan, signed-weight `DC-Box` Super-Boxes & zero-truncation prefill (`qwen4_hkv_cuda.py`, `superbox.py`):** Uses Qwen4's frozen `index_qk_proj`, `q_layernorm`/`k_layernorm`, and group-start RoPE for exact top-k selection with zero-truncation BF16 Tensor-Core disjoint online-softmax prefill (removing the legacy `2,048`-block cap), contiguous single-pass `.idx` scanning up to the `1M`-token crossover, and signed-weight hardened `B=64` Super-Boxes (`.sbox`) with deterministic tie-breaking.
3. **File-aligned `O(|diff|)` `update_diff()` (`diff_manifest.py`, `qwen4_hkv_cuda.py`):** Aligns each file to a 4-token block boundary during `prefill_files()`. On edits, `update_diff()` masks old file blocks to `-inf` before `topk`, restores the `61.9 MiB` linear SSM checkpoint and live (non-tombstoned) rolling-window K/V blocks, and prefills only changed files into child delta segments — leaving parent `.kv`/`.idx`/`.scl`/`.sbox` files byte-for-byte immutable with `0%` stale-code ghosting.
4. **Multi-tenant security (`crypto.py`, `vllm_v1_connector.py`, `config.py`, `compactor.py`):** Hardware AES-256-GCM AEAD (monotonic `write_epoch` across rewrites/reopens, `< 1 µs` crypto-shredding), CSPRNG/env `HKV_HMAC_SECRET` (rejects hardcoded legacy keys and `< 16`-byte secrets fail-closed), fail-closed HMAC-signed `kv_transfer_params` (`allow_untrusted_kv_transfer_params=False` default), and optional lossless-fallback pre-prefill compactors (`compactor=None` default).

### Memory Breakdown (Live 35B `Qwen4-35B-A3B-TableFree`, 4-bit Base, 48 GB L40S)

| Memory Tier | Measured Size | Notes |
|---|---:|---|
| **Idle GPU VRAM (per stored repo)** | **`0 B`** | Linear SSM (`61.88 MiB`) + KV blocks live on NVMe when idle. |
| **Active GPU session (full sum)** | **`108.9–109.7 MiB`** | Flat `16k → 133k`: `hot=5.00` + `tail=5.00` + `dec=37.0–37.8` + `ssm=61.88 MiB`. Zero hidden tensors. |
| **Query peak VRAM (`16k → 133k`)** | **`20.86 GiB`** | Identical to two decimal places across `8×` context growth (`23.69 GiB` peak during repo prefill vs. `24.39 GiB` stock at `8k`). |
| **Host RAM (`0 MiB` LRU mode)** | **`0 B` index** | `0 B–16 KiB` RSS drift across `32k → 133k` (`/proc/self/io` `read_bytes` matches `nvme_bytes_read` byte-for-byte). Optional `64 MiB` `.idx` LRU cuts TTFT. |
| **NVMe L4 disk (`O_DIRECT`)** | **`~10.5 KiB / tok`** | Lossless `int8`: `231.5 MiB` (`16k`) → `402.1 MiB` (`32k`) → `743.3 MiB` (`66k`) → `1,424.5 MiB` (`133k`). |

---

## Live 35B Standalone `HKV-CUDA-L4` Benchmarks (Single 48 GB L40S)

All runs execute on a single 48 GB NVIDIA L40S + local NVMe SSD (`O_DIRECT=True`, `transformers 5.27.1`, `Triton 3.9.0`, `fla 0.5.1`, `enable_thinking=False`, without compiled `causal_conv1d`/`flash_attn`).
Cell-by-cell CI-verified baseline receipt (`scripts/verify_receipts.py`, `73/73` cells): [`benchmarks/results/l40s_hkv_cuda_v100_results.json`](benchmarks/results/l40s_hkv_cuda_v100_results.json).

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

- `Uncached` uses `decode_refresh_interval=1` (reads NVMe on every decode token). `Amort-16` uses `decode_refresh_interval=16` (reuses the fetched top-512 working set across 16 steps).

### 3. Multi-File Codebase + `update_diff()` Zero-Ghosting (Suite 3)

Modifies 2 buried files (`src/auth/policy.py`: `80 → 95`, `Cargo.lock`: `rsa → ml-kem-768`) via `engine.update_diff()` and verifies zero stale-code ghosting:

| Context `L` | Full Prefill → `update_diff()` | Speedup | Tombstoned Selected | Day-0 → Post-Diff Outputs | Recall / Ghost / False Holds |
|---:|---:|---:|---:|---|---|
| `33,280` | `16,703 ms` → **`443 ms`** | **`37.7×`** | **`0`** (`69` masked) | `80`, `rsa` (`DISPROVEN`) → `95`, `ml-kem-768` (`HOLDS`) | **`1.00` / `0.00` / `0`** |
| `66,520` | `40,078 ms` → **`345 ms`** | **`116.1×`** | **`0`** (`69` masked) | `80`, `rsa` (`DISPROVEN`) → `95`, `ml-kem-768` (`HOLDS`) | **`1.00` / `0.00` / `0`** |

- Parent base files (`L0.kv`) verified byte-for-byte immutable via SHA-256 before and after `update_diff()`.

### 4. 4-Way Concurrent Multi-Tenant Isolation (Suite 4, `8,192` Tokens)

Four concurrent threads query two distinct tenant partitions over shared `O_RDONLY | O_DIRECT` `ReaderHandle`s:
- `io_errors = 0`, `cross_tenant_bleeds = 0`, **`logit_cosine = 1.000000`** (`max_abs_diff = 0.0` vs. sequential ground truth across all 4 workers).
- Wrong HMAC key raises `PartitionTamperError` and fails closed (`verdict = "NOT_ESTABLISHED"`).

### 5. `v1.2.0 → v1.3.1` Engineering Milestones (`124/124` Tests Passing)

- **`v1.3.1` ([`l40s_vllm_mxfp4_dflash2_prime_v131_results.json`](benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json), [`l40s_hkv_cuda_v131_results.json`](benchmarks/results/l40s_hkv_cuda_v131_results.json)):** Exported zero-fork `build_static_prefix_prime_payload()` (`1,371.65 tok/s` `B=32`, `169.19 ms` reading `B=1`, `45,056/45,056` oracle cache hits, `0.0 MiB` cycle-2 VRAM soak on stock vLLM `0.36.0rc1`) + verified live BF16 Tensor-Core disjoint online-softmax prefill (`33K/66K` `-21% to -23%`, `133.3K` `-58.7 s`, `103` Linux CUDA/Triton tests OK).
- **`v1.3.0` ([`l40s_hkv_cuda_v130_results.json`](benchmarks/results/l40s_hkv_cuda_v130_results.json)):** 4 pure-`O(1)` NVMe L4 wins (`133.3K` `0 MiB` `ri=1` decode **`2.68×` faster** `0.87 → 2.32 tok/s`, `64 MiB ri=16` **`9.27 tok/s`**, `0 B` RSS drift at `133K`, `420.3 ms` `65K update_diff()`, signed-weight Super-Box certificate fix), `build_bounded_dflash2_draft_overlay()`, and security/correctness hardening closing GitHub Issues **`#10–#14`** (`sign_kv_transfer_params` / `verify_kv_transfer_params_auth` fail-closed default, monotonic AES-256-GCM `write_epoch`, CSPRNG/env HMAC secrets, `CLSV2Register` `v2` full-envelope auth before JSON parse, `update_diff()` rolling-window live-block seeding).
- **`v1.2.0` ([`l40s_hkv_cuda_v120_results.json`](benchmarks/results/l40s_hkv_cuda_v120_results.json), [`l40s_hkv_bw_v120_train_receipt.json`](benchmarks/results/l40s_hkv_bw_v120_train_receipt.json)):** `HKVvLLMConnector` (`KVConnectorBase_V1`), `hot_state.bin` `1,480 → 1` cold-open reads, 3-layer-ahead async prefetch (`13.0 s` Stage 1.5 lookahead `53.4% → 99.5%` witness coverage), shared GPU page cache, AES-256-GCM AEAD + `< 1 µs` crypto-shredding, DFlash 2 exact SSM rollback, and fused Triton Split-K INT8 FlashDecode.

---

## Quickstart (CPU, `< 5 s`)

```bash
pip install -e ".[dev]"

# Full test suite (109 hkv_cuda_l4 tests + 15 hybrid_cls_v2 tests = 124 tests)
pytest -q

# Verify every README benchmark cell against raw L40S JSON receipt (73/73 cells)
python3 -B scripts/verify_receipts.py \
  --readme README.md \
  --receipt benchmarks/results/l40s_hkv_cuda_v100_results.json
```

### Reproduce on GPU (`Qwen4-35B-A3B-TableFree`, Linux + Local NVMe)

```bash
pip install -e ".[gpu]"

python3 benchmarks/bench_l40s_hkv_cuda.py \
  --mode gpu \
  --nvme-dir /mnt/nvme/hkv_bench \
  --lengths 16384,32768,65536,131072 \
  --output l40s_results.json
```

---

## Minimal Python API

### 1. Persistent `O(1)` NVMe L4 + Incremental `update_diff()`

```python
from hkv_cuda_l4 import (
    HKVCudaL4Config,
    NVMeL4BlockStore,
    Qwen4HKVCudaEngine,
)

cfg = HKVCudaL4Config.for_qwen4_35b(
    nvme_root="/mnt/nvme/hkv_store",
    idx_host_lru_bytes=64 * 1024 * 1024,  # 0 for strict zero host RAM
    decode_refresh_interval=16,           # 1 for uncached every-step NVMe refresh
)
engine = Qwen4HKVCudaEngine(cfg, store=NVMeL4BlockStore(cfg))

# 1. Prefill files once to NVMe L4 (compactor=None -> lossless)
handle = engine.prefill_files(
    model, tokenizer,
    files=[("src/auth/policy.py", policy_v0), ("Cargo.lock", lock_v0)],
    tenant_id="org", repo_id="repo", commit_sha="sha-0",
    compactor=None,
)

# 2. Query with flat ~109 MiB active GPU state
res = engine.generate(model, handle, query_ids, max_new_tokens=32)

# 3. Incremental O(|diff|) commit update (parent immutable; old blocks masked to -inf)
child = engine.update_diff(
    model, tokenizer,
    parent_handle=handle,
    modified_files=[("src/auth/policy.py", policy_v1)],
    deleted_files=[],
    new_commit_sha="sha-1",
)
```

### 2. Single-L40S `vLLM v1` Serving Helpers (Bounded DFlash 2 RoPE, Static-Prefix Priming & Signed Multi-Tenant Routing)

```python
import os
from hkv_cuda_l4 import (
    build_bounded_dflash2_draft_overlay,
    build_static_prefix_prime_payload,
    sign_kv_transfer_params,
)

# 1. Cap stock 1M-position DFlash 2 MRoPE table to 128K (4,096 MiB -> 256 MiB)
overlay_dir = build_bounded_dflash2_draft_overlay(
    "/models/RedHatAI--Qwen4-35B-A3B-speculator.dflash2",
    "/tmp/dflash2_overlay_131072",
    max_position_embeddings=131072,
)

# 2. Sign multi-tenant kv_transfer_params server-side (Issue #11 fail-closed default)
kv_params = sign_kv_transfer_params(
    os.environ["HKV_HMAC_SECRET"].encode("utf-8"),
    tenant_id="org", repo_id="repo", commit_sha="sha-1",
)

# 3. Build a 1-token static-prefix prime once per warm repo (100% 64-aligned cache oracle)
prime_payload = build_static_prefix_prime_payload(chat_completion_payload)
```

---

## Limitations & Tradeoffs

1. **Standalone PyTorch NVMe `O_DIRECT` vs. Compiled `vLLM v1` Serving:** Running standalone eager `transformers` decode with `decode_refresh_interval=1` (forcing 10-layer NVMe `pread` every token) is I/O-bound (`2.2–3.3 tok/s`; `9.0–9.3 tok/s` at `ri=16`). Production interactive serving uses compiled `vLLM v1` (`Online MXFP4 Marlin + DFlash 2 + ReplaySSM + static-prefix priming` → `1,371.65 tok/s` `B=32`, `169–203 ms` `B=1`) backed by `HKV-CUDA-L4` for persistent `0 B`-idle-VRAM storage.
2. **Online `MXFP4` Precision Qualification:** Switching routed experts from FP8 to Online `MXFP4` Marlin frees `+14.06 GiB` HBM on a 48 GB L40S, but represents a distinct numerical baseline — qualify against your task's blind evaluation suite before production cutover (or use `FP8` Hybrid APC `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint` as a zero-quant-change fallback).
3. **MoE routing jitter on raw 248k-vocab cosine:** On a 40-layer 256-expert NF4 MoE, symmetric `int8` KV quantization flips occasional top-8 expert boundaries (`0.976–0.981` full-vocab cosine, `0.028–0.101` nats KL) while keeping `24/24` (`100%`) bit-exact generated tokens and `5/5` (`100%`) top-1 & verdict parity. Dense non-MoE models (`ToyQwen4HybridLM`) hit `0.999995` cosine (`KL = 1e-6`).
4. **Architecture scope & backwards compatibility:** `hkv_cuda_l4` targets hybrid linear + sparse full-attention models (`Qwen4-35B-A3B` with native `QSAIndexer`; JL fallback for models without a native indexer). The earlier `v0.6.1` fixed-`27 MiB` LoRA + salience library (`hybrid_cls_v2/`), paper (`paper.pdf`), and historical receipts remain under `hybrid_cls_v2/` and `benchmarks/results/`.

---

## Raw Receipts & Docs

- [`benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json`](benchmarks/results/l40s_vllm_mxfp4_dflash2_prime_v131_results.json) — `v1.3.1` live 48 GB L40S `Qwen4-35B-A3B` `128K` Online `MXFP4` Marlin + `DFlash 2 (K=7)` + Triton `ReplaySSM` + zero-fork static-prefix prime & 2-cycle VRAM soak (`1,371.65 tok/s` `B=32`, `169.19 ms` reading `B=1`, `45,056/45,056` oracle cache hits, `0.0 MiB` cycle-2 VRAM drift)
- [`benchmarks/results/l40s_hkv_cuda_v131_results.json`](benchmarks/results/l40s_hkv_cuda_v131_results.json) — `v1.3.1` live 48 GB L40S `Qwen4-35B-A3B` BF16 Tensor-Core disjoint online-softmax prefill 4-suite `O_DIRECT` NVMe receipt (`133.3K` prefill `-58.7 s`, `33K/66K` `-21% to -23%`, flat `109.8 MiB` GPU state)
- [`benchmarks/results/l40s_hkv_cuda_v130_results.json`](benchmarks/results/l40s_hkv_cuda_v130_results.json) — `v1.3.0` live 48 GB L40S `Qwen4-35B-A3B` 4-suite `O_DIRECT` NVMe receipt (`2.68×` faster `133K` `ri=1` decode, `0 B` RSS drift, `420.3 ms` `65K update_diff()`, `0` cross-tenant bleeds)
- [`benchmarks/results/l40s_hkv_cuda_v100_results.json`](benchmarks/results/l40s_hkv_cuda_v100_results.json) — `v1.0.0` live 48 GB L40S `Qwen4-35B-A3B` 4-suite `O_DIRECT` NVMe receipt (verified cell-by-cell by `scripts/verify_receipts.py`)
- [`benchmarks/results/l40s_hkv_cuda_v120_results.json`](benchmarks/results/l40s_hkv_cuda_v120_results.json) — `v1.2.0` live 48 GB L40S `Qwen4-35B-A3B` CUDA + Triton 3.9.0 4-suite `O_DIRECT` NVMe receipt (`hot_state.bin` `1,480 → 1` read open)
- [`benchmarks/results/l40s_hkv_bw_v120_train_receipt.json`](benchmarks/results/l40s_hkv_bw_v120_train_receipt.json) — `v1.2.0` live 48 GB L40S `Qwen4-35B-A3B` Stage 1.5 3-layer-ahead lookahead & bandwidth training receipt
- [`benchmarks/results/l40s_low_vram_v061_results.json`](benchmarks/results/l40s_low_vram_v061_results.json) · [`l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) · [`l40s_pure_intrinsic_results.json`](benchmarks/results/l40s_pure_intrinsic_results.json) — historical `v0.5–v0.6` CLS-v2 receipts
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md)

## License & Acknowledgments

Released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Symbolia`).

`hkv_cuda_l4/` builds on and credits:
- **[HorizonKV (HKV)](https://github.com/ashhart/HKV)** (`Copyright (c) 2026 Ash Hart`, MIT License) — NVMe Direct-I/O L4 block paging, Qwen4 `QSAIndexer` sparse KV layout, Level-2 `DC-Box` Super-Box pruning (Quest ICML 2024 / ArkVale NeurIPS 2024), 1-read hot-state open, AES-256-GCM AEAD + crypto-shredding, staggered decode refresh, Split-K INT8 GQA FlashDecode, and cell-by-cell `verify_receipts.py`.
- **MFlashKV** (`saladday1/Qwen4-35B-A3B-MFlashKV`, Apache-2.0 License) — 3-layer-ahead async NVMe prefetch, shared GPU page cache, and exact local GPU page reselection.
- **DFlash 2** (`RedHatAI/Qwen4-35B-A3B-speculator.dflash2` / `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0 License) — parallel block-8 speculative decoding over `target_layer_ids=(19, 23, 27, 31, 35)`.
