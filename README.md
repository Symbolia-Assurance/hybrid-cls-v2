# HKV-CUDA-L4 + Hybrid CLS-v2 (`v1.0.0`): Constant-VRAM Linux `O_DIRECT` NVMe L4 KV-Cache Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Triton 3.x](https://img.shields.io/badge/Triton-3.x%20Fused%20Dequant-76B900.svg)](hkv_cuda_l4/triton_dequant.py)

> **v1.0.0 Architecture Evolution & MIT Re-License:** Beginning with `v1.0.0`, this repository is licensed under the **MIT License** and introduces **`hkv_cuda_l4`** — a CUDA/PyTorch + Linux `O_DIRECT` NVMe L4 sparse-attention KV engine built on the NVMe L4 paging architecture pioneered by Ash Hart's MIT-licensed [HorizonKV (HKV)](https://github.com/ashhart/HKV), combined with Symbolia's file-aligned `O(|diff|)` `update_diff()` tombstoning, multi-tenant HMAC isolation, pluggable pre-prefill neurosymbolic compaction, and complete GPU/RAM/NVMe memory accounting. The original `v0.6.x` LoRA + salience library (`hybrid_cls_v2/`) remains preserved for backwards compatibility.

---

## Why `v1.0.0` (`hkv_cuda_l4`)

Earlier `v0.x` releases compressed long contexts into a fixed `27 MiB` online-TTT LoRA + `1,536`-token salience cache — strong for sparse targeted Q&A, but lossy on dense unbounded generation (`~59%` NLL recovery).

`hkv_cuda_l4` solves general dense long-context serving **with zero retraining and zero backpropagation during prefill** by wrapping only the **10 `full_attention` layers** of hybrid linear/full-attention models (`Qwen4-35B-A3B-TableFree`, 30 Gated DeltaNet linear layers + 10 `QSAIndexer` sparse full-attention layers) on Linux/CUDA:

1. **Zero-Weight-Copy Native `QSAIndexer` + Linux `O_DIRECT` 4 KiB NVMe L4 (`hkv_cuda_l4/nvme_store.py`, `qwen4_hkv_cuda.py`):**
   - Stores 4-token `int8` K/V blocks (`L{li}.kv`, `4,096 B/block`), compressed `QSAIndexer` keys (`L{li}.idx`, `128 B/block`), and per-block scales + salience metadata (`L{li}.scl`, `64 B/block`) on local NVMe using strictly 4 KiB-aligned `O_DIRECT` bounce buffers (`0` OS page-cache drift; `/proc/self/io` `read_bytes` verified byte-for-byte).
   - Fused **Triton `int8 → bf16`** dequantization kernel (`triton_dequant.py`) + dedicated async CUDA H2D stream (`QD=16` concurrent `os.pread`).
   - **Flat `~109 MiB` total active GPU state** from `16k` to `133k` tokens — honestly summing **every** GPU tensor (`hot_pinned + rolling_tail + dec_working + linear_ssm`, zero hidden tensors).
2. **File-Aligned `O(|diff|)` `update_diff()` with `-inf` Tombstone Masks (`hkv_cuda_l4/diff_manifest.py`):**
   - Aligns each source file to a 4-token block boundary during `prefill_files()`.
   - When files change on a new commit, `update_diff()` tombstones old block ranges via `scores.masked_fill_(invalid_blk_mask, -inf)` strictly **before** `topk`, loads only the `~61.9 MiB` linear SSM checkpoint, and prefills **only the modified files** into child-only `delta_L{li}.{kv,idx,scl}` files.
   - Parent base files stay byte-for-byte immutable; measured **`37.7×` faster at `32k` (`443 ms`)** and **`116.1×` faster at `66k` (`345 ms`)** with **`0` tombstoned blocks selected, `100%` new-value recall, and `0%` stale-code ghosting**.
3. **Pluggable Pre-Prefill Neurosymbolic Compaction (`hkv_cuda_l4/compactor.py`):**
   - **Default (`compactor=None`):** 100% lossless verbatim source tokens for maximum general parity.
   - **Opt-in (`PrePrefillCompactor` / `PythonLockfileASTCompactor`):** Deterministically compacts files (e.g., via AST / lockfile / polyglot `SiteTable` extractors) *before* prefill and NVMe storage — cutting prefill compute and NVMe footprint by `3×–10×` while preserving file-level `update_diff()` alignment and failing closed to verbatim source on any parse error.
4. **4-Way Concurrent Multi-Tenant Isolation & HMAC-SHA256 Fail-Closed Security (`hkv_cuda_l4/router_bridge.py`):**
   - Sealed partitions are opened strictly `O_RDONLY | O_DIRECT`; concurrent queries share immutable base file descriptors while holding private per-query `QueryDeltaCache` GPU states and `threading.local()` hook dispatch (`0` I/O errors, `0` cross-tenant bleed, `1.0000` cosine / `0.0` max diff across 4 concurrent threads).
   - Wrong HMAC keys or truncated/tampered `.kv`/`.idx`/`.scl` segments raise `PartitionTamperError` fail-closed (`verdict="NOT_ESTABLISHED"`, `FALSE_HOLDS == 0`).

---

## Live 48 GB NVIDIA L40S Benchmarks (`Qwen4-35B-A3B-TableFree`)

All results below are measured directly on a single **48 GB NVIDIA L40S (`g6e.2xlarge`) + real local EC2 NVMe SSD (`O_DIRECT=True`)** running `gr0010/Qwen4-35B-A3B-TableFree@da45ea60c49a` (4-bit NF4 experts via Unsloth, `transformers 5.27.1`, `Triton 3.9.0`, `fla 0.5.1`, `enable_thinking=False`).
**Full sanitized raw JSON receipt:** [`benchmarks/results/l40s_hkv_cuda_v100_results.json`](benchmarks/results/l40s_hkv_cuda_v100_results.json).

> **Environment disclosure:** `causal_conv1d` and `flash_attn` were **not** installed on this benchmark host (linear layers ran PyTorch fallback conv1d and full-attention layers ran PyTorch SDPA). Numbers below reflect unaccelerated stock PyTorch + Triton dequant; compiled `causal_conv1d` / `flash_attn` will further improve absolute tok/s.

### Suite 1: Stock Reference vs. `HKV-CUDA-L4` Parity (`8,300` Tokens, Native `QSAIndexer` 10/10 Layers)

| Metric | Stock `Qwen4-35B-A3B` ($O(L)$ KV) | `HKV-CUDA-L4` (`O_DIRECT` NVMe) | Notes |
|---|---:|---:|---|
| **Generated token exact match (`24` tokens)** | baseline | **`100.0%` (`24 / 24`)** | Bit-for-bit identical output (`"**MIN_TRUST_SCORE = 80**\n\n**Verdict: HOLDS**..."`) |
| **Top-1 exact match / Top-5 overlap** | baseline | **`True` / `0.80`** | `5 / 5` (`100%`) top-1 match across Suites 1 & 3 (`8k`, `32k`, `64k`) |
| **Full 248k-vocab logit cosine / Next-token KL** | `1.0000` / `0.0000` | **`0.9760` / `0.1009` nats** | `0.9815` (`0.0306` KL) @ `32k`, `0.9807` (`0.0278` KL) @ `64k` (see MoE note below) |
| **Repo prefill latency (`8,300` tokens)** | `25,024 ms` | **`3,292 ms` (`7.6×` faster)** | Native `QSAIndexer` + Triton `int8` NVMe flush |
| **Peak VRAM during run** | `24.39 GiB` | **`23.69 GiB`** | Lower peak VRAM than stock |
| **Honest active GPU state (`hot+tail+dec+ssm`)** | grows $O(L)$ | **`109.46 MiB`** | `hot=5.00`, `tail=5.00`, `dec=37.59`, `ssm=61.88 MiB` |

*Transparency note on logit cosine:* On a 40-layer 256-expert top-8 MoE (`Qwen4-35B-A3B` in NF4), symmetric `int8` KV quantization introduces small hidden-state perturbations that flip occasional MoE expert routing boundaries across 40 layers, yielding `0.976–0.981` cosine over the full 248,320-dim logit vector (`0.028–0.101` nats KL) while maintaining **`100%` (`24/24`) bit-exact generated tokens** and **`100%` (`5/5`) exact top-1 & verification verdict parity**. On dense non-MoE models (`ToyQwen4HybridLM` CI gate), `int8` NVMe round-trip cosine is `0.999995` (`KL = 1e-6`).

---

### Suite 2: Honest Memory Scaling & Uncached vs. Amortized Decode (`16k → 133k` Tokens)

Every row reports the **complete** active GPU state (`hot_pinned + rolling_tail + dec_working + linear_ssm`), query/decode peak VRAM, real NVMe disk size (`O_DIRECT=True`), and **both** `refresh_interval=1` (100% uncached NVMe `pread` on every decode step) and `refresh_interval=16` (amortized decode working set) under `0 MiB` Host RAM and `64 MiB` `.idx` LRU:

| Context `L` | Active GPU State *(Full Sum)* | Query Peak VRAM | NVMe Disk (`O_DIRECT`) | RSS Drift (`0 MiB` LRU) | `0 MiB` LRU Decode *(Uncached / Amort-16)* | `64 MiB` `.idx` LRU Decode *(Uncached / Amort-16)* |
|---:|---:|---:|---:|---:|---:|---:|
| `16,588` | **`108.92 MiB`** | `20.86 GiB` | `231.5 MiB` | `+4.0 MiB` | `2.13` / **`8.92 tok/s`** | `2.51` / **`9.08 tok/s`** |
| `33,272` | **`109.07 MiB`** | `20.86 GiB` | `402.1 MiB` | **`0 B`** | `2.08` / **`7.59 tok/s`** | `2.31` / **`9.02 tok/s`** |
| `66,636` | **`109.66 MiB`** | `20.86 GiB` | `743.3 MiB` | **`+8 KiB`** | `2.08` / **`8.67 tok/s`** | `2.24` / **`7.84 tok/s`** |
| `133,256` | **`109.70 MiB`** | **`20.86 GiB`** | `1,424.5 MiB` | **`+16 KiB`** | `1.89` / **`8.66 tok/s`** | `2.31` / **`8.99 tok/s`** |

- **Flat VRAM across `8×` context growth:** Query peak VRAM stays identically **`20.86 GiB`** from `16k` to `133k` tokens; active GPU state stays **`108.9–109.7 MiB`** (`hot = 5.00 MiB`, `tail = 5.00 MiB`, `dec = 37.0–37.8 MiB`, `linear_ssm = 61.88 MiB`).
- **True `O_DIRECT` verified:** Across every timed query, Linux `/proc/self/io` `read_bytes` delta matches `nvme_bytes_read` byte-for-byte with near-zero RSS growth.

---

### Suite 3: Multi-File Codebase + `O(|diff|)` `update_diff()` Zero-Ghosting Proof (`32k` & `66k`)

Day-0 repository has `MIN_TRUST_SCORE = 80` in `src/auth/policy.py` and legacy `rsa` in `Cargo.lock` (expected: `DISPROVEN`). We then modify **only those 2 files** (`MIN_TRUST_SCORE = 95`, `ml-kem-768`) via `engine.update_diff()` and re-query (expected: `HOLDS`, `0%` stale ghosting):

| Context `L` | Full Prefill vs. `update_diff()` | Speedup | Parent Immutable | Tombstoned Blocks Selected | Day-0 Outputs *(vs. Stock Top-1 / KL)* | Post-Diff Outputs | Recall / Ghosting / False Holds |
|---:|---:|---:|:---:|---:|---|---|---|
| `33,280` | `16,703 ms` → **`443 ms`** | **`37.7×`** | `True` | **`0`** (`69` masked) | `"80 \| DISPROVEN"`, `"rsa \| DISPROVEN"` *(Top-1 `2/2`, KL `0.044` / `0.031`)* | `"95 \| HOLDS"`, `"ml-kem-768 \| HOLDS"` | **`1.00` / `0.00` / `0`** |
| `66,520` | `40,078 ms` → **`345 ms`** | **`116.1×`** | `True` | **`0`** (`69` masked) | `"80 \| DISPROVEN"`, `"rsa \| DISPROVEN"` *(Top-1 `2/2`, KL `0.066` / `0.028`)* | `"95 \| HOLDS"`, `"ml-kem-768 \| HOLDS"` | **`1.00` / `0.00` / `0`** |

---

### Suite 4: 4-Way Concurrent Multi-Tenant Read Isolation & HMAC Fail-Closed Gate (`8,192` Tokens)

Four concurrent worker threads query two distinct tenant partitions (`tenant-alpha` and `tenant-beta`) simultaneously over shared `O_RDONLY | O_DIRECT` `ReaderHandle`s:

- **`io_errors = 0`**, **`cross_tenant_bleeds = 0`**
- **`exact_answer_parity_all_workers = True`** (`logit_cosine_sim = 1.000000`, `max_abs_diff = 0.0` vs. sequential ground truth across all 4 workers)
- **`wrong_hmac_key_raised_tamper_error = True`**, **`bridge_fail_closed_not_established = True`**

---

## Quick Start (`hkv_cuda_l4`)

```python
import torch
from hkv_cuda_l4 import (
    HKVCudaL4Config,
    NVMeL4BlockStore,
    PythonLockfileASTCompactor,
    Qwen4HKVCudaEngine,
)

cfg = HKVCudaL4Config.for_qwen4_35b(
    nvme_root="/mnt/nvme/hkv_store",
    idx_host_lru_bytes=64 * 1024 * 1024,  # 0 for strict zero host RAM
    decode_refresh_interval=16,           # 1 for uncached every-step refresh
)
store = NVMeL4BlockStore(cfg)
engine = Qwen4HKVCudaEngine(cfg, store=store)

# 1. Prefill repository once to NVMe L4 (compactor=None -> lossless verbatim source;
#    pass compactor=PythonLockfileASTCompactor() for opt-in pre-prefill AST compaction)
handle = engine.prefill_files(
    model=model,
    tokenizer=tokenizer,
    files=[("src/auth/policy.py", policy_v0), ("Cargo.lock", lock_v0)],
    tenant_id="acme",
    repo_id="gateway",
    commit_sha="commit-0",
    compactor=None,
)

# 2. Query with flat ~109 MiB active GPU state
res = engine.generate(model, handle, query_ids, max_new_tokens=32)
print(res.memory.to_dict())

# 3. Incremental O(|diff|) commit update (parent stays immutable; old blocks masked to -inf)
child_handle = engine.update_diff(
    model=model,
    tokenizer=tokenizer,
    parent_handle=handle,
    modified_files=[("src/auth/policy.py", policy_v1)],
    deleted_files=[],
    new_commit_sha="commit-1",
)
```

### Running Tests & Benchmarks

```bash
# Pure-stdlib O_DIRECT alignment, HMAC manifest, tombstone & compactor tests (no GPU needed)
python3 -m unittest tests.test_hkv_cuda_l4.TestPureStdlibAlignmentAndManifest -v

# Full PyTorch + Triton + Toy 4-suite E2E test suite (12 tests)
python3 -m unittest tests/test_hkv_cuda_l4.py -v

# Live 48 GB L40S Qwen4-35B-A3B benchmark (all 4 suites)
python3 benchmarks/bench_l40s_hkv_cuda.py --mode gpu --nvme-dir /mnt/nvme/hkv_bench \
  --lengths 16384,32768,65536,131072 --output results.json
```

---

## Legacy `v0.6.x` Package (`hybrid_cls_v2/`)

The original `v0.6.1` fixed-`27 MiB` online-TTT LoRA + salience Hippocampus implementation, paper (`paper.pdf`), figures (`assets/`, `docs/figures/`), and historical L40S receipts (`benchmarks/results/l40s_*.json`) remain available under `hybrid_cls_v2/` for reproducibility and comparison.

---

## License & Acknowledgments

Released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Symbolia`).

`hkv_cuda_l4/` builds on the NVMe Direct-I/O L4 block paging and Qwen4 `QSAIndexer` sparse KV architecture introduced in **[HorizonKV (HKV)](https://github.com/ashhart/HKV)** (`Copyright (c) 2026 Ash Hart`, MIT License).
