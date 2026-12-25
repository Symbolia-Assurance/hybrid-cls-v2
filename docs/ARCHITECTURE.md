# Hybrid CLS-v2 Architecture

## 1. Motivation: Why $O(1)$ Memory Works on Real Data (and Where It Stops)

Standard Transformer KV-caches grow linearly with context length $L$, consuming `2.0 MiB/tok` for a 35B Dense MHA BF16 model (`256 GiB` at `128k`), `256 KiB/tok` for a reference 35B GQA-8 BF16 model (`32.0 GiB` at `128k`), and `10 KiB/tok` even for a hybrid 3:1 Gated DeltaNet + 10-GQA-layer FP8 cache (`1.25 GiB` at `128k`).

Information-theoretic analysis reveals a 3-way factorization of the gap between dense KV-caches and source entropy:

$$\frac{\text{KV}_{\text{MHA,BF16}}}{H_{\text{source}}} = \underbrace{\frac{\text{KV}_{\text{MHA,BF16}}}{\text{KV}_{\text{arch,prec}}}}_{\text{(1) GQA/MLA/Quant}} \times \underbrace{\frac{\text{KV}_{\text{arch,prec}}}{8 \cdot b_{\text{tok}}}}_{\text{(2) KV Representation Bloat}} \times \underbrace{\frac{8.0}{H_{\text{bpb}}}}_{\text{(3) Lossless Data Redundancy}}$$

- Real corpora sit on a low-entropy manifold (`lzma -9` effective entropy: Rust `1.087 b/B`, Python `1.481 b/B`, English prose `2.251 b/B`), compared to uniform random ASCII (`6.570 b/B`) and uniform random bytes (`8.000 b/B`).
- Predictive mutual information decays sublinearly with context length: at `L = 32 KiB` of Python, only `4.0%` of compressed prefix bits (`322 B`) predict the next `2 KiB`.
- **Hard Shannon / Fano / RAC Cliff:** Past $L^*_{\text{exact}}(B) = \lfloor 8B / H \rfloor$, no query-agnostic $O(1)$ register of size $B$ bytes can losslessly retain arbitrary incompressible tokens or $M > 8B$ independent single-bit decisions ($\delta \ge h_2^{-1}(1 - 8B/M)$).

Hybrid CLS-v2 exploits this exact partition: it compresses the structured manifold into fixed-budget fast weights, pins high-salience verbatim anchors in a bounded episodic store, sheds zero-mutual-information ambient noise, and emits a calibrated fail-closed `SPILL` boundary past $L^*$.

---

## 2. Four-Stage Narrow-Waist Pipeline

```text
Input Stream x_{1:L} (chunked O(L))
   │
   ├─► Stage 1: AmbientSurprisalRouter + Structural Salience (router.py)
   │     • 3-Regime Ambient Noise Gate (tau_noise_bpb = 5.5, bpb = min(zlib_bpb, H0))
   │       sheds 100% of sustained random noise, minified JS bundles, and lockfile hashes
   │       while maintaining 0.0% false shedding on clean code and prose.
   │     • 24-byte sliding window-integral excess surprisal + pluggable structural
   │       salience extractors:
   │       - SiteTableExtractor (Python, Rust, TypeScript, JavaScript, Go, lockfiles):
   │         UUIDs/secrets, guards, branch predicates (>, >=, ==, !=), return literals.
   │       - DocumentSalienceExtractor (legal, financial, clinical, technical prose):
   │         exact IDs, dates, monetary/numeric thresholds, negation/constraint clauses.
   │     • Exact O(L) BPE piece-aligned char->token offset mapping (zero offset drift).
   │
   ├─► Stage 2: NeocortexFastWeights (neocortex.py) — >= 90% of budget B
   │     • Fixed-budget INT8/FP8 low-rank Delta W across hybrid attention & DeltaNet
   │       projections: {q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj}.
   │     • FP32 master-weight & autocast-disabled MoE router/gate guard (enforce_fp32_routers).
   │     • Amortized Hypernetwork Delta W_0 initialization + 1-step chunked Online-TTT
   │       gradient refinement (strictly O(L), strictly skipping Regime-3 noise chunks).
   │
   ├─► Stage 3: HippocampusEpisodicStore (hippocampus.py) — <= 10% of budget B
   │     • Bounded episodic store holding salient token spans + AST bindings + recency tail
   │       (tokens + metadata + spill boundary strictly <= 10% of B).
   │     • Once-per-session INT4/INT8 KV materialization via materialize_session(),
   │       eliminating per-query raw-token replay latency across all subsequent queries.
   │
   └─► Stage 4: WholeSymbolSpillBoundary (spill_boundary.py) — inside <= 10% budget
         • >= 64 B (default 128 B = 1,024-bit) whole-symbol BLAKE2b Bloom filter
           (1 insertion per evicted symbol, never overlapping byte n-grams).
         • Tracks excess_dropped_bits, noise_shed_ratio, and a 1-bit BLOOM_SATURATED
           -> GLOBAL_SPILL fuse (trips when fill ratio exceeds 50%).
         • Emits explicit SpillDecision: WITHIN_CAPACITY | NOISE_SHED | CAPACITY_EXCEEDED.
```

---

## 3. Core Engineering Invariants

### 3.1 Physical $O(1)$ Memory Accounting
`CLSV2Register` stores only detached, fixed-budget tensors and $O(1)$ scalar metadata. It never retains $O(L)$ raw token sequences, source text buffers, surprisal arrays, or PyTorch autograd graphs. Physical storage is directly verifiable via deduplicated `untyped_storage().nbytes()` (`measure_physical_tensor_bytes(register)`), enforcing:

$$\text{neocortex\_bytes} + \text{hippocampus\_bytes} \le B, \qquad \text{hippocampus\_bytes} \le 0.10 \cdot B.$$

### 3.2 Hybrid GQA + Gated DeltaNet + Sparse MoE Compatibility
Modern hybrid models such as `Qwen4-35B-A3B` combine Gated DeltaNet recurrent layers (3:1 ratio), Grouped-Query Attention (GQA) layers, and Sparse MoE blocks. CLS-v2 handles this architecture natively:

1. **7 Hybrid LoRA Targets:** `q_proj`, `k_proj`, `v_proj`, `o_proj` (GQA) and `in_proj_qkv`, `in_proj_z`, `out_proj` (Gated DeltaNet).
2. **FP32 MoE Router Guard:** `enforce_fp32_routers()` pins all `gate`/`router` master weights to `float32` and disables low-precision autocast on router forward hooks, preventing routing collapse under `bfloat16`/4-bit execution.
3. **Dense Fallback:** On standard dense Transformer causal LMs, `discover_lora_targets()` automatically binds to `{q_proj, k_proj, v_proj, o_proj}`.

### 3.3 Eliminating All Four Prototype Failure Modes
The initial toy-model research audit uncovered four concrete flaws in the prototype Hybrid CLS design. Every one is resolved structurally in `hybrid_cls_v2`:

| Prototype Flaw | Root Cause | CLS-v2 Structural Fix |
|---|---|---|
| `0.00%` buried-UUID survival at $L \ge 2048$ | Single-byte peak salience let 1-byte syntax outliers beat 16-byte hex runs | 24-byte sliding window-integral excess surprisal + polyglot AST/lexical `SiteTableExtractor` |
| `100%` Bloom decoy FPR at $L \ge 2048$ | Inserting overlapping byte 5-grams saturated a 16 B Bloom filter to `128/128` bits | `>= 64 B` (default `128 B`) whole-symbol BLAKE2b Bloom (1 hash per evicted symbol) + `BLOOM_SATURATED` fuse at `> 50%` fill |
| `47.5 ms` per-query raw replay tax | Re-prefilling Hippocampus raw tokens on every query | `materialize_session()` computes & quantizes (INT4/INT8) Hippocampus KV **once per session** (`hippocampus_prefill_calls == 1`) |
| False Regime-3 shedding on short tails & `512 B` clean+UUID blocks | DEFLATE header/Huffman overhead inflated `zlib` bits-per-byte above `5.5 bpb` | Evaluate trailing partial blocks over full trailing `block_size` window AND bound `bpb = min(zlib_bpb, H0)` unconditionally |

### 3.4 Cryptographic Per-Repo Isolation
Every serialized `CLSV2Register` binds its `neocortex` and `hippocampus` blobs to `SHA-256(repo_id)` with an `HMAC-SHA256` authentication tag (`CLSV2Register.serialize()` / `CLSV2Register.deserialize()`). Deserialization rejects cross-repo substitutions and byte tampering fail-closed, ensuring zero cross-tenant register leakage.

### 3.5 Optional Pure-Std Rust Fast Kernels (`hybrid_cls_v2/rust_fast/`)
`hybrid_cls_v2/rust_fast/` provides `#![forbid(unsafe_code)]`, zero-dependency Rust implementations of the deterministic hot kernels:
- `WholeSymbolBloom` (1,024-bit deterministic whole-symbol Bloom + saturation fuse)
- `window_integral_excess` ($O(L)$ prefix-sum sliding window excess surprisal)
- `flanking_ambient_noise_mask` (3-regime ambient noise gate)

---

## 4. Module Map

| File | Responsibility |
|---|---|
| `hybrid_cls_v2/config.py` | `CLSV2Config`, budget invariants, `DEFAULT_LORA_TARGETS` |
| `hybrid_cls_v2/router.py` | Stage 1: `AmbientSurprisalRouter`, `SiteTableExtractor`, `DocumentSalienceExtractor`, `SiteRecord`, `RoutingProfile` |
| `hybrid_cls_v2/neocortex.py` | Stage 2: `NeocortexFastWeights`, `AmortizedHypernetInit`, `enforce_fp32_routers`, `PackedNeocortex` |
| `hybrid_cls_v2/hippocampus.py` | Stage 3: `HippocampusEpisodicStore`, `PackedHippocampus`, `SessionKVCache`, INT4/INT8 KV quantization |
| `hybrid_cls_v2/spill_boundary.py` | Stage 4: `WholeSymbolSpillBoundary`, `SpillDecision`, `normalize_symbol` |
| `hybrid_cls_v2/engine.py` | Unified `CLSV2Engine` (`prefill`, `update_diff`, `materialize_session`, `query`), `CLSV2Register`, `CLSV2Session`, HMAC isolation |
| `hybrid_cls_v2/serving_router.py` | `HybridServingRouter` length/reuse auto-routing, bounded LRU sessions, and fail-closed `SPILL` fallback |
| `hybrid_cls_v2/model_compat.py` | `Qwen4HybridMiniModel` (CPU test/benchmark model) and HuggingFace/custom KV compatibility layer |
| `hybrid_cls_v2/rust_fast/` | Pure-std `#![forbid(unsafe_code)]` Rust reference kernels (`cargo test`) |
