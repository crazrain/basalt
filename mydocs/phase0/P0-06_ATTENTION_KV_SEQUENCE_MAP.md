# P0-06 — Attention, Sequence and KV-Cache Compatibility

**Status:** IN_PROGRESS — model geometry and primary call graph are mapped; the Ada fallback/dispatch matrix needs closure.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Target:** Qwen4-35B-A3B (`qwen4exp`, `kA3b`), text inference first.

## 1. Model geometry that drives the audit

From `docs/models/qwen4-35b-a3b.md`:

- 40 transformer layers: 30 GDN recurrent layers and 10 QSA sparse-attention layers.
- Hidden width 2,048.
- 16 attention heads; 2 KV heads of width 256.
- Four hyper-connection streams, rank 256.
- QSA has an indexer and sparse block-selection path.
- Context configuration permits up to 1,048,576 tokens, while the documented serving example uses 262,144.

These are model requirements, not evidence that SM89 can already execute the full context range. First acceptance must establish correctness at a conservative context size and extend context only after memory and latency behavior are measured.

## 2. Call graph and data path

The P0-03 Qwen4Exp call graph identifies the following source-level sequence.

### Decode layer dispatch

`src/models/qwen4exp/decode/layer.cpp:1544-1577` determines the layer type, performs gated-residual work and enters `qsa_layer` or `gdn_layer`.

### QSA sparse attention

1. QSA performs its query/key projections and normalization, then applies RoPE.
2. The indexer features and KV/indexer state are updated.
3. `qsa_block_scores` and `qsa_block_topk` select sparse blocks.
4. `qsa_kv_resolve` resolves selected KV blocks into the required resident set.
5. The normal decode step calls `qsa_decode_attn_step`; alternate diagnostic/format paths gather Q8, Q4, K8V5 or pool-backed KV before attention.
6. Multi-token verify repeats block scoring/top-k and selected-KV resolution before the corresponding verify attention path.

Primary locators: `src/models/qwen4exp/decode/layer.cpp:1209-1218,1301-1322`; `src/models/qwen4exp/decode/verify/record_qsa.cpp:154-163,302-346`; `src/models/qwen4exp/prefill/qsa.cpp:139-221,249-277`.

### GDN recurrent path

- Prompt and decode have distinct preparation and recurrence paths.
- Decode resolves QKV/gate/output/recurrent weights, prepares activation images, then chooses fused or native preprocessing, gate and recurrence wrappers.
- Verify supports multi-token windows, dense QKV+Z projection, segmented/split recurrence, gates, normalization and Q8 output.
- Shared lower-level recurrence variants are in `src/kernels/cuda/gdn_window.cu`.

Primary locators: `src/models/qwen4exp/decode/layer.cpp:184-244`; `src/models/qwen4exp/decode/verify/record_gdn.cpp:58-109,149-179`; `src/kernels/cuda/gdn_window.cu`.

## 3. Architecture-sensitive attention findings

| Finding | Source and evidence | Current classification | Required SM89 handling |
|---|---|---|---|
| A3B dense INT8-row projections | `dense_tc()` and `dense_tc_pair()` select `dense_sk()` when `kNativeI8Row` and `dense_sk_supported()` pass; A3B input width is 2048 | **LIKELY existing Ada fallback**; per-output widths/alignment still to close | Enumerate every A3B projection; prove n_out multiple-of-8, alignment and format. Prevent Dense TC fallback if predicates fail |
| QSA half-query projection | `record_qsa.cpp` requires `N==2560`; A3B is `N==2048` and follows regular `dense_proj` | **NOT an A3B blocker**; separate `kFlash` path | Keep a separate Flash-Next audit; validate A3B regular dense/SK path |
| GDN middle-chain fusion | `hc_fused_supported()` accepts only compute major 12; `mid_chain_init()` logs unfused fallback on other devices | **CONFIRMED fused path excluded on SM89; unfused integration still open** | Keep fusion disabled and verify the actual unfused A3B path through HC FP8 and recurrence |
| A3B HC FP8 | `gr_read()` and A3B `fused_gr` route FP8 rows to `hc_fp8_mix_read(T=1)`; stream path avoids TMA but uses block-scaled MXFP8 MMA | **CONFIRMED mandatory Ada gap** | Replace block-scaled MMA with standard E4M3 `mma.sync` or a validated fallback; preserve row/segment scales |
| HC8 alternate path | `hc8_down_kernel` is cluster-based; standard A3B FP8 pack is checked by `hc_fp8_mix_has` first | **NOT standard A3B path; alternate fallback risk** | Do not select HC8 on SM89 unless capability-safe block-local variant exists |
| GDN recurrence | Below SM90, `rec_kernel` / `rec_seg_kernel` are omitted; ordinary host wrappers still choose `RecK` / `SegK`; split APIs exist | **CONFIRMED dispatch gap** | Route all A3B normal and segmented recurrence paths through `dec_gdn_rec_split` / `dec_gdn_rec_seg_split` on SM89 |
| QSA sparse/indexer/KV | A3B QSA call graph uses normal dense projections, block selection, KV resolve and attention | **PARTIAL** | Complete all remaining caller and format checks for selection, resolve, gather and attend |
| GDN projection and state | QKV/gate/output are dense projections followed by recurrence and state update | **PARTIAL** | Close dense-SK projection predicates and split recurrence; validate state parity |
| KV cache lifecycle | FP16 and INT8 model-supported KV paths | **PARTIAL** | Map append/resolve/gather/attend and verify state update/reset |



## 3.1 A3B-specific QSA architecture and dispatch findings

**Status:** source-mapped Ada candidate; physical SM89 parity and KV lifecycle remain open. Prompt-union and BF16 prompt-GDN test requirements are detailed in PH1-14 and PH1-15 of [the Phase 1 task breakdown](../PHASE_1_KERNEL_TASK_BREAKDOWN.md).  
**Sources:** `src/models/qwen4exp/prefill/qsa.cpp:138-198`; `src/models/qwen4exp/decode/layer.cpp:1290-1342`; `src/models/qwen4exp/kernels/qsa_select.cu:1207-1245,1330-1415`; `qsa_prompt_attn.cu:28-70`; `qsa_decode_attn.cu:27-70`; `qsa_dec_fused.cu:40-80`; `qsa_prompt_attn_body.inc:1-25,460-490`.

### Projection and shape routing

A3B has `N=2048`, so its QSA query/key/value projections use regular `dense_proj`. The optional `qsa_qproj_half` path is selected only when `N==2560`; this SM90+ TMA/mbarrier kernel is therefore not part of the A3B call path. A3B Q/K/V dense INT8-row projections use the Dense-SK candidate from P0-04/P0-05.

The prompt and decode attention wrappers route `kA3bShape` to the `q4_moe` attention body because A3B's query-head count matches that variant. The body uses ordinary FP16 `mma.sync.m16n8k16` and `cp.async` staging. The fused decode helper routes A3B to `q4_flash` only for the matching indexer-dimension specialization; its static assertion covers the indexer dimension, not all Flash-Next model geometry.

### Block-score and top-k selection

- `tc_device_ok()` queries the active device and accepts compute-capability major `>=8`. It enables the scorer's dynamic shared-memory size before returning true. The TF32 scorer and BF16 scorer are therefore source-eligible on SM89, subject to the device's shared-memory opt-in succeeding.
- Prompt selection tries the BF16 scorer first, optionally the two-pass scorer, then TF32, then the generic block-score kernel. Failure of one optimized scorer does not require a Blackwell-only path.
- Decode top-k attempts a clustered implementation only for small query counts. The host gate requires major `>=9`, PTX version `>=90`, and binary version `>=90`, as well as cluster occupancy/resource checks. SM89 returns false before launch.
- The ordinary top-k wrapper falls back to the one-CTA reference/register/wide kernels when the cluster path declines. The clustered device body is compiled only under `__CUDA_ARCH__ >= 900`; lower device code contains a trap stub, but the matching host gate prevents it from being launched.

### A3B QSA disposition

No new cluster/top-k or attention kernel is indicated for the first A3B SM89 port. Keep the regular projection, TF32/BF16/generic block-score selection, non-cluster top-k fallback and ordinary FP16/async-copy attention.

Required proof during implementation:
1. Assert that SM89 top-k takes the non-cluster path for one-token decode and that no cluster launch is attempted; compare register and wide fallbacks across short and long contexts. The optional --cluster-512k test is not an Ada gate.
2. Compare selected block IDs, tie-breaking and order, not just final attention output.
3. Compare prompt-union attention, oversized-union split-D fallback, per-query prompt fallback and decode attention outputs at A3B geometry against an independent FP64 reference.
4. Validate the complete KV lifecycle—append, selected-block resolve, gather, attention, state commit and reset—for FP16 and INT8 KV.
5. Verify that the A3B shape dispatch uses the intended q4_moe head geometry and the dedicated matching indexer specialization only where its dimension assertion holds.
6. Keep the existing qsa_prompt_attn_parity result distinct from prompt-union evidence: that test covers qsa_prompt_attn_batch, not qsa_prompt_attn_union.

The QSA architecture finding is source-level compatibility, not physical RTX 4090 validation.


## 4. KV-cache format, lifecycle and residency contract

Qwen4-35B-A3B accepts FP16 and INT8 KV; INT8 is the documented optimized recommendation. The source confirms that QSA stores K/V in paged arrays and gathers selected cells into FP16 scratch before the ordinary attention kernel. The first Ada port therefore does not need a new SM89-specific QSA attention kernel for these two formats. It must preserve the KV codecs, page mapping, selected IDs and state lifecycle.

### 4.1 Mandatory first-port formats

| Format | Stored K/V representation | Per-token bytes per QSA layer at A3B geometry | Initial use |
|---|---|---:|---|
| FP16 | 2 KV heads × 256 values × 2 bytes × K/V | 2,048 B | Correctness baseline |
| INT8 | K/V codes: 2 × 256 bytes; FP16 scales: 2 × 4 groups × 2 bytes for both K and V, group size 64 | 1,056 B | Required compressed acceptance path |
| Q4_0 / NVFP4 Q4 | Rotated K/V plus format-specific block scales | Not included in first budget | Experimental, defer |
| K8V5 | Rotated Q8_0 K + Q5_1 V | Not included in first budget | Experimental, defer |
| K8V4 hybrid | INT8 K + Q4_0 V with V rotation | Not included in first budget | Experimental / drafter-related, defer |

The Q8 cache group size is **64**, not 32. Each K/V stream has four scale groups for a 256-value head, and each stored scale is FP16. The gather kernel dequantizes selected INT8 cells into the same FP16 scratch consumed by QSA attention. The attention input contract remains unchanged.

### 4.2 Source-confirmed lifecycle

1. **State planning:** qsa_state_bytes() and qsa_state_init() in src/models/qwen4exp/decode/layer.cpp choose page count, resident slot count, K/V format, indexer pooled-key arrays, RoPE tables, step buffer and host mirror. src/models/qwen4exp/decode/session.cpp creates per-session QSA state, applies shared/elastic arena policy and resets state between sessions.
2. **K/V append:** record_qsa.cpp normalizes and rotates K, then appends K/V using kv_append_step() (FP16) or kv_append_q8_step() (INT8). Indexer raw-key append and pooled-key update are separate operations and must not be confused with value-KV storage.
3. **Indexer and selection:** qsa_index_step() scores completed blocks; qsa_block_scores*() and qsa_block_topk() produce ordered selected cell IDs. The selection contract includes ascending-index tie-breaking and an identity prefix below the top-k threshold.
4. **Resolve:** when state uses streaming mode, qsa_kv_resolve() calls kv_stream_resolve(); mode 0 uses an identity page table and requires no host-page resolve.
5. **Gather:** selected cells are gathered through the logical-to-physical page table into contiguous FP16 K/V scratch. INT8 gather applies the stored FP16 scale and converts to FP16; FP16 gather copies page values.
6. **Attention:** qsa_attend_step() runs ordinary per-query-head GQA softmax attention over selected FP16 scratch.
7. **State/reset:** qsa_state_zero() clears resident K/V, indexer tails/dead rows/pooled keys and resets the streaming page map. Session reset/restore and verify-window commits must preserve the same logical cells and state.

### 4.3 Residency modes

| QsaState::kv_mode | Meaning | Storage and transfer behavior | First-port disposition |
|---|---|---|---|
| 0 | Fully resident | All logical pages have a VRAM page; page table is identity. No pinned host mirror is allocated by streaming branch. | Default path; bring up FP16 first, then INT8 |
| 1 | Streaming / resident window | Full logical K/V copy is allocated in pinned mapped host RAM; selected resident pages are held in VRAM. kv_stream_resolve() chooses misses and copies page runs with ordinary CUDA uint4 load/store kernels. | Ada-compatible candidate; validate copy ownership, event order, cache replacement and counters |
| 2 | Ring | Page table maps logical pages modulo fixed slots; used for ring/drafter-style state, not first A3B QSA acceptance. | Defer unless ordinary A3B text runtime requires it |

The default resident limit is zero, which selects mode 0. Mode 1 is selected only when a positive resident limit is configured below the sequence's full page count. qsa_kv_resident_min() is 20,480 cells; with A3B's four-cell page granule, this is 5,120 pages. The streaming resolver uses a clock-style slot sweep and refuses fewer than 1,024 slots per pool block; the engine minimum provides 5,120.

Mode 1 allocates a full-context pinned host mirror with cudaHostAllocMapped | cudaHostAllocPortable and obtains a device-visible mapped pointer. kv_stream_resolve() launches an ordinary resolve kernel followed by a copy kernel; the copy uses aligned 16-byte uint4 accesses. There is no TMA dependency. Host mapping does not remove pinned-RAM capacity or PCIe bandwidth constraints.

### 4.4 KV bytes per token and context floors

Using A3B's 10 QSA layers, 2 KV heads and 256 values per head:

- FP16: 2 heads × 256 values × 2 bytes × 2 (K,V) = 2,048 B/token/layer. Across 10 QSA layers: **20,480 B/token**.
- INT8: K/V codes = 2 × 256 bytes; scales = 2 (K,V) × 2 heads × 4 groups × 2 bytes = 32 bytes. Total 1,056 B/token/layer. Across 10 layers: **10,560 B/token**.

| Context | FP16 K/V floor (10 QSA layers) | INT8 K/V floor (10 QSA layers) |
|---:|---:|---:|
| 8K | 160 MiB | 82.5 MiB |
| 32K | 640 MiB | 330 MiB |
| 128K | 2.5 GiB | 1.289 GiB |
| 262,144 | 5 GiB | 2.578 GiB |
| 1,048,576 | 20 GiB | 10.3125 GiB |

These are **K/V pool bytes only**. They exclude indexer pooled keys/tails/dead rows, page tables, position and RoPE storage, host/device staging, attention scratch, graph pools, allocator alignment and concurrent sessions. These are format-size calculations, not measured runtime allocations.

**RTX 4090 implication:** a fully resident 1M-context FP16 QSA cache consumes about 20 GiB before any model weights or other allocations, so it is not a viable first-port configuration on a 24 GB card. INT8 at 10.3125 GiB is also only a K/V floor and competes with weights, expert residency and scratch. Long-context acceptance therefore needs either a smaller context or explicit KV streaming with pinned host RAM. Neither path should be called “1M supported” before full-model measurements.

### 4.5 Initial SM89 operating order

- Start fully resident FP16 KV at a small context for the numerical baseline.
- Add fully resident INT8 KV next, checking the 64-value group scale contract and dequantized FP16 scratch.
- Add --kv-resident streaming as a separate memory-tier configuration, not as an invisible fallback.
- Measure resident slots, full pinned host bytes, page misses/copies, PCIe bytes and latency; keep CPU/host cache pressure visible.
- Defer Q4/K8V5/K8V4 and ring mode until standard FP16/INT8 paths pass.
- Increase context only after the K/V floor, indexer/RoPE overhead, model weights, expert cache and scratch are measured together.

Primary source map:
- Lifecycle and allocation: src/models/qwen4exp/decode/layer.cpp:448-518,522-575,580-810,886-922,1098-1103; src/models/qwen4exp/decode/session.cpp.
- Per-token append / selection / gather / attend: src/models/qwen4exp/decode/verify/record_qsa.cpp:43-91,209-260,294-360; src/models/qwen4exp/kernels/qsa.cu:121-175,405-512,596-694.
- INT8 codec: include/basalt/models/qwen4exp/kernels/kv_q8.hpp:18-36; src/models/qwen4exp/kernels/kv_q8.cu:22-135.
- Streaming resolver and copies: src/models/qwen4exp/kernels/kv_stream.cu:25-80,107-245,258-354.
- Layout contract: include/basalt/models/qwen4exp/kernels/qsa.hpp:65-85,137-180,336-355; include/basalt/models/qwen4exp/decode/kv_arena.hpp.


### A3B prompt GDN path

The prompt GDN path is separate from decode's recurrence wrappers:

- \`src/models/qwen4exp/prefill/gdn.cpp:35-52\` executes \`gdn_gates\` and then \`gdn_recurrence_bf16\`.
- \`gdn_recurrence_bf16\` is implemented by \`src/kernels/cuda/gdn_prompt.cu:752-764\`; it dispatches a prepare kernel, a 16-token chunk recurrence kernel, a convolution-history update and an output normalization kernel.
- The chunk kernel uses CTA-local shared-memory mbarriers and \`cp.async\`, but its initialization sequence contains \`fence.mbarrier_init.release.cluster\` (\`gdn_prompt.cu:491\`). PTX ISA 9.5 gates both \`.op_restrict\` and \`.cluster\` scope to SM90+, so the mandatory A3B prompt path has an independent Ada compatibility issue.
- The mbarrier objects are \`.shared::cta\`; an Ada alternative may use an appropriate CTA-local initialization/order sequence, but the exact replacement must preserve producer/consumer correctness. See P0-04 §3.19.

This prompt kernel is not replaced by the decode split path described below. Keep separate tests for prompt chunk progression and decode/verify state transitions.



## 5. Initial test and failure requirements

1. **State identity:** with fixed inputs, compare GDN recurrent state and QSA selected block IDs after every layer/window against the same baseline implementation.
2. **KV identity:** compare append/gather/read results before comparing final logits.
3. **Sparse selection:** validate top-k block IDs, tie-breaking and ordering, not only the final attention output.
4. **Numerics:** report maximum absolute/relative error, RMS error and final-logit/KLD effects for each format.
5. **Lifecycle:** verify prompt→decode, chunked prompt→decode, verify→commit and repeated session reset.
6. **No unsupported kernel selection:** SM89 must not enter TMA/mbarrier/cluster-only kernels, even when shape/type support checks pass.

## 6. P0-06 closure conditions

- [ ] A3B QSA projection/score/top-k/attention callers are linked to their architecture gates; physical block-ID and attention parity remains pending.
- [ ] A3B GDN normal/segmented recurrence callers are traced through every verify branch and split-kernel selection.
- [ ] Every SM90+/SM120-only kernel has a concrete SM89 replacement or an explicitly excluded optional feature.
- [ ] The fallback predicates are architecture-aware at the public dispatch boundary.
- [ ] FP16 and INT8 KV append/gather/attention paths are mapped and mode 0/1 transitions are understood.
- [ ] Pinned-host streaming resolve/copy behavior, 5,120-page minimum window and miss/counter reporting are mapped.
- [ ] Verify-window and recurrent-state semantics are included in parity tests.
- [ ] KV floors (20,480 B/token FP16; 10,560 B/token INT8 across 10 QSA layers) are reflected in context planning; 1M full-resident FP16 is not an RTX 4090 acceptance target.
- [ ] Context limits are staged and measured rather than inherited from the Blackwell model page.
- [ ] Physical SM89 test evidence is produced only during authorized implementation.

## 7. Evidence boundary

This report combines source mapping at `03e897d4d5534075733607eddce2e04832d4c213` with model/precision documentation. It does not claim full QSA, GDN, KV, 262K or 1M-context support on SM89. No source, CMake, workflow, model or runtime changes and no builds/tests/benchmarks/inference were performed.


## 8. A3B GDN prompt and QSA prompt-union close-out details

### GDN prompt (separate from decode recurrence)

- `gdn_prompt.cu` places its `mbarrier` objects in CTA dynamic shared memory and initializes them with `mbarrier.init.shared::cta`.
- The current `fence.mbarrier_init.release.cluster` is an SM90+ operation. The kernel already performs `__syncthreads()` after thread 0 initializes those CTA-owned barriers.
- The A3B prefill GDN call is BF16 and reaches `gdn_recurrence_bf16`; existing `gdn_chunk_parity.cu` covers the FP32 overload instead. A direct BF16 test is required.
- Keep this prompt-kernel issue separate from decode `dec_gdn_rec` / `dec_gdn_rec_seg` split dispatch.

### QSA prompt-union

- A3B `qsa.cpp` attempts `qsa_prompt_attn_union` (or BF16 variant) for eligible 16-head prompt rows before its per-query fallback.
- The union kernel is ordinary `cp.async` + FP16 `mma.sync`; it is not the QSA decode top-k cluster kernel.
- Add direct tests for ordinary union, oversized split-D and forced resource refusal at A3B geometry. Existing batch-attention parity alone does not cover the active union branch.

