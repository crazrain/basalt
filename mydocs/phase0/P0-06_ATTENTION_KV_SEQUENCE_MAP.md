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

## 4. KV-cache contract

The Qwen4-35B-A3B model page accepts FP16 and INT8 KV; its documented recommendation is INT8. The pack's precision page reports a paired comparison of `--kv int8` versus `--kv fp16` on a reference environment. That establishes model-level format intent, not SM89 execution correctness.

Initial SM89 plan:

- Use FP16 KV as the correctness baseline because it avoids making cache quantization a second variable while kernel dispatch is being ported.
- Add INT8 KV as the required optimized acceptance path after FP16 correctness.
- Keep Q4, K8V5 and other experimental formats outside the first mandatory gate unless the A3B runtime explicitly requires them.
- Preserve the indexer's own keys/values and sparse-block metadata separately from the value KV cache.
- Validate append, resolve, sparse gather, attention, eviction/residency, verify-window updates, and slot reuse as one lifecycle.
- Test short prompts, multi-chunk prefill, decode, verify windows, context truncation and long-context growth.

Primary source map:
- KV kernels: `src/models/qwen4exp/kernels/kv_q4.cu`, `kv_q8.cu`, `kv_k8v5.cu`, `kv_stream.cu`.
- RoPE: `native_rope.cu`, `rope.cu`.
- QSA selection: `qsa_select.cu`, `qsa_select_wide.cu`, `qsa_topk_part.cu`.
- QSA attention: `qsa_prompt_attn.cu`, `qsa_decode_attn.cu`, `qsa_dec_attn.cu`, `qsa_dec_fused.cu`.
- Call-site map: `mydocs/phase0/P0-03_QWEN4EXP_KERNEL_CALL_GRAPH.md`.

## 5. Initial test and failure requirements

1. **State identity:** with fixed inputs, compare GDN recurrent state and QSA selected block IDs after every layer/window against the same baseline implementation.
2. **KV identity:** compare append/gather/read results before comparing final logits.
3. **Sparse selection:** validate top-k block IDs, tie-breaking and ordering, not only the final attention output.
4. **Numerics:** report maximum absolute/relative error, RMS error and final-logit/KLD effects for each format.
5. **Lifecycle:** verify prompt→decode, chunked prompt→decode, verify→commit and repeated session reset.
6. **No unsupported kernel selection:** SM89 must not enter TMA/mbarrier/cluster-only kernels, even when shape/type support checks pass.

## 6. P0-06 closure conditions

- [ ] A3B-specific call sites for QSA and GDN are traced from layer driver to launch.
- [ ] Every SM90+/SM120-only kernel has a concrete SM89 replacement or an explicitly excluded optional feature.
- [ ] The fallback predicates are architecture-aware at the public dispatch boundary.
- [ ] FP16 and INT8 KV paths are mapped for append, resolve, gather and attend.
- [ ] Verify-window and recurrent-state semantics are included in parity tests.
- [ ] Context limits are staged and measured rather than inherited from the Blackwell model page.
- [ ] Physical SM89 test evidence is produced only during authorized implementation.

## 7. Evidence boundary

This report combines source mapping at `03e897d4d5534075733607eddce2e04832d4c213` with model/precision documentation. It does not claim full QSA, GDN, KV, 262K or 1M-context support on SM89. No source, CMake, workflow, model or runtime changes and no builds/tests/benchmarks/inference were performed.
