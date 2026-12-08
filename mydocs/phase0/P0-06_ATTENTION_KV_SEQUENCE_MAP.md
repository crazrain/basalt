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
| QSA half-query projection | `src/models/qwen4exp/kernels/qsa_mid.cu`; SM90+ TMA/mbarrier body, lower-architecture trap; host support predicate checks shape/type but has no visible architecture check in the inspected path | **CONFIRMED SM90-only kernel; caller fallback unresolved** | Make the public dispatch capability-aware; route to a regular projection or add an Ada implementation |
| GDN middle-chain fusion | `src/models/qwen4exp/kernels/mid_chain.cu`; persistent fused TMA/mbarrier implementation guarded for SM90+; init refuses fusion when the HC/shape/resource predicate fails and logs an unfused fallback | **CONFIRMED SM90-only fused path; fallback safety unresolved** | Keep fusion disabled on SM89 and prove every unfused stage is SM89-safe |
| A3B GDN middle-chain | `mid_chain_a3b.cu` is a separate A3B instantiation | **A3B-specific audit required** | Do not transfer Flash-Next template evidence without checking A3B instantiation and call site |
| GDN recurrence | `src/kernels/cuda/gdn_window.cu` has an SM90 cluster path and a split recurrence instantiation below SM90 | **Ada fallback candidate exists; runtime path needs proof** | Explicitly select split recurrence on SM89 and verify state/order parity |
| Dense Tensor Core path | `src/models/qwen4exp/kernels/dense_tc.cu`; device implementation is SM90+ and lower path traps; shape/type support predicate is not itself an architecture gate | **CONFIRMED dispatch gap** | Route to a supported dense-sk / INT8 row path or implement an Ada kernel for A3B geometry |
| HC8 / fused HC | `hc8_gr.cu`, `hc_fused.cu`, `hc_fused_a3b.cu`; cluster/DSM and/or SM120-only fused TMA paths are present | **CONFIRMED incompatible optimized variants; Ada algorithm required** | Rebuild block-local HC8 or use non-cluster/non-TMA HC operations; validate A3B separately |
| QSA prompt/decode kernels | Multiple QSA prompt, decode, selector, top-k and KV TUs are mapped in P0-03 | **Mixed / not yet closed** | Per-wrapper audit of TMA, cluster, mbarrier, shared memory, tile size and fallback |

The presence of `launch_pdl` plain-launch behavior below SM90 does not make a kernel that contains TMA or cluster operations Ada-compatible. The device body and the public caller must both be safe.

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
