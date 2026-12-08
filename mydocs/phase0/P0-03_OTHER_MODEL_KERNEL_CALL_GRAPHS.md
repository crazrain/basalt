# P0-03 — Other Model CUDA Kernel and Runtime Call Graphs

**Status:** COMPLETE — six non-Qwen model groups, production/test boundaries and runtime paths mapped  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`

## 1. Scope and build-target classification

This report covers the 45 CUDA translation units outside the Qwen4Exp and shared `src/kernels/cuda` groups:

| Model | Tracked `.cu` files | Production target(s) | Test-only CUDA TUs |
|---|---:|---|---|
| DeepSeek-V4.1 | 13 | `model_deepseek41`, `deepseek41_kernels`, `deepseek41_attn`, `deepseek41_vision` | `kernels/cache_rows_parity.cu` |
| ERNIE-5.5 | 5 | `ernie55_kernels` | None in the tracked CUDA set |
| GLM-5.3-Flash | 10 | `model_glm5next` | None in the tracked CUDA set |
| Hy4-flash | 4 | `hy4flash_kernels`, `hy4flash_dfly_kernels` | None in the tracked CUDA set |
| Inkling 2 | 10 | `inkling2_kernels`, `inkling2_experts` | `kv_int8_parity.cu`, `kv_nvfp4_parity.cu` |
| Gemma 4 | 3 | `gemma4_kernels` | None in the tracked CUDA set |
| **Total** | **45** | | **3 test-only** |

The count is derived from the complete tracked path inventory. It distinguishes production libraries from CUDA parity programs; a test TU being built in a testing configuration does not make it part of model runtime inference.

## 2. Architecture assignment and SM89 peer capability

### 2.1 Target-level architecture assignment

- `deepseek41_kernels` explicitly uses `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}` in `src/models/deepseek41/kernels/kernels.cmake:3-9`, SHA `2e4bf9f18389cc0b3d48266b0c6bb0326106ad7d`.
- `deepseek41_attn` in `src/models/deepseek41/kernels/attn.cmake:3-10`, SHA `ec15a6bdf78bc56bdb8dabe633402dd56ca02fba`, inherits the primary architecture.
- `inkling2_experts` explicitly uses `BASALT_CUDA_ARCH_A` in root `CMakeLists.txt:337-344`. It is not an SM89 peer compile target.
- Hy4, ERNIE, GLM and Gemma model kernel targets have no separate target-wide CUDA architecture assignment in the inspected CMake blocks; they inherit the primary architecture unless a source-level option says otherwise.
- PEER_ADA's special SM89 source additions for this report are `deepseek41/prefill_ffn.cu` and `hy4flash/kernels/ops.cu`. No equivalent per-source SM89 codegen was found for ERNIE, GLM, Inkling or Gemma.

### 2.2 Model-declared GPU modes

| Model | Adapter declaration | Meaning established by source | SM89 peer |
|---|---|---|---|
| DeepSeek-V4.1 | `{kMaxSecondCards + 1, 2, 0, true}` | Peer experts distributed by layer blocks and two-card layer split | **Declared** |
| Hy4-flash | `{kMaxSecondCards + 1, 2, 0, true}` | Peer experts by layer block and layer split | **Declared** |
| GLM-5.3-Flash | `{2, 0, 0, true}` | One peer holding experts; no prompt-stage or layer-split mode | **Declared** |
| ERNIE-5.5 | `{kMaxSecondCards + 1, 2, 0}` | Peer/split capability, but no fourth `peer_ada` field | **Not declared** |
| Inkling 2 | `{2, 2, 0}` | Peer/split capability; its comment says prompts read alone on two cards | **Not declared** |
| Gemma 4 | `{0, 0, 0}` | Adapter comment says a second card has no work to take | **Not enabled** |

Adapter evidence:
- DeepSeek: `src/models/deepseek41/adapter.cpp:75-81`, SHA `b462ae2097ca928b53ac01e755ca0781fc90da10`.
- Hy4: `src/models/hy4flash/adapter.cpp:125`, SHA `f89e29ded37dd62e227a4dafb9c32f99f268aa20`.
- GLM: `src/models/glm5next/adapter.cpp:64-67`, SHA `b45193adf8614260058de1b878298e6e6c9064a7`.
- ERNIE: `src/models/ernie55/adapter.cpp:60-64`, SHA `2e5fd88f123a8e6960bd946677265e01be7b6c27`.
- Inkling: `src/models/inkling2/adapter.cpp:50-56`, SHA `9918a4c4a284bc07eb938f93157ff895bbc746e9`.
- Gemma: `src/models/gemma4/adapter.cpp:70-71`, SHA `259184a7911244cc729501b976043051ef6e5d8a`.

**Important distinction:** a model may support a Blackwell-to-Blackwell peer or layer split without declaring SM89 peer support. ERNIE's session comments explicitly describe GPU 0 + GPU 1 expert placement and dual-GPU `PeerShare`, but its adapter omits the `peer_ada` field. Inkling likewise has peer expert and split concepts, but its adapter omits that flag. The common GPU selector therefore must not infer Ada eligibility from generic peer support.

## 3. Per-model kernel and call-graph map

### 3.1 DeepSeek-V4.1 — sparse MQA, indexer, MoE, peer prompt

**Production source groups**
- Base model target: `attn_dense.cu` (RMS norm), `dspark_kernels.cu` (DSpark/MoE/Markov utilities), `ops.cu` (row sums, argmax, copies and weighted sum), `prefill_ffn.cu` (SwiGLU and token weighted sum), plus C++-integrated CUDA units.
- `deepseek41_kernels`: `engram.cu` and `attn_index.cu`.
- `deepseek41_attn`: `attn_mqa.cu`, `q_path.cu`, `attn_out.cu`, `attn_out_grouped.cu`, `prefill_attn.cu`.
- `deepseek41_vision`: `vision/encoder.cu`.
- `cache_rows_parity.cu` is test-only.

**Runtime path**
1. `ops_kernels.cpp` prepares native Q8_1 activations and attention/MoE scratch; its call path uses shared `native_mmvq`, Q8_1 quantization, grouped native expert code and DeepSeek attention helpers.
2. `attn_index.cu` supplies latent/index key preparation, rotary/index score kernels and key compression. `attn_mqa.cu` supplies sparse MQA partial and merge. `prefill_attn.cu` supplies the fused prompt sparse-MQA route.
3. `dspark_kernels.cu` supplies the DSpark routed/drafter and auxiliary kernel family; `ops.cu` provides row-level utilities.
4. Expert placement is routed through `ExpertTier`; `ops_kernels.cpp:912-1031` arms/raises/runs/finalizes the peer expert share around the main GPU grouped expert launch.
5. For prompt rows, `prefill_ffn.cpp:503-551` creates the `PeerShare::Layer` callback using `swiglu_split_clamped`, and `start_peer` submits second-card experts through MMQ.

**SM89 evidence and caveat**
- The adapter explicitly declares `peer_ada=true` because `prefill_ffn.cu` is separately compiled for SM89.
- This establishes the prompt peer activation path plus the common peer expert path, not native SM89 primary attention or dense execution.
- `attn_index.cu` has a cluster-dimension indexer kernel and distributed shared-memory mapping. `prefill_attn.cu` includes MMA/TMA markers. The primary architecture requirements and fallbacks belong in P0-04.

Key source evidence:
- `src/models/deepseek41/ops_kernels.cpp:912-1031`, SHA `7d8428fe6514c6a5d06b5af7d4d5f534eb883dca`.
- `src/models/deepseek41/prefill_ffn.cpp:503-551`, SHA `150838fde1f25c831aabf83932a16d36f006b280`.
- `src/models/deepseek41/kernels/attn_index.cu`, SHA `22f3e50ef94291338bba874cbf366290e67e5a96`.
- `src/models/deepseek41/kernels/prefill_attn.cu`, SHA `0c34f61258cb22b03d86986bd5db534ae9a78518`.

### 3.2 Hy4-flash — MLA, indexer, latent expert, DFLY

**Production source groups**
- `hy4flash_kernels`: `kernels/mla.cu`, `kernels/ops.cu`, `kernels/indexer.cu`.
- `hy4flash_dfly_kernels`: `dfly_kernels.cu`.
- These are four production TUs; no test-only CUDA TU is counted in the model's four-file inventory.

**Runtime path**
1. `session.cpp` builds attention/indexer buffers and invokes `idx_pool`, `idx_scores_rows`, and `idx_select_rows` for pooled sparse selection.
2. `kernels/mla.cu` provides the head query/attention path, including the MMA attention variant.
3. MoE expert work is run through the shared native expert grouping and the layer's ExpertTier.
4. The model's second-card prompt share is a `PeerShare::Layer`; `session.cpp:2865-2884` supplies a clamped SwiGLU callback which calls `swiglu_split_clamped` in `kernels/ops.cu`.
5. `dfly_kernels.cu` contains DFLY's absorb/expand/gather/gate-add helpers. `dfly.cpp` calls these helpers while running the DFLY side path; session windows call `dfly_.begin_window`, `run`, `hidden`, and `draft_end`.

**SM89 evidence and caveat**
- The adapter explicitly declares `peer_ada=true`; CMake compiles only `kernels/ops.cu` as the model-specific SM89 peer addition because its SwiGLU callback runs on the peer.
- `mla.cu`, `indexer.cu`, and `dfly_kernels.cu` inherit primary architecture and are not separately compiled for SM89 by PEER_ADA.
- `mla.cu` has MMA/FP8 paths and `indexer.cu` has MMA. Their SM89-primary feasibility is separate work for P0-04/P0-09.

Key evidence:
- `src/models/hy4flash/session.cpp:2865-2884`, SHA `18ffa07508080811b6810e5068e028c1899620d2`.
- `src/models/hy4flash/kernels/ops.cu:387-390`, SHA `1c5769d78a46055bf9de724fd0e2fd7e60d78a30`.
- `src/models/hy4flash/kernels/mla.cu`, SHA `070c7d0f5506cebdc79934a5000d9c457a4b4f75`.
- `src/models/hy4flash/kernels/indexer.cu`, SHA `6e0410a2ecfe10040f32127419553724277add78`.

### 3.3 GLM-5.3-Flash — KDA recurrence, pooled indexer, sparse MLA, experts

**Production target:** `model_glm5next` includes all ten CUDA TUs: `kda.cu`, `kda_front.cu`, `kda_norm.cu`, `kpool.cu`, `idx_score.cu`, `idx_select.cu`, `mla_sparse.cu`, `cell_expand.cu`, `head_transpose.cu`, `expert_sum.cu`. The target inherits the primary CUDA architecture.

**Runtime path**
1. `forward.cpp` prepares KDA convolution/history, front projections, then calls `kda_front_rows` + `kda_scan` for multi-row windows or `kda_front` + `kda_step` for single-token execution.
2. The pooled indexer stages/compresses key pools with `kpool_stage`/`kpool_compress`; `idx_score` and `idx_select` generate sparse pool IDs; `cell_expand` converts pool picks into the exact sparse cell list; `mla_sparse` performs sparse MLA attention.
3. The FFN routes expert IDs and uses `ExpertTier`. `forward.cpp:1426-1503` obtains a peer expert, arms it, raises the expert plan, then runs the primary card's `native_expert_grouped_clamped`; fetched peer rows join the weighted sum and `finish`.
4. Prompt MoE in `prompt_moe.cpp` uses MMQ products and an optional `PeerShare::Layer` callback.

**SM89 evidence and caveat**
- The adapter declares `peer_ada=true`; comment says the model has one peer holding experts and no prompt stage or layer split.
- The ten model CUDA files themselves inherit the primary architecture; the PEER_ADA codegen list does not add model-specific GLM CUDA TUs. The peer expert path uses the generic PeerExperts grouped kernel infrastructure, not a distinct GLM SM89 kernel.
- `kpool.cu` was later inspected directly in P0-04: its three pooled-indexer kernels are ordinary CTA kernels, and no TMA, Cluster or distributed shared-memory operation was found in that file. This supersedes the earlier broad marker note.

Key evidence:
- `src/models/glm5next/forward.cpp:1010-1028,1068-1118,1426-1503`, SHA `39c08756838b0a79c117ea7419486468bce1c341`.
- `src/models/glm5next/prompt_moe.cpp:209-242,2386-2430,2549-2580`, SHA `eee488272b4b677cedf7d2b151071af156f114a2`.
- `src/models/glm5next/kernels/kda.cu`, SHA `8ef092586a60b4a0308d80b9ac1e74e7d771711f`.
- `src/models/glm5next/kernels/mla_sparse.cu`, SHA `05a419dab9c355af17c1e8b9444460f6cd699cb8`.

### 3.4 ERNIE-5.5 — HCA, MLA-DSA, mHC, MXFP4 MoE, DSpark

**Production target:** `ernie55_kernels` owns five CUDA TUs: `ops.cu`, `hca.cu`, `mla_dsa.cu`, `dspark.cu`, and `q8x.cu`. `model_ernie55` links the kernel library plus shared `ExpertTier`, `tiers`, `kernels`, CPU, MMQ, cuBLAS and CUDA runtime dependencies. No separate target-wide architecture assignment or PEER_ADA model TU was found.

**Runtime path and topology**
- Session source describes HCA on most layers, MLA-DSA on a subset, mHC, MXFP4 MoE, and a DSpark drafter.
- Decode uses `ExpertTier` with the main GPU LRU, a second GPU peer tier and CPU pool.
- Prompt uses shared MMQ plus copy-stream staging and `PeerShare`; split mode may temporarily borrow the partner GPU and lend/reclaim tier VRAM.
- HCA and DSA cache/index state are allocated per layer; `hca_attention_split_prepare` prepares the split attention path.
- Peer access in split mode is enabled at CUDA device level in `session.cpp:231-248`.

**SM89 boundary**
- `gpu_modes()` returns three fields and does **not** declare `peer_ada=true`.
- Therefore, the generic peer/split capability is not evidence that an Ada SM89 peer is accepted by the common GPU selector.
- HCA/DSA source has FP8 and TMA markers; its SM89 primary/peer disposition remains for P0-04/P0-09.

Key evidence:
- `src/models/ernie55/ernie55.cmake`, SHA `4291553606388c602d5ab72a09753522a58c9ee0`.
- `src/models/ernie55/session.cpp:1-8,231-260,1647-1703,2158-2171,2321-2580`, SHA `dca432472232d397efdd51b3f9c40fab73b48189`.
- `src/models/ernie55/kernels/hca.cu`, SHA `f39e5de39b55984e031988554d9dcfecbd33636f`.
- `src/models/ernie55/kernels/mla_dsa.cu`, SHA `3da6d068d19ed31f4d1c5e74ceb764c9eb07f831`.

### 3.5 Inkling 2 — flash attention, controlled residual, DSPark/DFLASH, quantized KV

**Production source groups**
- `inkling2_kernels`: `ops.cu`, `attn.cu`, `glue.cu`, `dspark.cu`, `dflash2.cu`, `attn_prompt.cu`, `prompt_ops.cu`.
- `inkling2_experts`: `experts.cu`, explicitly compiled for `BASALT_CUDA_ARCH_A`.
- `kv_int8_parity.cu` and `kv_nvfp4_parity.cu` are separate GPU parity executables, not production library members.

**Runtime path**
1. Decode runs the split/flash attention path from `attn.cu`; prompt attention comes from `attn_prompt.cu`.
2. `ops.cu`, `glue.cu` and `prompt_ops.cu` implement controlled residual, normalization, convolution and prompt staging.
3. Routed expert work uses the specialized `inkling2_experts` target for gate/up and down operations, with native quantized shared kernels used elsewhere.
4. `dspark.cpp` uses `dspark.cu` for draft-window state, Markov path, Q8 and head selection; `dflash2.cu` provides its draft/flash tensor helpers.
5. Session/prompt code supports a second card for expert homes and layer split; the prompt comment says that on two cards it reads alone. It does not declare Ada PEER_ADA support in the adapter.

**SM89 boundary**
- `gpu_modes()` is `{2,2,0}` and has no fourth `peer_ada=true` declaration.
- `inkling2_experts` uses the primary A-variant rather than an SM89 per-source addition.
- The two KV parity files are tests and must not be counted as production SM89 dependencies.
- Attention kernels include cluster, TMA, FP8, MMA, and asynchronous-copy source paths; exact guards and fallbacks require P0-04.

Key evidence:
- `src/models/inkling2/kernels/attn.cu`, SHA `dc90697a276b0d7b0a26f4e2fb3af543310a0476`.
- `src/models/inkling2/kernels/attn_prompt.cu`, SHA `85ff1a08d2b635a3c7206e895d8ed654742039a7`.
- `src/models/inkling2/kernels/experts.cu`, SHA `41a89e1f56afd39c8203ffc05efc7cc36ec4b708`.
- `src/models/inkling2/prompt.cpp:1049-1078,1142-1229`, SHA `f244ca89b9835f28b0109829b94b6fd980452838`.
- `src/models/inkling2/session.cpp:284-287,746-747,1894-1906`, SHA `b1c8555a3d5293a47e2f5d4ef25b67133c374a9a`.

### 3.6 Gemma 4 — prompt/decode attention and expert tier

**Production target:** `gemma4_kernels` contains `attn.cu`, `attn_mma.cu`, and `glue.cu`. No separate CUDA target architecture property exists; all inherit the primary architecture.

**Runtime path**
- Prompt attention: `prompt.cpp:269-292` does FP8 norm/quantization, segmented QKV GEMM, `attn_prep`, `attn_prompt`, then output GEMM.
- MoE prompt: `prompt.cpp:312-350` uses router selection, `moe_sort`, then FP4 block planning, quantization and products when the model's selected expert format supports it.
- Expert placement: `experts.cpp:165-227,289-308` consults `ExpertTier`, builds expert homes and runs `moe_ring`/ `moe_merge`.
- Decode attention is dispatched from `attn.cu` via shape-checked preparation and decode wrappers.

**SM89 boundary**
- Adapter declares `GpuModes{0,0,0}`; its comment says a second card has no work to take. There is no SM89 peer support declaration.
- Prompt paths use FP8/FP4 prefill backends, which are separate hardware-feature dependencies; they are not proven SM89-compatible by this call map.

Key evidence:
- `src/models/gemma4/adapter.cpp:70-71`, SHA `259184a7911244cc729501b976043051ef6e5d8a`.
- `src/models/gemma4/prompt.cpp:269-350`, SHA `8af1fa71e35061c7008d923a476484d1adccb5d6`.
- `src/models/gemma4/experts.cpp:165-227,289-308`, SHA `a6c86c97d9c7771301c69e5d8b6f39682198c0c7`.

## 4. Cross-model conclusions for P0-04 and P0-09

1. **SM89 PEER is model-declared, not inferred from generic multi-GPU capability.** Of the six groups in this report, only DeepSeek-V4.1, Hy4-flash and GLM-5.3-Flash set the fourth `peer_ada` capability flag. ERNIE and Inkling have peer/split modes but no Ada flag; Gemma is single-card only.
2. **Only two model-specific CUDA source files are directly added to the PEER_ADA source list here:** DeepSeek `prefill_ffn.cu` and Hy4 `kernels/ops.cu`. GLM's Ada peer uses shared generic peer expert kernels. No per-model Ada codegen was located for ERNIE, Inkling or Gemma.
3. **Architecture-heavy attention code is spread across model-specific targets.** DeepSeek indexer/vision, ERNIE HCA/DSA, Inkling flash attention, GLM KDA/MLA, Hy4 MLA, and Gemma prompt MMA contain TMA, cluster, FP8, NVFP4, MMA or asynchronous-copy markers. They must be analyzed by exact guard and runtime selection in P0-04.
4. **The peer lane is much narrower than the primary inference graph.** Even where a model has Ada peer support, the primary QSA/MLA/HCA/GDN/dense/attention path continues to use the primary architecture's own kernels.
5. **Parity and benchmark TUs remain a separate category.** DeepSeek cache-row parity and Inkling's KV INT8/NVFP4 parity tests do not belong in the production model compatibility matrix.

## 5. P0-03 completion and handoff

**P0-03 is COMPLETE.** All 45 non-Qwen/non-shared model CUDA TUs are assigned to production libraries or explicit parity/test-only targets. Major model-to-kernel execution paths and adapter GPU-mode declarations are recorded for DeepSeek, ERNIE, GLM, Hy4, Inkling and Gemma. The companion support-target report closes the common core/vision/tool and full device-header inventory.

Exact compute-capability minima and fallback correctness for architecture-sensitive operations transfer to P0-04. Model-specific acceptance and format coverage transfer to P0-09. This report does not claim that any full model is already compatible with an SM89 primary GPU.

No source, build configuration, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference operation was run.
