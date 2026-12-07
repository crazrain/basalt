# P0-03 — Qwen4Exp CUDA Kernel and Runtime Call-Graph Map

**Status:** IN_PROGRESS — Qwen4Exp tracked CUDA files and primary decode/prefill call paths mapped; further architecture-feature disposition remains in P0-04  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`

## 1. Qwen4Exp CUDA build ownership

The recursive source inventory contains **62 tracked Qwen4Exp CUDA translation units**. All 62 are referenced by the pinned CMake configuration and are split across four Qwen-specific targets:

| Target | CUDA TUs | Architecture assignment |
|---|---:|---|
| `model_qwen4exp_kernels` | 57 | Inherits primary `CMAKE_CUDA_ARCHITECTURES` |
| `model_qwen4exp_hc_fp8_mix` | 1 | Explicit `BASALT_CUDA_ARCH_A` |
| `model_qwen4exp_prefill` | 2 | Inherits primary `CMAKE_CUDA_ARCHITECTURES` |
| `model_qwen4exp_moe_fused` | 2 | Inherits primary `CMAKE_CUDA_ARCHITECTURES` |
| **Total** | **62** | |

Evidence:
- `src/models/qwen4exp/qwen4exp.cmake:4-63`, `65-69`, `72-122`, `125-154`, SHA `0f9495223a70197a92f65229731f615421f7967e`.
- Root `CMakeLists.txt:2425-2451`, SHA `5837ce220d5f27839101a75a4f93296730ae7a2c`.

The two fused prefill MoE translation units are not part of `model_qwen4exp_prefill`'s source list in the model CMake module: root CMake defines `model_qwen4exp_moe_fused` and links it into the prefill target. This separation matters when a future architecture change is proposed.

## 2. Model-specific TU inventory, grouped by responsibility

| Functional group | Translation units | Runtime role |
|---|---|---|
| Decode MoE / expert execution | `dec_moe.cu`, `dec_moe_peer_q0_m0.cu`, `dec_moe_peer_q0_m1.cu`, `dec_moe_peer_q1_m0.cu`, `dec_moe_peer_q1_m1.cu`, `dec_moe_vram.cu`, `pk_moe.cu`, `native_moe.cu`, `s_gemv.cu`, `s2_gemv_q8.cu`, `s2_expert_grouped.cu`, `shared_expert.cu`, `router_top10.cu`, `native_router.cu` | Router, local expert tiers, peer expert ring and weighted combine |
| Dense, gated-residual and hyper-connection | `dense_sk.cu`, `dense_tc.cu`, `dense_w8a8.cu`, `gr.cu`, `fused_gr.cu`, `native_gr_norm.cu`, `native_gr_postops.cu`, `hc8_gr.cu`, `hc_fp8_mix.cu`, `hc_fused.cu`, `hc_fused_a3b.cu` | Dense projections, tensor-core paths, gated residual and fused hyper-connection |
| GDN / recurrent state | `gdn.cu`, `fused_gdn.cu`, `native_gdn.cu`, `native_gdn_preprocess.cu`, `mid_chain.cu`, `mid_chain_a3b.cu` | Convolution, gate, recurrence, norm and combined decode windows |
| QSA / sparse attention / selector | `qsa.cu`, `qsa_mid.cu`, `qsa_decode_attn.cu`, `qsa_dec_attn.cu`, `qsa_dec_fused.cu`, `qsa_prompt_attn.cu`, `qsa_prompt_union.cu`, `qsa_select.cu`, `qsa_select_wide.cu`, `qsa_topk_part.cu`, `native_qsa.cu`, `native_qsa_indexer.cu` | Indexer, block scoring, top-k selection and prompt/decode attention |
| KV cache and position encoding | `kv_q4.cu`, `kv_q8.cu`, `kv_k8v5.cu`, `kv_stream.cu`, `native_rope.cu`, `rope.cu` | KV append/gather/streaming, Q4/Q8/K8V5 formats, RoPE and FWHT-related transforms |
| Head / logits | `q5k_head.cu`, `q6k_head.cu`, `q80_proxy.cu`, `q80_vhead.cu` | Vocabulary projection, proxy scoring, top-1/top-k and split-vocabulary head |
| PLE and control data | `ple.cu`, `ple_dev.cu`, `native_ple_postops.cu`, `cvec.cu` | Prompt lookup embeddings, gather, post-ops and control-vector application |
| Verification support | `verify_kernels.cu` | Window/ring helper kernels and captured verifier work |
| Prompt GEMM and fused prompt MoE | `prefill/gemm.cu`, `prefill/kernels.cu`, `prefill/moe_fused.cu`, `prefill/moe_fused_iq.cu` | Batched prompt projections, activation conversion, grouped expert compute |

The source manifest in `P0-03_CUDA_TRANSLATION_UNIT_INVENTORY.md` remains the canonical exhaustive file list. The grouping above is a functional classification, not a statement that each source is required by every pack configuration.

## 3. Decode call graph

### 3.1 Layer schedule and QSA/GDN branch

- `src/models/qwen4exp/decode/layer.cpp:1544-1577` determines whether the layer is QSA or GDN, performs gated-residual stages, then calls `qsa_layer` or `gdn_layer`.
- `layer.cpp:1620-1640` (the FFN half) calls `moe_route`, and the post-stage calls `moe_combine_parts` / `native_moe_combine`.
- The hyper-connection branches are implemented through `gr_read` / `gr_write`, with optional `fused_gr_read`; the FP8 2048-wide route is separately implemented by `hc_fp8_mix.cu`.

### 3.2 QSA sparse attention

Observed route:
1. `qsa_layer` performs weighted Q/K normalization and `native_rope_apply` (`decode/layer.cpp:1209-1218`).
2. The layer builds the indexer/query features and appends indexer data using the QSA/indexer and RoPE wrappers.
3. `qsa_block_scores` plus `qsa_block_topk` choose sparse blocks (`decode/layer.cpp:1301-1303`).
4. `qsa_kv_resolve` makes selected KV blocks resident (`1304-1305`).
5. `qsa_decode_attn_step` is the normal path (`1307-1309`); diagnostic/alternate formats explicitly gather KV with Q8, Q4, K8V5 or the default pool path before `qsa_attend_step` (`1311-1322`).

Prompt path:
- `src/models/qwen4exp/prefill/qsa.cpp:139-221` chooses BF16, two-pass, Tensor Core, or generic block-score routes, then applies block top-k.
- `prefill/qsa.cpp:249-277` chooses union/gated/batch prompt attention or a decode-attention fallback.
- It appends the selected KV format through `kv_append_q4`, `kv_append_k8v5`, Q8 paths and the common prompt kernels; when rotation/hybrid KV is enabled, the FWHT transforms run around KV writes/reads.

Verifier path:
- `decode/verify/record_qsa.cpp:154-163, 302-346` repeats block-score/top-k for a multi-token verify window, resolves selected KV blocks, then runs the matching decode attention kernel.
- QSA call sites are separate from the GDN verify path; see `record_gdn.cpp` below.

### 3.3 GDN recurrent path

Single-token decode:
- `decode/layer.cpp:184-244` resolves QKV, gate, output and recurrent weights; quantizes activations into the required Q8 images; then selects fused or native pre-processing, gate and recurrence wrappers.
- The observed functions include `fused_gdn_conv_l2`, `native_gdn_conv_silu`, `native_gdn_l2_norm`, `fused_gdn_ab`, `native_gdn_beta_gate`, `native_gdn_gate`, and the GDN recurrence functions.
- `decode/verify/record_gdn.cpp:58-109, 149-179` handles multi-token windows, optional dense tensor-core QKV+Z projection, segmented/split recurrence, gates, normalization and Q8 output.

The shared lower-level recurrence implementation is in `src/kernels/cuda/gdn_window.cu`; P0-03 treats its SM90 cluster versus split path as a feature dependency, not as an assumed Ada-compatible route.

### 3.4 MoE routing, expert execution and head

- `decode/layer.cpp:301-315`: uses `native_router` when `native_router_supported` and the normalized-top-k contract match; otherwise uses `router_top10`. It then publishes the doorbell for overlapping host/peer work.
- `layer.cpp:362-370`: the shared expert uses `shared_expert`; `372-387`: weighted routed expert results are combined through `native_moe_combine`.
- `decode/verify/record_moe.cpp:120-130`: the verifier distinguishes the main card's glue/local VRAM tier (`dec_moe_glue` / `dec_moe_vram`) from the other expert paths.
- `decode/verify/expert_execution.cpp:30-70`: the second card receives `DmPeerArgs` and launches `dec_moe_peer_launch` under its own device context.
- `decode/native_head.cpp:114-203`: selects Q6K head, W8A8, Q80 vhead, native Q5K, or native MMVQ paths according to weight format/shape.
- `decode/verify/head_split.cpp:80-126` and `record_head.cpp:97-132`: implement the optional vocabulary-head partition to the peer, with Q80 two-stage head operations and Q6K alternatives.

## 4. Prefill call graph

| Stage | Source / symbols | Kernel path |
|---|---|---|
| Chunk/layer driver | `prefill/run.cpp`, `prefill/layer.cpp` | Chooses QSA vs GDN, the two gated-residual halves, and the MoE path |
| QSA prompt | `prefill/qsa.cpp:30-277` | Projections -> native indexer/RoPE -> block scoring/top-k -> KV residency -> union/gated/batch sparse attention |
| GDN prompt | `prefill/gdn.cpp:11-54` | Dense QKV/Z projection -> gates -> `gdn_recurrence_bf16` / supported output projection |
| Expert routing | `prefill/routing.cpp:18-64` | Gate/up projection, router/top-k, optional shared expert |
| Expert scheduling | `prefill/experts.cpp:12-44` | Selects fused path, FP4-fused path, or grouped expert path |
| MMQ products | `prefill/expert_mmq.cpp:16-75` | `gather_native_group`, MMQ gate/up and down products |
| FP4 fused products | `prefill/expert_fp4.cpp:15-129` | Fused FP4 expert preparation, flush and compute |
| Peer expert rows | `prefill/peer_experts.cpp:16-71`, `prefill/peer.cpp` | MMQ peer product callback, peer-side expert rows and activation |

The fused Qwen prompt expert kernels are separate from the Qwen kernel target: root `CMakeLists.txt:2443-2451` defines `model_qwen4exp_moe_fused` from `moe_fused.cu` and `moe_fused_iq.cu`, then links that target into `model_qwen4exp_prefill`. Their code uses `cp.async` and integer `mma.sync` paths guarded for `__CUDA_ARCH__ >= 800`; shape/type and occupancy gates still determine whether the implementation is selected.

## 5. Device-header map

| Device header | Responsibility / notable requirement |
|---|---|
| `attn_chain_bound.cuh` | Bounded mbarrier wait helpers; includes the shared wait-abort contract |
| `attn_chain_kernel.cuh` | Attention-chain geometry, cluster/state layout, bulk copy helpers and mbarrier; contains `__CUDA_ARCH__ >= 900` branch for bulk-TMA support |
| `dec_moe.cuh` | Main MoE route/glue/local-VRAM device code; includes a guarded SM90 TMA path |
| `dec_moe_host.cuh` | Host launch wrappers, peer-function selection, format/shape eligibility and local VRAM launch |
| `dec_moe_kernels.cuh` | Route, wait and test kernels |
| `dec_moe_peer.cuh` | Cooperative peer expert-window kernel; used by the four peer-variant TUs |
| `dec_moe_prelude.cuh` | Deliberately includes `src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/gdn_window.cu` and `dec_moe.cuh` to reuse device code in the peer-window translation units |
| `resident_plan.cuh` | Device-side resident expert plan helper |
| `smem_opt_in.cuh` | Shared-memory opt-in helper |

The direct `.cu` inclusions in `dec_moe_prelude.cuh` are an important compile-ownership detail: the peer TUs compile selected shared device implementations into their own CUDA objects, rather than merely linking the primary `kernels` library.

## 6. Architecture-sensitive candidates for P0-04

Static inspection found the following concrete source markers. Their exact minimum SM, guard behavior and runtime reachability must be settled in P0-04:

- SM90-gated TMA/bulk-transfer code in `attn_chain_kernel.cuh`, `dec_moe.cuh` and related wrappers.
- Mbarrier, bulk async transfer and cluster coordination in attention-chain and QSA selector paths.
- Cluster-dimension / distributed-shared-memory usage in `hc8_gr.cu` and selected shared kernels.
- Tensor Core `mma.sync`, `ldmatrix` and `cp.async` in dense, MoE, QSA, prompt GEMM and fused prompt expert paths.
- FP8 and NVFP4 formats/paths in dense projection, QSA KV, head and fused hyper-connection paths.
- Explicit shape/type guards and fallback branches are present in several wrappers (for example, `qsa_dec_attn_supported`, `qsa_dec_fused_supported`, `q80p_supported`, `q6k_head_supported`, `dense_sk_supported`, `native_router_supported`); those are API/shape guards and must not be mistaken for complete architecture dispatch.

No SM89 compatibility decision is made here. The source inventory and caller map only establish where the relevant operations occur.

## 7. P0-03 completion and handoff

**P0-03 is COMPLETE.** Qwen4Exp's 62 tracked CUDA TUs are mapped to their four CMake targets and grouped by function. The primary decode, prompt, verify, MoE, attention, GDN, KV, head and peer paths are connected to their model-layer callers. All nine Qwen4Exp device headers are classified in this report.

The minimum architecture and guard disposition of TMA, mbarrier, clusters, MMA, FP8 and NVFP4 is handed to P0-04. This report does not infer SM89-primary support from a peer path or from instruction presence.

No source, build configuration, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference operation was run.
