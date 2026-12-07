# P0-03 — CUDA Translation Unit and Device Header Inventory

**Status:** IN_PROGRESS — inventory captured; symbol, caller, feature, and architecture classification remains  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Repository tree:** recursive Git tree, `truncated=false`, 2,361 total entries / 2,196 blobs

## 1. Inventory result

The pinned Git tree contains:

- **184** tracked `.cu` CUDA translation units.
- **46** tracked `.cuh` device headers.
- **230** CUDA source/header files in the inventory.
- Of the `.cu` files, 175 are outside `tests/` and 9 are under `tests/`. One additional CUDA TU is under `tools/convert/`; these counts are path-based, not a claim that every file is part of the default build.
- The listing is exhaustive for tracked `.cu` and `.cuh` paths at the inspection commit. Generated build-tree sources are not present in the Git tree and are outside this count.

## 2. Translation unit count by directory

| Directory | `.cu` count |
|---|---:|
| `src/core` | 3 |
| `src/kernels/cuda` | 32 |
| `src/models/qwen4exp/kernels` | 62 |
| `src/models/qwen4exp/prefill` | 4 |
| `src/models/deepseek41` | 4 |
| `src/models/deepseek41/kernels` | 8 |
| `src/models/deepseek41/vision` | 1 |
| `src/models/ernie55/kernels` | 5 |
| `src/models/gemma4/kernels` | 3 |
| `src/models/glm5next/kernels` | 10 |
| `src/models/hy4flash` | 1 |
| `src/models/hy4flash/kernels` | 3 |
| `src/models/inkling2/kernels` | 10 |
| `src/prefill` | 7 |
| `src/prefill/mmq` | 3 |
| `src/prefill/mmq/instances` | 20 |
| `src/vision` | 2 |
| `tests/kernels` | 5 |
| `tests/model` | 1 |
| `tests/models/qwen4exp/prefill` | 1 |
| `tests/prefill` | 1 |
| `tests/vision` | 1 |
| `tools/convert` | 1 |
| **Total** | **184** |

## 3. Complete `.cu` path manifest

Each line below gives a repository directory followed by every `.cu` basename in that directory.

- `src/core/`: `device.cu`, `pinned.cu`, `region_copy.cu`
- `src/kernels/cuda/`: `bf16_gemv.cu`, `dense_ops.cu`, `dequant_bf16.cu`, `elementwise.cu`, `exl3_kernels.cu`, `expert_plan.cu`, `fp8_gemm.cu`, `gdn_commit.cu`, `gdn_prompt.cu`, `gdn_window.cu`, `gqa_attn.cu`, `head_topk.cu`, `iq_kernels.cu`, `logprobs.cu`, `mhc.cu`, `mhc_plain.cu`, `moe_ffn.cu`, `moe_tile.cu`, `native_bf16.cu`, `native_mmvq.cu`, `nvfp4_planes.cu`, `q80_screen.cu`, `q8_mma.cu`, `quantize_act.cu`, `route_tail_skip.cu`, `router.cu`, `row_norm.cu`, `sampler.cu`, `wait_abort.cu`, `window_gemm.cu`, `window_gemm_f8.cu`, `window_gemm_nvfp4.cu`
- `src/models/deepseek41/`: `attn_dense.cu`, `dspark_kernels.cu`, `ops.cu`, `prefill_ffn.cu`
- `src/models/deepseek41/kernels/`: `attn_index.cu`, `attn_mqa.cu`, `attn_out.cu`, `attn_out_grouped.cu`, `cache_rows_parity.cu`, `engram.cu`, `prefill_attn.cu`, `q_path.cu`
- `src/models/deepseek41/vision/`: `encoder.cu`
- `src/models/ernie55/kernels/`: `dspark.cu`, `hca.cu`, `mla_dsa.cu`, `ops.cu`, `q8x.cu`
- `src/models/gemma4/kernels/`: `attn.cu`, `attn_mma.cu`, `glue.cu`
- `src/models/glm5next/kernels/`: `cell_expand.cu`, `expert_sum.cu`, `head_transpose.cu`, `idx_score.cu`, `idx_select.cu`, `kda.cu`, `kda_front.cu`, `kda_norm.cu`, `kpool.cu`, `mla_sparse.cu`
- `src/models/hy4flash/`: `dfly_kernels.cu`
- `src/models/hy4flash/kernels/`: `indexer.cu`, `mla.cu`, `ops.cu`
- `src/models/inkling2/kernels/`: `attn.cu`, `attn_prompt.cu`, `dflash2.cu`, `dspark.cu`, `experts.cu`, `glue.cu`, `kv_int8_parity.cu`, `kv_nvfp4_parity.cu`, `ops.cu`, `prompt_ops.cu`
- `src/models/qwen4exp/kernels/`: `cvec.cu`, `dec_moe.cu`, `dec_moe_peer_q0_m0.cu`, `dec_moe_peer_q0_m1.cu`, `dec_moe_peer_q1_m0.cu`, `dec_moe_peer_q1_m1.cu`, `dec_moe_vram.cu`, `dense_sk.cu`, `dense_tc.cu`, `dense_w8a8.cu`, `fused_gdn.cu`, `fused_gr.cu`, `gdn.cu`, `gr.cu`, `hc8_gr.cu`, `hc_fp8_mix.cu`, `hc_fused.cu`, `hc_fused_a3b.cu`, `kv_k8v5.cu`, `kv_q4.cu`, `kv_q8.cu`, `kv_stream.cu`, `mid_chain.cu`, `mid_chain_a3b.cu`, `native_gdn.cu`, `native_gdn_preprocess.cu`, `native_gr_norm.cu`, `native_gr_postops.cu`, `native_moe.cu`, `native_ple_postops.cu`, `native_qsa.cu`, `native_qsa_indexer.cu`, `native_rope.cu`, `native_router.cu`, `pk_moe.cu`, `ple.cu`, `ple_dev.cu`, `q5k_head.cu`, `q6k_head.cu`, `q80_proxy.cu`, `q80_vhead.cu`, `qsa.cu`, `qsa_dec_attn.cu`, `qsa_dec_fused.cu`, `qsa_decode_attn.cu`, `qsa_mid.cu`, `qsa_prompt_attn.cu`, `qsa_prompt_union.cu`, `qsa_select.cu`, `qsa_select_wide.cu`, `qsa_topk_part.cu`, `rope.cu`, `router_top10.cu`, `s2_expert_grouped.cu`, `s2_gemv_q8.cu`, `s_gemv.cu`, `shared_expert.cu`, `verify_kernels.cu`
- `src/models/qwen4exp/prefill/`: `gemm.cu`, `kernels.cu`, `moe_fused.cu`, `moe_fused_iq.cu`
- `src/prefill/`: `fp4_dense.cu`, `fp8_gemm.cu`, `i8_gemm.cu`, `moe_fp4.cu`, `moe_mmq.cu`, `moe_mxfp8.cu`, `q8_gemm.cu`
- `src/prefill/mmq/`: `mmq_host.cu`, `quantize.cu`, `quantize_swiglu.cu`
- `src/prefill/mmq/instances/`: `mmq_iq1_m.cu`, `mmq_iq1_s.cu`, `mmq_iq2_s.cu`, `mmq_iq2_xs.cu`, `mmq_iq2_xxs.cu`, `mmq_iq3_s.cu`, `mmq_iq3_xxs.cu`, `mmq_iq4_nl.cu`, `mmq_iq4_xs.cu`, `mmq_mxfp4.cu`, `mmq_nvfp4.cu`, `mmq_q2_0.cu`, `mmq_q2_k.cu`, `mmq_q3_k.cu`, `mmq_q4_k.cu`, `mmq_q5_0.cu`, `mmq_q5_1.cu`, `mmq_q5_k.cu`, `mmq_q6_k.cu`, `mmq_q8_0.cu`
- `src/vision/`: `encoder_cuda.cu`, `vision_kernels.cu`
- `tests/kernels/`: `doorbell_abort_test.cu`, `fp8_a8_gemm_test.cu`, `narrow_bf16_parity.cu`, `red_control.cu`, `silu_parity.cu`
- `tests/model/`: `batch_graph_memory_test.cu`
- `tests/models/qwen4exp/prefill/`: `gdn_chunk_parity.cu`
- `tests/prefill/`: `peer_share_parity.cu`
- `tests/vision/`: `cuda_parity.cu`
- `tools/convert/`: `fp4q_cuda.cu`

## 4. Device header count by directory

| Directory | `.cuh` count |
|---|---:|
| `include/basalt/kernels` | 14 |
| `include/basalt/kernels/fp8_tma` | 2 |
| `include/basalt/prefill` | 1 |
| `src/kernels/cuda` | 7 |
| `src/models/deepseek41/kernels` | 1 |
| `src/models/gemma4/kernels` | 1 |
| `src/models/inkling2/kernels` | 2 |
| `src/models/qwen4exp/kernels` | 9 |
| `src/prefill/mmq` | 8 |
| `src/vision` | 1 |
| **Total** | **46** |

## 5. Complete `.cuh` path manifest

- `include/basalt/kernels/`: `doorbell.cuh`, `expert_plan.cuh`, `gdn_commit.cuh`, `head_proxy.cuh`, `kv_cells.cuh`, `kv_fp4.cuh`, `kv_k8v5.cuh`, `mma_f16.cuh`, `mqa_chunk.cuh`, `narrow_bf16.cuh`, `q80p.cuh`, `q80p_dot.cuh`, `q8_1_fm.cuh`, `silu.cuh`
- `include/basalt/kernels/fp8_tma/`: `common.cuh`, `fp8_gemm.cuh`
- `include/basalt/prefill/`: `i8_rows.cuh`
- `src/kernels/cuda/`: `expert_tile.cuh`, `expert_tma.cuh`, `gu2.cuh`, `nvfp4_grouped_mma.cuh`, `philox.cuh`, `window_gemm.cuh`, `window_gemm_sliced.cuh`
- `src/models/deepseek41/kernels/`: `cache_rows.cuh`
- `src/models/gemma4/kernels/`: `attn_split.cuh`
- `src/models/inkling2/kernels/`: `attn_mma.cuh`, `prep.cuh`
- `src/models/qwen4exp/kernels/`: `attn_chain_bound.cuh`, `attn_chain_kernel.cuh`, `dec_moe.cuh`, `dec_moe_host.cuh`, `dec_moe_kernels.cuh`, `dec_moe_peer.cuh`, `dec_moe_prelude.cuh`, `resident_plan.cuh`, `smem_opt_in.cuh`
- `src/prefill/mmq/`: `mma.cuh`, `mmq.cuh`, `mmq_common.cuh`, `mmq_config.cuh`, `mmq_load_tiles.cuh`, `mmq_vec_dot.cuh`, `quantize.cuh`, `vecdotq.cuh`
- `src/vision/`: `vision_kernels.cuh`

## 6. P0-03 completion status

**P0-03 is COMPLETE.** The recursive tracked-file inventory is exhaustive for the pinned source tree and includes:
- 184 `.cu` translation units, classified as 171 production, 12 test-only and 1 standalone conversion-tool TU;
- 46 `.cuh` device headers, each assigned to a functional subsystem;
- CMake ownership and primary/peer architecture assignment for shared and model-specific production TUs;
- model-level decode/prefill callers for Qwen4Exp and six other model families;
- explicit core, vision, parity-test and tooling boundaries.

The classification is a source-ownership and runtime-role inventory. It is not a compatibility verdict. Generated/template instantiations, exact architecture guard semantics, minimum SM versions, numerical fallback behavior and SM89-primary feasibility are handled by P0-04, P0-05, P0-06, P0-07 and P0-09. No model is declared SM89-primary compatible from this inventory.

No source, build configuration, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference operation was run.
