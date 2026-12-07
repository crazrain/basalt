# P0-03 — Shared CUDA Kernel Symbol and Target Map

**Status:** IN_PROGRESS — shared CUDA target cluster mapped; model-specific TUs and end-to-end callers remain  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope:** The 32 translation units under `src/kernels/cuda/`.

## 1. Build-target ownership

Root `CMakeLists.txt:871-895` and `2448-2510` place the 32 translation units into four libraries:

| CMake target | CUDA TUs | Architecture rule |
|---|---:|---|
| `kernels` | 25 | Inherits primary `CMAKE_CUDA_ARCHITECTURES` |
| `kernels_tile` | 3 | Explicit `BASALT_CUDA_ARCH_A` |
| `fp8_tma` | 1 | Explicit `BASALT_CUDA_ARCH_A` |
| `window_gemm` | 3 | Explicit `BASALT_CUDA_ARCH_A` |
| **Total** | **32** | |

The `kernels_tile`, `fp8_tma`, and `window_gemm` targets therefore follow the 120a/121a target rule, not just the base 120/121 architecture. The ordinary `kernels` target inherits the primary architecture. None of these target-wide rules should be confused with the per-source SM89 additions documented in P0-02.

## 2. Translation unit map

The entrypoints below are representative exported wrappers or central symbols found in each source. They are a functional index, not a replacement for tracing every template instantiation and caller.

| Translation unit | Main responsibility / observed entrypoints | Notable source evidence |
|---|---|---|
| `bf16_gemv.cu` | BF16 weight GEMV; `bf16_gemv`, `bf16_gemv_split` | Three GEMV kernel variants; SHA `981d84ad3fd45efd1e554f2a257726a47e3263c1` |
| `dense_ops.cu` | RMS norm, add/scale, dtype conversion, SwiGLU, row-dot and GDN-gating projection | Contains TF32 `mma.sync`, `cp.async`, and a cluster-dimension GDN projection; SHA `9ebdf3655e851e4556d16340533e3368d0744558` |
| `dequant_bf16.cu` | Quantized block dequantization to BF16/F16/F32; `dequant_bf16`, `dequant_f16`, `dequant_f32` | `dequant_bf16_supported` format gate; SHA `b85b9ce8e1968beb220049b1da5a6245bdd62e5b` |
| `elementwise.cu` | Embedding gather, GDN gate, scale/add, F16/BF16 conversion, SiLU, doorbells/waits, row scatter | Peer path uses `wait_word` and `scatter_rows_f32`; SHA `15b38dc264a8707e5986005150eab0f310ecf7d3` |
| `exl3_kernels.cu` | EXL3 expert copy, grouped execution and dequantization | `exl3_expert_supported`, `exl3_expert_grouped`, multi-matrix dequant wrappers; SHA `0b03181b523bada0df7cf67d9f446490d121103e` |
| `expert_plan.cu` | MoE plan construction, count/scan/scatter sorting | `moe_plan`, `moe_sort`; SHA `f59bd57bca47735f7e72804c4714294c025ebbf0` |
| `fp8_gemm.cu` | Row-scaled FP8 A8 quantization and GEMM | `fp8_a8_quantize_*`, `fp8_a8_gemm_*`, `fp8_a8_swiglu_bf16`; FP8 TMA implementation; SHA `ec29588273f1ab14b05b0acd24e091216299571b` |
| `gdn_commit.cu` | GDN history/convolution commit | `gdn_commit_layers`, `gdn_conv_commit`; SHA `76443e2d4164a1e5ed910805733bbc6acff508cf` |
| `gdn_prompt.cu` | Prompt-time GDN preparation, recurrence, gates and history | `gdn_prompt_supported`, `gdn_gates`, `gdn_recurrence`; BF16/TF32 MMA, `cp.async`, mbarrier; SHA `159a9e9c9d6cca0ec2b7ee6f605f09ad109529c2` |
| `gdn_window.cu` | Decode-time GDN recurrence and segmented/split variants | `dec_gdn_rec_supported`, `dec_gdn_rec`, `dec_gdn_rec_split`; SM90 cluster path with a compile-time split fallback below SM90; SHA `44e41cc1b94a07fc3e287214daaa9258adfe5db0` |
| `gqa_attn.cu` | GQA decode, window and prompt attention; KV row transforms | `gqa_decode_attn`, `gqa_window_attn`, `gqa_prompt_attn`, `kv4_to_int8`; FP16/INT8 MMA and `cp.async`; SHA `5601c39df7ad7a758b1e3a756353b9b39d71ab85` |
| `head_topk.cu` | FP8/BF16 vocabulary head top-k selection and merge | MMA and `cp.async` tiled kernels; `run`, `scratch_bytes`; SHA `1db3f1dd0f80a269186fa8b9318373197925c169` |
| `iq_kernels.cu` | IQ/Q/K quantized dot products, Q8_1 quantization and native grouped expert execution | Includes NVFP4/MXFP8 dot paths and multiple MMVQ/grouped kernels; `native_expert_grouped` family; SHA `3cc4799a54cca5ea6e8686e4c3d5e0ff` |
| `logprobs.cu` | Token log-probability selection and merge | `row_logprobs`; SHA `31da52ae18c7e34db0aa1a1fb07d9b53d6082541` |
| `mhc.cu` | Hyper-connection coefficient, pre and post transforms | `hc_mixes`, `hc_pre`, `hc_post`; SHA `b4f0f7c26a4cd7a6c91dfcb12bc595c1e1ca85d8` |
| `mhc_plain.cu` | Plain hyper-connection mixing path | `hc_mixes_plain`; SHA `ca14ef3cd91b457119d87b9f952ba0b566afb712` |
| `moe_ffn.cu` | Router logits, top-k, expert grouping and weighted combine | `router`, `top_k`, `group`, `combine`; SHA `0644fa62418dd4f8772f34b6a6cdb512ef518cad` |
| `moe_tile.cu` | Tiled expert gate/up and down products | Uses `expert_tma.cuh` TMA helpers; `gate_up_tile`, `down_tile`; SHA `7c0541f13c1f36a83b680ee59652dc87f61562f5` |
| `native_bf16.cu` | Native BF16-weight / FP32-activation GEMV variants | `bf16_gemv_fp32_mmvf*`; SHA `37e291fded1b7c708fd5caa572e954bccb50329f` |
| `native_mmvq.cu` | Native quantized MMVQ, Q8_1 activation quantization, grouped expert kernels | Includes `native_quantize_q8_1`, quantized dot kernels and architecture-guarded MMA/async paths; SHA `6743bd944cf22367967330e1124f8401f4beabe3` |
| `nvfp4_planes.cu` | NVFP4 block/plane conversion and quantization from Q8/FP8 | `round_planes`, `to_blocks`, `from_blocks`, `from_q8`, `from_f8`; SHA `3ac3ffc0769b99ab21e1d1c88f838479ff563903` |
| `q80_screen.cu` | Q8_0 vocabulary-head screening and top-1/top-k | `q80_screen_pack`, `q80_screen_top1`, `q80_screen_topk`; INT8 MMA; SHA `47694e3727179079ee785a557b9a94353a1d4168` |
| `q8_mma.cu` | Q8 A16 products, sliced GEMM and epilogues | `dispatch`, `run`, small split/SwiGLU/add paths; BF16 MMA, `ldmatrix`, `cp.async`; SHA `17867f02f6c6557e67a9c37c44270a80cb69998c` |
| `quantize_act.cu` | Q8_0 and Q8_K activation quantize/dequantize | `quantize_q8_0`, `quantize_q8_K`, matching dequant wrappers; SHA `4e3f073a83beed086f375e1a144b3ab3f24c23ec` |
| `route_tail_skip.cu` | Prune routed entries covered by resident experts | `route_tail_skip`; SHA `90ced8f84e10e4eff5987e1ac7850301a0a345cf` |
| `router.cu` | Router projection, bias, selection and gate normalization | `router_logits`, `router_bf16`, `router_select`; SHA `f554feec7f6caaa151ea17cd2d529b1beac6b04b` |
| `row_norm.cu` | RMS norm, HC pre-norm and affine layer norm | `rms_norm_rows`, `hc_pre_rms_norm`, `layernorm_affine_rows`; SHA `b6a0f55b3f5abb51fb31ead157d28b4439344730` |
| `sampler.cu` | Greedy and sampled token selection, top-k/p and related filters | `sample_tokens`, `sample_wide`, greedy-cluster variant; cluster kernel is compiled only for `__CUDA_ARCH__ >= 900`, with older-target wrapper refusal; SHA `af4fff579c2a2f71a1f45df70f01e9cc5c568e53` |
| `wait_abort.cu` | Host-side mapped abort-word initialization, query and release | **No `__global__` kernel definition** in this TU; SHA `7cb4dfbe52e7108072d4cc27a951034934054f1b` |
| `window_gemm.cu` | Decode-window activation packing, normalization and product dispatch | `pack`, `norm_pack`, `gemm`, device planning; FP8/NVFP4 dispatch; SHA `cc193aa26a55565e564ddc228d9575b0a3677f5f` |
| `window_gemm_f8.cu` | FP8, BF16 and Q8 kernel schedule/format instantiations | Instantiation/selection functions `f8`, `bf16`, `q8`; no local `__global__` definition; SHA `b418deee71fa5a99aa413c0e749d08a23b4da2e8` |
| `window_gemm_nvfp4.cu` | NVFP4 window kernel schedule/format instantiations | `nvfp4`, `nvfp4_swiglu`; no local `__global__` definition; SHA `a3fc8f55870ce65a61725a3c357c9fdb55421772` |

## 3. Important compile-time distinctions for follow-up

- `gdn_window.cu` explicitly defines `DM_REC_NO_CLUSTERS` below SM90 and uses a split recurrence instantiation when cluster support is absent. This is a source-level compatibility/fallback design worth preserving in the feature inventory.
- `sampler.cu` guards the cluster argmax implementation on `__CUDA_ARCH__ >= 900`. The older-target kernel body is a trap stub; the public `sample_greedy_cluster` wrapper checks support before launching. This does not imply the peer expert runtime uses the sampler.
- `dense_ops.cu` contains a cluster-dimension GDN gating projection. It belongs to the ordinary `kernels` target, not the PEER_ADA source list. Its Ada disposition requires the P0-04 feature analysis.
- `moe_tile.cu`, `fp8_gemm.cu`, and the `window_gemm*` group use TMA/FP8/NVFP4-oriented paths and reside in targets with explicit `a-real` architecture properties.
- `wait_abort.cu`, `window_gemm_f8.cu`, and `window_gemm_nvfp4.cu` are structurally different from ordinary kernel-definition TUs: the first is host-side CUDA coordination; the latter two provide format/schedule instantiations without local `__global__` definitions.

The use of `mma.sync`, `cp.async`, `ldmatrix`, mbarrier, clusters, or TMA is recorded as a source marker only. P0-04 will determine minimum architecture, guards, runtime selection, and viable SM89 alternatives; no compatibility verdict is assigned here.

## 4. P0-03 completion and handoff

**P0-03 is COMPLETE.** All 32 shared CUDA translation units have a documented CMake target, role and representative kernel/entrypoint; non-kernel TUs and schedule/format instantiations are explicitly distinguished. Model target/caller maps, header inventory, test-only paths and tool/vision/core ownership are recorded in the companion P0-03 reports.

The precise minimum compute capability, every architecture guard's effective branch, and the Ada alternative for TMA/cluster/FP8/NVFP4 operations are deliberately assigned to P0-04. This is a hardware-feature compatibility analysis, not a missing file-inventory task.

No source, build configuration, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference operation was run.
