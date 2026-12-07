# P0-02 — Build Target, CI, Release, and Container Matrix

**Status:** COMPLETE (with explicitly recorded unresolved source-list rationale)  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope:** Static source/document inspection only. No build or runtime execution.

## 1. Executive result

The repository has one supported **primary CUDA architecture per build**: SM120 or SM121. Ordinary CUDA targets inherit that primary architecture. Fourteen targets explicitly select the corresponding `a-real` architecture variant. `PEER_ADA` is a separate, opt-in source-level compilation lane that adds SM89 code generation to selected CUDA translation units; it does not change the primary architecture setting or primary-device runtime gate.

Neither CI, official release builds, nor the Docker build path currently enables `PEER_ADA` or provides an SM89-primary build/test lane. CI builds primary SM120/SM121 artifacts and runs CPU-labelled tests only.

## 2. Primary architecture selection

### 2.1 Configure-time gate

| Evidence | Observed behavior |
|---|---|
| Root `CMakeLists.txt:1-16`, SHA `5837ce220d5f27839101a75a4f93296730ae7a2c` | Sets a default-architecture sentinel before `project()`; includes `cmake/target_arch.cmake` after CUDA language initialization |
| `cmake/target_arch.cmake:1-42`, SHA `0abecb05ed26d7dd58b554be2b3a37ba1d2d4bc7` | Defaults to 121 on Arm64 and 120 elsewhere; strips CMake suffixes; accepts one base capability only: 120 or 121 |
| `cmake/target_arch.cmake:24-34` | Defines `BASALT_CUDA_CC`, `BASALT_CUDA_ARCH_A=${BASALT_CUDA_CC}a-real`, and the compile definition `BASALT_CUDA_CC` |

A caller-provided `CMAKE_CUDA_ARCHITECTURES` must resolve to one base capability. SM89, mixed 120+121 lists, and any other primary capability are rejected at configure time. The optional peer codegen is intentionally outside this allowlist.

### 2.2 Explicit `a-real` target assignments

A complete search of the root and nested CMake files found fourteen explicit `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}` target assignments:

| Target | CMake evidence | Role noted by source |
|---|---|---|
| `inkling2_experts` | Root `CMakeLists.txt:343` | Routed experts using E2M1 / SM120a instructions |
| `kernels_tile` | Root `CMakeLists.txt:899` | Dense decode-window Tensor Core kernels |
| `narrow_bf16_parity` | Root `CMakeLists.txt:1413` | Architecture-specific conversion parity test |
| `prefill_fp8` | Root `CMakeLists.txt:2462` | Block-scaled FP8 MMA |
| `fp8_tma` | Root `CMakeLists.txt:2485` | FP8 TMA templates |
| `fp8_a8_gemm_test` | Root `CMakeLists.txt:2492` | FP8 GEMM test |
| `window_gemm` | Root `CMakeLists.txt:2500` | Decode-window FP8/NVFP4 products |
| `prefill_fp4` | Root `CMakeLists.txt:2504` | FP4 tensor-core prompt products |
| `prefill_mxfp8` | Root `CMakeLists.txt:2508` | MXFP8 prompt products |
| `prefill_i8` | Root `CMakeLists.txt:2519` | INT8 tensor-core prompt products |
| `prefill_q8` | Root `CMakeLists.txt:2530` | Q8 prompt products |
| `silu_parity` | Root `CMakeLists.txt:2642` | SwiGLU epilogue parity test |
| `deepseek41_kernels` | `src/models/deepseek41/kernels/kernels.cmake:3-9`, SHA `2e4bf9f18389cc0b3d48266b0c6bb0326106ad7d` | DeepSeek kernel library |
| `model_qwen4exp_hc_fp8_mix` | `src/models/qwen4exp/qwen4exp.cmake:64-67`, SHA `0f9495223a70197a92f65229731f615421f7967e` | FP8 hyper-connection mix |

The nine root assignments and the two nested-module assignments are production libraries; three root assignments are parity/test executables. Every other CUDA target inherits the build's primary `CMAKE_CUDA_ARCHITECTURES`, unless a per-source compile option adds another code-generation target. No additional `CUDA_ARCHITECTURES` assignments were found in the repository's CMake files.

The DeepSeek attention and vision libraries, Qwen4Exp's main kernel/engine/prefill targets, and ERNIE's kernel target do not declare a separate target-wide architecture in their inspected CMake modules; they use the inherited primary architecture. Qwen4Exp's peer source exceptions remain per-source flags inside its normal kernel target.

## 3. PEER_ADA source-list reconciliation

### 3.1 Exact code-generation inventory

Root `CMakeLists.txt:820-865`, SHA `5837ce220d5f27839101a75a4f93296730ae7a2c`:

- The main peer source-property list contains **38 entries / 37 unique CUDA files**.
- `src/prefill/mmq/instances/mmq_nvfp4.cu` is repeated in the list.
- A second `PEER_ADA` block appends SM89 code generation to `src/models/qwen4exp/kernels/q80_vhead.cu` at lines 941-945.
- A test-only block adds `tests/prefill/peer_share_parity.cu` at lines 2565-2569, when `BUILD_TESTING` is enabled.
- Therefore, there are 38 distinct non-test source files and 39 distinct files across all conditional declarations.

The option defaults OFF at root `CMakeLists.txt:33`. When enabled, the build defines `BASALT_PEER_ADA=1` and appends `--generate-code=arch=compute_89,code=sm_89` to the listed translation units. It does not set `CMAKE_CUDA_ARCHITECTURES=89` and does not change `BASALT_CUDA_CC`. The option help text says “in addition to sm_120”, but the actual `if(PEER_ADA)` blocks are not conditioned on `BASALT_CUDA_CC`; the same peer additions are therefore applied in either accepted primary build (120 or 121). The help text is narrower than the implementation.

### 3.2 Actual peer-runtime paths versus broad-list entries

| Sources | Confirmed role / caller | Finding |
|---|---|---|
| `qwen4exp/kernels/dec_moe.cu` and four `dec_moe_peer_q*_m*.cu` variants | `decode/verify/expert_execution.cpp:10-73` launches `dec_moe_peer_launch`; `dec_moe_host.cuh:285-310` selects the four variant functions | **Confirmed peer decode** |
| `prefill/moe_mmq.cu`, `mmq_host.cu`, `mmq/quantize.cu`, and 20 distinct MMQ format instances | `prefill/peer_share.cpp:149-180` runs MMQ products and quantization on the peer stream; Qwen4Exp, DeepSeek-V4.1 and Hy4-flash provide model callbacks | **Confirmed peer prompt product path** |
| `kernels/cuda/iq_kernels.cu` | `core/peer_experts.cpp:426-462` invokes Q8_1 quantization and grouped native expert kernels under the peer device context | **Confirmed peer expert compute** |
| `kernels/cuda/elementwise.cu` | The same `PeerExperts::arm` path calls `wait_word` and `scatter_rows_f32` | **Confirmed peer coordination/output path** |
| `deepseek41/prefill_ffn.cu` | `deepseek41/prefill_ffn.cpp:503-520` supplies the `PeerShare::Layer` activation callback | **Confirmed DeepSeek peer activation** |
| `hy4flash/kernels/ops.cu` | `hy4flash/session.cpp:2865-2884` supplies the peer `PeerShare::Layer` activation callback | **Confirmed Hy4 peer activation** |
| `qwen4exp/kernels/q80_vhead.cu` | `qwen4exp/decode/verify/head_split.cpp:80-126` copies a vocabulary slice to the peer and runs `q80p_vhead` there | **Confirmed peer vocabulary-head split** |
| `tests/prefill/peer_share_parity.cu` | Root CMake comment identifies the second-card SwiGLU test; only exists in the testing configuration | **Confirmed test-only peer path** |

### 3.3 Broad-list entries whose peer necessity is not established

These entries remain documented as unresolved rationale, not as evidence of a peer execution dependency:

- `dec_moe_vram.cu`: its located production caller is `decode/verify/record_moe.cpp:120-130`, which runs the local VRAM-tier MoE path. The peer decode path launches the separate `dm_peer` kernel family.
- `pk_moe.cu`: defines the persistent MoE kernel; the located explicit invocation is in `tests/models/qwen4exp/kernels/pk_moe_bench.cpp`. No production runtime caller was located.
- `quantize_act.cu`: implements Q8_0 activation quantization. The confirmed PeerExperts route uses Q8_1 conversion in `iq_kernels.cu`; a peer call to this Q8_0 implementation was not located.
- `sampler.cu`: sampling kernels are present in the broad list, but no peer sampling call was located in the inspected execution paths.
- `wait_abort.cu`: the inspected translation unit contains host-side mapped abort-word allocation and access, with no `__global__` kernel definition in that file. Its need for SM89 device code is not established.
- `mmq_host.cu`: host-side MMQ device/function loading and scratch-pool support participates in peer MMQ operation, but it is not itself the peer arithmetic kernel.

The list membership is confirmed; the exact reason for each of the six entries above is **UNRESOLVED**. No source-list change is recommended or authorized by this investigation. Carry these rationale questions into P0-11 rather than silently deleting entries or treating them as mandatory peer kernels.

## 4. CI, release, packaging, and container propagation

| Surface | Inspected evidence | Effective architecture and peer coverage |
|---|---|---|
| CI workflow | `.github/workflows/ci.yml`, SHA `3b5fce5517948a95469a5693e44fba04a3edb6d5` | CUDA 13.0.2; Ubuntu x64 + Windows x64 configure SM120; Ubuntu Arm64 configures SM121. No job sets `PEER_ADA=ON` or configures SM89. GPU-labelled tests are registered, but CI executes CPU-labelled tests only. |
| Single-model CI | Same workflow, `build-single-model` | Ubuntu x64, SM120, one selected model at a time; no PEER_ADA or SM89 lane; CPU tests only. |
| CI toolchain | `.github/actions/toolchain/action.yml`, SHA `24f4f7e77bea56fa6ff979c113b35dd6b3c38afd` | Linux packages CUDA 13.0 toolchain components; Windows installs the requested CUDA 13.0.2 toolkit. This is build-tool provisioning, not an SM89 test environment. |
| Official release | `.github/workflows/release.yml`, SHA `f452cc97ae04ef1a7ef99d8a1522c8eab69fec5b` | CUDA 13.0.2; linux-x64 SM120, linux-arm64 SM121, windows-x64 SM120; `BUILD_TESTING=OFF`; no PEER_ADA option. |
| Release packager | `tools/package_release.py`, SHA `e10369e041488480e41484baf693561208c07cfc` | Packages already-built binaries and runtime files. It checks version/tag and file presence, not embedded CUDA architectures; it does not add an SM89 build variant. |
| Docker image | `Dockerfile`, SHA `141a043cb61a5ccc5338d5691a1bb886b83eec8b` | CUDA image tag defaults to 13.4.3. Build passes `BASALT_MODELS` only; it does not expose `PEER_ADA` or a CUDA architecture build argument. The shared CMake defaults therefore select 120 on x86-64 and 121 on Arm64. The Docker comments describe a Blackwell SM120 deployment. The actual shared CMake default remains processor-dependent (120 on x86-64, 121 on Arm64), so the comment describes the documented x86 target rather than an explicit Dockerfile architecture argument. |

The CI matrix's actual configure command is authoritative for its Arm64 SM121 leg; the workflow's top-level comment that broadly says “sm_120” is a shorthand and does not describe that leg accurately. CI's native changes detection treats documentation-only changes as non-native, and `paths-ignore` excludes Markdown/docs paths from the main CI trigger.

## 5. P0-02 exit assessment

**P0-02 is COMPLETE.** The evidence now covers:
- The primary architecture allowlist and default selection.
- All explicit target-wide `a-real` assignments and the inherited-target rule.
- The complete PEER_ADA source declarations, duplicate entry, separate head/test additions, and confirmed runtime roles.
- The remaining source-list entries whose peer necessity cannot be proven from the inspected call paths.
- CI, release, toolchain, package, and Docker architecture propagation.

The unresolved reasons for six broad-list entries are explicitly recorded and carried forward to P0-11; they do not make the primary-versus-peer architecture boundary ambiguous. P0-03 and later work must still build the independent SM89-primary compatibility case. No implementation, configure, build, test, benchmark, or inference operation was performed.
