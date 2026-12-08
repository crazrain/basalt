# Phase 1 — SM89 Kernel and Integration Task Breakdown

**Status:** READY FOR IMPLEMENTATION PLANNING; no implementation is authorized by this document.  
**Code source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Primary acceptance target:** RTX 4090 / SM89, Qwen4-35B-A3B (`qwen4exp`, `kA3b`).  
**Secondary:** Qwen3.8-Flash-Next (`kFlash`) after A3B acceptance.  
**Companion:** [Phase 1 implementation blueprint](PHASE_1_IMPLEMENTATION_BLUEPRINT.md), [Phase 0 synthesis](phase0/P0-11_PHASE0_SYNTHESIS_AND_EXIT_REVIEW.md).

This file converts the source findings into implementation-sized work items. File references are based on the pinned source baseline above. The task list is deliberately specific enough to create commits, but is not a patch plan that assumes every existing candidate is correct. Every source candidate must pass the acceptance conditions below on actual SM89 hardware before it is considered complete.

---

## 1. Global implementation invariants

1. SM89 is a **primary GPU build/runtime target**. `PEER_ADA` remains a separate second-device code-generation path and cannot substitute for primary support.
2. Keep SM120 and SM121 behavior, A-variant targets and runtime selection intact. Do not assign an Ada device the Blackwell `a-real` architecture variable.
3. Capability selection must include actual device capability as well as format/shape eligibility. A passing shape predicate does not imply that the underlying instruction is legal.
4. The standard Qwen4-A3B pack remains the first acceptance artifact. Preserve NVFP4 routed-expert blobs, their FP32 scale tails, INT8 dense rows, FP8 HC rows, IQ4_NL PLE, INT8 head and Q8_0 embeddings.
5. **NVFP4 storage/execution compatibility is P0.** The first Ada route uses integer arithmetic (prefill MMQ and decode grouped DP4A); native Blackwell block-scaled FP4 acceleration is P2.
6. The A3B HC FP8 path needs Ada's per-tensor FP8 MMA. Existing T=1 path bypasses TMA but still contains a Blackwell block-scaled MXFP8 instruction.
7. GDN normal and segmented recurrence must explicitly select the split implementation on SM89. The split implementation's presence is not enough; current ordinary wrappers still select cluster variants.
8. Do not silently use CPU fallback and count it as GPU success. Always report GPU, peer, PCIe and CPU-served expert work separately.
9. Preserve prompt/decode state ordering, event dependencies, PDL behavior, scale application order, and session lifecycle.
10. Every task closes with a source diff, a reproducible test, and an explicit no-regression result for the relevant existing SM120/SM121 path.

## 2. Ticket dependency map

| Task | Title | Dependency | Priority | Output |
|---|---|---|---|---|
| PH1-01 | Primary SM89 build and target topology | Phase 0 baseline | P0 | Build accepts 89; all mandatory TUs have correct code generation |
| PH1-02 | Runtime capability contract | PH1-01 | P0 | One auditable primary-device capability policy |
| PH1-03 | Dense INT8 row fallback closure | PH1-02 | P0 | All A3B dense projections use Dense-SK or another proven Ada path |
| PH1-04 | HC FP8 Ada MMA | PH1-01, PH1-02 | P0 | Standard A3B HC FP8 works without block-scaled instruction or TMA |
| PH1-05 | GDN split recurrence dispatch | PH1-02 | P0 | All A3B normal/segmented SM89 recurrence routes use split kernels |
| PH1-06 | NVFP4 prefill dispatch | PH1-02 | P0 | All SM89 prompt sizes use MMQ, never direct Blackwell FP4 |
| PH1-07 | NVFP4 decode and expert tiers | PH1-02 | P0 | A3B 2048×512 grouped decode works and tier accounting is correct |
| PH1-08 | QSA, KV and sequence lifecycle | PH1-02, PH1-03 | P0 | A3B attention and state lifecycle run on Ada-safe paths |
| PH1-09 | A3B loader, PLE, embedding and head | PH1-01, PH1-02 | P0 | Standard pack loads without expert or HC re-quantization |
| PH1-10 | One-GPU text serving integration | PH1-03..09, PH1-13..18 | P0 | One RTX 4090 / one slot / text-only generation |
| PH1-11 | Correctness, sanitizer, quality and performance gate | PH1-10, PH1-17 | P0 | Reproducible acceptance evidence |
| PH1-12 | Flash-Next / optional features | PH1-11 | P1 | Independent `kFlash` and optional-feature acceptance |
| PH1-13 | W8A8 output-head Ada target split | PH1-01, PH1-02, PH1-09 | P0 | A3B `head_i8` T=1..8 uses Ada DP4A; TMA GEMM stays Blackwell-only |
| PH1-14 | GDN prompt CTA-local mbarrier init and BF16 path | PH1-01, PH1-02 | P0 | A3B BF16 prompt GDN compiles on SM89; no cluster fence; state parity passes |
| PH1-15 | QSA prompt-union parity and fallback | PH1-01, PH1-02, PH1-03 | P0 | A3B union and split-D paths preserve block IDs/attention outputs on SM89 |
| PH1-16 | Isolate unguarded SM90 Cluster/DSM kernel definitions | PH1-01, PH1-02 | P0 | All primary SM89 TUs compile without cluster-only definitions; Blackwell variants remain available |
| PH1-17 | A3B profile, cache and memory-tier acceptance | PH1-01, PH1-09 | P0 | Profile packaged, cache/RAM formulas observable, PLE/KV capacity measured |
| PH1-18 | A3B prompt dense INT8 Ada GEMM and dispatch | PH1-01, PH1-02, PH1-09, PH1-13 | P0 | Standard dense_i8 prompt runs without TMA for all A3B projection shapes |

PH1-13 through PH1-18 were appended after deeper source tracing to preserve the already assigned PH1-01..PH1-12 identifiers. Ticket numbering is therefore not a strict implementation order; the dependency column and Section 5 implementation gate ordering are authoritative. Work items PH1-03 through PH1-09 and PH1-13 through PH1-18 may be developed in bounded branches only after PH1-01/02 establish a stable build and capability interface. PH1-13 also depends on the PH1-09 head_i8 loader contract; PH1-17 depends on PH1-09's standard pack and loader contract; PH1-18 depends on PH1-09's `dense_i8` loader contract and PH1-13's shared Ada DP4A GEMV library. The merge order remains dependency-gated.

---

## 3. Detailed task specifications

### PH1-01 — Primary SM89 build and target topology

**Priority:** P0 / blocking  
**Primary files:**
- `CMakeLists.txt`
- `cmake/target_arch.cmake`
- `src/models/qwen4exp/qwen4exp.cmake`
- Any target-local CMake modules identified in P0-02

**Source facts:**
- Root `cmake/target_arch.cmake` currently accepts only one primary capability, 120 or 121; x86-64 defaults to 120.
- `PEER_ADA` appends SM89 code generation to a fixed peer-oriented source list. It does not set the primary architecture or `BASALT_CUDA_CC`.
- Fourteen target properties explicitly use `${BASALT_CUDA_ARCH_A}` (120a-real/121a-real), including the FP8 TMA/MXFp8/NVFP4-oriented libraries and Qwen4Exp HC FP8 library.
- Ordinary CUDA libraries inherit `CMAKE_CUDA_ARCHITECTURES`; a primary change therefore affects much more than the explicit peer list.
- CI/release currently configure primary 120/121; no SM89 GPU lane exists.

**Implementation intent:**
1. Add SM89 as an accepted primary capability without overloading `BASALT_CUDA_ARCH_A`.
2. Split architecture concepts into base primary capability, Blackwell-only A-variant capability and peer-device codegen.
3. Keep 120a/121a libraries architecture-specialized. Do not make them silently compile as 89.
4. Classify each mandatory A3B CUDA target/source as:
   - common code compiled for SM89 and SM120/121;
   - Ada-specific implementation;
   - Blackwell-only implementation;
   - optional/test/tool-only.
5. Add or retain a separate target for A3B's Ada HC FP8 implementation; do not let the existing block-scaled HC kernel's inline PTX be assembled as the SM89 path.
6. Review the MMQ NVFP4 object/instance target: ensure the MMQ kernel used on SM89 is actually compiled for 89 and linked into the A3B prefill target.
7. Preserve `PEER_ADA` semantics and existing peer compilation flags independently of primary architecture.
8. Keep the CUDA toolkit floor at 13.0 unless an API/ISA requirement proves a change is necessary; do not change the minimum speculatively.

**Acceptance:**
- Configure accepts one primary SM89 target and still rejects invalid or mixed primary lists according to the intended policy.
- Generated compile commands show SM89 code for every P0 A3B kernel and no SM89 codegen assignment to Blackwell-only targets.
- Existing SM120/SM121 architecture lists and target properties are unchanged.
- Build graph does not omit the new Ada HC FP8 implementation or the NVFP4 MMQ instances.
- Primary runtime target and `PEER_ADA` are independently testable.

**Do not close on configure success alone:** verify the effective architecture on each mandatory translation unit, including source files included textually by `dec_moe_prelude.cuh`.

### PH1-02 — Runtime capability contract

**Priority:** P0 / blocking  
**Primary files:**
- `src/program/gpu_select.cpp`
- `src/program/cli/gpu.cpp`
- `src/program/generate/configure.cpp`
- `src/core/device.cu`
- Qwen4Exp launch wrappers and existing capability helpers

**Implementation intent:**
1. Separate build capability from runtime primary-device capability.
2. Make the first selected/visible device's compute capability the primary dispatch input. Keep peer ordinal and peer capability independent.
3. Define named predicates for at least:
   - ordinary FP16/BF16 MMA;
   - INT8 MMA / DP4A;
   - per-tensor FP8 MMA;
   - block-scaled FP8/MXFP8;
   - block-scaled NVFP4/FP4;
   - TMA / bulk tensor copies;
   - thread-block clusters / DSM;
   - shared-memory and launch-resource limits.
4. SM89 capability must permit ordinary E4M3 per-tensor MMA and INT8/DP4A paths, while rejecting the block-scaled MXFP8/NVFP4 and TMA/cluster paths.
5. Put the capability gate at exported wrapper/dispatch boundaries, before unsupported device code can be selected. Do not depend on a lower-level trap.
6. Include model shape/format as a second eligibility test after hardware capability.
7. Ensure error messages identify the missing capability and the selected fallback or explicitly state that no fallback exists.

**Acceptance:**
- Table-driven dispatch tests cover SM89, SM120 and SM121.
- Negative tests prove block-scale, TMA and cluster-only wrappers reject SM89 before launch.
- Positive tests prove standard FP8 per-tensor, INT8/DP4A and `cp.async` paths remain eligible.
- The primary SM89 selection no longer depends on `PEER_ADA`.

### PH1-03 — Dense INT8 row decode fallback closure

**Priority:** P0  
**Primary files:**
- `src/models/qwen4exp/load/dense_i8.cpp`
- `src/models/qwen4exp/kernels/dense_tc.cu`
- `src/models/qwen4exp/kernels/dense_sk.cu`
- `src/models/qwen4exp/decode/verify/record_gdn.cpp`
- `src/models/qwen4exp/decode/verify/record_qsa.cpp`
- `src/models/qwen4exp/decode/verify/record_moe.cpp`
- `tests/models/qwen4exp/dense_i8_test.cpp`

**Source facts:**
- A3B dense projections are stored as INT8 codes plus FP32 row scales; decode registers the row-format copy as `kNativeI8Row`. Prompt execution is a separate path handled by PH1-18.
- `DenseI8::place()` requires input/output dimensions divisible by 128; `DenseI8::kAlign`, `codes_bytes()` and `scales_bytes()` align each tensor component to 256 bytes.
- The A3B loader allocates the dense weight block and Q8_1 activation scratch with `cudaMalloc`.
- `dense_tc()` / `dense_tc_pair()` select `dense_sk()` before Dense-TC for `kNativeI8Row` when the predicate passes.
- For ordinary A3B dense decode projections with K=2048, the loader's 128-wide output and 256-byte pointer-alignment contract is compatible with Dense-SK's output-row and weight-pointer requirements; verify the window-column bound at runtime. The shared expert is not Dense-SK: A3B's compiled shape defines `Shape.ff` as the routed/shared expert width and sets `kA3b.ff=512` (`include/basalt/models/qwen4exp/shape.hpp:17-29`). Its standard dense_i8 section registers gate/up/down as kNativeI8Row; `shared_expert` uses native_mmvq gate/up and the I8Row SwiGLU-down path when eligible, with Q8_1 MMVQ fallback.

**Implementation intent:**
1. Enumerate every A3B **decode** dense projection name and actual `(n_in,n_out,ncols)`; keep the prompt `Gemm::i8_multi` route assigned to PH1-18.
2. Demonstrate the INT8-row load path and confirm row scale pointer/offset semantics.
3. Verify actual pointers for weights, second paired weight and Q8_1 activations satisfy alignment.
4. Make SM89 explicitly select Dense-SK when all predicates pass.
5. Confirm each mandatory A3B **decode** caller has a safe route. Dense-SK covers attention/GDN/QSA K=2048/4096 projections when row/alignment/window predicates pass. The shared expert uses standard-pack kNativeI8Row gate/up/down paths (`decode/layer.cpp:338-365`; verifier `record_layer.cpp:467-489`). `native_i8row_swiglu_down_supported` requires 1..3 columns, K divisible by 512 and <=8192, and 16-byte weight alignment (`native_mmvq.cu:2943-2945`); A3B K=512 therefore uses the fused down path for T=1..3. Verify the Q8_1/native-MMVQ fallback for T>3 and the verifier's 320-row chunk boundaries. Do not route shared expert through Dense-SK or routed NVFP4 kernels. Prompt INT8 is owned by PH1-18.
6. Keep the existing Dense TC path unchanged on SM120/SM121.
7. Retain pair-kernel optimization only when both matrices independently satisfy the supported type and alignment contracts.

**Acceptance:**
- Machine-generated or test-logged projection matrix covers QSA, GDN, shared-expert and all other A3B INT8 projections.
- Every mandatory A3B attention/GDN/QSA decode projection selects Dense-SK only when its actual K/output/alignment/window predicates pass; shared expert gate/up uses native_i8row_mmvq_multi and K=512 down uses I8Row SwiGLU T<=3 or Q8_1/native-MMVQ fallback T>3. Prompt INT8 is verified separately under PH1-18.
- Every row reports the selected kernel and why.
- Tests cover aligned/misaligned pointers, output rows just inside/outside the row multiple, single and paired projections, and column boundaries.
- SM89 path parity is checked against a reference with max abs/rel and RMS errors.
- No SM89 call reaches the unsupported Dense TC stub.

### PH1-04 — HC FP8 Ada MMA

**Priority:** P0 / mandatory for the standard A3B pack  
**Primary files:**
- `include/basalt/kernels/fp8_tma/common.cuh`
- `include/basalt/kernels/fp8_tma/fp8_gemm.cuh`
- `src/models/qwen4exp/kernels/hc_fp8_mix.cu`
- `src/models/qwen4exp/kernels/gr.cu`
- `src/models/qwen4exp/kernels/fused_gr.cu`
- `src/models/qwen4exp/prefill/layer.cpp`
- `src/models/qwen4exp/prefill/kernels.cu`
- `src/models/qwen4exp/prefill/kernels_body.inc`
- `src/kernels/cuda/fp8_gemm.cu`
- `src/models/qwen4exp/qwen4exp.cmake`
- root `CMakeLists.txt` (`fp8_tma` target)
- `tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp`
- `tests/kernels/fp8_a8_gemm_test.cu`

**Source facts:**
- The standard A3B pack contains E4M3 HC down/up matrices and BF16 row scales in the separate `hc_fp8` section. Loader metadata and section offsets are parsed by `src/core/model_file.cpp`; the A3B loader calls `hc_fp8_place()`.
- Decode `gr_read()` and A3B `fused_gr` call `hc_fp8_mix_read(T=1)`. This avoids the wider-window TMA route but the stream path still uses block-scaled MXFP8 `mma_fp8_e4m3()`.
- Prompt `prefill/layer.cpp` selects the `f8` route from `fp8_scales`, then calls `hc_read_f8` → `fp8_a8_gemm_f32` (down product) → `gr_up_mix_f8` (up/mix).
- A3B `hc_read_f8` is an ordinary CTA candidate and `gr_up_mix_f8` uses standard per-tensor `mma.sync...e4m3.e4m3` plus `cp.async`; preserve these candidates pending SM89 compilation/parity.
- Prompt down `fp8_a8_gemm_f32` is different: its ordinary wrapper selects the TMA schedule and uses the block-scaled helper `mma_fp8_e4m3`. The limited non-TMA launcher shares this helper, so switching launchers alone is insufficient. The `fp8_tma` target is A-variant-only.

**Implementation intent:**
1. Keep the A3B `hc_fp8` pack format and loader unchanged.
2. Keep the Blackwell block-scaled helper for Blackwell code generation. Introduce an Ada-safe helper/translation-unit implementation using the standard per-tensor E4M3 MMA.
3. Do not include/assemble the block-scaled inline PTX in a code path compiled for SM89 unless it is guarded so the assembler cannot instantiate it for the Ada target.
4. Preserve the current raw-dot contract: unit MMA scaling; activation segment scale and weight row scale are applied in the existing FP32 order after the dot.
5. Preserve the down path's segment reduction and order, BF16 row scale, factor and SiLU; preserve the up path's activation and row scales and accumulation.
6. For SM89, force `hc_fp8_mix_read` through a non-TMA Ada implementation for every supported A3B read shape. A3B's present `T=1` wrapper is the first target; do not assume future `T>2` use is safe.
7. Keep HC fused/mid-chain fusion disabled on Ada until an independent, Ada-safe implementation is proven. The regular A3B HC FP8 path still must work.
8. Keep HC8 cluster fallback inaccessible on SM89 unless a distinct block-local Ada kernel is supplied.
9. Preserve A3B prompt `hc_read_f8` and `gr_up_mix_f8` CTA/per-tensor candidates. Replace the prompt down `fp8_a8_gemm_f32` TMA/block-scaled path with per-tensor E4M3 MMA + `cp.async`; retain the Blackwell `fp8_tma` path.

**Test changes:**
- Keep the current per-token/window bitwise-consistency test; it currently tests T=1..8 self-consistency, not accuracy against a separate reference.
- Add an independent scalar/FP32 E4M3 decode reference for down, up, injection, row/segment scales and final HC outputs.
- Compare the Ada kernel against the Blackwell path on the same input and against the independent reference. Report error metrics, not bitwise identity as the only criterion.
- Include activation ranges near E4M3 saturation/underflow, zero-scale and non-unit scales, different segment scale ranges, injection/no-injection, all HC modes and window widths.
- Test standard pack codes/scales loaded via actual `hc_fp8` metadata, not only synthetic direct registration.

**Acceptance:**
- SM89 disassembly/compiled-code inspection shows no `kind::mxf8f6f4.block_scale` instruction in the selected path.
- E4M3 scale semantics and accumulation order are documented and tested.
- A3B text prompt/decode performs HC read on SM89 without a TMA launch.
- Prompt `hc_read_f8`, `gr_up_mix_f8` and down-product GEMM pass independent real-pack/reference tests; prompt and decode HC are validated separately.
- Numerical tolerances are chosen from measured baseline/reference, not guessed.
- SM120/SM121 continues to use its existing optimized path.

### PH1-05 — GDN split recurrence dispatch

**Priority:** P0  
**Primary files:**
- `src/kernels/cuda/gdn_prompt.cu`
- `include/basalt/kernels/gdn_prompt.hpp`
- `src/models/qwen4exp/prefill/gdn.cpp`
- `src/kernels/cuda/gdn_window.cu`
- `include/basalt/kernels/gdn_window.hpp`
- `src/models/qwen4exp/decode/verify/record_gdn.cpp`
- `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu`
- `src/models/qwen4exp/decode/layer.cpp`
- GDN decode/verify tests and state reference helpers

**Source facts:**
- Prompt GDN is executed by `src/models/qwen4exp/prefill/gdn.cpp:35-52` through `gdn_gates()` and `gdn_recurrence_bf16()`; the production implementation is `src/kernels/cuda/gdn_prompt.cu`.
- `gdn_chunk_kernel` initializes `ChunkShared::full[]` and `empty[]` using `mbarrier.init.shared::cta`, then emits `fence.mbarrier_init.release.cluster` before a CTA sync (`gdn_prompt.cu:470-498`). PTX ISA 9.5 requires SM90+ for `.op_restrict` and `.cluster`; therefore the mandatory prompt path has a distinct Ada build blocker. The mbarrier objects themselves are CTA-local and their init/wait/arrive operations are available from SM80.
- Below SM90, `DM_REC_NO_CLUSTERS` excludes cluster-based `rec_kernel` and `rec_seg_kernel` device bodies; split recurrence kernels remain.
- `dec_gdn_rec()` and `dec_gdn_rec_seg()` still instantiate/dispatch `RecK` and `SegK`.
- `dec_gdn_rec_split()` and `dec_gdn_rec_seg_split()` exist, but `record_gdn.cpp` uses them only for certain fork or in-place branches.
- Other paths, including the `gs_split` branch, normal recurrence lambda, `pk_z` and some fused-GDN branches still call the ordinary wrappers.

**Implementation intent:**
1. Add a clear architecture-aware GDN compatibility contract for both prompt and decode.
2. For the prompt path, establish whether the cluster-scope mbarrier-init fence can be removed or replaced by a CTA-local ordering sequence. The existing barriers are `shared::cta`; prove the producer/consumer memory ordering before changing it.
3. For SM89 decode, all non-segmented recurrence work must select `SplitK`; all segmented/batch-verify recurrence must select `rec_split_seg_kernel` path.
4. Trace every `record_gdn.cpp` branch individually: `gs_split`, `batch_rec_ && batch_gdn_in_place`, normal `rec` lambda, `pk_z`, `gdnf_fork`, and non-fork `gdnf`.
5. Preserve the existing fork / side-stream event order. If split recurrence separates norm/output, ensure `ra.o`, gates and the follow-up `dec_gdn_rec_norm()` match the original dataflow.
6. Preserve segmented state offsets, row descriptors, destination offsets and commit semantics.
7. Do not remove the Blackwell clustered path; keep it selected for supported Blackwell devices.
8. Verify the unfused GDN middle-chain path separately from prompt and decode recurrence. A safe prompt fence or decode recurrence kernel does not establish the entire GDN stage is safe.

**Acceptance:**
- Production `gdn_prompt.cu` compiles for SM89 with no `.op_restrict` / `.cluster` fence instruction in the Ada path.
- Prompt tests cover 1, 15, 16, 17, full 16-token chunks, partial final chunks and recurrent state/history continuity.
- Static dispatch tests cover all decode recurrence call branches for SM89 vs SM120/SM121.
- No SM89 call attempts to use `RecK`/`SegK` cluster bodies.
- Compare recurrent state after each layer/window, not only logits.
- Test n_tok 1, small multi-token, segmented verify window boundaries, state fork, state commit, and reset/restore.
- Run relevant race/synchronization sanitizer checks after implementation authorization.

### PH1-06 — NVFP4 prefill dispatch

**Priority:** P0  
**Primary files:**
- `src/models/qwen4exp/prefill/experts.hpp`
- `src/models/qwen4exp/prefill/expert_mmq.cpp`
- `include/basalt/prefill/moe_mmq.hpp`
- `src/prefill/mmq/mmq.cuh`
- `src/prefill/mmq/mmq_common.cuh`
- `src/prefill/moe_fp4.cu`
- MMQ format-instance CMake/source list

**Implementation intent:**
1. Keep expert pack bytes NVFP4, including per-expert FP32 scale tails.
2. Add an architecture predicate to the `fp4_l` selection. On SM89, `fp4_l` must remain false for every prompt token count.
3. Route native NVFP4 experts to existing MMQ, retaining Q8_1 activations and INT8 Tensor Core products.
4. Verify the NVFP4 MMQ format instance is present in the SM89 build; do not infer it from a peer-only object.
5. Keep the direct W4A4 / block-scaled FP4 path for its supported Blackwell architectures.
6. Add an explicit trace/log/test showing model shape, layer format, token count, hardware capability and selected path.
7. Verify MMQ expert gather keeps all three tail scales and SwiGLU applies each scale exactly once.

**Acceptance:**
- Token counts below, at and above `FP4_MIN_TOKENS` all select MMQ on SM89.
- Blackwell keeps the direct path where currently supported.
- NVFP4 scale-tail values and final expert outputs match the existing MMQ reference path.
- The selected path never invokes `moe_fp4.cu` on SM89.

### PH1-07 — NVFP4 decode and expert tiers

**Priority:** P0  
**Primary files:**
- `src/models/qwen4exp/kernels/dec_moe.cuh`
- `src/models/qwen4exp/kernels/dec_moe_host.cuh`
- `src/kernels/cuda/iq_kernels.cu`
- `src/models/qwen4exp/decode/verify/expert_resources.cpp`
- `src/models/qwen4exp/decode/verify/record_moe.cpp`
- `src/models/qwen4exp/decode/verify/expert_execution.cpp`
- `src/models/qwen4exp/decode/expert_dispatch.cpp`
- `src/kernels/cpu/native_expert.cpp`

**Implementation intent:**
1. Preserve `DecMoe::vram=-1` as the current A3B generic grouped route unless a measured reason changes that policy.
2. Verify the `(NVFP4,NVFP4)` pair, type-40 Q8_1/DP4A kernel and the A3B 2048×512 specializations are compiled for SM89.
3. Ensure A3B's 512-wide `n_ff` does not enter the 640-wide glue route.
4. Audit every initializer and writer of `DecMoe::vram`; any non-negative alternate mode must have capability gating. The value `1` in the separate `dec_moe_vram` launcher is the TMA route.
5. Keep `DecMoe::vram` distinct from `DmRing::kind` / `sink_.ext_kind`, which classify external expert tiers.
6. Validate all tier transfers preserve native NVFP4 codes and FP32 scale tails. Keep pinned-host synchronization, copy completion and residency publication correct.
7. Validate the AVX2/AVX-512 CPU path as a format fallback, and report when it is used. It must not mask failed GPU dispatch.
8. Keep shared-expert dense projections outside the routed NVFP4 expert path.

**Acceptance:**
- SM89 compiles and runs the A3B 2048×512 grouped path.
- Expert outputs match reference and preserve routing IDs/order.
- No SM89-selected path enters the TMA mode.
- GPU/CPU expert-row and latency accounting is visible and reproducible.
- Tests cover local VRAM, pinned host/PCIe where applicable, CPU fallback, cache eviction and reload.

### PH1-08 — QSA, KV and sequence lifecycle

**Priority:** P0  
**Primary files:**
- `src/models/qwen4exp/decode/verify/record_qsa.cpp`
- `src/models/qwen4exp/decode/layer.cpp`
- `src/models/qwen4exp/prefill/qsa.cpp`
- `src/models/qwen4exp/kernels/qsa_prompt_union.cu`
- QSA selector, score, attention and KV kernel translation units enumerated in P0-03
- New acceptance test: `tests/models/qwen4exp/kernels/qsa_prompt_union_parity.cpp`
- `src/models/qwen4exp/kernels/qsa_mid.cu` (separate-shape review)

**Implementation intent:**
1. Keep A3B's QSA half-query path out of the first SM89 critical path: the current caller requires `N==2560`; A3B uses `N==2048` and the regular `dense_proj` route.
2. Close Dense-SK support for all regular A3B QSA Q/K/V projections under PH1-03.
3. Preserve the source-confirmed top-k policy: cluster launch only when major>=9 and the function has compatible PTX/binary; SM89 must take the ordinary reference/register/wide CTA fallback.
4. Keep QSA TF32/BF16 scoring on the compute-capability-major>=8 path where shared-memory opt-in succeeds; exercise the generic score fallback as a separate case.
5. Trace sparse block scoring/top-k, selected KV block resolution, gather and attention for prompt, decode and verify.
6. Keep indexer state distinct from the value KV cache; validate indexer keys, block IDs, tie-breaking/order and sparse metadata.
7. Establish FP16 KV as correctness baseline, then INT8 KV as the first compressed target; Q8 group size is 64 with FP16 scales.
8. Treat QSA mode 0 as fully VRAM resident and mode 1 as explicit pinned-host streaming; mode 1 keeps a full host mirror and resolves misses into a bounded VRAM window with ordinary 16-byte uint4 copy kernels.
9. Keep experimental Q4/K8V5 and ring mode out of mandatory acceptance unless the standard A3B path selects them.
10. Stage long contexts only after memory and sparse-KV costs are measured. Across the 10 QSA layers, K/V-only floors are 20,480 B/token for FP16 and 10,560 B/token for INT8; 1M full-resident FP16 is not a target for the 24 GB card.
11. Add a dedicated prompt-union parity test: existing qsa_prompt_attn_parity.cpp tests qsa_prompt_attn_batch, whereas A3B prefill calls qsa_prompt_attn_union first. Cover union, oversized-union split-D, shared-memory opt-in refusal, per-query fallback and real A3B dispatch.

**Acceptance:**
- A3B never selects the `N==2560` QSA half-query TMA route.
- SM89 block-top-k rejects the cluster path before launch and returns the same ordered block IDs through the one-CTA fallback.
- QSA scoring, prompt/decode attention and Q/K/V projection use the intended A3B shape variants and no TMA/cluster-only body.
- The A3B prompt-union path has its own FP64/reference parity result, including split-D and forced-resource fallback; the existing qsa_prompt_attn_parity result is not used as a substitute.
- QSA selected block IDs, KV append/resolve/gather results and attention outputs pass parity.
- Prompt→decode, chunked prompt→decode, verify→commit and session reset pass at conservative context.
- FP16 and INT8 KV each have independent correctness and memory evidence.
- K/V-only bytes agree with the source-derived floors: 20,480 B/token FP16 or 10,560 B/token INT8 across all A3B QSA layers.
- Mode 0 full residency and mode 1 pinned-host streaming are measured separately; mode 1 reports host pinned bytes, VRAM slots, page misses, PCIe copy bytes and latency.

### PH1-09 — A3B loader, PLE, embedding and output head

**Priority:** P0  
**Primary files:**
- `src/models/qwen4exp/load/model.cpp`
- `src/models/qwen4exp/load/weights.cpp`
- `src/models/qwen4exp/load/dense_i8.cpp`
- `src/core/model_file.cpp`
- `src/core/weights.cpp`
- Qwen4Exp PLE, embedding, head and projection TUs in P0-03

**Implementation intent:**
1. Freeze the exact published A3B pack and record its hash.
2. Validate all section metadata/offsets and tensor geometry. The standard pack includes NVFP4 experts, dense INT8, HC FP8, IQ4_NL PLE, INT8 output head, Q8_0 token embedding and BF16 control tensors.
3. Keep NVFP4 expert bytes unchanged; do not invent a Q6_K/Q8_0 expert conversion fallback not documented by the converter.
4. Keep the HC FP8 section as-is; PH1-04 changes its compute schedule, not its storage format.
5. Trace PLE IQ4_NL loader, device/host residency, random reads and `direct` vs `ram` policy.
5a. Treat the PLE table as a side-table I/O path, not as a resident model tensor: the default Direct mode uses `PleReader` + host `gather_rows` + FP32 staging + `cudaMemcpyAsync` to the device. Check the A3B active row width (`n_embd/16=128`) from the pack metadata. Compare Direct and RAM modes byte-for-byte at the decoded-row level. Do not assume the separate mapped-host `ple_dev_gather` path is the standard prompt caller.
5b. Preserve the Q8_0 embedding table's `NativeEmbed` mapped-host alias/hot-row mechanism. Test the ordinary `iq_embed_rows` dequant path, page-lock/device-alias success, and the full-VRAM fallback if pinning fails. Report the selected allocation mode.
5c. Keep `head_i8` codes and FP32 row scales unchanged. The output-head kernel/target separation is owned by PH1-13; PH1-09 validates its metadata, tensor geometry and loader contract.
6. Validate the `head_i8` metadata and exact A3B dimensions; the Ada DP4A implementation and T>8 policy are owned by PH1-13.
7. MTP/DFlash2 and vision tensors may be loaded but are not runtime acceptance prerequisites for the first plain text pass.

**Acceptance:**
- Exact pack metadata and section/tensor counts agree with the source pack.
- No format mismatch, missing tensor or invalid section offset.
- Expert blobs and FP32 tails are unchanged across host/VRAM/CPU.
- PLE direct and RAM modes both load the same IQ4_NL values and produce consistent PLE outputs.
- Text-only generation reaches the first token with MTP/DFlash2/vision disabled.

### PH1-13 — W8A8 output-head Ada target split

**Priority:** P0 for standard A3B one-token decode; wider-window support is an explicit sub-gate.
**Primary files:**
- `src/prefill/i8_gemm.cu`
- `include/basalt/prefill/i8_gemm.hpp`
- `src/models/qwen4exp/kernels/dense_w8a8.cu`
- `src/models/qwen4exp/decode/native_head.cpp`
- `src/models/qwen4exp/decode/verify/record_head.cpp`
- root `CMakeLists.txt` and `src/models/qwen4exp/qwen4exp.cmake`
- `tests/kernels/i8_gemm_epilogue_test.cpp`

**Source facts:**
- The published A3B pack provides `head_i8`; `NativeHead::load_i8` validates its tensor dimensions and loads INT8 codes plus FP32 row scales.
- `src/models/qwen4exp/load/token_path.cpp:141-144` confirms the ordinary token-generation head caller: its `run_head` lambda calls `native_head.run(...)` when the native head is loaded. `NativeHead::run` (`decode/native_head.cpp:187-195`) quantizes one row and passes fixed `T=1` to `w8a8_head`. This is the actual standard single-token serving route, not only a candidate.
- `Verifier::WindowRecorder::head` passes the real verifier window size `T` to `w8a8_head` (`record_head.cpp:89-92`); `Verifier::run_begin` accepts windows up to `solo_max_t()` (`execution.cpp`). Multi-token verification is a separate callsite and may cross the T=8 boundary; `include/basalt/prefill/i8_gemm.hpp:57-59` defines `kGemvMaxT=8`.
- `dense_w8a8.cu` delegates to `i8::gemm_segmented`. The host dispatcher calls `gemv_segmented` for `T<=8`, where the product uses `__dp4a`; `T>8` dispatches the tiled TMA GEMM.
- Both implementations live in `src/prefill/i8_gemm.cu`. The TMA GEMM half contains tensor-map operations, `mbarrier` initialization, `fence.mbarrier_init.release.cluster` and TMA kernel instantiations (`i8_gemm.cu:108-121,185-197`). The DP4A `gemv_kernel<T>` / `gemv_segmented()` path is in the same TU (`315-332,651-689`). Root CMake builds `prefill_i8` with `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}` (`CMakeLists.txt:2518-2521`), and Qwen4Exp links that library. The current object therefore is not an SM89 DP4A object, even though its short-window host branch selects GEMV.

**Implementation intent:**
1. Preserve the standard A3B `head_i8` section and FP32 per-row scales.
2. Create one shared Ada-compilable DP4A GEMV library from `gemv_kernel<T>` / `gemv_segmented()` and the minimal plane/scale helpers. PH1-13 owns the extraction and the W8A8-head wrapper; PH1-18 consumes the same library for prompt dense INT8. Do not create duplicate DP4A implementations or compile the complete TMA `i8_gemm.cu` object for SM89.
3. Provide an SM89 implementation of the short-window `gemm_segmented` API (or an explicit architecture-specific wrapper) that dispatches `T<=8` to DP4A and rejects or chunks `T>8` without entering the TMA GEMM. Avoid duplicate symbol definitions if Ada and Blackwell libraries are both linked.
4. Make Qwen4Exp's W8A8 wrapper link the Ada GEMV implementation on SM89 while retaining the existing Blackwell `prefill_i8` GEMM/TMA path for SM120/SM121.
5. For the initial one-slot, no-MTP/DFlash2 text-serving acceptance, route the confirmed `load/token_path.cpp:141-144` `run_head` call through `NativeHead::run` to the Ada DP4A object. Its `T=1` contract is fixed and should be asserted at the wrapper boundary.
6. Test the verifier callsite independently: `WindowRecorder::head` passes its actual `T`, so require DP4A for verifier `T=1..8` and define `T>8` as rejected/deferred or explicitly chunked. Do not let multi-token verification fall through to TMA on SM89.
7. Preferred wide-window options are chunking into DP4A groups of at most eight or a new Ada non-TMA INT8 GEMM; until one passes parity, do not claim >8-token verification support.
8. Keep verifier/head-output memory layout, row scales, output epilogue order and segmented offsets identical to the existing path.

**Acceptance:**
- SM89 compile/link includes the extracted DP4A GEMV object and its required scale/plane helpers, but not the TMA-only GEMM instructions from `i8_gemm.cu`.
- Tests exercise the ordinary serving caller in `load/token_path.cpp:141-144` (through `NativeHead::run`, fixed T=1), and independently exercise the verifier's actual-T `WindowRecorder::head()` call.
- A test executable linked to the Ada GEMV target validates T=1,2,3,4,5,8 against a reference. The T=9 case asserts explicit reject/chunk behavior and proves no Blackwell TMA code is called.
- Verifier T=1,2,5,8 and exact A3B `head_i8` dimensions have output parity.
- The T=8/T=9 boundary is explicit: T=9 either selects a verified chunked Ada fallback or is rejected as an unsupported verifier window; it never enters the Blackwell TMA kernel.
- SM120/SM121 continues to execute the existing TMA GEMM path and its current epilogue/split-K tests.
- The first end-to-end A3B text run reaches a token using the Ada head path and records the dispatch decision.
### PH1-14 — GDN prompt CTA-local mbarrier initialization and BF16 path

**Priority:** P0 / mandatory for A3B prompt inference  
**Primary files:**
- `src/kernels/cuda/gdn_prompt.cu`
- `include/basalt/kernels/gdn_prompt.hpp`
- `src/models/qwen4exp/prefill/gdn.cpp`
- `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu`
- shared `kernels` build target in root CMake

**Source facts:**
- `gdn_chunk_kernel` initializes `sm.full[]` and `sm.empty[]` with `mbarrier.init.shared::cta.b64`, all located in the CTA's own dynamic shared memory.
- Every producer/consumer warp participating in those barriers belongs to the same CTA. The kernel follows initialization with `__syncthreads()`.
- After the CTA sync, the current source unconditionally emits `fence.mbarrier_init.release.cluster`.
- PTX ISA target notes state cluster scope and release/acquire fence semantics require SM90. The PTX mbarrier section states that `mbarrier.init.shared::cta` itself requires SM80+, and demonstrates initialization followed by `bar.sync` for CTA-local use.
- The actual A3B prompt caller `Prefill::Run::Chunk::gdn` uses BF16 projections and calls `gdn_recurrence_bf16`, which reaches the same `gdn_chunk_kernel` through `recurrence_impl`.
- Existing `gdn_chunk_parity.cu` calls the FP32 `gdn_recurrence` overload in its main and split checks. It does not currently provide a direct A3B BF16-path parity test.

**Implementation intent:**
1. Keep the mbarriers CTA-local. Do not widen their address scope or introduce cluster semantics.
2. Remove the unconditional cluster-scope mbarrier initialization fence from the SM89 object; preserve the following CTA barrier and prove its happens-before relationship to every consumer.
3. If a shared helper needs a fence for another architecture/path, make scope selection compile-time and architecture-correct rather than emitting cluster scope for SM89.
4. Keep the existing cp.async producer arrival / consumer empty barrier phase counts and ordering unchanged.
5. Add a BF16 variant to the parity test that calls the actual production `gdn_recurrence_bf16` entrypoint with BF16 QKV/Z inputs, A3B state shape, and the 48-value-head geometry used by the pack.
6. Compare BF16 output rows, recurrent FP32 state, convolution history, normalization and optional Q8_1 output against an independent reference and current Blackwell behavior.
7. Include full 16-token chunks, partial chunks, split calls whose second chunk begins off the 16-token grid, and session state continuation/reset.

**Acceptance:**
- SM89 code generation contains no `fence.mbarrier_init.release.cluster` in `gdn_prompt.cu`; CTA-local `mbarrier.init.shared::cta` and barrier ordering remain valid.
- Actual `gdn_recurrence_bf16` A3B path compiles and runs on RTX 4090.
- BF16 output, recurrent state and conv history pass defined numeric tolerances against reference.
- Full/partial chunk and two-call split tests pass; Compute Sanitizer synccheck/racecheck are clean.
- SM120/SM121 path retains its existing fence/synchronization behavior unless an independently justified common-code change is proven safe.

**Architecture evidence:** [NVIDIA PTX ISA — mbarrier.init](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-init) describes CTA-local initialization with a CTA barrier; [PTX ISA 9.0 fence target requirements](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.0.pdf) records that cluster scope and acquire/release fence qualifiers require SM90 or newer.


### PH1-15 — QSA prompt-union attention parity and capacity fallback

**Priority:** P0 / mandatory A3B prompt attention acceptance  
**Primary files:**
- `src/models/qwen4exp/prefill/qsa.cpp`
- `src/models/qwen4exp/kernels/qsa_prompt_union.cu`
- `src/models/qwen4exp/kernels/qsa_prompt_attn.cu`
- `tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp`
- QSA prompt union test target in root CMake

**Source facts:**
- The A3B caller has 16 query heads and enters the block-union prompt path before the per-query batch/decode fallback when the KV format/rotation conditions permit it.
- `qsa_prompt_union.cu` stages keys/values with `cp.async` and computes attention using ordinary FP16 `mma.sync.m16n8k16`. The inspected union TU contains no TMA or thread-block cluster instruction.
- The kernel groups eight adjacent queries in a CTA, builds a deterministic ascending union of selected blocks, and uses a bounded union cap. An oversized union is represented as a split-D tile so the work can be handled per query rather than scanning a mostly masked oversized union.
- `qsa_prompt_attn_parity.cpp` currently compares the batch prompt attention path with decode-batch and an FP64 host reference. That does not directly test `qsa_prompt_attn_union` or its split-D / resource-refusal branches.
- The QSA top-k cluster implementation is compile-time guarded for SM90+; older architecture builds use the ordinary CTA register/wide fallback. Keep that selector decision separate from the prompt-union kernel.

**Implementation intent:**
1. Preserve the deterministic block-union membership bitmap, ascending block order, query-to-tile association and split-D fallback semantics.
2. Confirm the A3B standard FP16/INT8 KV pool formats select the correct union or non-union path; do not infer from synthetic format coverage.
3. Add direct tests for `qsa_prompt_attn_union` and BF16 variant where the A3B call can select it.
4. Force an ordinary union below the cap, an oversized union that selects split-D, and a resource/opt-in refusal that causes the caller's per-query fallback.
5. Exercise the real `prefill/qsa.cpp` dispatch so the test validates the same branch ordering and gating as production.
6. Compare against `qsa_prompt_attn_batch` and an FP64 host reference; check selected block IDs, query independence, output error and any INT8 o-projection epilogue image written by the union path.
7. Include both FP16 and INT8 K/V pools, gated/ungated variants, query counts around the 8-query tile boundary, and partial final tiles.

**Acceptance:**
- Exact A3B geometry runs the union path on SM89 when eligible.
- Oversized union and forced resource refusal correctly fall back to split-D or per-query attention without changing selected block IDs.
- Output parity and row-wise INT8 epilogue parity pass against references.
- The SM89 code object contains no cluster/TMA instruction from the union path; its async staging is CTA-local `cp.async`.
- Blackwell and existing per-query QSA paths retain their current dispatch behavior.


### PH1-16 — Isolate unguarded SM90 Cluster/DSM kernel definitions

**Priority:** P0 / blocking for the SM89 primary build  
**Primary files:**
- `src/kernels/cuda/dense_ops.cu`
- `src/models/qwen4exp/kernels/hc8_gr.cu`
- `src/models/qwen4exp/kernels/hc_fused.cu`
- `src/models/qwen4exp/kernels/hc_fused_a3b.cu`
- `src/kernels/cuda/fp8_gemm.cu` (`fp8_tma` A-variant)
- `src/prefill/i8_gemm.cu` (`prefill_i8` A-variant)
- root `CMakeLists.txt` and the relevant kernel target properties
- callers of `gdn_gating_proj()` and HC8 fallback dispatch

**Source facts:**
- The shared `kernels` target contains `dense_ops.cu` and inherits the selected primary `CMAKE_CUDA_ARCHITECTURES`.
- `dense_ops.cu:402` declares `gdn_gating_proj_kernel` with `__cluster_dims__(1,1,GP_S)`, where `GP_S=8`; its body constructs a `cooperative_groups::cluster_group`, calls `cluster.sync()`, maps distributed shared memory with `map_shared_rank`, and synchronizes the cluster again. No SM90 compile guard was found around this kernel definition.
- The kernel has exported `gdn_gating_proj()` wrappers at `dense_ops.cu:1050-1073`; those construct a grid with `grid.z=GP_S`. The traced A3B prefill and decode GDN callers do not use this function, but other model/runtime callers have not been exhaustively mapped.
- Qwen4Exp's `model_qwen4exp_kernels` target inherits the primary architecture and contains `hc8_gr.cu`.
- `hc8_gr.cu:195` declares `hc8_down_kernel` with `__cluster_dims__(MAX_HC,1,1)`; its body uses `cg::this_cluster`, `cl.sync()` and `cl.map_shared_rank`. No SM90 compile guard was found around this kernel definition.
- The standard A3B pack takes the HC FP8 route first, but the HC8 kernel remains part of the compiled Qwen4Exp translation unit. Runtime non-selection does not remove its compile-time architecture dependency.
- `hc_fused.cu:218-260,1171-1194,1357-1364,1903-1911,2123-2153` contains `mbarrier.init`, the unguarded `fence.mbarrier_init.release.cluster`, TMA bulk/tensor-map primitives and instantiated fused/wide kernels. The device definitions do not show an SM90+ preprocessor guard in the inspected source.
- `hc_fused_a3b.cu:1-7` defines the A3B dimensions (2048 / 256) and textually includes the same `hc_fused.cu`, producing an A3B-width instantiation of that TMA device implementation.
- `qwen4exp.cmake:4-62` places `hc_fused.cu`, `hc_fused_a3b.cu` and `hc8_gr.cu` in `model_qwen4exp_kernels`; this target inherits the primary architecture. The only explicitly A-variant Qwen4Exp target in this module is the separate `model_qwen4exp_hc_fp8_mix` library at lines 64-67.
- `hc_fused.cu:1663-1710` has a host-side `dev_info().ok` predicate requiring `major == 12`. This prevents runtime selection on SM89 but does not exclude its device asm/kernel definitions from the SM89 compilation pass.
- NVIDIA CUDA Programming Guide defines compile-time `__cluster_dims__` for compute capability 9.0 and higher. The relevant cluster/DSM/TMA device facilities are not an SM89 execution path.

**Implementation intent:**
1. Treat source compilation eligibility and runtime dispatch eligibility as separate gates. An unused cluster-only kernel can still prevent the full SM89 object from compiling.
2. Guard or move `gdn_gating_proj_kernel` and its device-only cluster body so the SM89 object does not contain the cluster attribute or DSM instructions. Keep the Blackwell implementation and its wrapper available in the Blackwell build.
3. Locate every `gdn_gating_proj()` caller across model and test targets. If any SM89-required caller exists, provide a CTA-local or multi-kernel alternative; otherwise return a clear unsupported result on SM89 and keep the operation outside the A3B acceptance path.
4. Guard or split `hc8_down_kernel` so the SM89 Qwen4Exp object does not instantiate the cluster/DSM body. Do not make the standard A3B HC FP8 route depend on HC8.
5. Guard or move the TMA/cluster-fence device implementation in both `hc_fused.cu` and `hc_fused_a3b.cu` out of the SM89 object. Preserve the host API so the existing runtime predicate can reject fused HC cleanly on Ada while Blackwell keeps its current implementation.
6. Keep the HC8 and fused-HC runtime selectors capability-aware. On SM89, each must either select a real Ada-safe implementation or return a deterministic unsupported/fallback result; neither may call the Blackwell cluster/TMA kernel.
7. Audit all other tracked production CUDA TUs for unguarded `__cluster_dims__`, `cooperative_groups::this_cluster`, `cluster.sync`, `map_shared_rank`, `barrier.cluster`, TMA bulk/tensor-map instructions and cluster-scope mbarrier fences. Record each occurrence as guarded, architecture-specific target, unused/optional or unresolved.
8. Keep the TMA-heavy `fp8_tma` and `prefill_i8` libraries as Blackwell A-variant targets. Supply separate Ada targets for the HC FP8 down and prompt dense INT8 operations; do not assign these TMA translation units to SM89 merely because they also contain limited per-tensor or DP4A branches.
9. Preserve target ownership and Blackwell code generation. Do not globally disable these kernels or weaken Blackwell paths to make the Ada build pass.

**Acceptance:**
- Every primary SM89 production CUDA TU compiles without unguarded cluster/DSM or TMA-only device instructions in its SM89 device object, including `hc_fused.cu` and its A3B include variant.
- Existing guard inventory is preserved: Dense TC, decode MoE TMA, mid-chain TMA, GDN recurrence clusters, sampler clusters and QSA top-k clusters stay behind their current architecture checks.
- Build/compile-command inventory explicitly shows the Blackwell cluster implementations remain compiled for their supported targets.
- All callers of `gdn_gating_proj()` are classified, and any SM89-required call has a validated fallback.
- Standard A3B HC FP8 execution cannot fall through to HC8 cluster code on SM89.
- SM89 compilation excludes the TMA/cluster-fence device code in both fused HC width variants; Blackwell fused implementations remain available.
- Existing `fp8_tma` and `prefill_i8` TMA objects remain Blackwell-specialized; Ada-only targets provide the replacement per-tensor FP8 and INT8 paths without TMA.
- A source-level audit table covers all production `__cluster_dims__`/DSM occurrences in the repository baseline.
- Blackwell SM120/SM121 behavior and performance path remain intact.

**Architecture reference:** [NVIDIA CUDA Programming Guide — Thread Block Clusters](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#thread-block-cluster) states compile-time cluster dimensions are a compute capability 9.0+ facility; [Compute Capability Feature Support](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) lists Thread Block Clusters and Distributed Shared Memory beginning at CC 9.0.


### PH1-17 — A3B expert profile, cache budget and memory-tier acceptance

**Priority:** P0 / required before the one-GPU serving milestone  
**Primary files:**
- src/models/qwen4exp/cli/options.cpp
- src/models/qwen4exp/load/qfn_run.cpp
- src/models/qwen4exp/load/cache_size.cpp
- src/models/qwen4exp/load/resident_plan.cpp
- src/models/qwen4exp/load/weights.cpp
- src/models/qwen4exp/kernels/ngram.cpp
- include/basalt/models/qwen4exp/kernels/ngram.hpp
- data/profiles/qwen4exp-40x256.prof
- tools/package_release.py

**Source facts:**
- `profile_key()` derives the key from GGUF metadata (`src/models/qwen4exp/cli/options.cpp:16-29`); A3B metadata resolves to profile key qwen4exp-40x256; the matching profile exists in data/profiles, and the release packager includes the full tree.
- Server mode refuses to start without an expert profile. The default path resolves the profile under the install root; --expert-profile can override it.
- The automatic GPU expert cache uses measured free VRAM less the multi-component reserve, divides by the profile-aligned expert slot stride and caps the slot count by the loaded profile's ranked-pair count (`cache_size.cpp:86-205`).
- The resident RAM planner uses container-aware available/pinnable memory, requested headroom and pin tracking, and includes the expert complement, swap spares, file cache, CPU topology and cgroup quota (`resident_plan.cpp:216-290`).
- A3B IQ4_NL PLE rows are 72 bytes at width 128 (`ngram.cpp:250-337`). The actual A3B loader in `load/vision.cpp:37-58` maps `--ple-io`, `ple_row_cache` and `ple_inflight` into `PleIoOptions` and calls `PleTable::open`; it sets 40 ms / 60 s SSD keepalive only for Direct mode and locks the full table in RAM mode (`vision.cpp:42-82`).
- QSA KV 1M fully resident FP16 K/V alone is 20 GiB; INT8 K/V alone is 10.3125 GiB across 10 A3B QSA layers. This excludes indexer and runtime state.

**Implementation / integration intent:**
1. Keep data/profiles/qwen4exp-40x256.prof in the release archive. Add a package-level test that checks this path and the profile's A3B geometry.
2. Verify profile_key() from the actual A3B pack metadata returns qwen4exp-40x256; verify qfn_run resolves the packaged profile without an explicit user-supplied path.
3. Keep the existing automatic expert cache policy initially. Do not replace it with an invented 24 GB fixed quota. Add startup telemetry for every source formula input and computed slot count.
4. Verify the expert slot stride used by the profile, cache-size numerator and ExpertCache allocation are identical, including 256-byte padding.
5. Verify resident_plan uses container-aware available_memory / pinnable_memory, respects resident_headroom, ram_reserve and pin-tracking cost, and accounts for all nonresident expert bytes.
6. Record the Direct PLE reader's actual A3B row count and cache capacity from the production call in `load/vision.cpp`; confirm its log and row-reader telemetry agree with the selected `PleIoOptions`. Compare Direct vs RAM in independent runs; do not hold both table modes in a single measurement.
7. Add an A3B KV configuration report for context 8K/32K/128K/262K/1M and FP16/INT8, clearly separating K/V payload floor from indexer/state/scratch/session allocations.
8. Keep the first acceptance at one slot and conservative context. Add long context only after pinned RAM, VRAM, PCIe and PLE costs are measured.

**Acceptance:**
- Release archive contains data/profiles/qwen4exp-40x256.prof and startup resolves it for the standard A3B pack.
- Profile shape validates against 40 layers and 256 experts.
- One-run report reproduces the cache formula from measured free_vram, reserve components and slot stride.
- RAM planner output shows available/pinnable RAM and protected headroom; it does not treat the full 96 GB physical total as free.
- Direct PLE reports 72-byte IQ4_NL rows, 1M-row cache configuration, 256 max inflight and actual row-cache occupancy; RAM PLE reports full table committed/locked bytes and verifies pio.lock/locked state.
- FP16 and INT8 KV reports match the source formulas and add indexer/state/session bytes separately.
- No “fits on 24 GB” or “fits in 96 GB” claim is made without an actual end-to-end allocation and serving run.


### PH1-18 — A3B prompt dense INT8 Ada GEMM and dispatch

**Priority:** P0 / mandatory for the standard A3B pack  
**Primary files:**
- `docs/model-file/qwen4-35b-a3b.md` (pack contract)
- `src/models/qwen4exp/load/qfn_run.cpp`
- `src/models/qwen4exp/prefill/projection.cpp`
- `src/models/qwen4exp/prefill/shared_expert.cpp`
- `src/models/qwen4exp/prefill/gemm.cu`
- `src/prefill/i8_gemm.cu`
- `include/basalt/prefill/i8_gemm.hpp`
- root `CMakeLists.txt` (`prefill_i8` target) and `src/models/qwen4exp/qwen4exp.cmake`

**Source facts:**
- The standard A3B pack's `dense_i8` section is the only copy of every dense layer projection, including attention, GDN, QSA and shared expert. It stores INT8 codes plus one FP32 scale per output row; prompt and decode both read it.
- `qfn_run.cpp` sees `attn_output.weight` and `ssm_out.weight` in the standard `dense_i8` section and sets `native_dense=false`.
- Prompt `dense_proj()` calls `Gemm::i8_multi()`; that quantizes activations into the INT8 plane and invokes `prefill::i8::gemm_segmented()`. Shared-expert prefill uses the same path for gate/up and down.
- `gemm_segmented()` sends T<=8 to `gemv_segmented()` / `gemv_kernel<T>` using `__dp4a`; T>8 selects the tiled TMA INT8 GEMM.
- Both code paths are in `src/prefill/i8_gemm.cu`. The TMA half uses tensor maps, TMA copies, mbarriers and a cluster-scope fence. The whole `prefill_i8` target is built for the Blackwell A-variant, so the short-window DP4A code is not currently supplied as an SM89 object.
- Decode Dense-SK is not a prompt replacement: it consumes Q8_1, has K=2048/4096 eligibility, and does not preserve the prompt INT8 plane/epilogue contract. Shared-expert down can have K=512.

**Implementation intent:**
1. Preserve the standard `dense_i8` pack bytes, activation quantization, per-token activation scale, per-row weight scale and output epilogue semantics.
2. Consume the shared Ada DP4A GEMV library produced by PH1-13; extend its segmented API for the prompt's multi-output/epilogue contract without duplicating the underlying kernel symbols.
3. Provide a correctness-first long-prompt route by chunking into <=8-token DP4A windows, or add an Ada tiled INT8 Tensor Core implementation using standard `mma.sync.aligned.m16n8k32...s8` and CTA-local `cp.async`. The latter is the expected throughput path; measure before choosing the default.
4. Preserve multi-segment outputs, split-K exact INT32 accumulation, row mapping where used, and Store/Add/StoreBF16 epilogues.
5. Enumerate exact A3B projection K/output shapes, including shared-expert down K=512. Do not force every projection through Dense-SK.
6. Keep the existing Blackwell `prefill_i8` TMA/GEMM object unchanged; SM89 links only the Ada prompt object.

**Acceptance:**
- Every standard A3B prompt dense projection is served by an SM89-built object, including shared expert.
- T=1,8,9 and larger prompt chunks run without TMA; T>8 chunks safely or uses the Ada INT8-MMA schedule.
- The selected Ada object has no tensor-map/TMA/cluster-fence code.
- Activation and row scales, split-K accumulation, segments and epilogues match the reference within documented tolerance.
- Tests cover K=512, 2048 and 4096 and actual A3B output-row shapes; include single/multiple output projections.
- Performance reports separate chunked DP4A fallback from tiled Ada INT8-MMA; no unmeasured speed threshold.
- Blackwell retains current TMA behavior.

### PH1-10 — One-GPU text serving integration

**Priority:** P0  
**Primary files:**
- Qwen4Exp startup/serve path: `src/models/qwen4exp/load/qfn_run.cpp`, `load/resident_plan.cpp`, `decode/expert_dispatch.cpp`
- CLI/GPU selection paths from PH1-01/02
- Existing server and Qwen4Exp test fixtures

**Configuration:**
- One visible RTX 4090 as primary device 0.
- One serving slot.
- Standard Qwen4-35B-A3B NVFP4 pack.
- Text only; MTP/DFlash2 disabled; no peer GPU.
- FP16 KV correctness baseline, then INT8.
- Bounded VRAM expert cache; CPU fallback measured, not hidden.
- Conservative context initially; extend only after memory measurements.

**Acceptance:**
- Startup identifies the actual SM89 primary card and selected capability profile.
- Prompt load, prefill, first token, ordinary decode, multi-token verify, commit, continuation and reset succeed.
- No unsupported TMA/cluster/block-scaled FP8/FP4 instruction is selected.
- GPU/CPU expert tier behavior is visible in logs/telemetry.

### PH1-11 — Correctness, sanitizer, quality and performance gate

**Priority:** P0  
**Primary evidence:** [P0-10 validation baseline](phase0/P0-10_VALIDATION_BASELINE.md).

**Required test groups:**
1. Build/architecture manifest and compiled-code audit.
2. CPU unit tests for loaders, format metadata, dispatch policy and residency planner.
3. Kernel parity for decode Dense-SK, prompt dense INT8 GEMV/INT8-MMA, HC FP8 prompt down/up/read and decode mix, GDN split, NVFP4 MMQ/grouped decode, QSA and KV.
4. Compute Sanitizer memcheck/racecheck/synccheck/initcheck for changed mandatory kernels, where applicable.
5. Full A3B text quality tests: fixed prompt tokens, tokenizer/chat template, greedy output, logits/KLD and PPL/top-1 where current harness supports it.
6. One-slot serving lifecycle and memory pressure tests.
7. Existing SM120 and SM121 build/test/regression gates.

**Report at minimum:** exact commit, GPU, compute capability, driver, CUDA toolkit/compiler, build command, test target and counts, pack hash, prompt fixture hash, numeric errors, output quality, prefill throughput, first-token latency, steady decode throughput, p50/p95, VRAM/RAM, expert residency, CPU-served rows and transfer volume.

Do not set an arbitrary speed threshold before an RTX 4090 baseline exists. Correctness and no unsupported instruction are pass/fail; performance is reported first, then optimization gates can be set.

### PH1-12 — Secondary model and optional features

**Priority:** P1 / after A3B first acceptance

1. Validate Qwen3.8-Flash-Next independently as `qwen4exp/kFlash`, including its different geometry, HC/QSA behavior and pack. A3B success does not close Flash-Next.
2. Add MTP and DFlash2 speculative execution only after plain decode is correct.
3. Add vision/video support as a separate modality track.
4. Extend context to 262K and then 1M only after measured KV, PLE, memory and latency budgets.
5. Reconsider a dedicated Ada NVFP4 or FP8 optimization only when the established MMQ/DP4A/per-tensor FP8 baseline identifies a measured bottleneck.

---

## 4. A3B source-to-task implementation map

| Source symbol / behavior | Owning task | Required SM89 disposition |
|---|---|---|
| `target_arch.cmake` primary allowlist / `BASALT_CUDA_ARCH_A` | PH1-01 | Add primary SM89 without turning 89 into an A-variant |
| `gpu_main_supported` / `gpu_peer_supported` | PH1-02 | Primary Ada check independent of peer support |
| `dense_i8.cpp::DenseI8::place` | PH1-03/09 | Retain kNativeI8Row and row-scale semantics |
| `dense_tc()` / `dense_tc_pair()` → `dense_sk()` | PH1-03 | Use Dense-SK only when exact A3B predicates pass; no SM90 fallback |
| `mma_fp8_e4m3()` decode helper | PH1-04 | Add standard per-tensor E4M3 MMA for SM89 |
| `prefill_a3b::hc_read_f8` / `gr_up_mix_f8` | PH1-04 | Preserve ordinary CTA/per-tensor candidates; validate on SM89 |
| `prefill/layer.cpp::fp8_a8_gemm_f32` | PH1-04 | Replace down-product TMA/block-scaled helper with non-TMA per-tensor E4M3 GEMM |
| `hc_fp8_mix_read(T=1)` | PH1-04 | Run non-TMA Ada implementation, preserve scale order |
| `gdn_recurrence_bf16()` / `gdn_chunk_kernel` | PH1-14 | Replace mandatory SM90-only mbarrier-init fence with a validated CTA-local sequence; add BF16 parity |
| `dec_gdn_rec()` / `dec_gdn_rec_seg()` | PH1-05 | Dispatch to split kernels on SM89 |
| `dec_gdn_rec_split()` / `dec_gdn_rec_seg_split()` | PH1-05 | Preserve state/norm/event flow across every caller branch |
| `experts.hpp::fp4_l` | PH1-06 | Force false on SM89; use NVFP4 MMQ |
| `prefill/projection.cpp::dense_proj` → `Gemm::i8_multi` → `gemm_segmented` | PH1-18 | Replace Blackwell TMA prompt INT8 GEMM with an Ada DP4A/INT8-MMA object |
| `mmq::Context::run` NVFP4 | PH1-06 | Confirm SM89 object and path selection |
| `DecMoe::vram=-1` / `native_expert_grouped` | PH1-07 | Keep A3B 2048×512 generic route; inspect alternate writers |
| `Fmt<40>::vec_dot_nvfp4_q8_1` | PH1-07 | Verify DP4A code and scale tail on SM89 |
| `qsa_qproj_half` with `N==2560` | PH1-08/12 | Not selected by A3B (N=2048); separate kFlash gate |
| `qsa_prompt_attn_union` | PH1-15 | A3B prompt caller tries this before per-query fallback; standard FP16 MMA + cp.async | Add dedicated A3B union/split-D parity; current batch-attention parity does not cover this entrypoint |
| `PleTable::gather_rows` / `Prefill::Run::ple_land` | PH1-09 | Direct SSD/RAM row gather to host FP32 staging then async H2D ping-pong upload | Verify A3B active row width, Direct/RAM equality, event ordering and memory/I/O telemetry |
| `NativeEmbed::load` / `iq_embed_rows` | PH1-09 | Q8_0 mapped-host alias + hot VRAM rows; ordinary per-token row dequant | Test host registration, row identity and full-VRAM fallback |
| `src/prefill/i8_gemm.cu::gemv_segmented` / `gemv_kernel<T>` | PH1-13/18 | Head and prompt DP4A implementation co-located with TMA GEMM in an A-variant-only TU | Extract to an Ada target and give it an Ada-linked T<=8 parity test |
| `load/token_path.cpp::run_head` → `NativeHead::run` → `w8a8_head` (fixed T=1) | PH1-13 | Confirmed ordinary generation path; wrapper quantizes one row and uses DP4A candidate | Link Ada DP4A object and test actual ordinary single-token output |
| `Verifier::WindowRecorder::head` → `w8a8_head` (actual T) | PH1-13 | Multi-token verifier passes its actual T; DP4A through T=8, T>8 current TMA GEMM | Test verifier T=1,2,5,8; reject or chunk T>8 on SM89; retain Blackwell TMA GEMM |
| `qsa_block_topk_cluster` | PH1-08 | Runtime major/PTX/binary gate rejects SM89; ordinary CTA top-k fallback must preserve block IDs/order |
| `kv_append_step` / `kv_append_q8_step` and `kv_gather_step` / `kv_gather_q8_step` | PH1-08 | Ordinary page append/gather; Q8 path stores 64-value FP16 scales and gathers to FP16 scratch |
| `kv_stream_resolve` / `copy_kernel` | PH1-08/10 | Explicit mode-1 pinned-host streaming; validate slot selection, 16-byte uint4 copies and miss counters on SM89 |
| `gdn_gating_proj_kernel` in shared `dense_ops.cu` | PH1-16 | Unconditional `__cluster_dims__(1,1,8)` + DSM; no A3B caller located, but the shared-TU SM89 compilation boundary must be guarded and all other callers classified |
| `hc8_down_kernel` in `hc8_gr.cu` | PH1-16 | Unconditional `__cluster_dims__(MAX_HC,1,1)` + DSM; guard from SM89 object and never use as standard A3B HC fallback |
| `hc_fp8_read/place` / `DenseI8::place` | PH1-09 | Retain standard pack sections |
| expert dispatch / residency plan | PH1-07/10/17 | Correct tier movement and explicit accounting; capture cache/resident planner formulas and host headroom |
| profile_key / qwen4exp-40x256.prof / package_release.py | PH1-17 | Standard A3B server profile is present and release package includes it; serve startup fails without a resolvable profile |
| PleTable::open / PleReader / ple_row_cache | PH1-17 | 128-wide A3B IQ4_NL row is 72 bytes; 1M-row Direct cache has 72 MiB nominal payload, separate from full-table RAM mode |
| qsa_kv_bytes_per_cell / QsaState | PH1-17 | Report K/V payload floor separately from indexer and session state |
| hosted CI / release CMake matrix | PH1-01/11 | Add build lane and separate physical SM89 device gate |

---

## 5. Implementation gate ordering

A task can be marked complete only if both its code review and its acceptance evidence pass. The implementation sequence is:

1. PH1-01: build-target topology.
2. PH1-02: capability contract and dispatch tests.
3. PH1-03/04/05/18: decode Dense-SK, prompt/decode HC FP8, GDN and prompt dense INT8 Ada paths.
4. PH1-06/07: NVFP4 prefill/decode.
5. PH1-08/09: QSA/KV, PLE/embedding and pack loaders.
6. PH1-13: A3B W8A8 head DP4A split and verifier-window policy.
7. PH1-14: GDN prompt barrier and BF16 path.
8. PH1-15: QSA prompt-union correctness and fallback coverage.
9. PH1-16: isolate the unguarded Cluster/DSM/TMA device definitions before the SM89 build.
10. PH1-17: verify A3B profile, expert-cache sizing, RAM headroom, PLE and KV capacity inputs.
11. PH1-10: end-to-end A3B text serving.
12. PH1-11: correctness, sanitizer, quality, memory/performance and Blackwell regression.
13. PH1-12: Flash-Next and optional capabilities.

If a mandatory subsystem cannot be completed, stop model-level claims at that boundary and document the explicit limitation. Do not compensate by silently routing all work to CPU or weakening model format requirements.

## 6. Evidence references

### Repository evidence at the pinned source baseline

- Build and architecture policy: `CMakeLists.txt`, `cmake/target_arch.cmake`, `src/models/qwen4exp/qwen4exp.cmake`, P0-02 reports.
- Model call graph: P0-03 Qwen4Exp call graph and source inventory.
- NVFP4 format/dispatch: `src/models/qwen4exp/prefill/experts.hpp`, `expert_mmq.cpp`, `src/prefill/mmq/mmq.cuh`, `src/prefill/moe_fp4.cu`, `src/models/qwen4exp/kernels/dec_moe.cuh`, `src/kernels/cuda/iq_kernels.cu`.
- Dense rows: `src/models/qwen4exp/load/dense_i8.cpp`, `dense_tc.cu`, `dense_sk.cu`.
- HC FP8: `src/core/model_file.cpp`, `src/models/qwen4exp/load/weights.cpp`, `include/basalt/kernels/fp8_tma/common.cuh`, `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp`.
- GDN prompt: `src/kernels/cuda/gdn_prompt.cu`, `src/models/qwen4exp/prefill/gdn.cpp`, `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu`.
- GDN decode: `src/kernels/cuda/gdn_window.cu`, `src/models/qwen4exp/decode/verify/record_gdn.cpp`.
- QSA/KV: `src/models/qwen4exp/decode/verify/record_qsa.cpp`, QSA/KV kernel inventory in P0-03.

### NVIDIA architecture / instruction references

- [NVIDIA Transformer Engine datatype and hardware support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html): compute capability 8.9 supports FP8 per-tensor but not FP8 block scaling, MXFP8 or NVFP4 native recipe.
- [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/): ordinary E4M3/E5M2 `mma.sync` alternate input types require SM89; block-scale qualifiers require the Blackwell architecture-specific path.
- [NVIDIA CUDA compute capability guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html): SM89 has 99 KiB maximum opt-in shared memory per block and does not provide TMA/cluster/DSM capability.

These NVIDIA library support matrices describe native acceleration formats, not the only way to execute a quantized file format. Basalt's NVFP4-on-SM89 design deliberately uses software dequantization/integer dot paths rather than assuming Ada has native NVFP4 Tensor Core support.

---

## 7. Change-control boundary

This is a planning document only. No source code, CMake, build workflow, converter, model, runtime option or CI file was changed by writing it. No configure, build, test, benchmark, sanitizer or inference command was run. Phase 1 begins only after Phase 0 exit review and the repository owner's explicit authorization.
