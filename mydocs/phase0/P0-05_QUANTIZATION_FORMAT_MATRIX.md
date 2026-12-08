# P0-05 — Quantization and Weight-Format Compatibility

**Status:** IN_PROGRESS — the Qwen4-35B-A3B pack contract and its principal NVFP4 routes are source-confirmed; the complete format-to-launcher matrix still needs call-site closure.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope:** Qwen4-35B-A3B (`qwen4exp`, `kA3b`) first. Flash-Next is a separate follow-up track.

## 1. Decision summary

The first SM89 target must load and execute the **standard Qwen4-35B-A3B Basalt pack**, including its NVFP4 routed experts. Deferring NVFP4 as a stored weight format is not an acceptable first-port shortcut: the published pack and the documented conversion route both use NVFP4 experts.

The correct priority split is:

1. **P0 / first implementation:** preserve NVFP4 checkpoint/pack bytes, expert layout, FP32 scale tails, loader metadata, CPU fallback, and a usable SM89 GPU execution route.
2. **P0 / first implementation:** use the existing NVFP4 MMQ route for prefill on SM89. MMQ keeps expert weights quantized, quantizes activations to Q8_1, and executes integer Tensor Core products.
3. **P0 / first implementation:** ensure the SM89 selector never chooses the direct block-scaled FP4 Tensor Core path.
4. **P0 / first implementation:** audit and validate the distinct decode expert path. The prefill MMQ finding does not, by itself, prove decode compatibility.
5. **P2 / later optimization:** add a native SM89 NVFP4/FP4 compute kernel only if measurements justify it. The Blackwell block-scaled FP4 instruction path is not required for the first correct implementation.

Therefore, **NVFP4 format support is mandatory; Blackwell-native FP4 acceleration is deferred.**

## 2. Qwen4-35B-A3B pack contract

Source: `docs/models/qwen4-35b-a3b.md`, `docs/model-file/qwen4-35b-a3b.md`, and `docs/precision/qwen4-35b-a3b.md` at the inspected baseline.

| Pack section / tensor family | Stored representation | SM89 first-port treatment |
|---|---|---|
| Routed experts, 256 per layer | NVFP4 E2M1 codes, UE4M3 scales per 16 values, plus FP32 scale tail `{s_gate, s_up, s_down, 0}` | Mandatory. Preserve bytes and scale-tail semantics. |
| Dense layer projections (attention, GDN, QSA, shared expert), indexer q/k | INT8 rows with one FP32 scale per row in the published pack | Mandatory. Must select an Ada-compatible INT8 GEMM schedule. |
| Hyper-connection down/up matrices | FP8 E4M3 rows with BF16 scale per row | Mandatory for the selected pack. Verify all non-TMA projection/mix routes. |
| PLE n-gram table | IQ4_NL | Mandatory. The table is read from SSD by default or held in RAM with `--ple-io ram`. |
| Output head | INT8 rows with one FP32 scale per row | Mandatory for the published pack's decode path. |
| Token embedding | Q8_0 | Mandatory. |
| Router, GDN alpha/beta, indexer and PLE key/value | BF16 | Mandatory. |
| MTP drafter | Q8_0/BF16 dense portions and Q2_0 experts | Optional first-port acceleration; plain decode must work without it. |
| DFlash2 drafter | Q8_0 projections and BF16 convolution/selector tensors | Optional first-port acceleration; plain decode must work without it. |
| Vision tower | Included in the pack | Separate multimodal gate, not required for initial text-only acceptance. |
| KV cache | FP16 or INT8 | Initial gate: FP16 baseline and INT8 target; other formats deferred unless required by the Qwen4 A3B pack contract. |

The model page describes 40 layers: 30 GDN and 10 QSA layers with an indexer; hidden size 2,048; 16 attention heads with 2 KV heads of width 256; four HC streams of rank 256; 256 routed experts per layer with top-8 routing plus a shared expert; and PLE on the second layer.

### Important conversion constraint

The documented Qwen4-A3B converter produces NVFP4 experts. The documented alternative pack variants concern dense/head/HC copies (for example Q6_K or Q8_0 when `dense_i8` is omitted); they do not establish a supported alternate expert-weight format. Do not assume that converting A3B experts to Q6_K/Q8_0 is an already available fallback. A new expert conversion format would be a separate feature and validation project.

## 3. NVFP4 path findings

### F05-01 — The published model pack requires NVFP4 expert data

- **Status:** CONFIRMED
- **Sources:** `docs/models/qwen4-35b-a3b.md:15-24`; `docs/model-file/qwen4-35b-a3b.md:14-31,44-52`; `docs/precision/qwen4-35b-a3b.md:14-24`.
- **Observed:** the published Basalt artifact is named `Qwen4-35B-A3B-NVFP4.basalt`; routed experts are NVFP4; each expert stores FP32 scales in a tail after the down matrix.
- **Implication:** NVFP4 byte layout, expert scale tail, and loader support are part of the initial acceptance contract.

### F05-02 — Prefill MMQ has an NVFP4 integer-Tensor-Core implementation

- **Status:** CONFIRMED at source level; physical SM89 execution is not yet tested.
- **Sources:** `include/basalt/prefill/moe_mmq.hpp:1-20,68-74,101-107`; `src/prefill/mmq/mmq.cuh:350-354`; `src/prefill/mmq/mmq_common.cuh:28-30,212-215`.
- **Observed:** MMQ supports `GGML_TYPE_NVFP4`; NVFP4 tiles are loaded by `ggml_cuda_mmq_load_tiles_nvfp4`; products use `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma`; activations are Q8_1 and products use INT8 Tensor Cores. The common MMQ CUDA header explicitly permits compute capability 8.9 and 12.0 and rejects lower than 8.9.
- **Implication:** the first SM89 prefill route can retain NVFP4 weights and use integer MMQ. This is not the native block-scaled FP4 MMA instruction.

### F05-03 — Current prefill selection can select the Blackwell FP4 route without an architecture check

- **Status:** CONFIRMED gap.
- **Sources:** `src/models/qwen4exp/prefill/experts.hpp:96-107`; `src/models/qwen4exp/prefill/expert_mmq.cpp:16-20,38-50,56-63`; `src/prefill/moe_fp4.cu:53-61`.
- **Observed:** `fp4_l` becomes true when MMQ is available, the layer is native NVFP4 with a nonzero tail, and token count meets `FP4_MIN_TOKENS`. The predicate does not include a visible compute-capability condition. The selected route quantizes activations to FP4 and calls the direct FP4 path. Its MMA assembly is `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X...`.
- **Implication:** an SM89 capability check must force `fp4_l=false`, leaving `use_mmq=true` and selecting the NVFP4 MMQ path. Do not merely lower `FP4_MIN_TOKENS` or rely on runtime failure inside the kernel.

### F05-04 — Native expert MMQ gathering preserves NVFP4 scale tails

- **Status:** CONFIRMED at source level.
- **Sources:** `include/basalt/prefill/moe_mmq.hpp:68-74,101-107,129-136`; `src/models/qwen4exp/prefill/expert_mmq.cpp:49-63,75-100`.
- **Observed:** `gather_native` copies the optional per-expert FP32 scale tail; MMQ's NVFP4 SwiGLU path applies `s_gate`, `s_up`, and `s_down` with expert-specific row bounds.
- **Implication:** an SM89 fallback must preserve the exact tail values and placement. A conversion to an intermediate format is not required for the existing prefill MMQ contract.

### F05-05 — Qwen4-A3B decode has a generic grouped NVFP4 GPU route

- **Status:** CONFIRMED source-level dispatch and format coverage; SM89 compilation/runtime validation remains pending.
- **Sources:** `src/models/qwen4exp/kernels/dec_moe.cuh:1048-1056`; `src/models/qwen4exp/kernels/dec_moe_host.cuh:18-40,242-282,370-430`; `src/models/qwen4exp/decode/verify/expert_resources.cpp:33-39,68-80,111`; `src/models/qwen4exp/decode/verify/record_layer.cpp:296-307`; `src/models/qwen4exp/decode/verify/record_moe.cpp:47-55,112-132`; `src/models/qwen4exp/decode/verify/expert_plan.hpp:14-26`; `src/kernels/cuda/iq_kernels.cu:623-647,742-760,773-775,1442-1457,1730-1750,3297-3311,3342-3380,3610-3645,3750-3868`.
- **Observed format gate:** `DM_GU_FMTS`, `DM_D_FMTS` and `DM_PAIRS` register NVFP4 type 40, including pair `(40,40)`. `dec_moe_layer_ok` calls `dec_moe_formats_ok`; the local-device width condition is `native_expert_supported`.
- **Observed geometry gate:** `Fmt<40>` has 64-value blocks. `native_expert_supported` checks the format traits, `is_iq`, block divisibility and 256-value alignment. NVFP4 is explicitly included by `is_iq`; A3B dimensions `n_embd=2048`, `n_ff=512` satisfy those divisibility checks.
- **Observed default dispatch:** `DecMoe::vram` is initialized to `-1` in `dm_init`. `record_moe.cpp` calls `dec_moe_vram` only when that field is non-negative. For the `-1` route, the generic `native_expert_grouped` path is used when the fused glue path is not eligible.
- **Why glue is not the A3B default:** `dec_moe_glue_ok` requires `L.n_ff == 640`. A3B uses `n_ff=512`, so the Qwen4-A3B shape does not enter that glue branch.
- **Observed generic GPU arithmetic:** `Fmt<40>` maps to `vec_dot_nvfp4_q8_1`; that routine uses integer code unpacking and `ggml_cuda_dp4a`, then applies the per-block UE4M3 scale. The grouped expert kernels apply the expert FP32 scale tail to gate/up/down outputs. For `n_embd=2048`, the gate/up launcher has an explicit NVFP4 `native_gu_multi_kernel<40, false, 128>` specialization. The down path includes the generic NVFP4 512-wide case.
- **Implication:** the current source describes an A3B decode candidate that keeps NVFP4 weights, uses Q8_1 activations and integer DP4A dot products in the ordinary grouped CUDA kernels, and does not require the direct Blackwell block-scaled FP4 instruction or the `dec_moe_vram` TMA path.
- **Boundary:** this is source-level route confirmation, not proof that the translation unit compiles for SM89 or that RTX 4090 output is correct/performs acceptably. The same TU includes a separate specialized NVFP4 grouped path; verify its compile-time guards and make sure A3B's 2048×512 dispatch does not instantiate or select Blackwell-only bodies.


### F05-06 — CPU native expert execution has NVFP4 kernels

- **Status:** CONFIRMED at source level.
- **Sources:** `src/kernels/cpu/native_expert.cpp:197-200,308-315,465-474,520-525`.
- **Observed:** native expert layout accounts for the NVFP4 scale tail; AVX-512 and AVX2 multi-token gate/up and down kernels are present.
- **Implication:** CPU fallback is a real format-compatible path, subject to runtime CPU-feature detection, model geometry, numerical parity and performance validation. Do not present it as an adequate GPU-performance substitute without measurement.

### F05-07 — Standard A3B HC FP8 storage has a block-scaled instruction dependency

- **Status:** CONFIRMED mandatory SM89 implementation gap.
- **Sources:** `src/models/qwen4exp/kernels/gr.cu:68-91`; `src/models/qwen4exp/kernels/fused_gr.cu:48-78`; `src/models/qwen4exp/kernels/hc_fp8_mix.cu:631-650,852-885,940-978`; `include/basalt/kernels/fp8_tma/common.cuh:117-132`.
- **Observed:** A3B's standard HC FP8 rows are routed through `hc_fp8_mix_read`. The A3B wrapper invokes it with `T=1` for each token; this uses the stream path rather than the wider-window TMA path. The stream path nevertheless executes `mma_fp8_e4m3`, which is encoded as block-scaled MXFP8 (`kind::mxf8f6f4.block_scale`), not Ada's ordinary per-tensor FP8 MMA.
- **Ada instruction candidate:** PTX ISA 9.2 documents the standard no-block-scale form `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`. E4M3 alternate-type MMA requires SM89; `.kind` / `.block_scale` qualifiers require SM120a. Keep FP32 accumulation on the K32 Ada form.
- **Implication:** retain the published HC FP8 row format but add an Ada-compatible compute schedule. Preserve row/segment scales, rounding and accumulation order. A fallback that merely bypasses TMA still reaches the unsupported block-scaled instruction.

### F05-08 — A3B dense INT8 rows map to the existing Dense-SK candidate

- **Status:** CONFIRMED loader/dispatch contract for standard `dense_i8` tensors; physical SM89 validation pending.
- **Sources:** `src/models/qwen4exp/load/dense_i8.hpp:24-37,108-121`; `src/models/qwen4exp/load/dense_i8.cpp:10-54`; `src/models/qwen4exp/load/weights.cpp:149-166`; `src/models/qwen4exp/kernels/dense_tc.cu:1600-1615,1644-1660`; `src/models/qwen4exp/kernels/dense_sk.cu:24-35,403-420`.
- **Observed:** `DenseI8::kAlign=256`; code and scale components are rounded to 256-byte offsets; the loader requires input/output dimensions divisible by 128; the A3B loader allocates the data block and Q8_1 scratch with `cudaMalloc`. Dense-TC wrappers select Dense-SK for `kNativeI8Row` before invoking the Dense-TC path.
- **Implication:** standard A3B 2048-wide INT8 rows satisfy Dense-SK's output-row and alignment contract by construction, subject to the standard window-column bound. Dense-SK uses Q8_1 × INT8 DP4A. The source provides an Ada candidate; validate all A3B projection names and actual SM89 results before closing this item.
- **Test boundary:** `tests/models/qwen4exp/dense_i8_test.cpp` verifies metadata and placement, not runtime kernel selection or GPU numerical parity.

### F05-09 — HC FP8 storage is independent of the MMA schedule

- **Status:** CONFIRMED pack/loader contract.
- **Sources:** `src/core/model_file.cpp:536-568`; `src/models/qwen4exp/load/weights.cpp:105-113`; `src/models/qwen4exp/kernels/gr.cu:68-91`.
- **Observed:** `hc_fp8_read` validates metadata, section offsets, code extents, rows/columns and BF16 scale ranges; the A3B loader places the stored copies.
- **Implication:** keep E4M3 bytes and BF16 row scales. SM89 work changes the compute schedule, not the stored representation.

## 4. Initial format compatibility matrix

| Format | Present in A3B pack | Existing source path | SM89 disposition | First-port requirement |
|---|---:|---|---|---|
| NVFP4 routed experts | Yes | Prefill MMQ; decode grouped native kernels; CPU AVX2/AVX-512 | **Feasible with dispatch work; physical GPU validation pending** | Keep pack bytes; MMQ for prefill; gate direct FP4; validate decode and CPU tier |
| INT8 dense/head rows | Yes | Dense/row-wise and specialized GEMM families | **Hardware arithmetic supported; complete TMA-free schedule not proven** | Trace every A3B call site and provide non-TMA fallback |
| FP8 HC rows | Yes | FP8/HC kernels; selected TMA schedules | **Arithmetic supported; schedule-specific fallback pending** | Keep E4M3 + scale representation; provide non-TMA execution |
| IQ4_NL PLE | Yes | GGUF/MMQ/CPU paths | **Likely feasible** | Verify loader, row-reader, device/host movement and PLE numerical identity |
| Q8_0 embedding | Yes | Existing GGUF/Q8 paths | **Likely feasible** | Verify actual A3B embedding call chain |
| BF16 control/projection tensors | Yes | Existing BF16/FP16 kernels | **Likely feasible at arithmetic level** | Audit cluster/TMA wrappers and fallback |
| Q2_0 MTP experts | Optional drafter | Existing Q2_0/native expert paths | **Defer** | Do not gate plain decode |
| Vision tensors | Included | Separate vision stack | **Unresolved / separate gate** | No text-only claim may imply image/video support |

“Likely feasible” is not an end-to-end model acceptance result. The exact loader, shape, call-site and runtime path still needs to be traced.

## 5. SM89 quantization implementation contract

The first implementation must preserve these invariants:

1. **Weights are not silently requantized.** The standard A3B NVFP4 expert blobs and scale tails remain bit-for-bit identical after loading and movement between VRAM, pinned host memory and CPU pools.
2. **Activation quantization is a path property.** Prefill MMQ's Q8_1 activation path, direct FP4 W4A4 path and decode's native expert path must remain separately named and measured.
3. **No Blackwell instruction reaches SM89.** Capability checks must happen before launching the kernel, including any shape-specific A3B wrapper.
4. **Fallbacks preserve scale semantics.** The three NVFP4 FP32 scale values must be applied once at the correct product stages; no duplicate application or omission.
5. **Format support is end-to-end.** “Loader accepts NVFP4” is not sufficient; prefill, decode, verification, CPU offload and serving must each have a valid execution route.

## 6. Required follow-up before P0-05 can close

- Trace the exact A3B conversion, loader and native-expert layout initialization from checkpoint section to `NativeExpertLayout`.
- Trace all A3B prefill call sites and demonstrate that SM89 selects MMQ regardless of token count.
- Audit all writers of `DecMoe::vram`; prove the A3B default remains `-1` and any alternate non-negative mode is capability-gated.
- Confirm `DM_PAIRS(40,40)` / `native_expert_grouped` A3B 2048×512 instantiations compile for SM89 and use only Ada-available instructions/resources.
- Trace CPU expert fallback invocation and confirm it can consume the same NVFP4 blob/tail.
- Audit dense INT8, HC FP8, head INT8 and PLE IQ4_NL loaders and every A3B call site.
- Add no source changes in this phase; record concrete implementation units in the Phase 1 blueprint.

## 7. Evidence boundary

All source locators in this report refer to `03e897d4d5534075733607eddce2e04832d4c213`. Model documentation and source establish stored formats and candidate paths, not successful SM89 execution. No C/C++/CUDA source, CMake, workflow, model artifact or runtime setting was changed. No configure, build, test, benchmark, sanitizer or inference command was run.
