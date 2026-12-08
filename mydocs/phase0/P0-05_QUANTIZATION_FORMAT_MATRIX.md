# P0-05 — Quantization and Weight-Format Compatibility

**Status:** IN_PROGRESS — the Qwen4-35B-A3B pack contract and its principal NVFP4 routes are source-confirmed; the complete format-to-launcher matrix still needs call-site closure.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope:** Qwen4-35B-A3B (`qwen4exp`, `kA3b`) first. Flash-Next is a separate follow-up track. Detailed implementation units are in [PHASE_1_KERNEL_TASK_BREAKDOWN.md](../PHASE_1_KERNEL_TASK_BREAKDOWN.md), especially PH1-04, PH1-06, PH1-07, PH1-09, PH1-13, PH1-17 and PH1-18.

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

### F05-10 — A3B IQ4_NL PLE uses host row gather before GPU compute

- **Status:** CONFIRMED source route; Ada arithmetic candidate, physical storage/transfer validation pending.
- **Sources:** `src/models/qwen4exp/adapter.cpp:50-53`; `include/basalt/program/options.hpp:61-63`; `src/program/generate/adapter.cpp:423-464`; `src/models/qwen4exp/kernels/ngram.cpp:167-245,343-380`; `src/models/qwen4exp/prefill/ple.cpp:21-37,54-83,120-174`.
- The A3B adapter declares `per_layer_token_embd.weight` as a PLE side table. `--ple-io direct` is the default. Direct mode uses a bounded `PleReader` for source-file row reads; `--ple-io ram` opens a locked RAM copy.
- The A3B prompt caller calculates the 16 n-gram row IDs on the host, gathers/dequantizes them into FP32 host staging, then uploads those selected rows asynchronously. It ping-pongs two buffers, orders copy completion with events, and prefetches the next chunk. It does not load the entire IQ4_NL table into VRAM.
- A3B's active width is 2048, so the PLE row width is based on `n_embd/16=128`; shared comments/constants for the separate 2560-wide Flash-Next shape must not be used as A3B table-size evidence.
- `ple_dev_gather` is a distinct mapped-host RAM alternative; the inspected A3B prompt call path does not establish it as the default route. Keep it separate from the proven host-gather/upload path.
- PLE GPU projection/post-op kernels use ordinary CUDA operations (BF16 MMVF, native Q8_1/MMVQ or Q8_0 S2 GEMV and pointwise post-ops); no Blackwell-only operation was found in the traced route.
- **Required proof:** compare exact A3B IQ4_NL row reads and dequantization across Direct and RAM modes; verify host-to-device buffer event ordering, dual-buffer reuse and PLE state/history parity; report SSD bytes/cache statistics, CPU gather time, H2D bytes/time, RAM and pinned-memory peak.

### F05-11 — Q8_0 token embedding uses mapped-host row reads and ordinary CUDA dequantization

- **Status:** CONFIRMED source route; device mapping and PCIe performance pending.
- **Sources:** `docs/model-file/qwen4-35b-a3b.md:51-52`; `src/models/qwen4exp/decode/native_head.cpp` (`NativeEmbed::load/gather_dev/gather_one`); `src/kernels/cuda/iq_kernels.cu:3572-3586`.
- The model pack stores `token_embd.weight` as Q8_0. The loader attempts pinned/mapped host memory and a device alias, with optional VRAM hot rows. The `iq_embed_rows` kernel dequantizes the requested rows with ordinary CUDA loads; it has no TMA, cluster or Blackwell-only MMA dependency.
- If pinned/mapped allocation fails, the loader can fall back to VRAM for the embedding table. This can materially alter the RTX 4090 memory budget and must be visible in acceptance logs.
- **Required proof:** run exact A3B embedding lookup on SM89 from mapped host and hot-row VRAM paths, exercise allocation failure/fallback handling, verify token-row identity and compare dequantized output against the CPU reference; record page-lock use and PCIe throughput.

### F05-12 — A3B W8A8 output head has a short-window DP4A path and a Blackwell-only wide-window path

- **Status:** CONFIRMED mandatory short-window arithmetic candidate and build/dispatch gap; wide-window SM89 path remains open.
- **Sources:** `src/models/qwen4exp/decode/native_head.cpp` (`NativeHead::load_i8/run`); `src/models/qwen4exp/kernels/dense_w8a8.cu`; `src/prefill/i8_gemm.cu`; `CMakeLists.txt:2519-2523`; `src/models/qwen4exp/qwen4exp.cmake:4-69`; `tests/kernels/i8_gemm_epilogue_test.cpp`.
- `head_i8` is part of the standard A3B pack and remains mandatory. The `NativeHead::run()` wrapper passes fixed `T=1` to W8A8 (`native_head.cpp:187-195`), establishing that wrapper's single-token contract; its actual ordinary serving caller still needs to be located.
- The verifier does not inherit that fixed token count: `Verifier::WindowRecorder::head()` passes the actual window `T` (`record_head.cpp:89-92`), while `Verifier::run_begin` accepts windows up to `solo_max_t()` (`execution.cpp:108-109`). `include/basalt/prefill/i8_gemm.hpp:57-59` defines `kGemvMaxT=8`; multi-token verification is a separate callsite and may cross the T=8 boundary.
- `gemm_segmented()` selects `gemv_segmented()` for `T <= 8`; the GEMV path uses `dp4a`. For `T > 8` the current implementation enters the TMA GEMM kernel.
- The current `prefill_i8` library is explicitly built for `${BASALT_CUDA_ARCH_A}` and linked into Qwen4Exp. Its translation unit also contains `mbarrier`, `fence.mbarrier_init.release.cluster` and TMA operations. Therefore the short-window GEMV source cannot be treated as Ada-ready until it is separated into an SM89-compilable object or the TMA portion is guarded from SM89 code generation.
- The first one-slot, no-MTP/DFlash2 text-serving acceptance must trace the actual ordinary head callsite and route its real T through the Ada DP4A object; `NativeHead::run()` is a fixed-T=1 candidate wrapper, not yet proven to be the active serving callsite. This does not close multi-token verification. Verifier windows `T<=8` are DP4A candidates; `T>8` must be rejected/deferred or receive a chunked-DP4A/non-TMA GEMM fallback before that verifier mode is enabled on SM89.
- **Required proof:** build and link an Ada-only DP4A head object; trace the actual ordinary serving head caller, verify `NativeHead::run()` fixed `T=1` and verifier `T=1,2,5,8` dispatch/parity; assert verifier `T=9` is rejected or chunked and no SM89 caller can enter the TMA GEMM. Keep the 120a/121a TMA path unchanged.

### F05-12 — Standard A3B prompt dense INT8 requires a separate Ada target

- **Status:** CONFIRMED from pack metadata, prompt call graph and build target.
- **Sources:** `docs/model-file/qwen4-35b-a3b.md:1-48`; `src/models/qwen4exp/prefill/projection.cpp:31-63`; `src/models/qwen4exp/prefill/gemm.cu:528-543`; `src/prefill/i8_gemm.cu:108-121,185-197,315-332,651-689`; root `CMakeLists.txt:2518-2523`.
- **Observed:** standard A3B prompt dense projections use an INT8 plane and `Gemm::i8_multi`; T<=8 chooses DP4A GEMV, while T>8 selects TMA GEMM. The entire object belongs to the Blackwell A-variant target.
- **Implication:** add a separately built Ada short-window DP4A implementation and a no-TMA long-prompt strategy. Keep prompt/decode INT8 requirements separate; Dense-SK is not a universal prompt replacement.

### F05-13 — Standard A3B prompt HC FP8 retains read/up candidates but needs an Ada down GEMM

- **Status:** CONFIRMED from the A3B prefill call path.
- **Sources:** `src/models/qwen4exp/prefill/layer.cpp:48-125`; `src/models/qwen4exp/prefill/kernels_body.inc:402-424,1069-1094`; `src/kernels/cuda/fp8_gemm.cu:110-178`; `include/basalt/kernels/fp8_tma/common.cuh:117-132`.
- **Observed:** `hc_read_f8` and `gr_up_mix_f8` use ordinary CTA/per-tensor E4M3 candidates. The down product enters `fp8_a8_gemm_f32` and its A-variant TMA/block-scaled library.
- **Implication:** preserve read/up source candidates; introduce the missing Ada down product independently from the decode `hc_fp8_mix_read` replacement.

### F05-14 — A3B shared-expert decode uses I8Row SwiGLU-down with MMQ fallback

- **Status:** CONFIRMED source-level call path; SM89 execution/quality validation pending.
- **Sources:** `include/basalt/models/qwen4exp/shape.hpp:17-29`; `src/models/qwen4exp/decode/layer.cpp:338-365`; `src/models/qwen4exp/decode/verify/record_layer.cpp:467-489`; `src/models/qwen4exp/kernels/shared_expert.cu:107-149,175-192,278-296`; `src/kernels/cuda/native_mmvq.cu:2943-2945`; `include/basalt/kernels/native_mmvq.hpp`.
- **Observed geometry:** `Shape.ff` is explicitly documented as the routed and shared expert width; `kA3b` fixes `embd=2048` and `ff=512`. The shared-expert down operation is therefore a 512→2048 product.
- **Observed standard-pack contract:** `model.cpp:86-102` excludes projection source tensors replaced by `dense_i8`; `dense_i8.cpp:11-49` loads INT8 codes and FP32 row scales and registers selected projection names as `kNativeI8Row`. This includes shared-expert gate/up/down.
- **Observed decode path:** ordinary single-token `moe_shared()` calls `shared_expert()`; verifier calls `shared_expert_multi()` or `shared_expert_multi_rows()`. For standard `kNativeI8Row` matrices, `shared_expert.cu:142-147,179-185` selects `native_i8row_mmvq_multi()` for gate/up. The I8Row SwiGLU-down predicate is `1<=ncols<=3`, `n_in%512==0`, `n_in<=8192`, and 16-byte weight alignment (`native_mmvq.cu:2943-2945`); A3B K=512 and its 256-byte-aligned dense_i8 row satisfy this fast-path contract for T=1..3. Wider windows quantize the SwiGLU intermediate to Q8_1 and call `native_mmvq()` (`shared_expert.cu:113-114`). This is not Dense-SK and not the optional GGUF legacy-format fallback.
- **Implication:** keep the shared-expert K=512 decode path separate from ordinary Dense-SK. Validate standard-pack kNativeI8Row gate/up, the I8Row SwiGLU-down T<=3 fast path, and Q8_1/native-MMVQ fallback for T>3 on SM89. Do not infer that Dense-SK must support K=512.

## 4. Initial format compatibility matrix

| Format | Present in A3B pack | Existing source path | SM89 disposition | First-port requirement |
|---|---:|---|---|---|
| NVFP4 routed experts | Yes | Prefill MMQ; decode grouped native kernels; CPU AVX2/AVX-512 | **Feasible with dispatch work; physical GPU validation pending** | Keep pack bytes; MMQ for prefill; gate direct FP4; validate decode and CPU tier |
| INT8 dense rows — decode | Yes | Dense-TC → Dense-SK Q8_1/DP4A for eligible attention/GDN/QSA K=2048/4096; shared expert standard pack uses kNativeI8Row gate/up and I8Row SwiGLU-down for T<=3, Q8_1/native-MMVQ fallback for T>3 at K=512 | **Source-confirmed candidate routes**; physical parity pending | Validate Dense-SK gates, I8Row fast-path predicate and wider-window MMQ fallback |
| INT8 dense rows — prompt | Yes | `dense_proj()` → `Gemm::i8_multi()` → `gemm_segmented()`; DP4A at T<=8, TMA GEMM above 8 | **Confirmed SM89 build/dispatch gap** | Extract Ada DP4A and provide a no-TMA long-chunk path; PH1-18 |
| INT8 output head (`head_i8`) | Yes | W8A8: T<=8 DP4A GEMV; T>8 TMA GEMM | **Short-window Ada arithmetic candidate; build split is a blocker** | Build GEMV-only code for SM89; protect TMA GEMM; define T>8 policy |
| FP8 HC rows — prompt/decode | Yes | Prompt: `hc_read_f8` and `gr_up_mix_f8` per-tensor/CTA candidates, but down uses `fp8_a8_gemm_f32` TMA/block-scale. Decode: `hc_fp8_mix_read` block-scaled MXFP8 | **Confirmed prompt down and decode mix gaps; read/up candidates exist** | Keep E4M3 + scale representation; add per-tensor Ada down and decode paths; PH1-04 |
| IQ4_NL PLE | Yes | `PleReader` Direct/RAM table + host `gather_rows` + FP32 staging + async H2D + ordinary PLE GPU ops | **Source-confirmed Ada candidate**; I/O/staging pending | Verify active A3B 128-wide row from metadata, Direct/RAM equality, event order and PLE state parity |
| Q8_0 embedding | Yes | `NativeEmbed` mapped-host table + `iq_embed_rows` ordinary CUDA dequant | **Source-confirmed Ada candidate**; mapping/PCIe pending | Validate pinned host/device alias, hot rows, VRAM fallback and row identity |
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
- Trace all A3B prefill call sites and demonstrate that SM89 selects NVFP4 MMQ regardless of token count; separately ensure all `dense_i8` prompt projections use the PH1-18 Ada path rather than TMA.
- Preserve the prompt HC FP8 `hc_read_f8` / `gr_up_mix_f8` candidates and supply a non-TMA Ada down product; validate prompt HC independently of decode HC.
- Audit all writers of `DecMoe::vram`; prove the A3B default remains `-1` and any alternate non-negative mode is capability-gated.
- Confirm `DM_PAIRS(40,40)` / `native_expert_grouped` A3B 2048×512 instantiations compile for SM89 and use only Ada-available instructions/resources.
- Trace CPU expert fallback invocation and confirm it can consume the same NVFP4 blob/tail.
- Audit dense INT8 and HC FP8 loaders, head_i8 dimensions/row scales, NativeEmbed mapped-host allocation and PLE IQ4_NL row geometry/Direct-RAM call chain.
- Split/guard the `prefill_i8` TMA translation unit so the A3B `head_i8` DP4A GEMV entrypoint can compile/link for SM89; explicitly decide the T>8 verifier-window policy.
- Add no source changes in this phase; record concrete implementation units in the Phase 1 blueprint.

## 7. Evidence boundary

All source locators in this report refer to `03e897d4d5534075733607eddce2e04832d4c213`. Model documentation and source establish stored formats and candidate paths, not successful SM89 execution. No C/C++/CUDA source, CMake, workflow, model artifact or runtime setting was changed. No configure, build, test, benchmark, sanitizer or inference command was run.