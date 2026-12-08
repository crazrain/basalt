# P0-07 — MoE Routing and Expert Execution Map

**Status:** IN_PROGRESS — prefill, decode format tables and CPU expert routes are mapped; tier producer and end-to-end SM89 dispatch need closure.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Priority:** Qwen4-35B-A3B, `qwen4exp`, `kA3b`.

## 1. Qwen4-A3B MoE shape

The model documentation describes 256 routed experts per layer, top-8 selection, plus one shared expert. There are 40 layers; the routed-expert system is therefore part of ordinary model execution, not an optional plug-in.

The model pack stores each routed expert as native NVFP4 data. Each expert blob contains gate/up and down matrices plus a tail of three FP32 scales (`s_gate`, `s_up`, `s_down`, fourth element reserved/zero). Scale tails travel with the expert blob through VRAM/host/CPU tiers.

## 2. Prefill execution map

The Qwen4Exp prefill expert dispatch is centered on:

- `src/models/qwen4exp/prefill/experts.hpp`
- `src/models/qwen4exp/prefill/expert_mmq.cpp`
- `include/basalt/prefill/moe_mmq.hpp`
- `src/prefill/mmq/mmq.cuh`
- `src/prefill/moe_fp4.cu`
- `src/models/qwen4exp/prefill/moe_fused_iq.hpp` and related fused files

Current source behavior:

1. The layer is eligible for MMQ based on the MMQ plan.
2. Native format types and expert layout are read from `ExpertLayout`.
3. Native NVFP4 layers with a tail and enough prompt tokens set `fp4_l`.
4. When `fp4_l` is false, input activations are quantized to Q8_1 and the expert blobs are gathered into MMQ group buffers, retaining the native FP32 scale tail.
5. MMQ executes gate/up and down products; the SwiGLU operation applies the three expert scales.
6. When `fp4_l` is true, activations are converted to FP4 and the direct block-scaled FP4 kernel is selected.

**SM89 requirement:** add a hardware capability term to the FP4 selection contract. For SM89, `fp4_l` must be false for all token counts. The preferred initial route is native NVFP4 blobs through Q8_1/INT8 MMQ. This keeps storage precision and changes the activation/product path; numerical effects must be quantified against the reference.

## 3. Decode/verify expert execution map

Decode is not the same execution path as prompt MMQ.

### 3.1 Format and kernel registration

`src/models/qwen4exp/kernels/dec_moe.cuh` defines:

- `DM_GU_FMTS` and `DM_D_FMTS` format sets.
- `DM_PAIRS` format-pair instantiations, including NVFP4 gate/up with NVFP4 down.
- Decode route, expert grouping, gate/up and down work items, plus Q8_1 activation data.

`src/models/qwen4exp/kernels/dec_moe_host.cuh:242-282` checks whether the format pair, gate/up split path, width and grouped kernels are supported. The predicate is principally format/geometry/feature-configuration based; no independent compute-capability guard is visible in the inspected function.

### 3.2 Qwen4-A3B decode/verify call path

The A3B route can be followed beyond the template table:

1. `Verifier::dm_init` checks each native expert layer with `dec_moe_layer_ok`. For local CUDA0 execution, `dec_moe_formats_ok` requires a registered pair, split gate/up and down format, and `native_expert_supported(gu_type, d_type, n_embd, n_ff)`.
2. NVFP4 is type 40 in the format tables. `DM_PAIRS` contains `(40,40)`; `Fmt<40>` has `qk=64`; `is_iq(40)` is true. A3B's `2048 × 512` geometry satisfies the support predicate's block and 256-value alignment requirements.
3. `DecMoe::vram` is initialized to `-1` in `expert_resources.cpp`. The field comment identifies it as the `dec_moe_vram` launch kind; `record_moe.cpp` calls `dec_moe_vram` only when it is non-negative.
4. The fused `dec_moe_glue` path is not eligible for A3B: `dec_moe_glue_ok` requires `n_ff == 640`, while the A3B routed expert width is 512.
5. Consequently, under the current `vram == -1` default and A3B geometry, `record_moe.cpp` takes `native_expert_grouped` for the local GPU share.
6. The generic CUDA grouped path has an explicit NVFP4 `Fmt<40>`. Its `vec_dot_nvfp4_q8_1` routine unpacks NVFP4 values and uses `ggml_cuda_dp4a` integer dot products; the gate/up and down kernels apply the FP32 expert scale tail. The 2048-wide NVFP4 gate/up path selects `native_gu_multi_kernel<40, false, 128>`; the 512-wide down case uses the generic NVFP4 down path.

This is the source-grounded initial A3B decode candidate: **native NVFP4 weights + Q8_1 activations + ordinary grouped CUDA/DP4A kernels**. It is distinct from prefill MMQ even though both paths use integer dot products.

### 3.3 Distinguish the two unrelated `kind` concepts

Do not merge these fields:

| Field | Meaning | Evidence |
|---|---|---|
| `DecMoe::vram` | Selects a `dec_moe_vram` persistent GPU kernel mode; `-1` means the generic grouped route is selected instead | `expert_plan.hpp:25`; initialized by `expert_resources.cpp:111`; consumed by `record_moe.cpp:124-132` |
| `DmRing::kind` / `sink_.ext_kind` | Identifies the external work/tier classification consumed by the host expert-pool path for a ring | `batch_execution.cpp:209-211`; `execution.cpp:316-320` |

The ring tier value is not the TMA mode. A route report or an external tier value must not be used as evidence that `dec_moe_vram(kind == 1)` was selected.

### 3.4 Specialized `dec_moe_vram` modes remain a separate audit

If a future configuration or implementation sets `DecMoe::vram >= 0`, the separate launcher has additional modes:

| `DecMoe::vram` value | Route in `dec_moe_vram` | Treatment |
|---|---|---|
| `>= 2` | Grouped gate/up rows, Q8_1 SwiGLU and grouped down | Non-TMA candidate; audit exact instantiated code and resources |
| `1` | TMA pair kernel guarded for SM90+ | Must never be selected on SM89 |
| `0` | Non-TMA pair launcher | Format registration alone does not prove A3B geometry/resource support |

In the inspected verification component, `dm_init` explicitly initializes this field to `-1`; no non-negative assignment was found in the traced verify files. Keep the alternate launcher under audit, but do not describe its TMA branch as the current A3B decode route.

## 4. CPU and non-resident execution

## 4. CPU and non-resident execution

`src/kernels/cpu/native_expert.cpp` contains AVX-512 and AVX2 NVFP4 multi-token gate/up and down implementations and computes the NVFP4 scale-tail layout. The decode expert dispatch code in `src/models/qwen4exp/decode/expert_dispatch.cpp` assigns work by residency:

- VRAM-resident expert: local GPU path.
- Peer-resident expert: peer GPU path when available.
- Eligible non-resident expert: transfer/bus staging may be selected.
- Remaining expert: CPU pool path using the host blob.

The multi-token dispatcher maintains per-window expert IDs and groups, schedules VRAM first, and can classify work by local residency, PCIe/bus availability and CPU service cost. The exact runtime contract for every A3B pack format remains to be traced.

**SM89 requirement:** keep the CPU fallback available for the same NVFP4 blob/tail while making the primary Ada GPU path the preferred VRAM compute tier. A CPU fallback must not conceal a broken GPU path in acceptance results; record CPU-served token/expert counts and timing.

## 5. Shared expert and dense projections

The A3B pack describes the shared expert's dense projection tensors in the dense INT8 section, separate from the routed NVFP4 expert blobs. Do not route shared-expert projections through the NVFP4 routed-expert kernel merely because both operations belong to the MoE block. The shared expert requires its own dense INT8/FP8 architecture audit.

## 6. SM89 MoE work breakdown

| Priority | Work | Acceptance |
|---|---|---|
| P0 | Gate direct block-scaled FP4 prefill path on architecture | All SM89 prompt sizes route to MMQ, no Blackwell FP4 instruction is launched |
| P0 | Keep native NVFP4 pack and scale tails intact | Blob bytes, offsets, tails and loaded metadata match reference |
| P0 | Preserve `DecMoe::vram=-1` A3B grouped route; audit all writers and guard alternate modes | A3B 2048×512 uses `native_expert_grouped`; no alternate TMA mode is selectable on SM89 |
| P0 | Validate NVFP4/NVFP4 decode template pair | GPU output parity at A3B geometry; all required templates/resources available |
| P0 | Verify CPU AVX2/AVX-512 fallback | Same input/blob produces reference-equivalent output; tier accounting is visible |
| P1 | Verify VRAM/host/PCIe expert movement and synchronization | No stale blob, scale-tail loss, ring reuse race or wrong expert placement |
| P1 | Verify shared expert and dense projection dispatch | No hidden dependency on SM90+/SM120-only dense kernels |
| P2 | Evaluate a dedicated Ada NVFP4 kernel | Only proceed when end-to-end measurement shows MMQ is a material bottleneck |

## 7. Required invariants

- Routing IDs, top-k order and duplicate handling remain unchanged.
- Each routed expert is computed exactly once per input entry.
- NVFP4 scale tail is carried with the associated expert through all tiers.
- Gate/up and down use the same format contract; mixed formats are rejected unless a specific supported instantiation exists.
- Q8_1 activation rows and expert output scaling preserve the existing rounding order.
- GPU, peer, PCIe and CPU results are numerically compared.
- Ring/pool completion, copy events and residency publication happen before consumers use the expert bytes.
- Optional drafting does not alter ordinary decode correctness.

## 8. P0-07 closure conditions

- [ ] Trace all Qwen4-A3B routed expert call sites (prefill, decode, verify and server).
- [ ] Audit every initializer and writer of `DecMoe::vram`; preserve `-1` for A3B default.
- [ ] Keep `DecMoe::vram` distinct from `DmRing::kind` host-tier classification.
- [ ] Prove the A3B generic grouped path is SM89-safe; guard any reachable alternate TMA mode.
- [ ] Confirm A3B NVFP4 GPU templates and instruction/resource requirements.
- [ ] Confirm MMQ prefill path retains expert scale-tail semantics.
- [ ] Confirm CPU fallback uses the same pack and provides measurable tier reporting.
- [ ] Map shared-expert dense operations separately.
- [ ] Record correctness and performance evidence after implementation authorization.

## 9. Evidence boundary

The findings refer to `03e897d4d5534075733607eddce2e04832d4c213`. The source confirms candidate code paths and registration; it does not establish successful SM89 execution. No source, build, test, benchmark, sanitizer or inference operation was performed.
