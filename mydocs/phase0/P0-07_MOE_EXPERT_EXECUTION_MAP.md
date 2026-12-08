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

### 3.2 Decode launch mode

`dec_moe_vram` has three relevant branches:

| `kind` value | Observed route | SM89 rule |
|---|---|---|
| `kind >= 2` | Gate/up rows via grouped `dm_gu_kernel`, Q8_1 SwiGLU rows, then grouped down kernels | Candidate non-TMA route; audit actual template instructions and runtime use |
| `kind == 1` | TMA pair kernel; compiled under an SM90+ guard | Must never be selected on SM89 |
| Other value (normal non-TMA pair route) | `dm_vram_pair_launch(..., false, ...)` | NVFP4 pair is registered, but actual SM89 launch eligibility and resources still need validation |

The host function checks and aborts if `kind == 1` reaches a build without the TMA implementation. This is an explicit failure, not an Ada fallback. A robust port must prevent that selection before this function is entered.

### 3.3 Required missing trace

The source inspection has not yet connected every producer of the `kind` argument to device capabilities and A3B model configuration. This is a blocking evidence item. Do not mark decode NVFP4 supported merely because the pair appears in a template table.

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
| P0 | Trace decode `kind` producer and force non-TMA path on SM89 | No SM89 execution can request TMA; no process exit on ordinary A3B decode |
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
- [ ] Trace the `kind` producer to its device/format capability checks.
- [ ] Prove SM89 selects only non-TMA decode kernels.
- [ ] Confirm A3B NVFP4 GPU templates and instruction/resource requirements.
- [ ] Confirm MMQ prefill path retains expert scale-tail semantics.
- [ ] Confirm CPU fallback uses the same pack and provides measurable tier reporting.
- [ ] Map shared-expert dense operations separately.
- [ ] Record correctness and performance evidence after implementation authorization.

## 9. Evidence boundary

The findings refer to `03e897d4d5534075733607eddce2e04832d4c213`. The source confirms candidate code paths and registration; it does not establish successful SM89 execution. No source, build, test, benchmark, sanitizer or inference operation was performed.
