# Phase 0 — SM89 Source Compatibility Analysis Breakdown

**Document version:** 1.1.0  
**Status:** Investigation plan  
**Scope:** Documentation and source inspection only; no implementation

## 1. Working rules

- Inspect the repository at a recorded commit SHA.
- Do not modify source, build configuration, workflows, model artifacts, or runtime behavior.
- Record exact paths, symbols, line ranges, and inspected SHA for each finding.
- Label each finding `CONFIRMED`, `LIKELY`, or `UNRESOLVED`.
- A task is complete only when its evidence and unresolved items are recorded.
- Execute tasks in order, one bounded task at a time.
- Do not start Phase 1 until P0-11 is reviewed and the user explicitly authorizes implementation.

## 1.1 Confirmed first-port model scope: two independent acceptance tracks

The first SM89 target is the shared Basalt `qwen4exp` execution family, but **Qwen3.8-Flash-Next and Qwen4-35B-A3B are distinct supported-model tracks**. The internal architecture ID does not collapse their model identity, shape, tokenizer, quantization or feature contracts.

- **Priority 1 — Qwen4-35B-A3B:** newest Qwen4 model integration (official release 2026-12-04; Basalt 0.7.0 model addition dated 2026-12-05); Basalt shape `kA3b`. Its Qwen4 tokenizer/chat encoder, A3B-specific kernels, pack formats and multimodal paths require first-priority inspection and independent acceptance.
- **Priority 2 — Qwen3.8-Flash-Next:** earlier Qwen4-Exp architecture preview (official release 2026-08-26); Basalt shape `kFlash`. It is a comparison/regression track, not a prerequisite for starting A3B.
- Current Basalt also compiles a `kMoe` geometry. Do not infer a named Qwen4-MoE checkpoint is included until the exact model and pack mapping is established.
- Both required tracks must pass their own shape-specific acceptance; Flash-Next evidence cannot be transferred to A3B.
- GLM-5.3-Flash and DeepSeek-V4.1 are **confirmed excluded** from first-port implementation.
- ERNIE-5.5, Hy4-flash and Gemma 4 are deferred, not rejected.
- Inkling 2 remains undecided; its Cluster attention finding is not an exclusion decision.
- Qwen3.8-27B and other Qwen architectures/checkpoints are not implicitly included.
- Initial execution acceptance is language/text inference. Vision and video paths are separate capability gates. MTP/DFlash2 drafting is an optional acceleration gate only where ordinary decoding remains valid; PLE remains mandatory wherever the checkpoint uses it.
- Existing findings for excluded/deferred models remain archived evidence and must not expand the first-port critical path.

The source evidence for this separation includes:
- [Basalt supported-model matrix](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md): lists Qwen3.8-Flash-Next and Qwen4-35B-A3B in separate columns while assigning both internal architecture ID `qwen4exp`.
- [Basalt Qwen4-35B-A3B model page](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md): names it the first Qwen4 release and says it uses the same architecture family at its own widths.
- [Basalt Qwen4Exp shape definitions](https://github.com/jesdga95/basalt/blob/main/include/basalt/models/qwen4exp/shape.hpp): defines separate `kFlash`, `kMoe` and `kA3b` geometries.
- [Basalt changelog](https://github.com/jesdga95/basalt/blob/main/docs/changelog/index.md): records Qwen4-35B-A3B joining in 0.7.0 on 2026-12-05 and 0.7.1 fixes on 2026-12-06.
- [Official Qwen4 release](https://huggingface.co/blog/qwen4) and [Qwen3.8-Flash-Next announcement](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501).

The public HF configuration IDs also differ: Qwen3.8-Flash-Next declares `qwen4_exp` / `Qwen4ExpForConditionalGeneration`, while Qwen4-35B-A3B declares `qwen4_moe` / `Qwen4MoeForConditionalGeneration`. Basalt's converter and pack use its own internal `qwen4exp` adapter path. Do not confuse the upstream checkpoint architecture metadata with Basalt's internal architecture ID. These references establish identity and current source scope, not SM89 compatibility.

## 2. Task status

Allowed statuses: `NOT_STARTED`, `IN_PROGRESS`, `BLOCKED`, `COMPLETE`, `NEEDS_REVIEW`.

| ID | Investigation | Current status | Output |
|---|---|---|---|
| P0-01 | Repository baseline and source topology | COMPLETE | `phase0/P0-01_REPOSITORY_BASELINE.md` + 2 companion inventories |
| P0-02 | Build system and architecture gates | COMPLETE | `phase0/P0-02_BUILD_ARCHITECTURE_GATES.md` + target/CI/release matrix |
| P0-03 | CUDA kernel and translation-unit catalogue | COMPLETE | Inventory + shared, Qwen4Exp, other-model and device-header/support-target maps |
| P0-04 | Blackwell-only instruction/API dependencies | PARTIAL | `phase0/P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md` |
| P0-05 | Quantization and weight-format contracts | IN_PROGRESS | `phase0/P0-05_QUANTIZATION_FORMAT_MATRIX.md` |
| P0-06 | Attention, sequence, and KV-cache map | IN_PROGRESS | `phase0/P0-06_ATTENTION_KV_SEQUENCE_MAP.md` |
| P0-07 | MoE routing and expert execution map | IN_PROGRESS | `phase0/P0-07_MOE_EXPERT_EXECUTION_MAP.md` |
| P0-08 | Memory hierarchy and transfer inventory | IN_PROGRESS | `phase0/P0-08_MEMORY_TRANSFER_INVENTORY.md` |
| P0-09 | Model-to-kernel compatibility matrix | IN_PROGRESS | `phase0/P0-09_MODEL_KERNEL_COMPATIBILITY.md` |
| P0-10 | Test, accuracy, and performance baseline | IN_PROGRESS | `phase0/P0-10_VALIDATION_BASELINE.md` |
| P0-11 | Dependency graph, risk register, exit review | IN_PROGRESS | `phase0/P0-11_PHASE0_SYNTHESIS_AND_EXIT_REVIEW.md` |

P0-01, P0-02 and P0-03 are COMPLETE. P0-03 inventories all tracked CUDA translation units and device headers, maps their build ownership and separates production, test and tool paths. P0-04 remains PARTIAL. P0-05 through P0-10 now have working technical drafts; none is marked COMPLETE until its remaining source evidence and explicit exit conditions are closed.

## 3. Detailed work packages

### P0-01 — Repository baseline and source topology
**Purpose:** Establish the exact source snapshot and map the repository before interpreting implementation details.

Inspect:
- Default branch HEAD and relevant tree structure.
- CMake files, CUDA/C++ source directories, headers, scripts, tests, benchmarks, and model-format documentation.
- Existing architecture/platform documentation.
- Build and test entry points.

Record:
- Commit SHA and inspection date.
- Relevant directory tree.
- Source-file counts grouped by language/subsystem.
- Entry points for build, test, benchmark, model loading, and serving.
- Missing or generated sources that affect reproducibility.

Exit condition: a reproducible repository map exists and every later task can reference the same baseline SHA or explicitly document a newer SHA.

### P0-02 — Build system and architecture gates
**Purpose:** Determine exactly where SM89 is currently accepted or rejected.

Inspect:
- `CMakeLists.txt` and all included CMake modules.
- `cmake/target_arch.cmake` and architecture-selection logic.
- `BASALT_CUDA_CC`, CUDA architecture lists, compiler flags, feature defines, and generated code paths.
- `PEER_ADA` and all references to it.
- CI workflows, build presets, and packaging scripts.

Record:
- Every architecture allowlist/denylist and its effect.
- Compile-time versus runtime architecture checks.
- Whether SM89 code is compiled, linked, selected, or only used as a peer.
- Toolkit/compiler constraints.
- A proposed minimal build/dispatch boundary, without editing it.

Exit condition: all architecture gates have exact source evidence and the difference between primary SM89 and peer SM89 is unambiguous.

### P0-03 — CUDA kernel and translation-unit catalogue
**Purpose:** Build a complete inventory of GPU code that must be evaluated for Ada.

Inspect:
- Every CUDA translation unit and relevant device header.
- Kernel declarations/definitions, templates, launch wrappers, and callers.
- Operations, supported dtypes, layouts, tile/warp assumptions, shared-memory use, and launch geometry.
- Architecture-specific compilation guards and dispatch macros.

Record per kernel:
- File and symbol.
- Operation and call path.
- Input/output types and layouts.
- Required hardware/API features.
- Existing fallback, if any.
- SM89 status and evidence.

Exit condition: no relevant CUDA translation unit remains unclassified; uncertain generated/template paths are explicitly listed.

### P0-04 — Blackwell-only instruction and API dependencies
**Purpose:** Identify code that cannot execute on SM89 as currently written.

Search source, headers, inline PTX, generated code, and build macros for:
- Blackwell-specific Tensor Core instructions and block-scaled operations.
- NVFP4 and other Blackwell-specific low-precision paths.
- TMA descriptors, transfers, and barriers.
- Thread Block Clusters, cluster launch attributes, and distributed shared memory.
- Architecture-specific synchronization, pipelines, and barriers.

For every hit, record:
- Exact symbol/instruction/API and source location.
- Compile-time guard and runtime caller.
- Whether it is mandatory or optional.
- Ada equivalent, alternative algorithm, or fallback candidate.
- Numerical and performance implications.

Exit condition: every identified Blackwell dependency has a documented SM89 disposition or remains an explicit blocker.

Latest A3B-focused investigation (see P0-04 §§3.14–3.23): the 2048-wide QSA half-query TMA branch is not selected by A3B; standard HC FP8 selects a non-TMA stream kernel but its MMA is block-scaled MXFP8; GDN prompt has a mandatory SM90 cluster-scope mbarrier-init fence and GDN decode needs explicit split recurrence dispatch. Dense INT8 has a Q8_1/DP4A Dense-SK candidate. PLE Direct/RAM uses host row gather plus async H2D; Q8_0 embedding uses mapped-host row loads. The standard `head_i8` W8A8 path has DP4A for T<=8, but its containing `prefill_i8` library is a Blackwell A-variant and T>8 uses TMA. Split the short-window GEMV build from the Blackwell TMA GEMM before claiming SM89 head support. P0-04 remains PARTIAL until the remaining loader, dispatch and fallback contracts are closed.

### P0-05 — Quantization and weight-format contracts
**Purpose:** Separate file-format compatibility from kernel/hardware compatibility.

Inspect:
- Supported weight formats and tensor metadata.
- Packing, group size, scales, zero points, alignment, and layout rules.
- Model loader and conversion paths.
- Dequantization and quantized GEMM kernels.
- FP16, BF16, FP8, INT8, NVFP4, and other formats actually present.

Record a matrix of format → loader support → in-memory representation → kernel support → SM89 feasibility. Do not infer support from a format label alone.

Exit condition: every priority format has a traceable loader-to-kernel contract and a clear native/fallback/unsupported status for SM89.

### P0-06 — Attention, sequence, and KV-cache map
**Purpose:** Determine whether the attention and sequence path can operate correctly on Ada.

Inspect:
- Prefill and decode attention implementations.
- KV allocation, layout, indexing, paging, precision, and cache lifecycle.
- RoPE, masking, head dimensions, sequence-length assumptions, and long-context paths.
- Async copies, barriers, and architecture-specific pipelines.

Record:
- Call graph from model layer to kernel.
- Supported shapes and dtypes.
- Memory footprint and synchronization assumptions.
- Blackwell-only dependencies and fallback candidates.

Exit condition: prefill/decode and KV-cache paths are mapped independently, with correctness risks identified.

### P0-07 — MoE routing and expert execution map
**Purpose:** Map the full path from router output to expert computation and residency.

Inspect:
- Router, top-k selection, token permutation/dispatch, and combine.
- Expert GEMM kernels and quantization.
- Expert placement across VRAM, host RAM, and NVMe.
- Prefetch, eviction, transfer overlap, and scheduling.
- Any architecture-specific grouped GEMM or asynchronous execution.

Record:
- Token/expert data flow.
- Kernel and memory dependencies.
- Capacity and concurrency assumptions.
- Ada-specific constraints and fallback candidates.

Exit condition: routing, compute, and expert movement are traceable as one end-to-end path.

### P0-08 — Memory hierarchy and transfer inventory
**Purpose:** Verify that SM89 support does not assume Blackwell-only memory behavior.

Inspect:
- Device allocation and memory pools.
- Pinned host memory and host/device transfer APIs.
- NVMe-backed paths, staging buffers, prefetch, eviction, and cache policies.
- Stream/event synchronization and CUDA Graph usage.
- Alignment, granularity, and capacity assumptions.

Record:
- Ownership and lifecycle of each memory tier.
- Transfer direction, synchronization, and overlap behavior.
- Failure and fallback paths.
- SM89 constraints and required invariants.

Exit condition: every cross-tier movement has a documented producer, consumer, synchronization point, and failure behavior.

### P0-09 — Model-to-kernel compatibility matrix
**Purpose:** Connect actual model requirements to the source inventory.

Priority models and dispositions (in implementation order):
- **P1 / first:** Qwen4-35B-A3B on Basalt's internal `qwen4exp` path, shape `kA3b`. Its Qwen4 protocol, A3B-specific kernels, pack formats and multimodal components require independent mapping.
- **P2 / second:** Qwen3.8-Flash-Next on the same internal `qwen4exp` path, shape `kFlash`. Use it as the shared-engine comparison/regression model; it must not delay A3B investigation.
- **Separate review:** the compiled `kMoe` geometry and any other Qwen4 checkpoints; a shape row alone does not select a model for acceptance.
- **Excluded from first-port target:** GLM-5.3-Flash and DeepSeek-V4.1 (confirmed).
- **Deferred, not rejected:** ERNIE-5.5, Hy4-flash and Gemma 4.
- **Undecided:** Inkling 2; do not record it as excluded.
- **Not implicitly included:** Qwen3.8-27B and other Qwen architectures/checkpoints until their exact model, raw architecture, Basalt pack architecture, shape and loader/kernel contracts are established.

For both required Qwen tracks, separate mandatory language-model execution from optional MTP/DFlash2 drafting and separately scoped vision/video components. Keep PLE in scope wherever required by the checkpoint. Never infer one track's SM89 compatibility from the other merely because both packs use Basalt's internal `qwen4exp` architecture ID.

For each model, inspect repository adapters/configuration and record:
- Architecture and layer structure.
- Weight formats and quantization.
- Attention/RoPE/KV requirements.
- MoE routing and expert requirements.
- Optional acceleration features.
- Required kernels and SM89 evidence.

Exit condition: every priority model is classified as feasible, feasible with fallback, blocked, or not yet evidenced. No unsupported compatibility claim is made.

### P0-10 — Test, accuracy, and performance baseline
**Purpose:** Define how correctness and regression will be demonstrated.

Inspect:
- Unit, integration, model-load, and end-to-end tests.
- CPU/reference implementations and numerical tolerances.
- Kernel microbenchmarks and end-to-end benchmark harnesses.
- Existing quality/perplexity or output-parity checks.
- CI coverage and hardware availability.

Record:
- Existing test names and commands.
- What can run without SM89 hardware.
- What requires an SM89 GPU.
- Numerical comparison method and tolerance source.
- Baseline throughput, latency, memory, and quality metrics where existing evidence is available.

Exit condition: a reproducible validation matrix exists, and missing hardware-dependent evidence is explicit.

### P0-11 — Dependency graph, risk register, and Phase 0 exit review
**Purpose:** Consolidate findings into an implementation decision package.

Produce:
- Dependency graph from build/dispatch through kernels, model loading, memory, and serving.
- Blocker list with evidence and severity.
- Ada alternative/fallback options with trade-offs.
- Implementation ordering and parallelism constraints.
- Regression risks for SM120/SM121.
- Unresolved decisions requiring user input.
- Phase 0 exit checklist and recommendation.

Exit condition: every Phase 0 task is COMPLETE or has a consciously accepted unresolved item; the recommendation is reviewable and implementation remains unauthorized until explicit approval.

## 4. Dependency and execution order

Primary sequence:

`P0-01 → P0-02 → P0-03 → P0-04 → P0-05 → P0-06 → P0-07 → P0-08 → P0-09 → P0-10 → P0-11`

P0-03 and P0-04 form the technical spine. P0-05 through P0-08 should refer to their kernel and feature identifiers rather than creating duplicate inventories. P0-09 consumes all subsystem maps. P0-10 defines evidence for later implementation but must not invent baseline results. P0-11 consolidates the complete record.

## 5. Evidence quality

Each finding must include:
- `Finding ID`
- `Status`: CONFIRMED / LIKELY / UNRESOLVED
- `Repository path`
- `Symbol/API/setting`
- `Line range or reproducible search locator`
- `Inspected commit SHA`
- `Observed behavior`
- `SM89 implication`
- `Follow-up dependency`

If a symbol is generated, macro-expanded, or template-instantiated, identify the generation/instantiation path. If line numbers may shift, include a stable symbol or search expression.

## 6. Current known constraints (not a substitute for source evidence)

- Existing primary-GPU architecture selection has been observed to focus on SM120/SM121.
- `PEER_ADA` has been observed as a limited peer-GPU concept; it must not be interpreted as native SM89 primary support.
- TMA, Thread Block Clusters, and Blackwell-specific low-precision paths require exact source-level dependency mapping.
- Existing SM120/SM121 behavior is a non-regression requirement.

These observations must be revalidated against the commit SHA recorded in P0-01.

## 7. Phase 0 exit decision

Phase 0 may be recommended complete only when the P0-11 review includes:
- Evidence coverage summary.
- Complete list of blockers and unresolved assumptions.
- SM89 implementation strategy and alternatives.
- SM120/SM121 regression strategy.
- Test and benchmark acceptance criteria.
- Explicit statement that no implementation has been performed.

A Phase 0 completion recommendation is not permission to implement Phase 1.


## 8. Development-start handoff snapshot

This section records the current handoff state after the first consolidated subsystem-document pass. The detailed implementation sequence is in `PHASE_1_IMPLEMENTATION_BLUEPRINT.md`; this snapshot does not replace the individual P0 evidence reports.

### 8.1 Decisions already established

- SM89 means a primary Ada GPU target, not `PEER_ADA`.
- Preserve the existing SM120/SM121 target and runtime behavior.
- First acceptance model: Qwen4-35B-A3B (`qwen4exp`, `kA3b`), text-only, one GPU, one slot, ordinary decode.
- Qwen3.8-Flash-Next (`kFlash`) is secondary; its model shape and pack evidence cannot be transferred to A3B.
- The standard A3B NVFP4 expert pack is in scope. Prefill uses the SM89 MMQ candidate; decode uses the A3B generic grouped NVFP4/Q8_1/DP4A candidate.
- Direct Blackwell block-scaled FP4 MMA, TMA, clusters and DSM are not valid SM89 instructions/APIs and must be excluded from Ada dispatch.
- MTP/DFlash2, vision/video, multi-GPU peer and very-long-context acceptance remain separate gates.

### 8.2 Critical blockers / unresolved mandatory work

| Area | Current evidence | Remaining work |
|---|---|---|
| Build / primary device selection | Current primary allowlist is SM120/SM121; PEER_ADA is separate | Design primary SM89 build selection and runtime device policy without touching the Blackwell lane |
| NVFP4 prefill | MMQ source supports NVFP4 and CC 8.9; direct FP4 selector lacks visible capability term | Document exact selector callsites, then add capability gate only in authorized implementation |
| NVFP4 decode | A3B 2048×512 generic grouped DP4A route is source-confirmed | Prove SM89 code generation, no incompatible body instantiation, and physical numerical parity |
| Dense INT8 | SM90-only Dense TC paths and alternate dense-SK/W8A8 candidates mapped | Close every A3B projection callsite and prove a shape-correct Ada alternative |
| HC FP8 / HC8 | Cluster/DSM and TMA-specialized kernels identified | Complete A3B-specific block-local/non-TMA path and publication/synchronization contract |
| QSA | QSA middle projection has SM90+ TMA path; sparse selection and KV chain mapped | Close all A3B caller fallbacks and exact attention/selector shapes |
| GDN | A3B prompt chunk kernel has an SM90-only cluster-scope mbarrier-init fence; decode wrappers select cluster RecK/SegK below SM90 although split APIs exist | Verify a CTA-local prompt barrier-ordering alternative; route every decode/verify branch to split recurrence and prove both state paths |
| Output head | `head_i8` W8A8 T<=8 has DP4A but is linked through the 120a/121a `prefill_i8` target; T>8 uses TMA | Build the Ada DP4A GEMV separately and explicitly defer or implement a T>8 non-TMA fallback |
| PLE / embedding | PLE default is host row gather + H2D; Q8_0 embedding uses mapped host memory with VRAM fallback | Validate Direct/RAM row identity, two-buffer events, host mapping/hot rows and memory telemetry |
| KV / PLE | FP16/INT8 KV and IQ4_NL PLE pack intent documented | Close lifecycle, loaders, storage movement, correctness and capacity path |
| Memory / serving | VRAM, pinned host, CPU, SSD and optional peer tiers documented | Trace exact residency planner inputs; no estimated 24GB fit or performance claim |
| CI / validation | Hosted CI is not a physical SM89 GPU test | Freeze a reproducible SM89 device gate and preserve SM120/SM121 regression |

### 8.3 Phase 1 entry sequence

1. Freeze source baseline and classify all targets by architecture.
2. Specify a single runtime capability boundary (primary device vs peer device).
3. Implement and parity-test Ada fallback kernels before model-level activation.
4. Validate A3B pack formats and loader contracts, keeping NVFP4 expert blobs unchanged.
5. Complete QSA/GDN/HC/KV and dense projections.
6. Complete NVFP4 decode and expert tier lifecycle.
7. Bring up one-GPU, one-slot text serving.
8. Run correctness, sanitizer, quality, memory and performance acceptance; verify SM120/SM121 non-regression.
9. Only then consider Flash-Next, drafting, vision/video or Blackwell-specific FP4 acceleration.

### 8.4 Source/evidence boundary

All new kernel-path conclusions in this handoff refer to source baseline `03e897d4d5534075733607eddce2e04832d4c213`. Source-level route availability is not runtime validation. No C/C++/CUDA, CMake, workflow, packaging, model or runtime file was changed. No configure/build/test/benchmark/sanitizer/inference command was run. P0-11 remains open until the remaining blocker matrix and exit review are completed.
