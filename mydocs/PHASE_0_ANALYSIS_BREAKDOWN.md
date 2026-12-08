# Phase 0 — SM89 Source Compatibility Analysis Breakdown

**Document version:** 1.0.0  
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

## 1.1 Confirmed first-port model scope

The first SM89 support target is **Qwen3.8-Flash-Next using the current Basalt `qwen4exp` architecture path**. Treat the checkpoint as the first acceptance target for that architecture path, not as a separate architecture alongside Qwen4Exp.

- GLM-5.3-Flash and DeepSeek-V4.1 are **confirmed excluded** from the first-port target.
- ERNIE-5.5, Hy4-flash and Gemma 4 are deferred, not rejected.
- Inkling 2 remains undecided; its Cluster attention finding is not an exclusion decision.
- Qwen3.8-27B and other Qwen architectures are not implicitly included.
- Initial acceptance is language/text inference. Vision and multimodal input are separate scope decisions.
- MTP/speculative draft execution may be deferred only if the selected checkpoint and ordinary decode contract permit it. PLE must remain in scope wherever required by the checkpoint.
- Existing findings for excluded/deferred models remain in the evidence archive; they must not expand the first-port implementation critical path.

The scope decision narrows implementation priority, not the evidence obligations for shared runtime components or preservation of SM120/SM121 behavior.

Architecture identity and modality references:
- Qwen3.8-Flash-Next model metadata: [published config.json](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) declares `qwen4_exp` / `Qwen4ExpForConditionalGeneration`.
- Text-only versus multimodal model classes: [Transformers Qwen4-Exp documentation](https://huggingface.co/docs/transformers/main/en/model_doc/qwen4_exp).
- Model-family context: [Qwen official repository](https://github.com/QwenLM/Qwen4).

These external references identify the checkpoint contract; they do not prove that current Basalt implements all required operations. Repository call graphs and exact loader/kernel contracts remain the compatibility evidence.

## 2. Task status

Allowed statuses: `NOT_STARTED`, `IN_PROGRESS`, `BLOCKED`, `COMPLETE`, `NEEDS_REVIEW`.

| ID | Investigation | Current status | Output |
|---|---|---|---|
| P0-01 | Repository baseline and source topology | COMPLETE | `phase0/P0-01_REPOSITORY_BASELINE.md` + 2 companion inventories |
| P0-02 | Build system and architecture gates | COMPLETE | `phase0/P0-02_BUILD_ARCHITECTURE_GATES.md` + target/CI/release matrix |
| P0-03 | CUDA kernel and translation-unit catalogue | COMPLETE | Inventory + shared, Qwen4Exp, other-model and device-header/support-target maps |
| P0-04 | Blackwell-only instruction/API dependencies | PARTIAL | `phase0/P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md` |
| P0-05 | Quantization and weight-format contracts | NOT_STARTED | `phase0/P0-05_QUANTIZATION_FORMAT_MATRIX.md` |
| P0-06 | Attention, sequence, and KV-cache map | NOT_STARTED | `phase0/P0-06_ATTENTION_KV_SEQUENCE_MAP.md` |
| P0-07 | MoE routing and expert execution map | NOT_STARTED | `phase0/P0-07_MOE_EXPERT_EXECUTION_MAP.md` |
| P0-08 | Memory hierarchy and transfer inventory | NOT_STARTED | `phase0/P0-08_MEMORY_TRANSFER_INVENTORY.md` |
| P0-09 | Model-to-kernel compatibility matrix | NOT_STARTED | `phase0/P0-09_MODEL_KERNEL_COMPATIBILITY.md` |
| P0-10 | Test, accuracy, and performance baseline | NOT_STARTED | `phase0/P0-10_VALIDATION_BASELINE.md` |
| P0-11 | Dependency graph, risk register, exit review | NOT_STARTED | `phase0/P0-11_PHASE0_SYNTHESIS_AND_EXIT_REVIEW.md` |

P0-02 and P0-03 are COMPLETE. P0-03 inventories all tracked CUDA translation units and device headers, maps their build ownership and separates production, test and tool paths. P0-04 remains PARTIAL and owns exact hardware-feature/guard compatibility analysis.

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

Latest investigation batch (see P0-04 report §§3.9–3.11): added Qwen QSA middle-projection and GDN middle-chain analysis, plus GLM KDA and sparse-MLA call-path review. QSA projection is a confirmed SM90-only kernel with an unresolved caller-level fallback; GDN middle-chain has a confirmed SM90-only fused kernel and an initialization-time unfused fallback whose full SM89 safety remains unresolved. GLM KDA and sparse MLA wrappers are likely Ada-friendly ordinary-CTA paths, pending shared-kernel and runtime validation. P0-04 remains PARTIAL until the remaining model, format, loader, dispatch and fallback contracts are closed.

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

Priority models and dispositions:
- **Primary:** Qwen3.8-Flash-Next on the current `qwen4exp` architecture path.
- **Excluded from first-port target:** GLM-5.3-Flash and DeepSeek-V4.1 (confirmed).
- **Deferred, not rejected:** ERNIE-5.5, Hy4-flash and Gemma 4.
- **Undecided:** Inkling 2; do not record it as excluded.
- **Not implicitly included:** Qwen3.8-27B, Qwen4-35B-A3B and other Qwen architectures/checkpoints until their exact architecture/configuration mapping is established.

For the primary target, separate mandatory language-model execution from optional MTP/speculative decoding and separately scoped vision/multimodal components. Keep PLE in scope wherever required by the checkpoint.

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
