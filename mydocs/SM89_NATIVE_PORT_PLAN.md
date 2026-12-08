# Basalt SM89 Native Port Plan

**Document version:** 1.1.0  
**Status:** Implementation blueprint documented; Phase 0 exit review still open  
**Detailed implementation tickets:** [PH1-01..PH1-17 kernel and integration task breakdown](PHASE_1_KERNEL_TASK_BREAKDOWN.md).
**Implementation authorization:** Not granted

## 1. Objective

Add a native primary-GPU execution path for NVIDIA Ada Lovelace GPUs with compute capability 8.9 (SM89), while retaining the existing Blackwell SM120/SM121 paths and their behavior.

The target includes the RTX 4090. The objective is not merely to compile the project for SM89: model loading, kernel dispatch, memory movement, quantization, attention/KV-cache behavior, MoE execution, correctness, and serving must all work on the SM89 path.

## 2. Explicit boundaries

### In scope
- Source-level compatibility analysis for SM89.
- Build-system and architecture-selection design.
- Identification of Blackwell-specific instructions and APIs.
- Ada-compatible kernel and runtime alternatives.
- Model/quantization compatibility mapping.
- Correctness, performance, and regression acceptance criteria.
- Documentation under `mydocs/` until Phase 0 is reviewed.

### Out of scope until separately approved
- Editing C/C++/CUDA source files.
- Editing CMake, compiler flags, CI workflows, or packaging.
- Changing model files, quantization artifacts, or runtime defaults.
- Removing or weakening existing SM120/SM121 functionality.
- Treating peer-GPU support as proof of primary-GPU support.

## 3. Architectural principle

Use an explicit architecture-specific backend boundary. Shared model/runtime functionality should remain shared where its semantics are architecture-independent; architecture-specific kernels and launch paths should be selected explicitly.

Conceptual dispatch target:

| Device compute capability | Intended backend |
|---|---|
| 8.9 | SM89 / Ada |
| 12.0 | SM120 / Blackwell |
| 12.1 | SM121 / Blackwell |
| Other | Explicit unsupported-device result unless separately supported |

This table is a target design, not a claim that dispatch is already implemented.

## 4. Compatibility areas to investigate

### 4.1 Build and dispatch
- CMake architecture detection and accepted architecture values.
- CUDA compiler/toolkit minimums and architecture-specific flags.
- Runtime device capability detection.
- Compile-time and runtime dispatch boundaries.
- CI coverage for each supported architecture.

### 4.2 Compute kernels
- GEMM and matrix multiplication paths.
- Attention, normalization, activation, and reduction kernels.
- Data layouts, tile sizes, warp arrangements, and launch geometry.
- Supported accumulation and input types: FP16, BF16, FP8, INT8, and other formats actually used by the repository.

### 4.3 Blackwell-specific functionality
Investigate all use of:
- Blackwell Tensor Core instructions and block-scaled/NVFP4 operations.
- Tensor Memory Accelerator (TMA).
- Thread Block Clusters and distributed shared memory.
- Architecture-specific barriers, synchronization, and asynchronous pipelines.

For each dependency, determine whether SM89 has a direct equivalent, a different implementation path, or requires a fallback.

### 4.4 Quantization and model loading
- On-disk tensor formats and metadata.
- Packing, scaling, zero-point, and group-size conventions.
- Loader-to-kernel contracts.
- Whether a format can be consumed natively on SM89 or requires conversion/dequantization.
- Avoid assuming that a format name alone proves hardware-kernel compatibility.

### 4.5 Attention and KV cache
- Prefill and decode implementations.
- KV-cache layout, indexing, precision, and allocation.
- RoPE, masking, sequence lengths, and long-context behavior.
- Synchronization and data-transfer assumptions.

### 4.6 MoE and memory hierarchy
- Router/top-k and token dispatch.
- Expert GEMM and expert residency.
- VRAM, host RAM, pinned memory, and NVMe tiers.
- Prefetch, eviction, transfer overlap, and synchronization.
- Ensure Ada fallback paths preserve the intended memory semantics.

## 5. First-wave model targets: shared engine, distinct model contracts

The first SM89 target is the **Qwen4-Exp execution family**, represented by two distinct model-support tracks in current Basalt. The internal Basalt architecture ID `qwen4exp` is a shared engine/adapter path; it is **not a model name and does not make the checkpoints interchangeable**.

| Track | Model identity and release position | Current Basalt identity | SM89 role |
|---|---|---|---|
| **1 — primary target** | **Qwen4-35B-A3B**, official release 2026-12-04; Basalt 0.7.0 lists it as joining on 2026-12-05, followed by 0.7.1 fixes on 2026-12-06 | Listed separately with internal architecture ID `qwen4exp`; shape `kA3b`; Qwen4 tokenizer/chat protocol and model-specific multimodal/pack paths | **First implementation and acceptance priority.** Audit its shape-specific kernels, loader, tokenizer, PLE, MoE, KV, vision/video and drafter contracts first. |
| **2 — secondary compatibility track** | **Qwen3.8-Flash-Next**, released 2026-08-26 as an early architecture preview for Qwen4 | Model registry lists it separately with architecture ID `qwen4exp`; shape `kFlash` | **Second priority.** Use as a shared-engine comparison and regression/reference track; it must not block beginning the Qwen4-35B-A3B work. |

### 5.1 What is shared, and what is not

Shared:
- Basalt's internal `qwen4exp` model adapter and much of the Qwen4-Exp execution framework.
- Common QSA/GDN/GR/HC/MoE/PLE concepts and kernel families where the exact implementation supports both shapes.

Not interchangeable:
- Model/checkpoint identity and raw configuration.
- Shape-specific kernel instantiations and launch geometry.
- Quantization and pack section contracts.
- Tokenizer/chat protocol and request encoding.
- Optional/mandatory draft components.
- Vision/video processing and model-specific loading paths.
- Correctness, memory and serving acceptance evidence.

The current source shape table contains `kFlash`, `kMoe` and `kA3b`. `kMoe` is a compiled geometry, not by itself proof that a separately named Qwen4-MoE checkpoint is an in-scope supported model. Any additional Qwen4 checkpoint must be mapped to an exact model identity and shape before inclusion.

### 5.2 Initial acceptance boundary

- **Required SM89 model tracks:** Qwen4-35B-A3B (`kA3b`) first, then Qwen3.8-Flash-Next (`kFlash`); each requires independent pass/fail evidence.
- **Sequencing:** start the A3B-specific loader, format, kernel and runtime audit immediately. Reuse shared `qwen4exp` work where proven, and use Flash-Next as a secondary comparison/regression track. Flash-Next completion is not a prerequisite for A3B.
- **Primary GPU:** NVIDIA Ada SM89, including RTX 4090; existing SM120/SM121 behavior must remain unchanged.
- **Initial execution milestone:** language/text inference. Qwen4-35B-A3B's image/video paths and any Flash-Next multimodal paths are tracked as separate capability gates; text-path support must not be described as full multimodal support.
- **Drafting:** MTP/DFlash2 are acceleration paths. Their deferral is allowed only after a normal decode path is shown to work and the checkpoint contract is respected.
- **Embedding/memory:** PLE is mandatory wherever required by the checkpoint and must be accounted for in loading, host/VRAM residency, paging and correctness.

### 5.3 Explicit model disposition

| Model / family | Phase 0 / initial SM89 disposition | Rule |
|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`, `kA3b`) | **P1 — FIRST PRIORITY** | Treat as a distinct model integration, not a renamed Flash-Next checkpoint. Complete its own shape-specific loader, kernels and runtime path first. |
| Qwen3.8-Flash-Next (`qwen4exp`, `kFlash`) | **P2 — SECOND PRIORITY / COMPARISON** | Map and validate its shape independently; use it to compare shared paths and protect against regressions. It does not gate starting A3B work. |
| Qwen4-MoE / `kMoe` geometry and other Qwen4 checkpoints | SEPARATE REVIEW | A compiled shape alone does not establish a selected checkpoint, supported pack or acceptance target. |
| GLM-5.3-Flash | **EXCLUDED — confirmed decision** | Do not spend first-port implementation or validation effort on this model. Existing findings remain archived evidence only. |
| DeepSeek-V4.1 | **EXCLUDED — confirmed decision** | Same boundary as GLM; keep its model-specific kernels outside the first-port critical path. |
| ERNIE-5.5, Hy4-flash, Gemma 4 | DEFERRED, NOT REJECTED | Preserve findings; reconsider after the two required Qwen tracks are stable. |
| Inkling 2 | UNDECIDED / SEPARATE REVIEW | Its Cluster finding is not an exclusion decision. |
| Qwen3.8-27B and other Qwen architectures | NOT IN INITIAL ACCEPTANCE SET | Require exact model, architecture, shape, loader and kernel mapping before inclusion. |

For **each** required track, Phase 0 must map its exact loader/configuration, shape, tensor formats, QSA/GDN/HC execution, MoE routing, PLE memory behavior, attention/KV behavior, tokenizer/chat format and mandatory kernel paths. Shared source code is not a substitute for separate checkpoint-level acceptance.

This is a scope decision, not a claim that either model currently runs on SM89.

## 6. Delivery phases

| Phase | Deliverable | Exit condition |
|---|---|---|
| 0 | Source compatibility analysis | Evidence-backed inventory, dependency graph, risks, and implementation sequence reviewed |
| 1 | Build-system support design/implementation | SM89 can be selected without regressing SM120/SM121 |
| 2 | Core Ada kernels | Required core operations pass correctness tests on SM89 |
| 3 | Blackwell-feature alternatives | Every required Blackwell-only dependency has an Ada implementation or explicit supported fallback |
| 4 | Model integration | Priority models load and execute through the intended SM89 path |
| 5 | Optimization | Performance and memory behavior measured and tuned |
| 6 | Regression verification | SM89 correctness plus SM120/SM121 regression suite passes |
| 7 | Release readiness | Documentation, support matrix, reproducible build/test evidence, and release notes complete |

Only Phase 0 is currently authorized, and only as documentation/investigation work.

## 7. Phase 0 acceptance criteria

Phase 0 is complete only when:
- Build gates and architecture dispatch are mapped to exact source locations.
- CUDA translation units, kernels, callers, data types, and launch assumptions are catalogued.
- Blackwell-only instructions/APIs and their dependency chains are identified.
- Quantization formats and loader/kernel contracts are documented.
- Attention/KV, MoE, and memory-transfer paths are mapped.
- Priority model requirements are linked to actual repository implementations.
- Existing test coverage and measurable baselines are recorded.
- Risks, unresolved questions, fallback options, and implementation dependencies are consolidated.
- A reviewer can trace every material conclusion to a repository path and inspected commit.

## 8. Regression invariants

The eventual implementation must preserve:
- Existing SM120/SM121 build and runtime behavior.
- Existing model formats and adapters unless a separately reviewed change is required.
- Shared server/API and sampling semantics.
- Memory-tier correctness and synchronization guarantees.
- Explicit failure behavior for unsupported hardware or unsupported model features.

## 9. Change-control rule

No implementation work follows automatically from completion of an investigation task. Phase 0 completion produces a reviewable recommendation. Moving into Phase 1 requires explicit user approval.


## 10. Qwen4-A3B NVFP4 disposition and traced execution

The standard A3B Basalt pack stores routed experts in NVFP4. This format is **mandatory for the first model-support milestone**. The optional work is the dedicated Blackwell block-scaled FP4 compute optimization, not the NVFP4 pack itself.

### Prefill

- The current prefill selector can choose the direct block-scaled FP4 path when the prompt token count reaches `FP4_MIN_TOKENS`.
- The direct kernel uses the Blackwell block-scaled `mxf4nvf4` MMA instruction and is not an SM89 route.
- On SM89, the selector must choose the existing NVFP4 MMQ path: Q8_1 activation rows, INT8 Tensor Core products, and the native FP32 expert scale tail.
- This needs an explicit capability predicate before launch. A token threshold is not an architecture check.

### Decode / verify

The pinned source baseline shows a separate A3B path:

1. Decode's native expert format table includes NVFP4 gate/up and down pair `(40,40)`.
2. `dec_moe_layer_ok` uses `native_expert_supported`; its format traits include NVFP4 type 40. A3B's 2048×512 dimensions satisfy the checked block/alignment constraints.
3. `DecMoe::vram` is initialized to `-1`. Under this mode `record_moe.cpp` uses `native_expert_grouped` rather than `dec_moe_vram`, provided the fused glue path is not eligible.
4. `dec_moe_glue_ok` requires an intermediate width of 640; A3B uses 512, so its generic grouped route is selected.
5. `iq_kernels.cu` maps `Fmt<40>` to an NVFP4/Q8_1 dot routine built from integer unpacking and `dp4a`. The grouped A3B gate/up path has an explicit 2048-wide NVFP4 specialization and applies the FP32 scale tail.

This is a source-confirmed **candidate path**, not physical SM89 validation. The same CUDA translation unit contains other specialized paths, including a separate NVFP4 grouped optimization. Verify that those bodies are guarded/compiled appropriately and that A3B dispatch cannot select a Blackwell-only variant.

Keep the two `kind` concepts separate:
- `DecMoe::vram` selects a specialized GPU-kernel mode.
- `DmRing::kind` / `sink_.ext_kind` carries external expert-tier classification into the host pool.

The TMA path in `dec_moe_vram` is a separate alternate mode, not evidence that the current A3B `vram=-1` grouped path uses TMA.

## 11. Document handoff and current status

The Phase 1 overview is captured in [the implementation blueprint](PHASE_1_IMPLEMENTATION_BLUEPRINT.md); the canonical file/symbol-level tickets are in [PHASE_1_KERNEL_TASK_BREAKDOWN.md](PHASE_1_KERNEL_TASK_BREAKDOWN.md). Subsystem evidence is indexed in the README and detailed in P0-04 through P0-10.

Current interpretation:

- The SM89 port is technically feasible enough to proceed to implementation planning; there is no reason to abandon it.
- The first model target remains Qwen4-35B-A3B. Flash-Next is a separate second target.
- A3B NVFP4 storage is mandatory. Prefill MMQ and decode grouped DP4A are the first source-grounded Ada routes. Native Blackwell FP4 acceleration is deferred.
- Dense INT8, HC FP8, QSA/GDN, KV, build architecture and model serving still contain unresolved mandatory work; therefore Phase 0 is not declared complete.
- No source, CMake, CI, packaging, model or runtime change has been made. No build, test, benchmark, sanitizer or inference operation has been run.
- Phase 1 remains unauthorized until Phase 0 exit review and the repository owner's explicit approval.
