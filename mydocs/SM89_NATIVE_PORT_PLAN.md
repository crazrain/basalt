# Basalt SM89 Native Port Plan

**Document version:** 1.0.0  
**Status:** Planning  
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

## 5. Model validation priority and initial support boundary

The first SM89 implementation target is deliberately narrowed to one model execution family:

- **Primary checkpoint:** Qwen3.8-Flash-Next.
- **Implementation architecture:** `qwen4exp`. Qwen3.8-Flash-Next is treated as a checkpoint/model variant handled by this architecture path, not as a second independent architecture to port.
- **Primary GPU:** NVIDIA Ada SM89, including RTX 4090.
- **Initial modality boundary:** language/text inference first. Vision-tower and multimodal image-input support are separate scope items and must not be implied by text-path support.
- **Optional acceleration boundary:** MTP/speculative-draft execution is not an initial acceptance requirement unless the selected checkpoint/runtime contract makes it mandatory. The ordinary target decode path must work without silently assuming MTP availability.
- **Memory/embedding boundary:** PLE is part of the model contract where present and must be accounted for in loading, host/VRAM residency, paging and correctness. It must not be dropped merely to simplify the port.

### 5.1 Explicit model disposition

| Model / family | Phase 0 / initial SM89 disposition | Rule |
|---|---|---|
| Qwen3.8-Flash-Next on `qwen4exp` | **PRIMARY TARGET** | Complete the current Basalt architecture path for SM89 end to end; this is the first acceptance model. |
| Other checkpoints using `qwen4exp` | FOLLOW-UP CANDIDATES | Reuse the architecture work only after checkpoint-specific shapes, tensor formats, optional components and loader contracts are verified. |
| GLM-5.3-Flash | **EXCLUDED — confirmed decision** | Do not spend first-port implementation or validation effort on this model. Existing source findings remain historical evidence only. |
| DeepSeek-V4.1 | **EXCLUDED — confirmed decision** | Same boundary as GLM; do not include its model-specific kernels in the first-port critical path. |
| ERNIE-5.5, Hy4-flash, Gemma 4 | DEFERRED, NOT REJECTED | Preserve the source findings; reconsider after the Qwen4Exp target is stable. |
| Inkling 2 | UNDECIDED / SEPARATE REVIEW | Cluster-based attention risk is recorded, but exclusion has not been approved. Do not mark it excluded. |
| Qwen3.8-27B and other Qwen architectures | NOT IN INITIAL ACCEPTANCE SET | Do not infer support from the Qwen brand or from Qwen4Exp support; require an explicit architecture/checkpoint mapping. |

For the primary checkpoint, Phase 0 must map the exact current-Basalt loader/configuration, layer shapes, tensor formats, QSA/GDN/HC execution, MoE routing, PLE memory behavior, attention/KV behavior and all mandatory kernel paths. A successful compile or one working kernel is not model support.

This is a prioritization decision, not a claim that the current source already runs on SM89.

### 5.2 Architecture identity evidence

The checkpoint identity is grounded in the published model metadata: the Qwen3.8-Flash-Next configuration declares `model_type: qwen4_exp` and `architectures: [Qwen4ExpForConditionalGeneration]`. The Transformers architecture documentation distinguishes the text-only `Qwen4ExpForCausalLM` / `Qwen4ExpTextConfig` route from the multimodal `Qwen4ExpForConditionalGeneration` / `Qwen4ExpConfig` route. Use these as model-contract references; the current Basalt loader and its own adapter remain the implementation source of truth.

- [Qwen3.8-Flash-Next published configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)
- [Transformers Qwen4-Exp architecture documentation](https://huggingface.co/docs/transformers/main/en/model_doc/qwen4_exp)
- [Qwen official model-family repository](https://github.com/QwenLM/Qwen4)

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
