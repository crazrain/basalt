# Basalt SM89 Native Port — Documentation

This directory contains the planning and source-analysis documents for adding native NVIDIA Ada Lovelace (SM89) primary-GPU support.

## Scope and change boundary

- Target: NVIDIA Ada Lovelace, compute capability 8.9 (including RTX 4090).
- Preserve existing SM120/SM121 primary-GPU behavior.
- Treat SM89 peer-GPU support (`PEER_ADA`) as distinct from SM89 primary inference support.
- This phase is documentation and investigation only. No source, build, workflow, model, or runtime changes are authorized by these documents.
- Implementation may begin only after Phase 0 exit review and explicit user approval.

## First-port model scope

- Shared internal execution family: `qwen4exp`; this is a Basalt architecture ID, not a model name.
- **Priority 1:** Qwen4-35B-A3B (`kA3b`, newest Qwen4 integration).
- **Priority 2:** Qwen3.8-Flash-Next (`kFlash`, earlier architecture-preview comparison/regression track).
- Both tracks require separate checkpoint, shape, format, tokenizer, memory and correctness evidence. Sharing `qwen4exp` does not make them interchangeable; Flash-Next completion does not gate starting A3B work.
- Qwen4-35B-A3B was released on 2026-12-04; Basalt 0.7.0 records it joining on 2026-12-05 and 0.7.1 fixes on 2026-12-06.
- `kMoe` is another compiled shape, not automatic inclusion of another checkpoint.
- Confirmed excluded: GLM-5.3-Flash and DeepSeek-V4.1. Deferred: ERNIE-5.5, Hy4-flash and Gemma 4. Undecided: Inkling 2.
- Initial modality gate: language/text inference; vision and video are separate capability gates.
- PLE remains required wherever the checkpoint uses it. MTP/DFlash2 is an acceleration gate only where ordinary decoding is valid.
- Details and evidence: [plan](SM89_NATIVE_PORT_PLAN.md), [Qwen4/Flash-Next distinction in P0-04](phase0/P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md).

## Documents

| Document | Purpose |
|---|---|
| [SM89 Native Port Plan](SM89_NATIVE_PORT_PLAN.md) | Goals, model scope, architecture boundaries and the current implementation handoff |
| [Phase 0 Analysis Breakdown](PHASE_0_ANALYSIS_BREAKDOWN.md) | Atomic investigation tasks, evidence requirements and live status |
| [Phase 1 Implementation Blueprint](PHASE_1_IMPLEMENTATION_BLUEPRINT.md) | Ordered implementation packages and acceptance gates; not an authorization |
| [Phase 1 Kernel Task Breakdown](PHASE_1_KERNEL_TASK_BREAKDOWN.md) | Canonical PH1-01..PH1-18 file/symbol-level tickets, dependencies and acceptance criteria |
| [P0-01 Repository Baseline](phase0/P0-01_REPOSITORY_BASELINE.md) | Canonical source snapshot, source/test layout and project constraints |
| [P0-01 Build/Test/Bench Inventory](phase0/P0-01_BUILD_TEST_BENCH_ENTRYPOINTS.md) | Build, CTest, CI, benchmark and probe entrypoints |
| [P0-01 Tracked/Generated Inventory](phase0/P0-01_TRACKED_GENERATED_THIRD_PARTY_INVENTORY.md) | Git-tracked files, generated outputs, fixtures and third-party code |
| [P0-02 Build Architecture Gates](phase0/P0-02_BUILD_ARCHITECTURE_GATES.md) | Primary CUDA architecture defaults, allowlist and peer-ADA distinction |
| [P0-02 Build Target/CI/Release Matrix](phase0/P0-02_BUILD_TARGET_CI_RELEASE_MATRIX.md) | Target architecture assignments, PEER_ADA reconciliation, CI and artifact coverage |
| [P0-03 CUDA Translation Unit Inventory](phase0/P0-03_CUDA_TRANSLATION_UNIT_INVENTORY.md) | Complete tracked .cu/.cuh inventory and subsystem counts |
| [P0-03 Shared CUDA Kernel Map](phase0/P0-03_SHARED_CUDA_KERNEL_MAP.md) | Shared CUDA responsibilities, wrappers, target ownership and architecture markers |
| [P0-03 Qwen4Exp Kernel Call Graph](phase0/P0-03_QWEN4EXP_KERNEL_CALL_GRAPH.md) | Qwen4Exp target/source mapping and decode/prefill call graph |
| [P0-03 Other Model Kernel Call Graphs](phase0/P0-03_OTHER_MODEL_KERNEL_CALL_GRAPHS.md) | Other model target/caller maps and model-declared peer support |
| [P0-03 Device Header and Support Target Map](phase0/P0-03_DEVICE_HEADER_AND_SUPPORT_TARGET_MAP.md) | Device headers, core/vision CUDA libraries, test-only and tool TUs |
| [P0-04 SM90+ Feature Dependencies](phase0/P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md) | TMA, Cluster/DSM, Dense TC, GDN, HC8, FP8/NVFP4 and Adamant precedent |
| [P0-05 Quantization and Weight Formats](phase0/P0-05_QUANTIZATION_FORMAT_MATRIX.md) | A3B pack formats and the NVFP4 prefill/decode split |
| [P0-06 Attention, Sequence and KV](phase0/P0-06_ATTENTION_KV_SEQUENCE_MAP.md) | QSA/GDN paths, KV lifecycle and architecture-sensitive fallbacks |
| [P0-07 MoE and Expert Execution](phase0/P0-07_MOE_EXPERT_EXECUTION_MAP.md) | Router, NVFP4 prefill/decode, expert residency and CPU fallback |
| [P0-08 Memory and Transfers](phase0/P0-08_MEMORY_TRANSFER_INVENTORY.md) | VRAM/RAM/SSD tiers, async transfers, resource budget and failure cases |
| [P0-09 Model/Kernel Compatibility](phase0/P0-09_MODEL_KERNEL_COMPATIBILITY.md) | Qwen4-A3B subsystem compatibility matrix and first acceptance profile |
| [P0-10 Validation Baseline](phase0/P0-10_VALIDATION_BASELINE.md) | Build, correctness, model, sanitizer, accuracy and performance evidence |
| [P0-11 Synthesis and Exit Review](phase0/P0-11_PHASE0_SYNTHESIS_AND_EXIT_REVIEW.md) | Consolidated blockers, dependencies, open investigations and Phase 0 exit checklist |

## Phase 0 evidence convention

Every technical finding should record:
1. Repository-relative path and exact symbol or setting.
2. Line range or other reproducible locator.
3. Commit SHA inspected.
4. Classification: `CONFIRMED`, `LIKELY`, or `UNRESOLVED`.
5. Impact on SM89 feasibility and the next dependent investigation.

Do not convert assumptions into confirmed facts. Record unavailable evidence as unresolved.

## Status

- Phase 0: `IN_PROGRESS` — P0-01/02/03 complete; P0-04 partial; P0-05 through P0-10 and P0-11 have working drafts, but source/dispatch/physical-validation exit items remain open.
- Phase 1: implementation work is decomposed into PH1-01..PH1-18 in `PHASE_1_KERNEL_TASK_BREAKDOWN.md`; not authorized.
- Implementation: `NOT_AUTHORIZED`.
