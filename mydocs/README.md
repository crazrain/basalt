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
| [SM89 Native Port Plan](SM89_NATIVE_PORT_PLAN.md) | Goals, architecture boundaries, phases, acceptance criteria |
| [Phase 0 Analysis Breakdown](PHASE_0_ANALYSIS_BREAKDOWN.md) | Atomic investigation tasks, evidence requirements, status |\n| [P0-01 Repository Baseline](phase0/P0-01_REPOSITORY_BASELINE.md) | Canonical source snapshot, source/test layout, project constraints |\n| [P0-01 Build/Test/Bench Inventory](phase0/P0-01_BUILD_TEST_BENCH_ENTRYPOINTS.md) | Build, CTest, CI, benchmark and probe entrypoints |\n| [P0-01 Tracked/Generated Inventory](phase0/P0-01_TRACKED_GENERATED_THIRD_PARTY_INVENTORY.md) | Git-tracked files, generated outputs, fixtures and third-party code |
| [P0-02 Build Architecture Gates](phase0/P0-02_BUILD_ARCHITECTURE_GATES.md) | Primary CUDA architecture defaults, allowlist and peer-ADA distinction |
| [P0-02 Build Target/CI/Release Matrix](phase0/P0-02_BUILD_TARGET_CI_RELEASE_MATRIX.md) | Target architecture assignments, PEER_ADA source reconciliation, CI and artifact architecture coverage |
| [P0-03 CUDA Translation Unit Inventory](phase0/P0-03_CUDA_TRANSLATION_UNIT_INVENTORY.md) | Complete tracked .cu/.cuh path inventory and subsystem counts |
| [P0-03 Shared CUDA Kernel Map](phase0/P0-03_SHARED_CUDA_KERNEL_MAP.md) | Shared CUDA responsibilities, launch wrappers, target ownership and architecture markers |
| [P0-03 Qwen4Exp Kernel Call Graph](phase0/P0-03_QWEN4EXP_KERNEL_CALL_GRAPH.md) | Qwen4Exp target/source mapping, decode/prefill call graph and device-header roles |
| [P0-03 Other Model Kernel Call Graphs](phase0/P0-03_OTHER_MODEL_KERNEL_CALL_GRAPHS.md) | DeepSeek, ERNIE, GLM, Hy4, Inkling and Gemma target/caller maps; model-declared SM89 peer support |
| [P0-03 Device Header and Support Target Map](phase0/P0-03_DEVICE_HEADER_AND_SUPPORT_TARGET_MAP.md) | All 46 device headers, core/vision CUDA libraries, test-only and tool translation units |
| [P0-04 SM90+ Feature Dependencies](phase0/P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md) | TMA, Cluster/DSM, Dense TC, GDN, HC8, FP8/NVFP4 Ada compatibility and Adamant precedent |

## Phase 0 evidence convention

Every technical finding should record:
1. Repository-relative path and exact symbol or setting.
2. Line range or other reproducible locator.
3. Commit SHA inspected.
4. Classification: `CONFIRMED`, `LIKELY`, or `UNRESOLVED`.
5. Impact on SM89 feasibility and the next dependent investigation.

Do not convert assumptions into confirmed facts. Record unavailable evidence as unresolved.

## Status

- Phase 0: `IN_PROGRESS` — P0-01, P0-02 and P0-03 complete; P0-04 partially investigated; P0-05 through P0-11 remain open.
- Implementation: `NOT_AUTHORIZED`.
