# Basalt SM89 Native Port — Documentation

This directory contains the planning and source-analysis documents for adding native NVIDIA Ada Lovelace (SM89) primary-GPU support.

## Scope and change boundary

- Target: NVIDIA Ada Lovelace, compute capability 8.9 (including RTX 4090).
- Preserve existing SM120/SM121 primary-GPU behavior.
- Treat SM89 peer-GPU support (`PEER_ADA`) as distinct from SM89 primary inference support.
- This phase is documentation and investigation only. No source, build, workflow, model, or runtime changes are authorized by these documents.
- Implementation may begin only after Phase 0 exit review and explicit user approval.

## Documents

| Document | Purpose |
|---|---|
| [SM89 Native Port Plan](SM89_NATIVE_PORT_PLAN.md) | Goals, architecture boundaries, phases, acceptance criteria |
| [Phase 0 Analysis Breakdown](PHASE_0_ANALYSIS_BREAKDOWN.md) | Atomic investigation tasks, evidence requirements, status |

## Phase 0 evidence convention

Every technical finding should record:
1. Repository-relative path and exact symbol or setting.
2. Line range or other reproducible locator.
3. Commit SHA inspected.
4. Classification: `CONFIRMED`, `LIKELY`, or `UNRESOLVED`.
5. Impact on SM89 feasibility and the next dependent investigation.

Do not convert assumptions into confirmed facts. Record unavailable evidence as unresolved.

## Status

- Phase 0: `IN_PROGRESS` — breakdown defined; detailed source evidence remains to be collected.
- Implementation: `NOT_AUTHORIZED`.
