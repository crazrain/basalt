# P0-01 — Repository Baseline and Source Topology

**Status:** IN_PROGRESS  
**Work package:** P0-01  
**Inspection date:** 2026-12-08 (Asia/Seoul)  
**Repository:** `crazrain/basalt`  
**Default branch:** `main`  
**Inspection boundary:** Read-only repository metadata and Git tree inspection; no source files changed.

## 1. Canonical source snapshot

| Item | Observed value |
|---|---|
| Default branch | `main` |
| Main HEAD | `03e897d4d5534075733607eddce2e04832d4c213` |
| Commit subject | `qwen4exp serve: a one-slot read returns its expert loan in the background instead of before the first decode window (#1767)` |
| Main commit timestamp (GitHub) | `2026-12-07T23:02:31Z` |
| Root Git tree SHA | `6721da2413dcd20b18093257832e36e396f0c566` |
| Recursive tree complete | `true` (`truncated=false`) |
| Work branch | `docs/sm89-native-port-phase0` |
| Work branch HEAD at inspection | `5382748eee10787f8509407678e8a80a5b59b1a5` |

The default branch HEAD matches the baseline SHA recorded in the initial SM89 port plan. The documentation work branch was created from that baseline and currently contains only the documentation commits created for this effort.

## 2. Repository tree shape

The recursive Git tree at `main` HEAD contains:

- 2,361 total entries.
- 2,196 file entries.
- 165 directory entries.
- GitHub returned `truncated=false`; the inventory was not cut off by the recursive tree endpoint.

Top-level directories:

` .github `, `assets`, `cmake`, `data`, `docs`, `include`, `serve`, `src`, `tests`, `tools`.

Top-level files include:

- Build and repository metadata: `CMakeLists.txt`, `Dockerfile`, `.dockerignore`, `.gitattributes`, `.gitignore`.
- Project guidance: `AGENTS.md`, `README.md`, `CONTRIBUTING.md`.
- Licensing: `LICENSE`, `THIRD_PARTY_LICENSES`.
- Python dependency declarations: `requirements.txt`, `requirements-test.txt`.

## 3. File counts by top-level path

Counts are derived from the complete recursive Git tree. For a top-level file, the count is one under its own filename.

| Top-level path | File entries |
|---|---:|
| `src/` | 768 |
| `docs/` | 400 |
| `tests/` | 335 |
| `include/` | 295 |
| `serve/` | 194 |
| `tools/` | 130 |
| `data/` | 38 |
| `.github/` | 12 |
| `assets/` | 6 |
| `cmake/` | 6 |

These are file counts, not a classification of implementation ownership or compilation units. Later P0 tasks will establish the actual dependency and build relationships.

## 4. File counts by extension

| Extension | Count |
|---|---:|
| `.cpp` | 668 |
| `.hpp` | 440 |
| `.json` | 324 |
| `.py` | 306 |
| `.cu` | 184 |
| `.md` | 82 |
| `.cuh` | 46 |
| `.ids` | 28 |
| `.inc` | 18 |
| `.txt` | 15 |
| `.yml` | 12 |
| `.cmake` | 11 |

Additional source or support extensions exist. The `.cu` and `.cuh` totals are preliminary repository-wide counts only; they do not yet identify active CUDA compilation units, generated files, architecture guards, or callers. P0-03 will do that classification.

## 5. Initial subsystem map

| Path | Initial interpretation | Follow-up |
|---|---|---|
| `cmake/` and root `CMakeLists.txt` | Build configuration and architecture selection | P0-02 |
| `src/` | Main implementation source tree | P0-03 and subsystem mapping |
| `include/` | Public/internal headers and shared interfaces | P0-03 onward |
| `serve/` | Serving/runtime-facing implementation | P0-03, P0-07, P0-08 |
| `tests/` | Test sources and fixtures | P0-10 |
| `tools/` | Developer/build/inspection utilities | P0-01 continued, P0-10 |
| `docs/` | Existing project documentation | P0-01 continued, P0-09 |
| `data/` | Repository data and support assets | P0-05, P0-09 |
| `.github/` | CI and repository automation | P0-02, P0-10 |

These interpretations are path-based and provisional. Exact ownership and relationships must be confirmed by inspecting the files and build graph.

## 6. Evidence and confidence

| Finding | Evidence locator | Inspected SHA | Classification |
|---|---|---|---|
| Default branch is `main` | Repository metadata: `default_branch` | N/A | CONFIRMED |
| Main HEAD is `03e897d4...` | `GET /repos/crazrain/basalt/commits/main` | `03e897d4...` | CONFIRMED |
| Root tree SHA is `6721da24...` | Main commit `commit.tree.sha` | `03e897d4...` | CONFIRMED |
| Recursive tree contains 2,361 entries and is not truncated | `GET /repos/crazrain/basalt/git/trees/6721da24...?recursive=1` | `03e897d4...` | CONFIRMED |
| File and extension counts | Recursive tree path/type/extension aggregation | `03e897d4...` | CONFIRMED |
| Directory roles | Directory names only | `03e897d4...` | LIKELY |

## 7. Remaining P0-01 work

This document completes only the baseline snapshot and top-level topology portion of P0-01. P0-01 remains `IN_PROGRESS`.

Remaining bounded investigations:
1. Read repository-specific guidance and project overview (`AGENTS.md`, `README.md`, relevant contributor guidance).
2. Map nested source, CUDA, test, benchmark, and model/documentation directories.
3. Identify build/test/benchmark entry points and distinguish checked-in, generated, and fixture files.

No inference about SM89 compatibility is made in this baseline report. No source, CMake, CI, model, or runtime file was changed.
