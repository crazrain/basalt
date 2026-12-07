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

## 7. Repository guidance and project constraints

The following project guidance files were read at the same canonical source commit, `03e897d4d5534075733607eddce2e04832d4c213`:

| File | Blob SHA |
|---|---|
| `AGENTS.md` | `ff4184cf4cfba9d0ed075f6b1780db6229b7a25b` |
| `README.md` | `c7be706a9c4150801e4b6ec084ce60720203d73d` |
| `CONTRIBUTING.md` | `2e305dd9b6d5cd591063fa4afcc2a47b7333dd5e` |

### 7.1 Project identity and code boundaries

| Source locator | Confirmed information |
|---|---|
| `AGENTS.md`, opening project description | Basalt describes itself as a local inference engine built for NVIDIA Blackwell (`sm_120`) on Linux and Windows x64. |
| `AGENTS.md`, opening project description | C++/CUDA engine code is in `src/` and `include/`; each model's code is under `src/models/<model>`; the Python server and API are in `serve/`. |
| `README.md`, Requirements | Main x64 platform is Linux x86-64 or Windows x64 with Blackwell compute capability 12.0. GB10/DGX Spark uses compute capability 12.1 on Linux Arm64; N1X integrated graphics is documented for Windows on Arm. |
| `README.md`, Requirements | The documented toolchain includes CUDA 13, CMake 3.24+, Ninja, GCC 13+ on Linux, Python 3.12+, and sufficient host RAM for experts outside VRAM. |
| `README.md`, Quick start | Build uses CMake and Ninja; model selection is controlled by `BASALT_MODELS`; documented executable outputs include `basalt`, `basalt-bench`, `basalt-probe`, and `basalt-vision`. |
| `README.md`, Quick start / server | Serving is launched through `bin/basalt serve --config ...`; the server exposes OpenAI- and Anthropic-compatible APIs. |

### 7.2 Explicit hardware support boundary

`CONTRIBUTING.md` → **Scope** defines a stricter target than generic CUDA support:

- The declared primary compute target is CUDA on Blackwell `sm_120`.
- Split and tensor multi-GPU modes require every participating card to be `sm_120`.
- Older NVIDIA GPUs, including Ada, Ampere, and Hopper, are accepted only in roles that compute no model layers: peer cards holding experts or the `--vision` sidecar encoder.
- Those roles are optional build features, off by default. `-DPEER_ADA=ON` is the documented example; the stated intent is to add their own cubins while leaving the Blackwell path unchanged.
- The same section rejects compatibility layers or architecture branches for other roles.

**SM89 port implication:** native SM89 primary-GPU inference is outside the repository's currently documented contribution scope. It requires an explicit scope/architecture-policy change for this fork or a deliberate upstream policy change. `PEER_ADA` is not evidence of primary-GPU support.

### 7.3 Architecture and code organization rules

From `CONTRIBUTING.md` → **Code structure** and `AGENTS.md` → **Rules**:

- Shared engine code is model-agnostic; model-specific behavior belongs behind adapters, with model-owned code under `src/models/<model>`.
- Shared logic should exist once and take model-specific values as parameters.
- One serving loop handles all requests and models. `serve/` parses, routes, and streams; it must not become model-specific or repair model output.
- Engine tokenization and per-request work belongs in C++; OS/compiler-specific calls belong in the platform layer.
- CUDA translation units should remain small because nvcc compiles each `.cu` on one core. Variant-heavy kernels are split into separate translation units with getters; shared device code belongs in headers without kernels. A `.cu` file should not include another `.cu`.
- Agent workflow rules require reading code, docs, and existing evidence before making claims; designing the end state before coding; checking for duplicate PRs; and never amending or force-pushing commits.
- Remote publishing requires user approval.

### 7.4 Performance, correctness, and change-evidence requirements

From `CONTRIBUTING.md` → **Scope**, **What every change must include**, **Code style**, and **Commits and pull requests**:

- There is one intended fast path, not a collection of user-selectable runtime kernel paths. A/B and diagnostic flags are off by default; environment-variable knobs are not allowed.
- Decode performance has priority: a prefill improvement must also report decode performance.
- Every new or changed kernel requires parity tests using random inputs and real model geometry, compared with the replaced Basalt kernel and a plain CPU reference. Maximum absolute and relative errors must be reported.
- Every kernel change requires a microbenchmark with latency and achieved bandwidth or throughput, plus an end-to-end `basalt-bench` result reporting decode-window latency and passes per second.
- Numerically changed paths require the documented quality suite against the model's BF16 reference, paired against the previous build, with KLD, top-1 agreement, PPL ratio, and error bars.
- Performance comparisons require ABBA measurements in the same session, fixed expert placement, exact candidate/baseline revisions, command/configuration, GPU power limit, and raw or durable evidence.
- New or changed `.cu` files must be timed alone with `nvcc --time`; the project states a clean Release build target under ten minutes on 32 threads.
- Commits must be small and logical, and each commit must build. PRs must include parity, benchmark, quality, and reproducible evidence as applicable.
- Documentation is expected to remain under 300 lines per file, short, stateless, and non-duplicative.

### 7.5 Documentation-scope note

`CONTRIBUTING.md` says not to add notes, scratch files, or generated reports to the upstream project repository. The `mydocs/` tree in this work branch exists because the repository owner explicitly requested a dedicated location for the SM89 port plan and investigation records. It is intentionally isolated from product source, build, runtime, and upstream documentation paths. Before any upstream-facing pull request, this repository-owner planning material must be reviewed separately against the upstream contribution policy; it must not be silently presented as ordinary product documentation.

## 8. Remaining P0-01 work

This work package remains `IN_PROGRESS`. The baseline, repository guidance, and high-level code-boundary portions are recorded. Remaining work:

1. Map nested source, CUDA, test, benchmark, and model/documentation directories.
2. Identify build, test, and benchmark entry points from their actual definitions.
3. Distinguish checked-in source from generated files, fixtures, and vendored/generated data where the tree permits it.

No inference about SM89 kernel compatibility is made by this report. No source, CMake, CI, model, or runtime file was changed.
