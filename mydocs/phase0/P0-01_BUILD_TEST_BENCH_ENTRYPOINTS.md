# P0-01 — Build, Test, and Benchmark Entry Points

**Status:** COMPLETE  
**Work package:** P0-01 subtask — build/test/benchmark entrypoint inventory  
**Inspection date:** 2026-12-08 (Asia/Seoul)  
**Repository baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Inspection mode:** Read-only source and workflow inspection. No build or test command was executed.

## 1. Evidence snapshot

| File | Blob SHA | Relevant locator |
|---|---|---|
| `CMakeLists.txt` | `5837ce220d5f27839101a75a4f93296730ae7a2c` | L27-L67, L1125-L1287 |
| `cmake/models.cmake` | `29e658b532008616d228ffcd7fc90663909a3be8` | Model selection and generated registration |
| `cmake/target_arch.cmake` | `0abecb05ed26d7dd58b554be2b3a37ba1d2d4bc7` | Architecture defaults and validation |
| `docs/building.md` | `8dcc81fb610cf5f4879d054295480ac15a3d3cee` | L18-L22, L35-L78 |
| `.github/workflows/ci.yml` | `3b5fce5517948a95469a5693e44fba04a3edb6d5` | L1-L8, L100-L123, L127-L198 |
| `tools/vision/CMakeLists.txt` | `6811f8196e90f3066a0dd2914f9b9e75dcb59e49` | L1-L5, L30, L63-L75 |
| `src/program/bench_main.cpp` | `42144d3a13b263c77bf261647fb4f572ad8c3e45` | L1-L3, L42-L48 |
| `src/program/probe_main.cpp` | `a9137352e76ef37f099b0d2f7de4801cf9e0e1b2` | L1-L3, L47-L75 |

All files above were read from the canonical baseline commit, not from a moving branch head.

## 2. Main build entry point

The project build is rooted at the top-level `CMakeLists.txt`.

Documented configure/build flow:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build
```

The model selection is required. `cmake/models.cmake` defines the built-in model IDs; `BASALT_MODELS=all` resolves to that list. A selected-out model is not compiled, linked, registered, or tested in that build.

The normal product executables defined by the root build include:

| Target | Source / definition | Role |
|---|---|---|
| `basalt` | `src/program/generate.cpp` plus CLI/generation sources; root CMake L1125-L1147 | Main engine and CLI, including server launch |
| `basalt-bench` | `src/program/bench_main.cpp` and `src/program/quality_suite.cpp`; root CMake L1206-L1218, L1262-L1276 | Standard benchmark and quality-suite driver |
| `basalt-probe` | `src/program/probe_main.cpp`; root CMake L1278-L1287 | Manual machine-rate and cold-decode probe |
| `basalt-vision` | `tools/vision/vision.cpp`; `tools/vision/CMakeLists.txt` L63-L75 | Vision encoder sidecar |

The root project includes `tools/vision/` as a subdirectory. That directory can also be configured independently:

```sh
cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target basalt-vision
```

## 3. CTest registration and test classes

Root CMake behavior:

- `BUILD_TESTING` defaults to `OFF` (`CMakeLists.txt` L27).
- With `BUILD_TESTING=ON`, CMake calls `enable_testing()` (L51-L53).
- All registered tests should use `basalt_cpu_test(...)` or `basalt_gpu_test(...)`. Both helpers call the shared labelled-test function, which calls `add_test` and appends the label (L57-L67).
- CPU tests are intended to run without a GPU or driver; GPU tests require a device. This distinction is explicit in the root CMake comments (L55-L56).
- Some GPU tests set `SKIP_RETURN_CODE 77`, allowing a test with an unavailable optional hardware path to be reported as skipped. This is target-specific, not a global property.

Documented local CTest flow:

```sh
cmake -S . -B build -G Ninja -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build
```

Other documented or CI test entry points are separate from CTest:

| Area | Command / mechanism | Evidence |
|---|---|---|
| Python server tests, documented local invocation | `python -m unittest discover -s serve/tests -t .` | `docs/building.md` L63-L69 |
| Python server tests, hosted CI invocation | `python -m pytest serve/tests -n auto --dist worksteal -q` | `.github/workflows/ci.yml` L112-L116 |
| Web log tests | `node serve/tests/test_web_logs.cjs` | CI L117-L118 |
| Tool tests | Explicit pytest file list under `tools/` and `tools/quality_suite/` | CI L118-L120 |
| Converter tests | `python -m unittest discover -s tools/convert -p "test_*.py"` | CI L121-L122 |
| Migration tests | `python -m unittest discover -s tools/migrations -p "test_*.py"` | CI L123-L124 |

For reproducing the hosted CI gate, the workflow's pytest command is the authoritative invocation for server tests; the local building guide documents a unittest-discovery invocation.

## 4. Hosted CI coverage and its limits

At this baseline, `.github/workflows/ci.yml` defines:

- A lint job with platform-boundary, stderr-logging, and CUDA translation-unit include checks, plus Python server, web, tool, converter, and migration tests.
- A native build/test matrix on Ubuntu x64, Ubuntu Arm64, and Windows 2022.
- A configure step using `BUILD_TESTING=ON`, `BASALT_MODELS=all`, Release, Ninja, and architecture 120 for x64 / 121 for Arm64.
- A separate one-model build job for the model(s) affected by a pull request.
- A test-label completeness check. It enumerates CTest names and verifies every registered test belongs to the CPU or GPU label set.
- The hosted runner has no GPU. The main build job runs `ctest --test-dir build -L cpu -LE avx512 -j 4 --output-on-failure --timeout 300` (CI L194-L198); it does not execute the GPU-labelled tests.

**SM89 consequence:** the current hosted CI does not build a primary SM89 configuration and does not execute GPU tests on an SM89 device. CI-green status alone cannot establish native SM89 kernel correctness or runtime compatibility. A future SM89 validation lane will need suitable hardware or a separate controlled hardware test process. This is a gap in current evidence, not proof that any individual kernel fails on Ada.

## 5. Benchmark and measurement entry points

### 5.1 Standard benchmark — `basalt-bench`

The source identifies this as the standard benchmark. It launches the engine as a child process and drives its stdin/stdout protocol with pre-tokenized fixtures. The stated intent is to keep tokenizer and chat-template changes from moving benchmark inputs. Decode fixtures run in fixed order; prefill uses scaled, cache-busted prompts; an optional quality session reports PPL/KLD.

- Default fixtures are compiled from `data/bench` (root CMake L1270-L1276 and `bench_main.cpp` L42-L48).
- The building guide says to run from the repository root or provide `--fixtures DIR` (`docs/building.md` L78-L78).
- The CMake target depends on both `basalt` and `basalt-device` (root CMake L1262).
- The regular `basalt-bench` target is not itself gated by `BASALT_BUILD_BENCH`.

### 5.2 Probe — `basalt-probe`

The source describes this as a manual first-stage tuner: it asks the engine for machine rates, measures cold decode on the standard fixtures, and prints suggested values. Its usage requires `--model FILE.basalt`; engine flags can be passed after `--`. The source comment states that it prints and saves nothing. It is a diagnostic/probe program, not a CTest suite.

### 5.3 Optional microbench executables

`BASALT_BUILD_BENCH` defaults to `OFF` and is documented as enabling microbenchmark executables when `BUILD_TESTING` is on (`CMakeLists.txt` L28). These are separate from the regular `basalt-bench` executable.

Observed conditional examples in root CMake include:
- `tokenizer_bench` (L1196-L1200).
- `dense_window_bench` (around L1380-L1382).
- `pk_moe_bench` (around L1670-L1674).
- `q4_attn_bench` (around L1930-L1934).
- `native_expert_bench` (around L2700-L2705).

These names are examples from inspected conditional blocks, not an exhaustive benchmark catalogue. Their exact current source/build dependencies belong to the later subsystem inventories.

## 6. Initial validation map for the SM89 port

| Evidence class | Existing entry point | What it can establish | What it cannot establish alone |
|---|---|---|---|
| Build integration | Root CMake build | Selected sources/targets compile for the configured architecture | Runtime correctness on a physical SM89 device |
| CPU unit tests | `ctest -L cpu` | Host logic, parsers, planning, reference and CPU-tier behavior covered by those tests | CUDA kernel execution correctness |
| GPU parity tests | `ctest -L gpu` on suitable hardware | Per-test GPU behavior when the test is actually run | Full model-level quality unless the test explicitly covers it |
| Server/tool tests | pytest, Node, unittest commands | Python API, UI log, conversion, migration, and tool behavior | CUDA device kernel parity |
| Standard engine benchmark | `basalt-bench` | End-to-end engine performance under its fixtures/configuration | Cross-architecture parity without controlled paired runs |
| Manual probe | `basalt-probe` | Machine rates and cold decode measurements | Full correctness or quality-suite acceptance |
| Quality suite | `basalt-bench --quality ...` plus scoring tools | KLD, top-1, PPL ratio against a stored reference | Build compatibility or low-level race/memory safety |

## 7. P0-01 subtask conclusion

**Confirmed:** build, CTest, server/tool test, benchmark, probe, and optional microbenchmark entry points are identified from source, documentation, and CI definitions.

**Unresolved for later phases:** exact full test inventory and per-target source membership; model-specific tests omitted by selected `BASALT_MODELS`; hardware-specific skip/availability semantics; and a future physical-SM89 test lane.

This document records definitions only. No build, test, benchmark, model inference, CI dispatch, or source modification was performed.
