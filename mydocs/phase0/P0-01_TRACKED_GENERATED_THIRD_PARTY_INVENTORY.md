# P0-01 — Tracked, Generated, Fixture, and Third-Party Inventory

**Status:** COMPLETE  
**Work package:** P0-01 final investigation unit  
**Inspection date:** 2026-12-08 (Asia/Seoul)  
**Canonical source commit:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Inspection mode:** Read-only Git tree, ignore rules, build declarations, and fixture-source inspection

## 1. Evidence snapshot

| File | Blob SHA | Relevant locator |
|---|---|---|
| `.gitignore` | `b54160e8db10cefa2bece9657a303a221e526cac` | L1-L16 |
| `.gitattributes` | `a28e63595eb453213c228c0378b99903f5054c92` | L1-L4 |
| `.dockerignore` | `289d39b86cf2bf310327af140fff77caa33820be` | L1-L10 |
| `CMakeLists.txt` | `5837ce220d5f27839101a75a4f93296730ae7a2c` | L17, L1155-L1159, L1436-L1439, L1536-L1549 |
| `cmake/models.cmake` | `29e658b532008616d228ffcd7fc90663909a3be8` | L6-L45 |
| `cmake/engine_flags.cmake` | `e68fa2aa5de6781c1a8c9094fd84ef310fa466f7` | L1-L32 |
| `cmake/platform.cmake` | `f7862bcf4bc057fa4abb48e6fa683040eb922d20` | L48-L52 |
| `tools/iq_fixture.py` | `f2183679a406f7e14ef435d45a8cc50be31d60f4` | L1-L17, L100-L140 |
| `tests/models/glm5next/pack_test.cpp` | `110ba042fc8f21459eb521812a251536dd9f6326` | L1-L4, fixture helper |
| `THIRD_PARTY_LICENSES` | `5d9c454eac1a5e6e0d5f10a16558b278d712ab6e` | Project/source attribution sections |

The inventory refers to the same baseline tree SHA `6721da2413dcd20b18093257832e36e396f0c566` used by the other P0-01 documents.

## 2. Git-tracked, ignored, and container-excluded content

### 2.1 Ignored local/generated content

The root `.gitignore` excludes:

- Build and output locations: `build*/`, `/bin/`, `pack/`, `logs/`.
- Local model/runtime material: `/models/`, `/packs/`, `/mtp/`.
- Local development state: `.venv/`, `.ccache/`, Python caches, logs, profiler captures, and OS metadata.

The key distinction is that the Git tree inventory counts checked-in files only. A developer's local model packs, model downloads, build outputs, and profiling files are intentionally outside that count.

### 2.2 Docker build context exclusions

`.dockerignore` excludes `build`, `dist`, `.venv`, `models`, Python caches, `*.basalt`, `*.tar.gz`, and `*.zip`.

The Dockerfile builds binaries from the repository source and installs Python packages into a virtual environment. It copies the resulting binaries, server, tools, data, requirements, and licences to the runtime image. It does not copy locally downloaded model packs into the image; model files are mounted separately at `/models`.

### 2.3 Text and binary handling

`.gitattributes` contains:
- `tests/data/native_experts/** -text` so test copies of native expert files are not newline-translated.
- LF normalization for community preset and benchmark-run JSON files.

The inspected attributes file does not declare Git LFS filters. The recursive Git tree has 2,196 blobs, 165 tree objects, no `commit` entries, and no root `.gitmodules` file. Therefore the inspected baseline uses ordinary tracked tree content rather than Git submodules. This is a statement about the inspected Git tree, not a claim about files present in a developer's local working directory.

## 3. Build-generated files and outputs

The following generated paths are explicitly identified by the build configuration:

| Generated path | Generator | Purpose | Evidence |
|---|---|---|---|
| `${CMAKE_BINARY_DIR}/generated/basalt_version.h` | Root `file(CONFIGURE)` | Project version macro | `CMakeLists.txt` L17 |
| `${CMAKE_BINARY_DIR}/generated/builtin_models.inc` | `cmake/models.cmake` `file(CONFIGURE)` | Compile-time registration list for selected `BASALT_MODELS` | `cmake/models.cmake` L45 |
| `${CMAKE_BINARY_DIR}/generated/engine_flags.inc` | `cmake/engine_flags.cmake` `file(CONFIGURE)` | Sorted engine flag names derived from selected engine/model sources | `cmake/engine_flags.cmake` L8-L32 |
| `${CMAKE_BINARY_DIR}/stamp/basalt_git.h` | `cmake/git_stamp.cmake`, invoked by target `git_stamp` | Build's short Git revision and tracked-file dirty bit | Root `CMakeLists.txt` L1155-L1159; script body |
| `${CMAKE_BINARY_DIR}/iq_fixture/` | CTest fixture setup runs `tools/iq_fixture.py` | Deterministic binary/reference fixtures for i-quant parity | Root `CMakeLists.txt` L1436-L1439, L1536-L1549; script |

The engine-flags generator uses `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)` and records the discovered source set as configure dependencies. The model registration include is derived from `BASALT_MODELS`; it is not a hand-maintained source file.

One build-output exception is intentional: `cmake/platform.cmake` places shipped runtime executables in `<source>/bin` through `basalt_ship_to_bin()` (L48-L52). The root `.gitignore` excludes `/bin/`.

## 4. Test fixtures and generated test packs

### 4.1 Tracked fixtures

The baseline Git tree contains:
- `data/bench/`: 28 tracked `.ids` inputs used by `basalt-bench`.
- `data/profiles/`: 8 tracked `.prof` expert placement profiles.
- `data/draft-vocab/`: 2 tracked vocabulary text files.
- `tests/data/`: 8 tracked fixture files, including native-expert text fixtures, an Inkling merge-ignore TSV, and a synthetic video clip.
- `assets/`: 6 tracked PNG/SVG image assets.

These are repository inputs, not generated build output.

### 4.2 Generated i-quant fixtures

The CMake comments explicitly state that the i-quant parity fixtures are generated rather than shipped. CTest runs `tools/iq_fixture.py` into the current binary directory under `iq_fixture/`; the generator writes paired `.bin` weight blocks and `.f32` reference arrays. A CTest fixture dependency makes generation precede the GPU parity test, including under parallel execution. This avoids modifying the source tree.

The generator requires Python with NumPy and imports the repository's own `tools/ggufq.py` and `tools/gguf_writer.py`; the CMake configuration checks for NumPy and registers or omits these tests based on availability.

### 4.3 Generated model-format test pack

`tests/models/glm5next/pack_test.cpp` describes a tiny generated `.basalt` pack produced by `tools/convert/glm5next_tiny_pack.py`. The default helper writes the temporary pack at `/tmp/glm5next_tiny_test.basalt`; an existing path can be supplied through `GLM5NEXT_TINY_PACK`. This pack is a test fixture and not a shipped model checkpoint.

### 4.4 Community-run writer test

`community_row_test` tests writing a community-run JSON file. Its built-in test uses the platform temporary directory. Its explicit `--apply DIR CASE` mode writes below the directory supplied by the caller. This is an intentional test/tool output path, not a configure-time source-generation step; callers must use a temporary or disposable directory when testing it.

## 5. Third-party and externally supplied material

### 5.1 Third-party code integrated into the repository

`THIRD_PARTY_LICENSES` identifies code that is included, extracted, adapted, or ported, with the relevant source paths and licence text. Examples include:

- ggml / llama.cpp components under `include/basalt/ggml/`, `src/kernels/cpu/ggml/`, and `src/prefill/mmq/`, with adapted kernels elsewhere.
- gguf-py helper code used by the converter/test fixture tools.
- ExLlamaV3 format handling, stb_image, and kernel adaptations from Infernix, NInfer, and other named projects.

The licence inventory also distinguishes some reference-design influences from code copied or adapted. A reference-design attribution must not automatically be classified as vendored source. The exact licence and file-level attribution must be preserved when a kernel or helper is changed.

### 5.2 External tools, packages, and model weights

- `docs/building.md` says the source build fetches no source dependencies. The repository carries the ggml/llama.cpp portions it uses.
- `requirements.txt` and `requirements-test.txt` pin Python packages; installation obtains those packages from package indexes.
- The Dockerfile installs OS packages and pinned Python requirements as part of image construction.
- The README's model setup uses an explicit `hf download` command to retrieve a model pack. Model checkpoints are not part of the baseline source tree and local model directories are ignored by Git and Docker build context rules.
- CUDA toolkit, compiler, CMake, Ninja, Python, and optional runtime libraries are toolchain/system dependencies rather than checked-in source files.

## 6. SM89 investigation implications

1. Do not mistake ignored local model packs or build products for missing source files in the repository baseline.
2. The generated model-registration and engine-flags includes depend on the selected model set. A future architecture port must preserve those configuration-time inputs and not hardcode generated content.
3. The i-quant tests have both a fixture-generation prerequisite and a GPU parity prerequisite; a skip or absent NumPy interpreter is not equivalent to a successful GPU parity run.
4. A test pack generated by a converter can validate loader/format logic without being a downloadable customer checkpoint. Keep synthetic fixture evidence distinct from real-model evidence.
5. Third-party kernel provenance and licence terms are part of the implementation dependency map for P0-04/P0-05, not merely release housekeeping.

## 7. P0-01 final disposition

**P0-01: COMPLETE.** The baseline snapshot, repository policy, nested source/test topology, executable/test/benchmark entry points, tracked fixture inventory, generated outputs, third-party provenance, and external model/toolchain boundaries are documented in the linked P0-01 records.

No source, CMake, workflow, model, fixture, or runtime file was modified. No build, test, benchmark, or inference command was executed.
