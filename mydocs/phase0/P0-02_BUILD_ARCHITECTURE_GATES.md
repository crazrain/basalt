# P0-02 — CMake Primary CUDA Architecture Selection

**Status:** PARTIAL — atomic investigation 1 recorded; P0-02 remains open  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope of this record:** root CMake entry and `cmake/target_arch.cmake` only. This is not the complete P0-02 architecture-gate inventory.

## Findings

### P0-02-A01 — Root project selects the architecture policy module

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:1-16`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** Before `project()`, the root file sets `_basalt_cuda_arch_default=ON` only when `CMAKE_CUDA_ARCHITECTURES` was not supplied. It then enables CUDA as a project language and includes `cmake/target_arch.cmake` immediately after `project()`.
- **SM89 implication:** A caller-provided architecture is not silently replaced by the platform default; it proceeds into the target-architecture validation module.

### P0-02-A02 — Platform default is SM120 or SM121

- **Status:** CONFIRMED
- **Path / locator:** `cmake/target_arch.cmake:7-22`
- **Blob SHA:** `0abecb05ed26d7dd58b554be2b3a37ba1d2d4bc7`
- **Observed:** `BASALT_ARM64` is derived from the target CPU architecture. If the caller did not provide a CUDA architecture, the module force-sets `CMAKE_CUDA_ARCHITECTURES=121` for Arm64 and `120` otherwise.
- **SM89 implication:** On the user's x86-64 Ada host, the default is SM120, not SM89. This default alone is not the whole restriction; the following allowlist is decisive.

### P0-02-A03 — Primary architecture allowlist rejects SM89

- **Status:** CONFIRMED
- **Path / locator:** `cmake/target_arch.cmake:24-34`
- **Blob SHA:** `0abecb05ed26d7dd58b554be2b3a37ba1d2d4bc7`
- **Observed:** The module strips CMake suffixes such as `-real` and `a`, then accepts only capability `120` or `121`. It also rejects a list containing more than one distinct capability. On success it defines `BASALT_CUDA_CC` and `BASALT_CUDA_ARCH_A=${BASALT_CUDA_CC}a-real`.
- **SM89 implication:** Supplying `CMAKE_CUDA_ARCHITECTURES=89` fails at configure time. This is a build-system gate, before kernel compilation or runtime device selection.

### P0-02-A04 — PEER_ADA is explicitly an additional peer-kernel path

- **Status:** CONFIRMED (documented intent at root CMake level)
- **Path / locator:** `CMakeLists.txt:27-35` and `CMakeLists.txt:58-65`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** `PEER_ADA` defaults OFF and is described as compiling peer-tier kernels for `sm_89` in addition to `sm_120`. The nearby architecture comment states main kernels are built for `sm_120` and the primary `CMAKE_CUDA_ARCHITECTURES` must be one capability, 12.0 or 12.1.
- **SM89 implication:** The option's documented purpose does not make SM89 a valid primary target. The exact target-level compilation assignments and all `PEER_ADA` consumers remain to be traced in a later atomic task.

### P0-02-A05 — CUDA toolkit minimum is an independent configure gate

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:63-65`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** Configuration terminates when `CMAKE_CUDA_COMPILER_VERSION` is below 13.0.
- **SM89 implication:** Even after an architecture policy change, the documented current build requires CUDA 13.0 or newer. Whether the complete SM89 port needs a different toolkit floor is unresolved and must be assessed against the APIs/kernels.

## Current conclusion

The root configuration has a hard primary-GPU allowlist of one compute capability, either 12.0 or 12.1. SM89 is only mentioned here as an optional peer-kernel architecture. Native SM89 primary support therefore requires an intentional build-policy redesign; toggling `PEER_ADA` is insufficient.

## Unresolved follow-ups

1. Trace target-level `CUDA_ARCHITECTURES` and `BASALT_CUDA_ARCH_A` assignments, including model and kernel libraries.
2. Enumerate every `PEER_ADA` reference and establish exactly which source files/targets receive SM89 code generation.
3. Trace compile definitions and runtime architecture checks that consume `BASALT_CUDA_CC`.
4. Check CI and packaging architecture lists for independent SM120/SM121 gates.

No source, build configuration, workflow, model, or runtime files were changed. No configure, build, test, benchmark, or inference command was run.

## Atomic investigation 2 — target-level CUDA architecture assignment

**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`

### P0-02-A06 — Most CUDA targets inherit the primary architecture

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:887-900` (kernel libraries), `CMakeLists.txt:2425-2450` (MMQ and prompt libraries)
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** `kernels` and `mmq` are defined as CUDA static libraries without an explicit target `CUDA_ARCHITECTURES` override in the inspected blocks. The project-level `CMAKE_CUDA_ARCHITECTURES` therefore governs their ordinary CUDA compilation. This is also the case for multiple CUDA model libraries in the root file unless a target-specific property is set.
- **SM89 implication:** These ordinary targets do not become SM89-capable merely because peer-only files are compiled with an additional SM89 code-generation option.

### P0-02-A07 — A-variant targets are explicitly specialized to the primary Blackwell architecture

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:343`, `CMakeLists.txt:899`, `CMakeLists.txt:2462-2530`, `CMakeLists.txt:2642`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** Several libraries and parity targets set `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}`. The variable is generated in `cmake/target_arch.cmake:34` as `${BASALT_CUDA_CC}a-real`. Examples include `inkling2_experts`, `kernels_tile`, `prefill_fp8`, `fp8_tma`, `window_gemm`, `prefill_fp4`, `prefill_mxfp8`, `prefill_i8`, and `prefill_q8`.
- **SM89 implication:** On the current accepted primary architectures, these become `120a-real` or `121a-real`; they are not Ada targets. The code comments associate several of these targets with block-scaled MMA, NVFP4, or SM120a-specific instruction use. An SM89 port cannot simply substitute 89 into this A-variant variable.

### P0-02-A08 — PEER_ADA adds SM89 code generation to a fixed source-file list

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:823-867`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** When `PEER_ADA` is enabled, CMake defines `BASALT_PEER_ADA=1` and appends `--generate-code=arch=compute_89,code=sm_89` to a fixed list of peer-oriented translation units. The block appears before the relevant targets are created, as its comment requires.
- **SM89 implication:** This is additive code generation for selected source files, not a global change to `CMAKE_CUDA_ARCHITECTURES` or the A-variant targets. The peer list includes selected expert, MMQ, quantization, sampler, elementwise, and model-specific peer-share files; it does not establish complete SM89 primary coverage.

### P0-02-A09 — Peer-only source exceptions extend beyond the main PEER_ADA list

- **Status:** CONFIRMED
- **Path / locator:** `CMakeLists.txt:941-944`, `CMakeLists.txt:2565-2570`
- **Blob SHA:** `5837ce220d5f27839101a75a4f93296730ae7a2c`
- **Observed:** Additional conditional blocks append explicit SM89 code generation to `q80_vhead.cu` and to the `peer_share_parity.cu` test when `PEER_ADA` is enabled.
- **SM89 implication:** The peer architecture footprint is distributed across multiple CMake blocks, not fully represented by the central source-file list alone. A complete PEER_ADA source inventory still needs a dedicated pass over all CMake files and runtime consumers.

### Target-level conclusion

The build has two distinct compilation lanes:

1. **Primary lane:** targets inherit the validated single-capability `CMAKE_CUDA_ARCHITECTURES`, with selected Blackwell-specialized targets explicitly using the corresponding `a-real` architecture.
2. **Peer lane:** selected source files receive an additional explicit `sm_89` code-generation option under `PEER_ADA`.

This confirms that peer SM89 code is a narrow additive lane layered onto a Blackwell primary build. It is not a reusable global SM89 primary configuration.

### Remaining work

- Enumerate every `PEER_ADA` source exception and its consuming target/runtime call path.
- Inspect other CMake modules and model-specific CMake files for target architecture overrides.
- Trace `BASALT_CUDA_CC` compile-time guards and runtime device capability checks.

No source, build, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference command was run.
