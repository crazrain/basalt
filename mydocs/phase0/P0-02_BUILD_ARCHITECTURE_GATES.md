# P0-02 — CMake Primary CUDA Architecture Selection

**Status:** COMPLETE — primary architecture policy and companion target/CI/release matrix finalized  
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

## Atomic investigation 3 — model CMake and peer-device runtime boundary

**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`

### P0-02-A10 — Model-specific CMake modules retain the primary A-variant policy

- **Status:** CONFIRMED
- **Paths / locators:**
  - `src/models/deepseek41/kernels/kernels.cmake:3-9`
  - `src/models/qwen4exp/qwen4exp.cmake:1-66`
- **Blob SHAs:** `2e4bf9f18389cc0b3d48266b0c6bb0326106ad7d`; `0f9495223a70197a92f65229731f615421f7967e`
- **Observed:** DeepSeek's `deepseek41_kernels` and Qwen4Exp's FP8 mix target explicitly use `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}`. Qwen4Exp's main kernel target contains the peer decode translation units, but does not set a separate target-wide SM89 architecture; the per-source flags are supplied by the root-level `PEER_ADA` block.
- **SM89 implication:** Model-local CMake does not introduce a separate SM89 primary build lane in these inspected modules. Model kernels still participate in the same primary architecture policy, with peer source exceptions layered on top.

### P0-02-A11 — Peer runtime is a secondary CUDA device, not primary-device substitution

- **Status:** CONFIRMED (for the PeerExperts component)
- **Paths / locators:**
  - `include/basalt/core/peer_experts.hpp:35-37`
  - `src/core/peer_experts.cpp:170-190`
  - `src/core/peer_experts.cpp:141-160`
- **Blob SHAs:** `b8511d07013bff78b2d5b0788576713a0e20a16a`; `d17aff75a74ee969485dc31e7f90d3c51081626e`
- **Observed:** `include/basalt/core/peer_experts.hpp:35-37` contains a `--peer-device N` comment, but that comment is stale relative to the current public CLI. The active user-facing selectors are `--gpu`, `--gpu-mode peer`, and optional `--gpu-share`; model startup derives internal peer ordinals from the selected card list. `PeerExperts::prepare` validates that its internal CUDA ordinal is at least 1 and below the process-visible device count, then allocates peer-side resources under that device context.
- **SM89 implication:** The runtime component assumes device 0 is primary and the peer is a distinct secondary device. The current selector/runtime path confirms that `PEER_ADA` adds a peer-only capability; it does not make an Ada card eligible as the primary device. The `--peer-device` text is a stale source comment, not the current public option.

### P0-02-A12 — CUDA architecture assignments in model modules are not exhaustive

- **Status:** PARTIAL
- **Paths / locators:** `src/models/deepseek41/kernels/kernels.cmake:3-9`; `src/models/qwen4exp/qwen4exp.cmake:1-66`; root `CMakeLists.txt:1-2867`
- **Observed:** The model CMake modules inspected here show explicit A-variant assignments, while several ordinary CUDA libraries inherit the root architecture. The root file contains the additional specialized assignments already enumerated in A07. This pass did not yet prove every target's effective architecture across every included CMake module and generator behavior.
- **SM89 implication:** Treat the architecture map as a verified sample and not yet as a complete target matrix. A later exhaustive inventory is needed before designing a replacement policy.

### Runtime boundary conclusion

The evidence supports two separate roles:
- device 0 is the primary inference device after the selected list is narrowed into `CUDA_VISIBLE_DEVICES`;
- `--gpu` plus `--gpu-mode peer` selects secondary cards; `--gpu-share` optionally controls their relative share;
- model startup maps those selected cards to internal peer ordinals, and the peer runtime rejects ordinal 0 as a peer.

The Ada support currently documented by the build therefore cannot be interpreted as native single-GPU SM89 inference support.

### Remaining work

- Complete the exhaustive mapping between every `PEER_ADA` source exception, the model `peer_ada` declarations, and the model's runtime kernel paths.
- Complete the target-by-target primary CUDA architecture inventory; A12 remains PARTIAL.

No source, build, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference command was run.

### P0-02-A13 — Current CLI/server selection to peer-kernel execution path

- **Status:** CONFIRMED for the selection and Qwen4Exp peer path; model-wide source-exception matching remains open.
- **Baseline:** `03e897d4d5534075733607eddce2e04832d4c213`
- **Paths / blob SHAs:**
  - `src/program/cli/arguments.cpp` — `0179b25045fd0be077bc54f87ba3d695e1491726`
  - `include/basalt/program/options.hpp` — `6bfbac7e2774cfa6b0e9dc6a2903df127bba5174`
  - `src/program/generate/configure.cpp` — `6562c01a9d7d4ab9b8b11bda41c113e68f6dfef8`
  - `src/program/cli/gpu.cpp` — `43793c3ecbf78805ad275cf8d4973c4405fefb22`
  - `src/program/gpu_select.cpp` — `b25fd4513a3101a76f5071454691ebf44fef3534`
  - `serve/config.py` — `9acca0456913ce972bbf4e78e7f7d3cdf0c1504d`; `serve/server.py` — `ae7e37b405d7204cfab9fc378ef4d219e2288b5d`
  - Qwen4Exp: `src/models/qwen4exp/adapter.cpp` — `a98ce864d74e01db2d9fb8ec1e029b5bb85216c8`; `load/qfn_run.cpp` — `1e7e2885f649762e082d9293fbf8c828aad3fb45`; `load/resident_plan.cpp` — `b58b268ac6e0c934af74b353c72ead7b10e92520`; `load/token_path.cpp` — `a6944af0c2c328722a695b25286e9d86aaedf835`; `load/peers.cpp` — `72eb598e75db6ce863e5459adc15788afa568a46`
  - Runtime: `src/models/qwen4exp/decode/expert_dispatch.cpp` — `9155d08afdf1e567f0c488cdf7675025c48184d0`; `src/models/qwen4exp/prefill/peer.cpp` — `fc9a3cee23d982b2e47ec009bf76a5cf332dda5c`; `src/core/expert_tier.cpp` — `63a670fc107814fc7e97158a9f7778df9f07665f`
- **Observed — public option and selector:**
  1. `src/program/cli/arguments.cpp:111-114` parses `--gpu`, `--gpu-mode`, `--gpu-share`, and `--gpu-plan`; `--peer-reserve-mib` is a separate resource setting. `CommonOptions` stores the three GPU selectors.
  2. `src/program/generate/configure.cpp:20-30` runs `cli::select_gpus` before model loading. `src/program/cli/gpu.cpp:18-78` parses the list/mode, discovers visible cards, applies the shared checks, narrows the CUDA view, and constructs `GpuCards`.
  3. The narrowed `GpuCards::Card.device` is a process-local CUDA ordinal: the first selected card is ordinal 0, later cards are 1+. This is not necessarily the physical `nvidia-smi` index.
  4. `src/program/cli/gpu.cpp:104-109` enables peer access for ordered card pairs after the CUDA view is narrowed.
- **Observed — SM89 policy gate:**
  - `src/program/gpu_select.cpp:174-186`: `gpu_main_supported` requires this build's primary compute capability; only `gpu_peer_supported` adds SM89 when `BASALT_PEER_ADA` is defined.
  - `src/program/gpu_select.cpp:226-274` applies the main-card gate before validating subsequent cards; SM89 is accepted as a later card only in `peer` mode.
  - `src/program/gpu_select.cpp:280-305` additionally checks the model's `GpuModes::peer_ada` declaration. A globally accepted SM89 peer is still refused for a model that does not declare SM89 peer kernels.
  - **Consequence:** `PEER_ADA` does not relax the primary-card gate. `--gpu 1,0` with an SM89 first card is rejected even when the second card is a supported Blackwell GPU.
- **Observed — server path:**
  - `serve/config.py:657-661` exposes `--gpu`, `--gpu-mode`, and `--gpu-share` as server settings; server config accepts the corresponding model-entry keys.
  - `serve/server.py:217-224, 243-275` obtains the engine's GPU plan, records the chosen device sequence, and forwards a narrowed `--gpu` plus mode/share to the engine. The server does not implement a separate `--peer-device` selector.
- **Observed — Qwen4Exp peer runtime:**
  1. `src/models/qwen4exp/adapter.cpp:50` declares a peer mode and `peer_ada=true`.
  2. `load/qfn_run.cpp:154-156` derives `peer_devices` from `o.gpus.peers()` and sets `peer_device` to the first internal peer ordinal. It also turns off prompt *layer-stage* splitting on an older-architecture peer, because those layer kernels are primary-architecture-only; that does not disable the separate expert-peer path.
  3. `load/token_path.cpp:24-33, 310-312` creates the `PeerExperts` objects and the model's `TierPeers` driver. `load/resident_plan.cpp:108-145` prepares the peer deal and calls `TierPeers::peer_open(o.gpus)`.
  4. `load/peers.cpp:18-20, 28-49` opens each peer with `PeerExperts::prepare`, describes an expert deal, and fills the selected peer slots.
  5. Decode uses the peer tier through `decode/expert_dispatch.cpp:261-275, 360-370` (`launch` then `finish`). Prompt expert-row sharing has a separate `Prefill::set_peer` path in `prefill/peer.cpp:81-113`.
- **Observed — shared block-peer runtime:** `src/core/expert_tier.cpp:127-134` invokes `peer_open(s_.gpus, err)` as part of `ExpertTier::open`; its `peer_card` implementation opens the peer's `PeerExperts` storage with `open_plain`. This is the common peer driver used by block-deal models, including GLM-5.3-Flash.
- **Model declarations cross-check:** inspected adapters declare `peer_ada=true` for DeepSeek-V4.1, Hy4-flash, Qwen4Exp/Flash-Next, and GLM-5.3-Flash. ERNIE-5.5, Inkling 2 Mini, and Qwen3.8-27B do not set this fourth field. This agrees with `docs/configuration/gpus.md:185-186`, but `docs/architecture/multi-gpu.md:180` names only Flash-Next and GLM-5.3-Flash; treat the latter line as incomplete until reconciled.
- **SM89 implication:** the full path is a *second-device peer lane*: public selection -> primary/peer architecture gates -> narrowed local ordinals -> model-specific peer hooks -> peer expert storage and execution. The SM89 card never replaces device 0 as the inference primary.
- **Unresolved:** match every root-level `PEER_ADA` per-source codegen exception to the exact runtime kernels and all `peer_ada=true` model declarations. This is the next focused source-inventory task.

No source, build, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference command was run.

## Atomic investigation 4 — PEER_ADA source exceptions mapped to runtime paths

**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`

### P0-02-A14 — Exact inventory and role classification

- **Status:** PARTIAL — peer execution paths are confirmed for the major model-specific groups; some files in the broad codegen list do not have a confirmed SM89 peer kernel caller.
- **Primary evidence:** root `CMakeLists.txt`, blob SHA `5837ce220d5f27839101a75a4f93296730ae7a2c`.
- **Inventory count:**
  - The main `PEER_ADA` source-property list contains **38 entries / 37 unique CUDA translation units**.
  - `src/prefill/mmq/instances/mmq_nvfp4.cu` is listed twice in that property list. The repeated path is a duplicate entry, not evidence of a separately declared target or second object.
  - A separate `PEER_ADA` block adds `src/models/qwen4exp/kernels/q80_vhead.cu`; another adds `tests/prefill/peer_share_parity.cu`.
  - Total unique source files receiving these peer-related SM89 additions: **39** (37 main-list files + Qwen4 vocabulary head + peer-share parity test).
- **CMake locators:** `CMakeLists.txt:820-864`, `941-945`, `2560-2569`.

### Confirmed peer execution groups

| Source group | Runtime evidence | Classification |
|---|---|---|
| `qwen4exp/kernels/dec_moe.cu` + four `dec_moe_peer_q*_m*.cu` variants | `Verifier::dm_begin` launches `dec_moe_peer_launch` on the peer device; the host wrapper selects the four variant entrypoints | **CONFIRMED peer decode** |
| `prefill/moe_mmq.cu`, `mmq_host.cu`, `mmq/quantize.cu`, 20 unique `mmq/instances/*.cu` files | `PeerShare::products` runs MMQ products and activation quantization on its peer stream; model callers include Qwen4Exp, DeepSeek-V4.1, and Hy4-flash | **CONFIRMED peer prompt products** |
| `kernels/cuda/iq_kernels.cu` | `PeerExperts::arm` invokes `quantize_q8_1_rows_copy` and `native_expert_grouped`; both are implemented in this TU | **CONFIRMED peer expert compute** |
| `kernels/cuda/elementwise.cu` | `PeerExperts::arm` invokes `wait_word` and `scatter_rows_f32`; both are implemented here | **CONFIRMED peer synchronization/output staging** |
| `deepseek41/prefill_ffn.cu` | `prefill_ffn.cpp` builds a `PeerShare::Layer` callback that invokes `swiglu_split_clamped` on peer rows | **CONFIRMED DeepSeek peer prompt activation** |
| `hy4flash/kernels/ops.cu` | `hy4flash/session.cpp` builds its peer `PeerShare::Layer` callback using `swiglu_split_clamped` | **CONFIRMED Hy4-flash peer prompt activation** |
| `qwen4exp/kernels/q80_vhead.cu` | `decode/verify/head_split.cpp` copies vocabulary rows to `dm_->pdev` and launches `q80p_vhead`, fetch, and list operations there | **CONFIRMED Qwen4 peer vocabulary-head split** |
| `tests/prefill/peer_share_parity.cu` | CMake describes its second-card SwiGLU and marks it for SM89 when `PEER_ADA` is enabled | **CONFIRMED test-only peer path** |

### Source-level details and evidence

- **Qwen4 decode peer:** `src/models/qwen4exp/decode/verify/expert_execution.cpp:10-73` constructs `DmPeerArgs` and calls `dec_moe_peer_launch` under the peer device context. `src/models/qwen4exp/kernels/dec_moe_host.cuh:285-310` selects `dm_peer_fn_q0_m0`, `q0_m1`, `q1_m0`, or `q1_m1`. The four tiny variant TUs each return the corresponding `dm_peer_kernel<Q2,MIX>` instantiation.
- **Qwen4 local VRAM path:** `src/models/qwen4exp/decode/verify/record_moe.cpp:120-130` calls `dec_moe_vram` for the verifier's local VRAM tier. The peer device has its separate `dm_peer` ring path. No direct call to `dec_moe_vram` on the SM89 peer was located; its inclusion in the broad PEER_ADA list is therefore **UNRESOLVED as peer-required codegen**, not proof of peer execution.
- **Qwen4 persistent MoE path:** `pk_moe.cu` defines `pk_moe_experts`; the explicit call site located is `tests/models/qwen4exp/kernels/pk_moe_bench.cpp`. No production model-runtime caller was located in this pass. Classify its reason for PEER_ADA compilation as **UNRESOLVED / benchmark-visible**, not confirmed peer runtime.
- **MMQ peer prompt path:** `src/prefill/peer_share.cpp:149-180` gathers peer activation rows, runs `mmq::Product`, invokes the layer's activation callback, quantizes the hidden rows, and runs the down product. `src/models/qwen4exp/prefill/peer_experts.cpp:16-71`, `src/models/deepseek41/prefill_ffn.cpp:503-551`, and `src/models/hy4flash/session.cpp:2865-2884` provide concrete model callbacks and call paths.
- **Generic peer expert path:** `src/core/peer_experts.cpp:426-462` runs Q8_1 row quantization, grouped native expert compute, and mapped-row scatter under `On(device_)`. The quantizer/grouped kernels are in `iq_kernels.cu`; `wait_word` and `scatter_rows_f32` are in `elementwise.cu`.
- **DeepSeek and Hy4 activation kernels:** `src/models/deepseek41/prefill_ffn.cpp:503-520` wires the DeepSeek callback; `src/models/hy4flash/session.cpp:2865-2884` wires Hy4's callback. Both execute inside the peer-share product pipeline, not merely a primary-card model path.
- **Qwen4 vocabulary head:** `src/models/qwen4exp/decode/verify/head_split.cpp:80-126` prepares buffers and copies the peer's vocabulary weight slice to `dm_->pdev`, then performs the head share on that device.
- **MMQ format breadth:** the main CMake list includes 20 distinct per-format instance files. NVFP4 is explicitly annotated as an integer per-16-scale peer dot path with no FP4 tensor cores. This is a useful concrete Ada strategy: the peer path need not rely on Blackwell FP4 Tensor Cores for those expert products.

### Broad-list entries not yet justified as peer-required

- `dec_moe_vram.cu`: its confirmed caller is the local VRAM-tier branch in `record_moe.cpp`; no peer-device caller found.
- `pk_moe.cu`: explicit invocation found in its benchmark, but no production runtime call site found.
- `quantize_act.cu`: this file implements Q8_0 activation quantization; the confirmed `PeerExperts` path uses Q8_1 quantization from `iq_kernels.cu`. A separate SM89 peer caller was not confirmed.
- `sampler.cu`: sampling kernels are present in the peer codegen list, but sampling occurs after the model's peer expert results are joined; no peer sampling call was identified.
- `wait_abort.cu`: the inspected TU contains host-side mapped abort-word allocation/access and no `__global__` kernel definition. It is multi-device control support, but the added SM89 device-code requirement is not established by this file itself.
- `mmq_host.cu`: it supplies the MMQ host-side CUDA glue and function loading; it participates in the peer MMQ call path, but it is not itself a peer arithmetic kernel.
- The six entries above are not to be deleted or changed in Phase 0. Their compile-list presence may be intentional for shared code, future use, or build consistency; the exact necessity is unresolved.

### Architecture implication

The source inventory supports several distinct classes rather than one undifferentiated “Ada kernel set”:
1. **Peer execution kernels:** direct second-device expert, prompt, and vocabulary-head work.
2. **Shared host/runtime support:** dispatch, mapped-memory coordination, and MMQ host glue.
3. **Broadly compiled or test/benchmark code:** present in the SM89 list without a confirmed production peer-device caller.

This is important for a future SM89-primary design: the first class can offer reusable Ada-compatible algorithms, but it does **not** establish that the primary attention, dense, KV, sampler, or full-model decode stack is SM89-ready. A primary port must independently inventory and validate those paths.

### P0-02 package status

**P0-02 is COMPLETE.** The companion [Build Target, CI, Release, and Container Matrix](P0-02_BUILD_TARGET_CI_RELEASE_MATRIX.md) closes the target-level architecture inventory and CI/release/container propagation review. It also records the exact PEER_ADA source list and distinguishes confirmed peer execution from broad-list entries whose individual compile rationale is still unresolved.

The unresolved rationale for six broad-list entries is explicitly retained for P0-11; it is not treated as evidence that those files execute on an SM89 peer. The primary-versus-peer architecture boundary is now unambiguous.

No source, CMake, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference command was run.
