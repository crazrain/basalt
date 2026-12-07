# P0-03 — Device Header, Core, Vision, Test and Tool Map

**Status:** COMPLETE — all tracked CUDA paths and device headers have a role class and target ownership  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Scope:** Complete the 46-header map and classify CUDA translation units outside the model/shared-kernel call-graph reports.

## 1. Complete device-header classification

The recursive Git tree contains 46 `.cuh` files. The directory groups and roles below account for all tracked headers.

### 1.1 Public/shared kernel headers — 14

| Header | Role |
|---|---|
| `include/basalt/kernels/doorbell.cuh` | Device-side release/acquire doorbell word operations and bounded spin helper |
| `expert_plan.cuh` | Template device helper that compacts/group-plans routed expert entries |
| `gdn_commit.cuh` | Device helpers for committing GDN convolution/history state |
| `head_proxy.cuh` | Head proxy weight packing, tile scoring and candidate reduction; source has TMA marker path |
| `kv_cells.cuh` | Generic typed pointer/offset calculation for KV cells |
| `kv_fp4.cuh` | FP8/NVFP4 code/scale conversion, decode and Hadamard helper |
| `kv_k8v5.cuh` | K8V5/Q8/Q5 cache-row layouts, quantize/store/dequant helpers |
| `mma_f16.cuh` | Shared FP16/BF16/FP8 fragment loads and `mma.sync` helper; includes `ldmatrix` |
| `mqa_chunk.cuh` | Templated sparse-MQA chunk score/value accumulation and chunk merge |
| `narrow_bf16.cuh` | Narrow-format conversion helpers for FP8/E2M1 and BF16 |
| `q80p.cuh` | Q80 proxy/screen row decoding and block-code extraction |
| `q80p_dot.cuh` | Q80 proxy dot/reduction helpers over Q80 row blocks |
| `q8_1_fm.cuh` | Q8_1 fast-math quantization/store implementation using CUDA inline floating-point instructions |
| `silu.cuh` | Shared SiLU quotient helper |

### 1.2 FP8 TMA and prompt quantization headers — 3

| Header | Role |
|---|---|
| `include/basalt/kernels/fp8_tma/common.cuh` | Vector load/store, shared-memory address, L2 policy, copy/TMA and synchronization primitives |
| `include/basalt/kernels/fp8_tma/fp8_gemm.cuh` | FP8 A8 GEMM schedule templates and TMA split-K schedule types |
| `include/basalt/prefill/i8_rows.cuh` | INT8 row quantization and warp/block reduction helpers |

The FP8/TMA headers contain `cp.async`, `ldmatrix`, TMA and synchronization implementation details. Their exact minimum compute capability and guarded fallbacks must be established in P0-04.

### 1.3 Shared CUDA implementation headers — 7

| Header | Role |
|---|---|
| `src/kernels/cuda/expert_tile.cuh` | Tiled expert gate/up and down compute; NVFP4/FP8 conversion, `cp.async` and MMA helpers |
| `expert_tma.cuh` | Producer/consumer TMA expert-tile pipeline with mbarrier coordination |
| `gu2.cuh` | Quantized gate/up row loading, integer dot products and format-specific decode |
| `nvfp4_grouped_mma.cuh` | Grouped NVFP4/MXFP8 matrix-fragment load and integer `mma.sync`; uses mbarrier/TMA helpers |
| `philox.cuh` | Device-side Philox counter RNG helper used by sampler kernels |
| `window_gemm.cuh` | Decode-window NVFP4/BF16/Q8 product kernel; staged `cp.async` weights and BF16 MMA |
| `window_gemm_sliced.cuh` | Sliced-K decode-window product specialization with staged `cp.async` |

### 1.4 Model-specific headers — 13

| Model/path | Header | Role |
|---|---|---|
| DeepSeek-V4.1 | `src/models/deepseek41/kernels/cache_rows.cuh` | KV/cache row quantization, FP8 and E2M1 value/scale representation |
| Gemma 4 | `src/models/gemma4/kernels/attn_split.cuh` | Prompt attention chunk boundaries and split metadata |
| Inkling 2 | `src/models/inkling2/kernels/attn_mma.cuh` | Shared-memory fragment load and FP16 MMA helper (`ldmatrix`) |
| Inkling 2 | `src/models/inkling2/kernels/prep.cuh` | Attention preparation, convolution/KV row prep and FP8/NVFP4 store helpers |
| Qwen4Exp | `attn_chain_bound.cuh` | Bounded mbarrier wait/abort helper |
| Qwen4Exp | `attn_chain_kernel.cuh` | Attention-chain geometry, bulk async transfer and mbarrier; SM90 conditional path |
| Qwen4Exp | `dec_moe.cuh` | Main decode MoE route/glue/VRAM device code; guarded SM90 TMA path |
| Qwen4Exp | `dec_moe_host.cuh` | Host launch dispatch, peer function selection and decode MoE format/shape gate |
| Qwen4Exp | `dec_moe_kernels.cuh` | Route, wait and test device kernels |
| Qwen4Exp | `dec_moe_peer.cuh` | Cooperative persistent peer expert-window kernel |
| Qwen4Exp | `dec_moe_prelude.cuh` | Includes shared `iq_kernels.cu`, `gdn_window.cu` and `dec_moe.cuh` device implementations into peer variant TUs |
| Qwen4Exp | `resident_plan.cuh` | Device-side resident expert plan helper |
| Qwen4Exp | `smem_opt_in.cuh` | Dynamic shared-memory opt-in helper |

The exact Qwen4Exp peer header-to-TU relationship is recorded in `P0-03_QWEN4EXP_KERNEL_CALL_GRAPH.md`. The source-level `.cu` inclusion in `dec_moe_prelude.cuh` is intentional device-code reuse, not a link-time dependency.

### 1.5 MMQ headers — 8

| Header | Role |
|---|---|
| `src/prefill/mmq/mma.cuh` | MMQ fragment loading and matrix multiply helpers; includes `ldmatrix` |
| `mmq.cuh` | Main MMQ tile/layout/configuration, format dispatch, shared-memory and NVFP4 handling |
| `mmq_common.cuh` | Shared MMQ constants, CUDA device/PDL helpers and common format utilities |
| `mmq_config.cuh` | Format/shape-specific MMQ tile configuration |
| `mmq_load_tiles.cuh` | Quantized weight tile unpack/decode/load implementations, including NVFP4 |
| `mmq_vec_dot.cuh` | MMQ vector dot implementation over quantized tiles and MMA helpers |
| `quantize.cuh` | MMQ Q8_1 activation quantization and SwiGLU+quantize declarations |
| `vecdotq.cuh` | Quantized format unpack and scalar/vector-dot decode helpers |

The MMQ headers are shared by prompt MMQ and the peer prompt `PeerShare` route. They expose multiple Q formats, FP4 scaling and MMA/ldmatrix paths. The peer codegen subset and its runtime call sites are cross-referenced in P0-02 and P0-03 other-model maps.

### 1.6 Vision header — 1

- `src/vision/vision_kernels.cuh`: public CUDA launch declarations for image patch embedding, positional encoding, layernorm, QKV epilogue, attention and residual/activation functions.

**Count check:** 14 public/shared + 3 FP8/INT8 + 7 shared implementation + 13 model-specific + 8 MMQ + 1 vision = **46 tracked `.cuh` files**.

## 2. Core CUDA runtime translation units

Root `CMakeLists.txt:803`, SHA `5837ce220d5f27839101a75a4f93296730ae7a2c`, puts three TUs in the `core` static library:

| TU | Role | Observed entrypoints |
|---|---|---|
| `src/core/device.cu` | CUDA device inventory, device summaries, PCIe/NVML rates, memory probes and one-word poison test | `device_count`, `device_summary`, `device_pci_bus_id`, `device_rates`, `device_memory`, `devices_allocate`; contains `poison_kernel` |
| `src/core/pinned.cu` | Pinned/file-backed RAM loading and async host-to-device transfer paths | Host-side copy/read staging; no `__global__` definition found in this TU |
| `src/core/region_copy.cu` | Gather/scatter arbitrary device memory regions into/from a packed buffer | `region_copy_kernel`, `region_copy`, `regions_gather`, `regions_scatter` |

These are runtime infrastructure dependencies rather than model-specific math kernels. The device and region-copy paths are relevant to multi-GPU, snapshot/checkpoint and memory-transfer behavior; no special SM89 guard was identified in the sampled source. P0-08 will map their ownership/synchronization in detail.

## 3. Vision CUDA ownership and test boundary

The two common vision CUDA TUs are owned by the `vision_cuda` target in `tools/vision/CMakeLists.txt`, SHA `6811f8196e90f3066a0dd2914f9b9e75dcb59e49`:

- `src/vision/encoder_cuda.cu`: host-side CUDA encoder lifecycle, image-weight staging, device arena/slots and cuBLAS-backed tower orchestration; contains a minimal `probe_kernel`.
- `src/vision/vision_kernels.cu`: patch embedding finish, rope table, BF16 layernorm, QKV epilogue, attention, bias/residual, GELU and copy kernels. Contains FP16 MMA and `ldmatrix`.
- `vision_kernels.cuh`: launch API for those operations.

Root CMake adds `tools/vision` as a subdirectory at line 1211. Models including Hy4-flash, Qwen4Exp and Inkling link `vision_cuda`; DeepSeek's separate `deepseek41_vision` target uses its own `vision/encoder.cu` and links `vision_core`.

The image-encoder parity CUDA TU `tests/vision/cuda_parity.cu` is declared conditionally by `tools/vision/CMakeLists.txt` under `BUILD_TESTING`. It is a validation executable, not a production kernel source.

DeepSeek also has a model-specific `src/models/deepseek41/vision/encoder.cu` in `deepseek41_vision`; the associated `vision/parity.cpp` and `reserve_test.cpp` are C++ tests, not extra CUDA TUs.

## 4. CUDA test and tool translation-unit boundary

### 4.1 Test-only CUDA translation units

The 9 paths under `tests/` are:
- `tests/kernels/doorbell_abort_test.cu`
- `tests/kernels/fp8_a8_gemm_test.cu`
- `tests/kernels/narrow_bf16_parity.cu`
- `tests/kernels/red_control.cu`
- `tests/kernels/silu_parity.cu`
- `tests/model/batch_graph_memory_test.cu`
- `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu`
- `tests/prefill/peer_share_parity.cu`
- `tests/vision/cuda_parity.cu`

Three more test-only CUDA translation units live beside model sources and must not be misclassified as production:
- `src/models/deepseek41/kernels/cache_rows_parity.cu` — declared by `kernels.cmake` as `ds41_cache_rows_parity`.
- `src/models/inkling2/kernels/kv_int8_parity.cu` — `inkling2_kv_int8_parity`.
- `src/models/inkling2/kernels/kv_nvfp4_parity.cu` — `inkling2_kv_nvfp4_parity`.

Therefore the path-based tracked CUDA classification is:
- **171 production CUDA TUs**
- **12 test-only CUDA TUs**
- **1 tooling CUDA TU**
- **184 total**

Some parity tests are only created under `BUILD_TESTING`; their presence in the Git tree does not imply production target membership. The full CMake test list includes additional C++ parity/test programs, outside this `.cu` count.

### 4.2 Conversion tool CUDA TU

- `tools/convert/fp4q_cuda.cu` is a standalone FP4Q row converter, not an engine production target.
- Its file header documents direct `nvcc -O3 -fmad=false -arch=sm_120` compilation into a DLL.
- The TU defines `fp4q_kernel` and exported init/row conversion functions. It currently has a hard-coded SM120 compile recipe in its source comment, so it is a separate utility portability item, not proof of an engine-wide SM120 requirement.

## 5. P0-03 completion and handoff

**P0-03 is COMPLETE.** The full tracked `.cu` and `.cuh` path universe is classified into:
- shared kernel libraries;
- model production kernel targets;
- core and vision runtime libraries;
- test-only parity/validation programs, including parity TUs stored under model source directories;
- standalone conversion tooling.

The report set now joins the shared CUDA map, Qwen4Exp runtime call graph, six other model call graphs, the 46-header inventory, and core/vision/test/tool target ownership. All 184 tracked CUDA TUs have a role class; all 46 device headers have a functional category.

P0-04 owns exact minimum-SM and architecture-guard analysis. P0-05 through P0-09 own quantization, attention/KV, MoE, memory and model-specific compatibility decisions. No SM89 compatibility conclusion is inferred from this inventory.

No source, build configuration, workflow, model, or runtime files were modified. No configure, build, test, benchmark, or inference operation was run.
