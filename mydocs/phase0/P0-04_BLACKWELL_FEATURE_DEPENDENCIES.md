# P0-04 — SM90+ Feature Dependencies and SM89 Alternatives

**Status:** PARTIAL — Qwen4Exp plus selected DeepSeek, Inkling, ERNIE, GLM, Hy4 and Gemma paths inspected; full runtime/shape matrix remains  
**Inspection baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Reference port:** `nixcat-dev/adamant` Ada port commit `043b67fa02b4b8552872b1969aafc7741b6f0898` (2026-11-02)

## 1.1 Model identity correction and SM89 investigation scope

The current Basalt tree contains **two distinct Qwen model integrations on one internal architecture path**:

1. **Qwen3.8-Flash-Next** — the earlier architecture-preview checkpoint (official release 2026-08-26), mapped by Basalt to `qwen4exp` and shape `kFlash`.
2. **Qwen4-35B-A3B** — the newest Qwen4 model track (official release 2026-12-04; Basalt 0.7.0 records it joining on 2026-12-05), mapped by Basalt to the same internal `qwen4exp` adapter but shape `kA3b`. The source adds A3B-specific GDN middle-chain and fused hyper-connection translation units, and has a Qwen4 tokenizer/chat encoder and model-specific pack/vision paths.

This shared internal ID is an implementation reuse boundary, not a claim that the two checkpoints are identical. **Qwen4-35B-A3B is the first SM89 target.** Its SM89 status must be established independently; a Flash-Next kernel or shape result cannot be inherited without checking the A3B instantiation and callsites. A3B-specific work starts first and must not wait for completion of the Flash-Next track.

Evidence locators:
- `include/basalt/models/qwen4exp/shape.hpp`: `kFlash`, `kMoe`, `kA3b`.
- `src/models/qwen4exp/kernels/mid_chain_a3b.cu` and `hc_fused_a3b.cu`: A3B-specific instantiations.
- `serve/models/qwen4.py` and `serve/models/qwen4_encoding.py`: Qwen4-specific chat protocol and segment encoder.
- `docs/models/index.md` and `docs/models/qwen4-35b-a3b.md`: separate model registry rows and model-specific features.
- Git history: the Qwen3.8 shared-engine merge/reapply is commit a2fe116193147ab950f2394a14ab8accdf59b894 (2026-12-03); A3B shape is commit 106cac10711c1bf10a864eaaa6465680398328d8 (2026-12-03); A3B middle-chain instantiation is commit a9e55be2a75e700b4f5e9d51d9baca252d146ea7 (2026-12-04).

The investigation priority is **Qwen4-35B-A3B (`kA3b`) first**. Qwen3.8-Flash-Next (`kFlash`) is a secondary comparison/regression track and must not gate the A3B investigation. GLM-5.3-Flash and DeepSeek-V4.1 remain excluded; ERNIE-5.5, Hy4-flash and Gemma 4 remain deferred; Inkling 2 remains undecided. Language/text inference is the initial gate; vision/video and draft acceleration are separate capability gates. PLE remains required wherever the checkpoint uses it.

## 1. Executive finding

Native SM89 primary-GPU support remains a viable engineering target. The current Basalt source is not ready to run on SM89 by changing only `CMAKE_CUDA_ARCHITECTURES`: several production paths still select kernels whose device bodies are compiled only for SM90+ or explicitly trap below SM90, and some model dispatch gates check format/shape but not the GPU capability.

The most important distinction is that **Ada supports FP8 and INT8 Tensor Core operations, but it does not support the SM90+ TMA, Thread Block Cluster, or distributed-shared-memory facilities used by a number of current pipelines**. Ada also lacks the native FP4 Tensor Core operation used by the current NVFP4 prompt path. These differences call for alternate schedules and kernels, not abandonment of the model formats.

The current CUDA Programming Guide's compute-capability matrix lists FP8 and INT8 Tensor Core acceleration for 8.9, but not FP4; it lists Thread Block Clusters, Distributed Shared Memory and TMA for 9.0+, not 8.x. It also lists a 99 KiB maximum shared-memory allocation per block for 8.9. See [NVIDIA CUDA Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). The guide also documents hardware-accelerated global-to-shared `memcpy_async` from compute capability 8.0, while TMA is introduced at 9.0: [Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) and [Asynchronous Data Copies / TMA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html).

## 2. Ada capability boundary

| Facility / datatype | SM89 status | Port implication |
|---|---|---|
| FP16 / BF16 Tensor Core MMA | Supported | Reuse where existing kernel uses SM80+ `mma.sync` and Ada-compatible layouts |
| INT8 Tensor Core MMA | Supported | Strong candidate for dense and quantized fallback kernels |
| FP8 Tensor Core | Supported | FP8 weights/activations may remain viable; TMA-dependent schedules need an alternate staging path |
| Native FP4 Tensor Core / MXF4-NVF4 block-scaled MMA | Not supported | Do not dispatch the current native FP4 instruction on Ada; use integer MMQ, supported-format conversion, or another Ada kernel |
| `cp.async` global-to-shared | Supported from SM80 | Suitable building block for replacing TMA pipelines |
| Thread Block Clusters | Not supported on 8.9 | Cluster kernels need independent-CTA or multi-kernel decomposition |
| Distributed Shared Memory / cluster shared mapping | Not supported on 8.9 | `map_shared_rank` and cluster barriers need a different data exchange strategy |
| TMA / bulk tensor and bulk async copies | Not supported on 8.9 | Replace with `cp.async`, ordinary loads/copies, or staged multi-kernel execution |
| SM90 grid dependency control / PDL | Not supported on 8.9 | Current PDL wrapper already has a plain-launch fallback; preserve its memory-ordering contract |

This is an architectural feature matrix, not a claim that every existing kernel is automatically compatible merely because it uses a supported datatype or instruction family. The calling code, tile sizes, shared-memory requirements and exact instruction forms still matter.

## 3. Source-level dependency matrix

### 3.1 TMA, bulk-copy pipelines and tensor maps

| Current Basalt path | Source evidence | Ada assessment | Required direction |
|---|---|---|---|
| FP8 A8 GEMM | `src/kernels/cuda/fp8_gemm.cu:110-178`, SHA `ec29588273f1ab14b05b0acd24e091216299571b` | Main `gemm()` path launches TMA schedules. A non-TMA `launch_fp8_a8_mma` variant exists for a limited SwiGLU schedule, but this is not yet a general fallback for all shapes/entrypoints. | Retain FP8 arithmetic; provide a complete non-TMA schedule and dispatch on device capability. |
| Fused HC read | `src/models/qwen4exp/kernels/hc_fused.cu:1670-1700,1990-2075`, SHA `5d85c16b905ef78d12c9171da75b317e37209ae7` | Its device probe requires `major == 12`; the implementation constructs tensor maps and uses bulk tensor copies. It will not select this fast path on SM89. | Use a true Ada HC read implementation, not the SM120-only fused TMA route. |
| Expert tile TMA | `src/kernels/cuda/expert_tma.cuh:277-325`, SHA `084dd2cee2ce6bd916655a62ffe2938ce1bab158` | `gate_up_tma` and `down_tma` compile their work only for `__CUDA_ARCH__ >= 900`; the lower-architecture body traps. | Use the existing non-TMA expert tile/MMQ/native grouped kernels where they cover the same format; otherwise build an Ada staging schedule. |
| Qwen decode VRAM TMA | `src/models/qwen4exp/kernels/dec_moe.cuh:1410-1551`, SHA `662d5ce828e1d9c9a3b6eba6af65cf8dd395db2b`; host dispatch `dec_moe_host.cuh:407-430`, SHA `df829d0ba4d81bb94dd85401a751e53566764b5a` | A TMA implementation is explicitly SM90+, and the host rejects `kind == 1` when that implementation is not built. A non-TMA `dm_vram_pair_launch(..., false, ...)` path also exists. However the current verifier's `DecMoe::vram` field is initialized to -1 in `expert_resources.cpp:111`; its active positive-kind selection has not been located in this pass. | Keep the non-TMA implementation as a candidate, but finish tracing the selector before claiming this is an active default runtime path. |
| Decode dense Tensor Core | `src/models/qwen4exp/kernels/dense_tc.cu:378-495` and other launch bodies, SHA `a64cbad359580b741ad2f85c0d611fb6d3809550` | Several device bodies compile only at SM90+ and use bulk async copies/mbarriers; the SM89 branch of the kernel wrapper is an explicit trap. | Replace this schedule with Ada-compatible `cp.async` + supported MMA or route to another proven projection backend. |

**Important:** disabling TMA alone is insufficient when the surrounding kernel still executes an SM90-only instruction or relies on cluster/DSM coordination. Each pipeline must have its whole producer/consumer and synchronization contract replaced.

### 3.2 Thread Block Clusters and distributed shared memory

| Current Basalt path | Source evidence | Current fallback state |
|---|---|---|
| Qwen GDN recurrence | `src/kernels/cuda/gdn_window.cu:199-210,492-506,543-550`, SHA `44e41cc1b94a07fc3e287214daaa9258adfe5db0` | Cluster kernels are conditionally excluded below SM90. A separate `rec_split_kernel`, `rec_split_seg_kernel` and `dec_gdn_rec_split` / `dec_gdn_rec_seg_split` implementation exists, but ordinary call sites do not always select it. |
| Qwen HC8 gated-residual | `src/models/qwen4exp/kernels/hc8_gr.cu:300-384`, SHA `3d3e8a2c62fc9e43f886a5dd0c219a8983b1aad0` | `hc8_down_kernel` uses `__cluster_dims__(MAX_HC,1,1)` and cluster shared memory. The host entrypoint has no SM89-specific CTA fallback. |
| DeepSeek indexer | `src/models/deepseek41/kernels/attn_index.cu:270-325`, SHA `22f3e50ef94291338bba874cbf366290e67e5a96` | `index_key_kernel` explicitly distributes one projection across a cluster and reads partials with `map_shared_rank`. A complete Ada launch alternative has not been confirmed. |
| Inkling fused window attention | `src/models/inkling2/kernels/attn.cu:1440-1535`, SHA `dc90697a276b0d7b0a26f4e2fb3af543310a0476` | `attn_fused_kernel` uses an 8-CTA cluster to prepare, split and merge attention. Other multi-kernel attention paths exist, but the exact Ada selection gate needs tracing. |
| Qwen HC fused / TMA path | `src/models/qwen4exp/kernels/hc_fused.cu` | It is already excluded by its SM120-only runtime probe; the subsequent HC8 fallback is itself cluster-based (see §4.2). |

A cluster fallback must preserve cross-CTA reduction order, state ownership, barriers and output layout. Replacing `map_shared_rank` with a local barrier is not sufficient when the algorithm depends on data produced by another CTA.

### 3.3 Dense TC and GDN dispatch: confirmed Ada blocker

The current Qwen verifier has an important runtime-selection gap:

- `include/basalt/kernels/gdn_window.hpp:114`, SHA `f48b87b2978ac700d013c2821dab1f89ba5f0e0a`, defines `dec_gdnf_mode()` as the fixed value **3**.
- `src/models/qwen4exp/decode/verify/record_gdn.cpp:85-109,128-179`, SHA `4829652a77dc9ebf8f352576f2cafaf8a6c7b9a5`, uses format/shape support to determine `pair_ok` and then calls `dense_tc_pair` when it is true.
- `src/models/qwen4exp/kernels/dense_tc.cu:1511-1528,1589-1608` checks supported types, widths, alignment and shared-memory size. Those support functions do not check compute capability.
- `dense_tc.cu`'s actual kernel bodies are SM90-gated; the older-architecture device body traps. This is therefore not a safe SM89 dispatch contract.
- The normal GDN recurrence lambda in `record_gdn.cpp` calls `dec_gdn_rec` or `dec_gdn_rec_seg`. The split implementations are used only in specific branches. The ordinary cluster kernels are the default path when the split branch is not selected.

**Conclusion: CONFIRMED compatibility gap.** The current verifier can satisfy its format/shape tests and still enter an SM90-only Dense TC/cluster path. Phase 1 must add capability-aware dispatch and use the existing split recurrence where correct, while providing an Ada Dense TC alternative or a format-compatible generic projection path. A mere SM89 CMake allowlist change would not fix this.

### 3.4 HC8 fallback: confirmed gap with an older Ada precedent

- `src/models/qwen4exp/kernels/hc_fused.cu:1810-1814` returns `hc8_enabled() == true`; its TMA fused route separately requires `major == 12`.
- `src/models/qwen4exp/kernels/fused_gr_body.inc:658-711`, SHA `190e484b6fdddd18a69368a0294b352d21c0b01a`, tries `hc8_gr_read_multi` before the older per-kernel fallback for single-token and multi-token reads.
- `hc8_gr_read_multi` launches the current cluster-based `hc8_down_kernel` and `hc8_up_kernel` for its supported layouts; there is no SM89 capability gate on the `hc8_enabled` decision.

**Conclusion: CONFIRMED compatibility gap.** When the SM120 TMA fused-HC path rejects an Ada device, the fallback can still choose a cluster-based HC8 implementation. It needs an Ada variant or a dispatch to a genuinely non-cluster path.

The older Ada implementation in Adamant demonstrates one viable design: independent CTAs compute HC8 down/up tiles with local shared-memory reductions, avoiding the cluster's remote shared-memory exchange. This is a useful algorithmic precedent, not a source file to copy: current Basalt has newer shapes, call graphs and arithmetic contracts that require fresh mapping and parity.

### 3.5 NVFP4 prompt experts: confirmed format dispatch gap

- `src/models/qwen4exp/prefill/experts.hpp:95-106`, SHA `bce1948351604078e58cc36d58c393226d98d142`, sets `fp4_l` from the expert format, tail-scale metadata and token threshold. The decision does not check the active GPU capability.
- `src/prefill/moe_fp4.cu:40-65`, SHA `9afbc6b000ef5165fa0aa36994b07b0f00f1b665`, defines the native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X...` operation.
- `expert_fp4.cpp:14-80`, SHA `dd17c2e00c63a694758f08a3ad3698163400204e`, sends this path through `fp4::run_batch`; `fp4::tma_fits` only determines whether an additional TMA down-product staging path fits. Turning that boolean off does not replace the FP4 Tensor Core instruction.
- `expert_mmq.cpp:14-46`, SHA `cf1e16dc1967666c10824f7c3e45c435b6250546`, contains the alternative MMQ setup: Q8_1 activation quantization plus grouped integer MMQ products when `fp4_l` is false.

**Conclusion: CONFIRMED compatibility gap.** The current NVFP4 selection is format/length-based rather than architecture-based. On SM89 it must avoid the native FP4 Tensor Core path and route NVFP4 blobs through a supported integer MMQ or conversion implementation. The on-disk NVFP4 format need not necessarily change.

The Adamant Ada documentation explicitly describes this strategy: NVFP4 prompt experts use integer MMQ, with different activation rounding and larger scratch requirements. That is a concrete trade-off to validate with quality and long-prompt memory tests, not a claim of bitwise equivalence.

### 3.6 PDL and sampler: reusable fallbacks already present

| Feature | Evidence | SM89 status |
|---|---|---|
| Programmatic dependent launch (PDL) | `include/basalt/kernels/pdl.hpp:1-100`, SHA `753d568cdafe7e81d3cda8890b0cde6167e458e3` | **CONFIRMED fallback.** Device `pdl_wait` / `pdl_launch_dependents` compile to no-ops below SM90; `launch_pdl` checks both device capability and kernel binary support and uses an ordinary launch where PDL is unavailable. Preserve the documented read-after-write/wait contract. |
| Cluster greedy argmax | `src/kernels/cuda/sampler.cu:168-187,1556-1593,1666-1675`, SHA `af4fff579c2a2f71a1f45df70f01e9cc5c568e53` | **CONFIRMED fallback.** Cluster kernels are trap stubs below SM90; the host launcher requires device major >=9, a compatible kernel binary and cluster occupancy. The normal sampler continues with its single-block path when the cluster path is not selected. |

These are positive examples of the desired design: capability is checked at the point of dispatch, and a fully valid non-cluster implementation remains available. Adamant's earlier removal of PDL from some paths should not be copied wholesale when current Basalt already has a guarded plain-launch fallback.

### 3.7 FP8: keep the datatype, replace TMA schedules where necessary

SM89 supports FP8 Tensor Core acceleration according to NVIDIA's compute-capability table. The limitation is the current transfer/schedule implementation, not FP8 as a datatype.

- `src/kernels/cuda/fp8_gemm.cu:110-178` exposes both TMA and a non-TMA `launch_fp8_a8_mma` route, but the ordinary `gemm()` wrapper chooses TMA schedules. The non-TMA path is currently visible for a limited SwiGLU schedule, not yet a full general replacement.
- `src/models/qwen4exp/kernels/hc_fp8_mix.cu` is built around the FP8 TMA utilities and requires its own Ada schedule review.
- FP8 support must therefore be classified per entrypoint and matrix shape. Do not disable all FP8 formats simply because the current FP8 GEMM wrapper uses TMA.

### 3.8 Other-model feature and fallback review

The following pass extends the callsite review beyond Qwen4Exp. It separates actual SM90-only execution from ordinary SM80+ MMA code and from paths that already have a fallback.

| Model / source | Observed feature and dispatch | SM89 finding |
|---|---|---|
| DeepSeek-V4.1 — `src/models/deepseek41/kernels/attn_index.cu:284-305,1650-1667`, SHA `22f3e50ef94291338bba874cbf366290e67e5a96` | `index_key_kernel` uses `__cluster_dims__(kKeyBlocks,1,1)`, `this_cluster()` and `map_shared_rank`. The `index_keys` wrapper launches it directly, without a compute-capability branch. | **CONFIRMED gap.** The index-key compression path has a mandatory cluster kernel at this entrypoint. It needs an Ada implementation, e.g. a non-cluster projection/reduction schedule, or a dispatch to a proven alternative. The ordinary BF16 MMA/ldmatrix score kernels are a separate SM80-friendly path. |
| Inkling 2 — `src/models/inkling2/kernels/attn.cu:1467-1475,1745-1752,2280-2350`, SHA `dc90697a276b0d7b0a26f4e2fb3af543310a0476` | `attn_fused_kernel` is an 8-CTA cluster and reads peer CTA partials using `cluster.map_shared_rank`. `attention_window` selects this fused path for eligible INT8 windows (up to three rows and cluster-split constraints), then launches it with cluster dimensions. The branch checks format, row count, segment use and MMA-plan selection, but does not gate on compute capability or cluster support. | **CONFIRMED gap.** An eligible short INT8 window can take the fused cluster path on SM89. A separate `decode_prepare` + `attention_decode` path exists for other shapes/formats; the current selector does not choose it merely because clusters are unavailable. Add an explicit capability branch to force the ordinary multi-kernel path on Ada, or create an independently-CTA implementation. |
| ERNIE-5.5 — `src/models/ernie55/kernels/hca.cu:538-560,855-890`, SHA `f39e5de39b55984e031988554d9dcfecbd33636f` | HCA's head-dimension-512 attention MMA path is compiled for `__CUDA_ARCH__ >= 800`; it checks the shared-memory opt-in/availability and otherwise runs `hca_attention_gqa512_kernel`. Other head dimensions use a regular CTA kernel. | **CONFIRMED SM89-friendly kernel design** for this attention entrypoint: SM89 satisfies the SM80 guard, with a non-MMA fallback if the MMA resource probe fails. This does not independently prove every ERNIE operation or model feature is validated. |
| ERNIE-5.5 — `src/models/ernie55/kernels/mla_dsa.cu:1819-1898,1898-1940`, SHA `3da6d068d19ed31f4d1c5e74ceb764c9eb07f831` | DSA indexer uses SM80+ Tensor Core score kernels and has a fast non-MMA path in its lower-architecture branch. Preabsorbed MLA attention attempts the SM80+ MMA implementation only when the dynamic shared-memory probe succeeds; otherwise it launches the GQA512 kernel. | **CONFIRMED SM89-friendly dispatch pattern.** The MMA instruction family is SM80+, and a block-per-head GQA fallback exists. Verify numerical parity/resource limits on Ada during implementation. |
| GLM-5.3-Flash — `src/models/glm5next/kernels/kpool.cu:14-104`, SHA `c1d736ca1a11e3a78470685f0a8ce439a3673144` | `kpool_compress_kernel`, `kpool_stage_kernel` and `kpool_pend_kernel` are ordinary CTA kernels; the inspected file contains no TMA, Cluster or distributed shared-memory operation. | **LIKELY Ada-friendly** for this pooled-indexer unit. The earlier P0-03 note that `kpool.cu` contained TMA markers was incorrect; direct source inspection did not find such a marker. GLM's separate KDA and sparse MLA paths still require their own feature review. |
| Hy4-flash — `src/models/hy4flash/kernels/mla.cu`, SHA `070c7d0f5506cebdc79934a5000d9c457a4b4f75`; `kernels/indexer.cu`, SHA `6e0410a2ecfe10040f32127419553724277add78` | The inspected MLA attention is a normal CTA/chunked kernel. The indexer uses FP16 `mma.sync` but no Cluster or TMA operation was found in the inspected files. | **LIKELY Ada-friendly** for these two kernel groups. Hy4's model-specific PEER_ADA compile remains the prompt SwiGLU callback; primary MLA/indexer still need end-to-end shape and launch validation. |
| Gemma 4 — `src/models/gemma4/kernels/attn_mma.cu:1-100`, SHA `a874793839f547d18d608a3df20ea7ad564fb70e`; `attn.cu`, SHA `b596cc56ce05d5d1a29f16c99ff0a54e28193cd3` | The inspected MMA attention uses FP16 `mma.sync`, `ldmatrix` and ordinary `cp.async`; no TMA, Cluster or distributed shared-memory use was found in these files. | **LIKELY Ada-friendly** at the primitive level (SM80+ path). Gemma remains single-card by adapter declaration; the full prompt/decode geometry and shared-memory resource limits still need validation. |

The distinction between PDL and Cluster remains important: `launch_pdl` correctly becomes an ordinary launch below SM90, but that does not make a kernel using `__cluster_dims__`, `this_cluster()` or `map_shared_rank` valid on SM89.

**Cross-model result:** DeepSeek's index-key generation and Inkling's eligible short INT8 fused-window path are now confirmed Cluster dispatch gaps. ERNIE demonstrates that useful SM80+ MMA paths can keep their tensor-core implementation on Ada with a regular CTA fallback. Hy4/Gemma's inspected paths look Ada-compatible at the primitive level; they remain LIKELY rather than model-wide compatibility verdicts.

## 4. Adamant: proven SM89 precedent, but an older Basalt generation

Adamant proves that a Basalt-derived Qwen inference engine can be built and exercised on an RTX 4090 with an SM89-primary target. It is not a patch set for the current Basalt source tree.

### 4.1 What the port demonstrated

The historical Ada retarget commit is [`043b67fa02b4b8552872b1969aafc7741b6f0898`](https://github.com/nixcat-dev/adamant/commit/043b67fa02b4b8552872b1969aafc7741b6f0898), dated 2026-11-02. Its commit description records these architectural changes:

- Native FP4 expert tensor instructions replaced with integer MMQ operations.
- Tensor-map/TMA staging replaced by local asynchronous-copy staging.
- Distributed shared-memory / cluster exchange replaced by block-local or multi-kernel decomposition.
- Some dependent-launch pipelines changed to ordered launches.
- Device selection and tests retargeted to compute capability 8.9.

That commit reports an RTX 4090 Release build, 67/67 CPU tests, 94/94 GPU tests, and successful memcheck/synccheck/racecheck for the stated test scopes. These are results for that historical Adamant source and its specific fixtures; they are not validation results for the current Basalt tree.

Adamant's own [Ada execution and validation report](https://github.com/crazrain/adamant/blob/main/docs/precision/ada.md) still marks end-to-end quality and performance gates as open. It reports numerical changes from its NVFP4-to-MMQ route and increased scratch use for larger prompts.

### 4.2 Why direct source transplantation is unsafe

A tree/blob comparison between Adamant `main` (`23eb5fb9da20bcc309afd7861fb674886ca9ac1e`) and the pinned current Basalt source found 924 paths present in both trees, but only 253 shared paths have identical Git blob IDs; 671 shared paths differ. There are also 1,272 paths only in the current Basalt tree and 166 only in Adamant.

The same-path Qwen4Exp comparison is especially divergent: 211 common paths, 30 identical blobs, 181 changed blobs, plus 36 current-Basalt-only Qwen4Exp paths. This is a design-history comparison, not a compatibility proof.

**Use Adamant for algorithmic precedents, test design and known trade-offs. Do not copy its older Qwen/CMake implementation as if it were a current-Basalt patch.** Every candidate must be reconciled against the current source's shape tables, model adapters, prompt/decode call graphs, data layouts, and exact arithmetic contract.

## 5. Prioritized SM89 work candidates

| Priority | Current gap | Existing asset / precedent | Required Phase 1 design item |
|---|---|---|---|
| P0 | Qwen Dense TC / GDN mode selects SM90-only kernels without a compute-capability gate | Existing split GDN kernels; Adamant integer-MMA Dense TC | Add explicit Ada dispatch and a non-TMA Dense TC implementation; route GDN through split recurrence where needed |
| P0 | HC8 fallback is cluster-based after the SM120-only fused HC path rejects the device | Adamant's block-local HC8 implementation | Port/rebuild the local-CTA HC8 algorithm against current Basalt shapes and prove parity |
| P0 | NVFP4 prompt path is selected without an architecture gate | Existing MMQ integer expert path; Adamant's NVFP4-to-MMQ strategy | Select MMQ on SM89 before allocating/quantizing FP4 scratch; quantify rounding, memory and performance changes |
| P0 | DeepSeek index-key compression launches a Cluster kernel without a capability branch | Existing per-block key-row and score kernels; split/serial key projection design | Replace the cross-CTA partial exchange with an Ada-safe decomposition and prove index-key parity |
| P0 | Inkling short INT8 windows can select the 8-CTA fused attention kernel without a Cluster capability check | Existing `decode_prepare` + `attention_decode` multi-kernel route | Force that route on SM89 or add an independent-CTA fused variant; validate 1–3 row windows and FP16/FP8/INT8/NVFP4 cache formats |
| P1 | FP8 GEMM and HC-FP8 schedules depend on TMA in their normal route | FP8 is supported on SM89; some non-TMA MMA wrappers already exist | Complete non-TMA scheduling and runtime entrypoint selection |
| P1 | Remaining Qwen QSA/mid-chain and GLM KDA/sparse-MLA paths need exact guard and format coverage | Existing non-cluster score/attention routes in some subsystems | Finish callsite-by-callsite dispatch review and map each shape/format to an Ada implementation |
| P1 | Qwen VRAM TMA `kind==1` path lacks a proven Ada selector | Non-TMA decode VRAM kernel family exists | Trace who assigns `DecMoe::vram` and ensure the selected kind cannot request unavailable TMA |
| P2 | 99 KiB SM89 per-block shared-memory ceiling can invalidate Blackwell tile assumptions | Smaller CTA tiles and more stages/kernels | Audit every opt-in shared-memory request and resource/occupancy calculation |

## 6. Remaining P0-04 evidence required

This report is deliberately **PARTIAL**. The following work remains before P0-04 can close:

1. Extend the runtime caller/guard matrix to the remaining model-specific paths and Qwen QSA/mid-chain variants. DeepSeek index-key generation and Inkling's eligible short INT8 fused-window path are already confirmed Cluster gaps; ERNIE's HCA/DSA and the inspected Hy4/Gemma kernels have SM80-friendly paths or fallbacks.
2. Trace `DecMoe::vram`'s positive-kind selector; the inspected `dm_init` sets it to -1, so do not assume the TMA VRAM kernel is active in the default verifier.
3. Finish FP8 and QSA/MLA non-TMA alternative coverage by exact shape and format.
4. Map the current Qwen model shapes separately: Flash-Next (`kFlash`), Qwen4-35B-A3B (`kA3b`) and the compiled Qwen4-MoE geometry (`kMoe`). Trace each shape-specific kernel instantiation, caller and launch contract to its Ada replacement; do not transfer a result between shapes.
5. Record per-kernel shared-memory, block/cluster geometry, numerical reduction-order and capture constraints for the eventual Phase 1 design.
6. Link the final feature results into P0-05 quantization, P0-06 attention/KV, P0-07 MoE, P0-08 memory and P0-09 model compatibility.

No C/C++/CUDA source, CMake, workflow, model artifact or runtime behavior was changed. No configure, build, test, benchmark or inference operation was run for current Basalt during this investigation.

## 3.9 Qwen4Exp QSA projection and middle-chain fusion

This pass adds two Qwen4Exp execution paths that were not sufficiently represented in the earlier feature matrix.

| Path | Source evidence | Dispatch / fallback finding | SM89 classification |
|---|---|---|---|
| QSA half-query projection | `src/models/qwen4exp/kernels/qsa_mid.cu:16-120,132-208`, SHA `df947d45b308a7fc31e65453679b0540b12641fd` | `qproj_half_kernel` executes `qproj_half_block` only for `__CUDA_ARCH__ >= 900`, and explicitly traps on lower device images. The block uses TMA bulk copies, mbarriers and cluster-scope mbarrier initialization fence. `qsa_qproj_half_supported` checks dense-TC support, type, shape, alignment, SM count and tile sizing, but does not query compute capability. The public launcher calls that predicate and then launches the kernel. | **CONFIRMED kernel incompatibility and dispatch gap.** An SM89 image cannot execute this kernel body safely if the caller selects it. The remaining caller-side selection and non-QSA projection alternative must be mapped before deciding whether this blocks an entire QSA configuration or only this optional fused optimization. |
| Qwen GDN middle-chain fusion | `src/models/qwen4exp/kernels/mid_chain.cu:102-104`, SHA `2ee512c8428138663ecb0714faeb6dba11cd5c5e`; host init at lines 645-680 | `k_mid` has its entire device implementation inside an SM90+ compile guard and has no lower-architecture body in the inspected definition. Its implementation uses TMA tensor maps, bulk global-to-shared copies and mbarriers. However, `mid_chain_init` first checks `hc_fused_supported()`, SM count and opt-in shared-memory capacity; on a rejected device it leaves the fused path disabled and logs that unfused kernels run. The exact SM89 behavior of `hc_fused_supported()` and all unfused GDN kernels remains to be traced. | **CONFIRMED SM90-only fused kernel; fallback candidate exists, runtime safety UNRESOLVED.** Do not treat the init fallback message as proof that every unfused GDN stage is SM89-compatible. |
| Qwen middle-chain support predicate | Same `mid_chain.cu`, lines 691-749 | `mid_chain_supported` depends on per-device init state and argument/shape checks. It does not independently test architecture. The init-time `hc_fused_supported()` gate is therefore a critical part of its safety contract. If future changes bypass init or make that gate broader, the SM90-only kernel could become selectable. | **UNRESOLVED integration contract.** Phase 1 must make architecture eligibility explicit at the public dispatch boundary, not rely on incidental initialization side effects. |

The QSA middle projection is structurally related to the Dense TC implementation, but it is a distinct launcher and should be tracked as its own call path. The fact that `launch_pdl` has a pre-SM90 ordinary-launch fallback does not make the QSA kernel itself compatible: its TMA/mbarrier body is separately guarded and traps below SM90.

## 3.10 GLM-5.3-Flash KDA and sparse MLA: ordinary-CTA paths

The GLM KDA and sparse MLA kernels were inspected directly rather than inferred from model naming or their mathematical algorithms.

| Path | Source evidence | Observed implementation | SM89 classification |
|---|---|---|---|
| KDA single-step recurrence | `src/models/glm5next/kernels/kda.cu:1-58,140-155`, SHA `8ef092586a60b4a0308d80b9ac1e74e7d771711f` | One ordinary CTA per head; uses shared memory, `__syncthreads`, scalar FP32 accumulation and FMA. No TMA, Cluster, DSM, or SM90-only instruction found in this translation unit. | **LIKELY Ada-friendly.** The kernel uses ordinary CUDA primitives and no observed SM90-only facility. |
| KDA multi-row scan | Same file, lines 60-139, 158-173 | Ordinary CTA scan kernel with shared-memory vectors and block barriers. Host dispatch specializes head dimensions 16/32/64/128 and launches a conventional grid. | **LIKELY Ada-friendly.** The supported GLM head dimension (128) has a concrete specialization. Correctness and resource behavior still require SM89 execution tests. |
| Sparse MLA attention | `src/models/glm5next/kernels/mla_sparse.cu:1-145`, SHA `05a419dab9c355af17c1e8b9444460f6cd699cb8` | Chunked attention delegates to shared `basalt::kernels::mqa::chunk`, followed by an ordinary CTA merge kernel. No TMA, Cluster, DSM or explicit SM90-only instruction appears in the GLM wrapper. | **LIKELY Ada-friendly at the GLM wrapper level.** The shared `mqa_chunk` implementation and its instantiated device instructions must also be checked before marking the complete path CONFIRMED. |

GLM's `forward.cpp` calls `kda_scan` for multi-token windows and `kda_step` for single-token decode; sparse MLA is called through `mla_sparse`. These are concrete runtime callsites, not merely unused kernel definitions. The GLM path therefore appears to offer a substantial amount of ordinary-CTA code that can be retained for Ada. This finding does not cover every GLM projection, quantized GEMM, prefill or shared-kernel dependency.

## 3.11 Consolidated findings from this investigation batch

| Subsystem | New finding | Confidence | Remaining dependency |
|---|---|---|---|
| Qwen QSA half-query projection | SM90-only TMA/mbarrier body; caller selects only for `N==2560`, while A3B is `N==2048` | CONFIRMED kernel boundary; **not an A3B runtime blocker** | Keep A3B on regular `dense_proj`; audit the separate `kFlash` 2560-wide call path |
| Qwen GDN middle-chain | SM90-only persistent fused kernel; init has an unfused fallback gate | CONFIRMED kernel boundary; UNRESOLVED fallback | Trace `hc_fused_supported()`, GDN callsites and all unfused kernels |
| GLM KDA | Ordinary CTA/shared-memory implementation | LIKELY Ada-friendly | Validate shared dependencies and runtime parity |
| GLM sparse MLA | Ordinary CTA chunk/merge wrapper over shared MQA chunk | LIKELY Ada-friendly | Inspect instantiated shared MQA kernel implementation and launch limits |

### Investigation boundary

This batch was source inspection only. No source files, CMake files, build settings, workflows, model weights, runtime settings or tests were changed. No configure, compile, test, benchmark, sanitizer or inference command was run. The findings are tied to the source baseline recorded at the top of this report and must be revalidated against the exact implementation commit when Phase 1 is authorized.



## 3.12 Qwen3.8-Flash-Next versus Qwen4-35B-A3B: shape and integration split

Do not merge the model-level evidence merely because both rows use Basalt's internal `qwen4exp` architecture ID.

| Dimension | Qwen3.8-Flash-Next (priority 2) | Qwen4-35B-A3B (priority 1) | SM89 consequence |
|---|---|---|---|
| Release position | Architecture preview, 2026-08-26 | First Qwen4 model release, 2026-12-04 | Qwen4-35B-A3B gets first implementation and validation priority. |
| Basalt release | Existing supported model before 0.7.0 | Added in Basalt 0.7.0 (2026-12-05); 0.7.1 (2026-12-06) contains fixes | The latest model-support work is not just an old Flash-Next support rename. |
| Internal architecture ID | `qwen4exp` | `qwen4exp` | Shared adapter/framework only. |
| Compiled geometry | `kFlash = {2560, 24, 48, 128, 640, 320}` | `kA3b = {2048, 16, 32, 128, 512, 256}` | Every shape-templated kernel and launch contract needs the correct instantiated case. |
| A3B-specific kernels | Not the A3B instantiation | `mid_chain_a3b.cu`, `hc_fused_a3b.cu` | Inspect the A3B translation units and their inherited template bodies independently. |
| Chat/tokenizer | Flash-Next chat path | Qwen4 protocol, tokenizer and segment encoder | Model protocol cannot be assumed identical. |
| Modalities | Its own vision support path | Qwen4-35B-A3B includes image/video features and a dedicated vision path | Keep text, vision and video acceptance separate. |
| Pack/quantization | Flash-Next NVFP4/dense formats and available UD/EXL3 routes | A3B pack has its own expert, dense, HC, PLE, head and drafter sections | Loader-to-kernel format contracts differ and require separate audit. |

Source pointers: [Basalt shape definitions](https://github.com/jesdga95/basalt/blob/main/include/basalt/models/qwen4exp/shape.hpp), [Qwen4 model page](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md), [model matrix](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md), [release history](https://github.com/jesdga95/basalt/blob/main/docs/changelog/index.md).

The upstream checkpoint metadata is also distinct: Qwen3.8-Flash-Next declares `qwen4_exp` / `Qwen4ExpForConditionalGeneration`, whereas Qwen4-35B-A3B declares `qwen4_moe` / `Qwen4MoeForConditionalGeneration`. Basalt's converter/model pack maps both to the internal `qwen4exp` engine path; external model_type must not be confused with the pack's architecture id.

This is a static source/document comparison. It does not establish that either model, or any of its A3B-specific kernels, is SM89-compatible.

---

## 3.13 NVFP4 policy decision for Qwen4-35B-A3B

This section is tied to source baseline `03e897d4d5534075733607eddce2e04832d4c213` and separates the **NVFP4 stored format** from the **Blackwell-native FP4 compute path**.

### Decision

- **P0 / required:** load the standard Qwen4-35B-A3B pack with NVFP4 routed experts, preserve native expert blobs and the FP32 tail `{s_gate, s_up, s_down, 0}`, and provide working prefill/decode/CPU-tier execution.
- **P0 / prefill:** use the existing NVFP4 MMQ path on SM89. MMQ uses Q8_1 activations and INT8 Tensor Core products; `mmq_common.cuh` explicitly has an SM89 compile path.
- **P0 / dispatch fix:** the current `experts.hpp` predicate can set `fp4_l` for a native NVFP4 layer once `T >= FP4_MIN_TOKENS`, without a visible architecture check. SM89 must force `fp4_l=false` regardless of token count.
- **P0 / decode:** use the source-confirmed A3B generic `native_expert_grouped` route: `DecMoe::vram` starts at `-1`; `record_moe.cpp` calls `native_expert_grouped` for that mode; the A3B 2048×512 geometry does not meet `dec_moe_glue_ok`'s 640-wide requirement. `Fmt<40>` uses Q8_1 + DP4A and applies the expert scale tail. The alternate `dec_moe_vram` TMA mode remains guarded work if a non-negative mode becomes reachable.
- **P2 / deferred:** dedicated native block-scaled FP4 MMA and its W4A4 prefill path. It is not required to establish initial NVFP4 format compatibility on SM89.

### Exact source evidence

| Evidence | Source locator | Finding |
|---|---|---|
| A3B pack uses NVFP4 routed experts | `docs/model-file/qwen4-35b-a3b.md:14-31,44-52` | The published A3B pack is NVFP4 and scale tails are part of the expert blob |
| MMQ supports NVFP4 | `include/basalt/prefill/moe_mmq.hpp:1-20,68-74,101-107` | Q8_1 activations, INT8 Tensor Core products, NVFP4 scale-tail copy |
| NVFP4 MMQ implementation | `src/prefill/mmq/mmq.cuh:350-354` | NVFP4 tile loader and Q8_1/INT8 MMA dot-product function |
| MMQ architecture floor | `src/prefill/mmq/mmq_common.cuh:28-30` | Accepts compute capability 8.9 and 12.0; rejects below 8.9 |
| Current direct FP4 selector | `src/models/qwen4exp/prefill/experts.hpp:96-107` | Selects direct FP4 for native NVFP4 once token threshold is reached; no visible device-capability term |
| Direct FP4 instruction | `src/prefill/moe_fp4.cu:53-61` | Uses `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X...`, unavailable on SM89 |
| Native MMQ expert gather | `src/models/qwen4exp/prefill/expert_mmq.cpp:16-20,38-50,56-63` | MMQ path gathers native expert matrices and the FP32 scale tail |
| Decode NVFP4 pair | `src/models/qwen4exp/kernels/dec_moe.cuh:1048-1056`; `src/models/qwen4exp/kernels/dec_moe_host.cuh:242-282` | `(40,40)` is registered and A3B geometry is accepted by the local native format predicate |
| Default decode launcher | `src/models/qwen4exp/decode/verify/expert_resources.cpp:68-80,111`; `src/models/qwen4exp/decode/verify/record_moe.cpp:124-132` | `DecMoe::vram=-1` selects `native_expert_grouped`; A3B width 512 does not meet the 640-wide glue predicate |
| Generic NVFP4 arithmetic | `src/kernels/cuda/iq_kernels.cu:623-647,742-760,1442-1457,1730-1734,2365,3297-3311,3610-3628,3750-3868` | `Fmt<40>` computes NVFP4 × Q8_1 with DP4A and applies FP32 expert scales; A3B 2048-wide gate/up specialization exists |
| Alternate TMA launcher | `src/models/qwen4exp/kernels/dec_moe_host.cuh:366-430` | Separate `dec_moe_vram` mode; `kind==1` is TMA, not the current `DecMoe::vram=-1` A3B grouped route |
| Decode mode vs residency tier | `src/models/qwen4exp/decode/verify/expert_plan.hpp:25`; `src/models/qwen4exp/decode/verify/batch_execution.cpp:209-211`; `src/models/qwen4exp/decode/verify/execution.cpp:316-320` | `DecMoe::vram` is kernel mode; `DmRing::kind` / `sink_.ext_kind` is external host-tier classification |
| CPU NVFP4 fallback | `src/kernels/cpu/native_expert.cpp:465-474,520-525` | AVX-512 and AVX2 multi-token NVFP4 gate/up/down kernels exist |

### Required follow-up

1. Trace every writer/initializer of `DecMoe::vram`; retain `-1` generic grouped path for A3B and capability-gate any non-negative alternate mode.
2. Verify the exact 2048×512 `Fmt<40>` translation units compile for SM89, including TU-level specializations from `nvfp4_grouped_mma.cuh`.
3. Add a capability gate before the prefill direct FP4 selector.
4. Prove the NVFP4 scale tail is preserved through MMQ gather, GPU VRAM, pinned host and CPU paths.
5. Measure quality and performance for MMQ Q8_1 prefill and grouped DP4A decode against the same standard A3B pack.

This decision **does not** claim that all NVFP4 paths are already SM89-compatible. It means the data format is in scope, the prefill MMQ route is the first Ada candidate, the direct Blackwell FP4 optimization is deferred, and decode remains an explicit verification item.


## 3.14 Qwen4-35B-A3B: actual HC, QSA, Dense and GDN call-site reconciliation

**Scope:** this subsection narrows the generic kernel findings above to the first target `kA3b` (`n_embd=2048`). Where this subsection disagrees with a generic Qwen/Flash observation, use the A3B call-site and shape gate below for the first release. Source baseline remains `03e897d4d5534075733607eddce2e04832d4c213`.

### F04-A3B-01 — Dense INT8 row projections have an existing Ada candidate

- **Status:** CONFIRMED source-level Ada fallback for the standard A3B `dense_i8` section; physical SM89 execution/parity pending.
- **Sources:** `src/models/qwen4exp/load/dense_i8.hpp:24-37,108-121`; `src/models/qwen4exp/load/dense_i8.cpp:10-54`; `src/models/qwen4exp/load/weights.cpp:149-166`; `src/models/qwen4exp/kernels/dense_tc.cu:1600-1615,1644-1660`; `src/models/qwen4exp/kernels/dense_sk.cu:24-35,403-420`.
- **Observed storage guarantee:** `DenseI8::kAlign=256`; `codes_bytes()` and `scales_bytes()` round to 256-byte boundaries; `place_plan()` packs tensors at those aligned offsets. `DenseI8::place()` rejects `in` or `out` dimensions not divisible by 128, then binds INT8 codes as `kNativeI8Row`. The A3B loader allocates the block and Q8_1 scratch with `cudaMalloc`.
- **Observed dispatch guarantee:** Dense-SK requires input 2048/4096, output rows divisible by 8, 16-byte weight alignment, 4-byte activation alignment and `1 <= ncols <= 8*65535`. The loader's 128-wide shape rule implies the 8-row requirement; 256-byte block offsets and CUDA allocations provide weight/scratch alignment. `dense_tc()` and `dense_tc_pair()` call `dense_sk()` and return before the Dense-TC launcher when these conditions pass.
- **Arithmetic:** A3B 2048-wide Dense-SK uses Q8_1 × INT8 DP4A and applies the existing per-row FP32 scale.
- **Implication:** no new dense kernel is indicated for standard A3B `dense_i8` projections. Confirm all mandatory projection tensors are included in this section and exercise the branch on SM89. This is source-proven, not yet physically validated.

### F04-A3B-02 — The QSA half-query TMA projection is not selected for A3B

- **Status:** NOT AN A3B BLOCKER; remains relevant to the separate Flash-Next shape.
- **Sources:** `src/models/qwen4exp/decode/verify/record_qsa.cpp:93-105`; `src/models/qwen4exp/kernels/qsa_mid.cu:16-120,132-208`; model shape `kA3b` has `N=2048`.
- **Observed:** `record_qsa.cpp` sets `qhalf` only when `N == 2560` and `qsa_qproj_half_supported(...)` passes. A3B has `N=2048`, so it uses the regular `dense_proj` route for the Q projection, as well as regular dense projections for K/V. The SM90+ TMA/mbarrier implementation therefore is not the A3B query-projection route.
- **Implication:** remove the A3B-wide blocker label from this particular fused projection. Keep an independent `kFlash` audit; do not transfer A3B's non-selection to Flash-Next.

### F04-A3B-03 — A3B HC FP8 avoids TMA for its one-token path but uses a Blackwell block-scaled FP8 MMA

- **Status:** CONFIRMED mandatory SM89 gap for the standard A3B pack.
- **Sources:** `src/models/qwen4exp/kernels/gr.cu:68-91`; `src/models/qwen4exp/kernels/fused_gr.cu:48-78`; `src/models/qwen4exp/kernels/hc_fp8_mix.cu:624-650,740-765,852-885,940-978`; `include/basalt/kernels/fp8_tma/common.cuh:117-132`.
- **Observed dispatch:** the standard 2048-wide A3B pack's FP8 row weights are detected by `hc_fp8_mix_has()`. Both normal `gr_read()` and A3B `fused_gr` route to `hc_fp8_mix_read()`. The A3B fused wrapper explicitly sets `T=1`; its multi-token wrapper loops and calls the same T=1 function per token.
- **Observed copy route:** `hc_fp8_mix_read()` chooses `launch_stream()` for `T <= 2`; A3B's T=1 route therefore avoids the `down_small` TMA encoded-segment path used for wider windows.
- **Observed instruction:** the stream kernel still calls `mma_fp8_e4m3()`, whose inline PTX is `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X...`. This is the Blackwell block-scaled FP8 instruction form. It is not equivalent to the standard per-tensor E4M3 `mma.sync` form supported by Ada.
- **Implication:** SM89 needs a dedicated standard-FP8 MMA implementation (or an explicitly measured dequantized fallback) that preserves the per-segment/row scale placement and accumulation order. Merely bypassing TMA is insufficient. The standard A3B pack must remain supported; do not make HC FP8 an optional feature.

### F04-A3B-04 — HC fused and HC8 are distinct from the standard A3B FP8 route

- **Status:** CONFIRMED boundaries; optional fallback coverage remains unresolved.
- **Sources:** `src/models/qwen4exp/kernels/hc_fused.cu:1663-1684,1812-1814,1903-1914`; `src/models/qwen4exp/kernels/mid_chain.cu:645-658,696-714`; `src/models/qwen4exp/kernels/hc8_gr.cu:300-385`; `src/models/qwen4exp/kernels/gr.cu:68-108`.
- **Observed:** the fused HC device probe accepts only `major == 12`; the persistent fused/mid-chain initialization therefore rejects SM89 and logs that unfused kernels run. The standard A3B FP8 path takes `hc_fp8_mix` before the HC8 path. If an alternate A3B pack or missing FP8 registration reaches HC8, its down kernel uses clusters and is not a safe Ada fallback.
- **Implication:** keep Blackwell fused HC disabled on SM89, and fix the standard HC FP8 arithmetic path independently. Treat HC8's cluster route as an alternate-pack / fallback risk that needs its own capability gate or block-local replacement; do not claim it is the standard A3B FP8 route.

### F04-A3B-05 — GDN recurrence wrappers do not automatically select the split implementation below SM90

- **Status:** CONFIRMED source-level dispatch gap; SM89 compile/link and call behavior requires build-time verification after authorization.
- **Sources:** `src/kernels/cuda/gdn_window.cu:199-210,490-506,543-550,850-942`; `src/models/qwen4exp/decode/verify/record_gdn.cpp:45-190`.
- **Observed device guards:** below SM90, `DM_REC_NO_CLUSTERS=1`; the clustered `rec_kernel` and `rec_seg_kernel` definitions are excluded. The ordinary `rec_split_kernel` and `rec_split_seg_kernel` implementations are retained and use CTA-local `cp.async`.
- **Observed host dispatch:** `dec_gdn_rec()` still selects `RecK`; `dec_gdn_rec_seg()` still selects `SegK`. Separate `dec_gdn_rec_split()` and `dec_gdn_rec_seg_split()` APIs exist, but `record_gdn.cpp` calls them only in specific fork / in-place branches. Its normal recurrence lambda calls `dec_gdn_rec` or `dec_gdn_rec_seg`.
- **Implication:** an SM89 build/runtime path must route all A3B recurrence modes to the split APIs (including segmented verify), or provide an Ada-specific dispatcher that chooses split kernels before launch. It is not enough that split kernels exist. Validate state progression and tree/window behavior against the clustered reference.

### A3B-specific acceptance checklist

- [ ] Enumerate all A3B INT8-row projections and prove each satisfies `dense_sk_supported`; any exception has an Ada implementation.
- [ ] Ensure `dense_tc` / `dense_tc_pair` cannot fall through to SM90-only device bodies on SM89.
- [ ] Verify QSA A3B uses regular 2048-wide dense projection and does not select `qsa_qproj_half`.
- [ ] Replace HC FP8 block-scaled MMA with Ada per-tensor FP8 MMA or a separately validated fallback; compare raw dots and scaled results.
- [ ] Prove A3B T=1 HC FP8 stays on the non-TMA route, and capability-guard any wider TMA route if it can become reachable.
- [ ] Audit all GDN callers so non-segmented and segmented SM89 paths choose split recurrence kernels.
- [ ] Verify persistent GDN/HC fusion remains disabled on SM89 and every unfused stage is safe.


## 3.15 Qwen4-A3B QSA attention and selection: SM89 fallback already exists

**Status:** source-confirmed candidate path; physical RTX 4090 parity remains pending.  
**Sources:** `src/models/qwen4exp/prefill/qsa.cpp:138-198`; `src/models/qwen4exp/decode/layer.cpp:1290-1342`; `src/models/qwen4exp/kernels/qsa_select.cu:1207-1245,1330-1415`; `src/models/qwen4exp/kernels/qsa_prompt_attn.cu:28-70`; `src/models/qwen4exp/kernels/qsa_decode_attn.cu:27-70`; `src/models/qwen4exp/kernels/qsa_dec_fused.cu:40-80`; `src/models/qwen4exp/kernels/qsa_prompt_attn_body.inc:1-25,460-490`.

### QSA-01 — A3B Q/K/V projection selection

- The A3B shape is `N=2048`; the special `qsa_qproj_half` path is considered only when the caller's `N==2560` condition passes. A3B uses regular `dense_proj` for Q/K/V.
- The special half-query kernel is genuinely SM90+ only: its device body is guarded by `__CUDA_ARCH__ >= 900`, uses TMA/mbarrier, and traps in a lower-architecture image. This remains an independent `kFlash` shape risk, not a current A3B call.
- A3B's regular dense INT8-row projection uses the standard `kNativeI8Row` path and the Dense-SK fallback documented in F04-A3B-01.

### QSA-02 — Block-score arithmetic has an SM89 candidate

- `tc_device_ok()` queries the selected device's compute-capability major and accepts `major >= 8`; it opts in the required shared memory before returning true.
- The TF32 scorer and BF16 scorer therefore have an SM89-eligible host predicate. If the predicate or shared-memory opt-in fails, the prompt caller falls back through the two-pass / generic score paths; the final generic block scorer remains available.
- The prompt caller in `prefill/qsa.cpp` tries BF16 scoring first, then two-pass when eligible, then TF32, and finally generic block scores. This is a runtime selection chain, not one hard requirement on Blackwell Tensor Cores.

### QSA-03 — Clustered block top-k is safely optional on SM89

- `qsa_select.cu` compiles the clustered device body only for `__CUDA_ARCH__ >= 900`; older device images define `SEL_CLUSTER=0` and the device body is a trap stub.
- More importantly, the host `topk_cluster_launch()` checks compute-capability major `>=9` and the selected function's PTX/binary versions before requesting a cluster launch. On SM89 it returns false before launch.
- `qsa_block_topk()` then selects the ordinary one-CTA reference/register/wide kernels. Thus QSA's cluster selector is not an SM89 port blocker; retain the capability/binary checks and test that the non-cluster branch is taken.

### QSA-04 — Prompt/decode attention arithmetic uses ordinary Ada-capable primitives

- The A3B prompt's primary attention candidate is the block-union implementation in `qsa_prompt_union.cu`; its union and split-D kernels use FP16 `mma.sync.m16n8k16`, `cp.async` staging and CTA-local synchronization. No TMA, block-scale MMA or cluster operation was found in this TU. `union_attn_ready()` / `split_d_ready()` opt in their dynamic shared memory and return false if the device cannot support the requested resource size. The prompt caller in `prefill/qsa.cpp` can then try `qsa_prompt_attn_gated()` or fall back to `qsa_prompt_attn_batch()` / `qsa_decode_attn_batch()` plus the output gate.
- The separate `qsa_prompt_attn_body.inc` implementation for `qsa_prompt_attn_batch` also uses ordinary FP16 MMA and `cp.async`; it is the explicit per-query fallback tested by `qsa_prompt_attn_parity.cpp`.
- The A3B decode attention wrapper dispatches to the `q4_moe` body because A3B's query-head count matches that shape. `qsa_decode_attn_body.inc` and `qsa_dec_attn_body.inc` use ordinary FP16 MMA and contain no TMA/cluster/block-scale instruction markers. The fused decode helper reuses the `q4_flash` body for A3B only because the A3B indexer dimension matches Flash-Next's indexer dimension; the compile-time assertion checks that dimension, not the whole model geometry.
- The inspected K/V translation units `kv_q8.cu`, `kv_q4.cu`, `kv_k8v5.cu` and `kv_stream.cu` contain no direct TMA/cluster instruction path. They use ordinary CUDA kernels and a pinned-host streaming route. This does not remove the need to validate page-map ownership, copy completion and slot reuse on a physical Ada device.

### QSA-05 — A3B selection/attention disposition

**Disposition:** do not add a new cluster/top-k or attention kernel to the initial A3B SM89 work list. Keep regular dense projection, TF32/BF16 score selection, non-cluster top-k fallback, and ordinary FP16/async-copy attention. Existing test coverage is useful but does not yet cover every A3B default entrypoint.

### QSA-06 — Existing tests do not cover the prompt union entrypoint

- tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp compares qsa_prompt_attn_batch() against the older per-query decode-batch and an FP64 host reference for synthetic FP16/INT8/Q4_0 pools. It does not call qsa_prompt_attn_union() or its BF16 variant.
- The A3B prompt caller in src/models/qwen4exp/prefill/qsa.cpp attempts qsa_prompt_attn_union() before qsa_prompt_attn_gated() and the per-query batch fallback. The union path is therefore a real default candidate, not merely an unused helper.
- tests/models/qwen4exp/kernels/qsa_topk_parity.cpp --selftest exercises qsa_block_topk() against the reference over short and long contexts (including contexts up to 524,288 cells), query counts 8 and 64, and checks batch-width consistency. Its separate --cluster-512k mode explicitly requires a successful cluster launch; that is a SM90+ test and must not be required on SM89.
- tests/models/qwen4exp/kernels/qsa_scores_parity.cpp compares dispatched top-k with the reference under continuous, tied and all-equal scores at query widths 1, 3, 8 and 16. qsa_dec_attn_parity.cpp tests decode attention with Q4_0, NVFP4, INT8 and FP16 pools; kv_stream_parity.cpp tests resident-versus-pinned-host streaming for FP16, INT8 and Q4_0.

**Required addition:** create an independent qsa_prompt_attn_union parity test for the A3B 16-query-head/2-KV-head/256-dimension shape. Test FP16 and INT8 KV, gated and ungated output, ordinary union tiles, oversized-union split-D fallback, and forced shared-memory-opt-in refusal. Compare against the per-query batch path and an FP64 host reference. Test the actual prefill/qsa.cpp dispatch decision on SM89, not only direct kernel calls.

**Required acceptance work:**
1. Prove runtime SM89 selects the non-cluster top-k path.
2. Compare QSA block IDs, tie-breaking/order, and attention outputs against the same A3B reference.
3. Validate QSA KV append, selected-block resolve, gather, attention and state lifecycle for FP16 and INT8 KV independently.
4. Confirm no unexamined include/translation-unit dependency introduces a newer instruction into the selected route.

This is a source-level compatibility assessment, not evidence of RTX 4090 model-level success.


## 3.16 Shared GDN gating-projection kernel: compile risk versus A3B runtime dependency

- **Source:** `src/kernels/cuda/dense_ops.cu:397-506,1050-1073`; exported declaration in `include/basalt/kernels/dense_ops.hpp:50-53`.
- **Observed:** `gdn_gating_proj_kernel` declares `__cluster_dims__(1,1,GP_S)`, calls cluster synchronization and maps remote shared-memory ranks. Its public wrappers launch it directly without a visible architecture dispatch in those functions.
- **A3B caller boundary:** the inspected A3B prompt path in `src/models/qwen4exp/prefill/gdn.cpp` uses `gdn_gates()` followed by `gdn_recurrence_bf16()`; decode uses `dec_gdn_gates()` and `dec_gdn_rec*`. No A3B caller to this separate `gdn_gating_proj()` wrapper was located in the traced model call graph.
- **Classification:** **UNRESOLVED common-TU compile/ownership risk, not a confirmed A3B runtime blocker.** Before SM89 build, verify whether the cluster kernel is emitted/instantiated in the shared `kernels` target and whether an external model calls the wrapper. A3B acceptance must not accidentally route to it. If the translation unit cannot compile the cluster body for SM89, guard/split that implementation while retaining the Blackwell path.

## 3.17 NVIDIA architecture and PTX confirmation for HC FP8

- [Transformer Engine datatype and hardware support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) classifies compute capability 8.9 as supporting per-tensor FP8 but not FP8 block scaling, MXFP8 or the native NVFP4 recipe. This is a library recipe matrix; it does not mean an NVFP4 file cannot be run using another arithmetic path.
- [NVIDIA PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/), section 9.7 warp-level MMA: E4M3/E5M2 alternate-type MMA requires SM89. The standard no-block-scale form `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` is in the SM89-supported FP8 MMA family. The `.kind`, `.block_scale` and `.scale_vec_size` qualifiers are architecture-gated to Blackwell-class targets; the K32 FP16-accumulator variant has an additional SM120 requirement, so the initial Ada candidate must retain FP32 accumulation.
- [NVIDIA Ada GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/) specifies 99 KiB maximum shared memory per thread block at CC 8.9.

**Implementation interpretation:** Basalt's HC FP8 kernel multiplies E4M3 codes after applying activation segment and weight row scales outside the MMA. The block-scale arguments in the present helper are unit scale values used to preserve the raw dot; they are not the pack's actual row/segment scales. An Ada helper can therefore keep the same E4M3 inputs, FP32 accumulator and external scale application while removing `.kind`/`.block_scale` operands. This is a source-backed implementation candidate, not yet a compiled or measured result.

## 3.18 A3B prompt GDN chunk kernel: CTA barrier initialized with an SM90-only fence scope

- **Status:** CONFIRMED mandatory SM89 source incompatibility candidate; exact replacement must preserve barrier-initialization ordering.
- **A3B caller:** `src/models/qwen4exp/prefill/gdn.cpp:35-52` calls `gdn_gates()` and then `gdn_recurrence_bf16()` for every GDN prompt chunk. This is a separate prompt implementation from decode's `gdn_window.cu`.
- **Kernel:** `src/kernels/cuda/gdn_prompt.cu:470-498` defines `gdn_chunk_kernel`. It has ordinary CTA launch geometry, per-CTA shared `ChunkShared` storage and per-CTA `mbarrier.init.shared::cta` objects (`full[]`, `empty[]`). After initialization, the code executes `fence.mbarrier_init.release.cluster` and then `__syncthreads()`.
- **PTX constraint:** in PTX ISA 9.5, `.op_restrict` requires SM90 or higher, and the `.cluster` scope qualifier requires SM90 or higher. Thus `fence.mbarrier_init.release.cluster` cannot be treated as an Ada-compatible CTA-only barrier operation merely because the mbarrier objects themselves use `.shared::cta`. By contrast, `mbarrier.init.shared::cta`, `mbarrier.try_wait.parity.shared::cta`, `mbarrier.arrive.shared::cta` and `cp.async` are Ada-capable instruction families.
- **Implication:** the current standard A3B prompt GDN TU contains an SM90-only instruction qualifier on a mandatory path. The `gdn_prompt.cu` file must not simply be added to SM89 code generation unchanged.
- **Candidate Ada treatment:** examine whether the cluster-scope mbarrier-init fence is unnecessary or can be replaced by the documented CTA-local init/synchronization sequence. PTX's CTA-local mbarrier examples initialize a `.shared::cta` barrier and synchronize the CTA before use. Do not perform a blind string substitution: confirm the memory-ordering contract for the producer/consumer pipeline, then validate against the original kernel.
- **Required validation:** compile the exact production TU for SM89, run the prompt GDN parity path over full and partial 16-token chunks, verify the post-chunk recurrent state and convolution history, and run synccheck/racecheck. Preserve the Blackwell fence/path on SM120/SM121 if its scope is required there.

Primary source locators:
- `include/basalt/kernels/gdn_prompt.hpp:3-5,14-39`
- `src/kernels/cuda/gdn_prompt.cu:289-306,470-498,677-684,686-755`
- `src/models/qwen4exp/prefill/gdn.cpp:35-52`

Official ISA reference:
- [PTX ISA 9.5, fence target ISA notes](https://docs.nvidia.com/cuda/parallel-thread-execution/) states that `.op_restrict` and `.cluster` scope require SM90+; see the `fence` instruction target notes.
- [PTX ISA 9.5, mbarrier.init](https://docs.nvidia.com/cuda/parallel-thread-execution/) lists `mbarrier.init.shared::cta` as requiring SM80+.

This is a separate P0 issue from decode's `rec_kernel`/split dispatch. A working decode recurrence path does not close prefill GDN.

## 3.19 A3B PLE table: host-side row gather is the default prompt route

- **Status:** SOURCE-CONFIRMED Ada candidate; storage/PCIe/RAM budgets and physical throughput remain unmeasured.
- **Model contract:** `docs/models/qwen4-35b-a3b.md:17-19,29,59-60` identifies the n-gram/Persistent-Layer-Embedding table as IQ4_NL and says `--ple-io direct` is default; `--ple-io ram` locks the table in RAM. The A3B shape is 2048-wide, so the per-layer PLE row width is derived from the active shape (`n_embd / 16 = 128`), not copied from Flash-Next's 2560-wide (160-value) table constants.
- **Side-table registration:** `src/models/qwen4exp/adapter.cpp:50-53` declares `per_layer_token_embd.weight` as the Qwen4Exp PLE side table. The CLI default is `ple_io="direct"` in `include/basalt/program/options.hpp:61-63`; `src/program/generate/adapter.cpp:423-464` forwards it through `LoadRequest`.
- **Direct mode:** `src/models/qwen4exp/kernels/ngram.cpp:167-245,343-380` parses the GGUF table metadata and then, for Direct mode, releases the file mapping and opens `PleReader` with a bounded cache/in-flight budget. It reads requested rows from the source file rather than mapping or pinning the entire table in process memory.
- **RAM mode:** the `Mmap + lock` option uses `PleReader::open_ram()` and records the held RAM backing. This is a different memory and I/O profile, not the default direct-reader route.
- **Actual A3B prompt caller:** `src/models/qwen4exp/prefill/ple.cpp:21-37` calculates n-gram row IDs on the host and calls `PleTable::gather_rows()` into a host FP32 staging buffer. `ple_land()` at lines 54-83 uploads the gathered `T × n_embd` floats with `cudaMemcpyAsync`, uses events to order the copy, alternates two host buffers and starts the next chunk's gather asynchronously.
- **GPU PLE compute:** `ple_layer()/ple_rows()` at `prefill/ple.cpp:120-174` calls the ordinary PLE block or batched post-op path. `src/models/qwen4exp/kernels/ple.cu` and `native_ple_postops.cu` use ordinary CUDA launches, BF16 MMVF, Q8_1/MMVQ or Q8_0 S2 GEMV and elementwise/post-op kernels; no TMA, cluster or block-scaled instruction was found in the inspected mandatory path.
- **Separate mapped-host alternative:** `ple_dev_get()/ple_dev_gather()` in `src/models/qwen4exp/kernels/ple_dev.cu:95-166` can register a host-view table with `cudaHostRegisterMapped` or use an already-held RAM mapping, then have a GPU kernel decode rows. `include/basalt/models/qwen4exp/kernels/ple_dev.hpp:1-31` describes it as the RAM-table device-gather alternative. This is not the host-gather path actually traced from the A3B `prefill/ple.cpp` caller; do not claim it is selected by default without a separate caller trace.
- **Implication:** the standard A3B PLE format does not require a Blackwell-only arithmetic instruction for the traced prompt route. Its risk is storage latency, host staging, pinned-buffer behavior, PCIe overlap, RAM commitment and correct reuse of the two staging buffers—not TMA/cluster compatibility.
- **Required validation:** run the existing `tests/ngram/ple_reader_test.cpp`, `ple_reader_concurrency_test.cpp`, `ple_reader_ram_test.cpp`, `tests/kernels/ple_gather_pool_test.cpp`, and Qwen4Exp PLE parity tests in the SM89 build. Compare Direct and RAM row bytes, dequantized values and PLE outputs using the same A3B pack; record bytes read, cache hit/miss, CPU gather time, H2D transfer time, peak RAM/pinned RAM and overlapped time. The A3B table dimensions and row-byte calculation must be read from the actual file metadata, not inferred from the Flash-Next 160-wide comments.

## 3.20 Q8_0 token embedding: mapped host memory and ordinary dequantization

- **Status:** SOURCE-CONFIRMED Ada candidate; host-registration fallback and RTX 4090 transfer performance remain unvalidated.
- **Sources:** A3B format contract `docs/model-file/qwen4-35b-a3b.md:51-52`; loader/runtime `src/models/qwen4exp/decode/native_head.cpp` (`NativeEmbed::load`, `gather_dev`, `gather_one`); kernels `src/kernels/cuda/iq_kernels.cu:3572-3586`.
- **Observed:** the standard pack keeps `token_embd.weight` as Q8_0. `NativeEmbed::load` tries a pinned/mapped host allocation and obtains a device alias; it can also keep selected hot rows in VRAM. `gather_dev` calls `iq_embed_rows` on the mapped table plus optional hot-row storage; `gather_one` uses the scalar/flat Q8 dequantization path. The inspected `iq_embed_rows` implementation launches an ordinary per-token CUDA kernel that dequantizes the selected row; no TMA, cluster or Blackwell-only MMA is involved.
- **Fallback risk:** if mapped/pinned host allocation or device aliasing fails, the current loader can fall back to a full VRAM allocation. That must be visible in the memory report because it changes the 24 GB VRAM budget materially.
- **Implication:** Q8_0 embedding is an Ada-capable arithmetic candidate. Validate host registration, the device pointer alias, optional hot-row copies, PCIe reads and the full-VRAM fallback on the RTX 4090. Do not treat the source path as proof that the pinned-memory allocation will always succeed under the target OS and memory pressure.

## 3.21 A3B INT8 output head: DP4A GEMV is usable for short windows, but its current library is Blackwell-only

- **Status:** CONFIRMED build/dispatch gap for the mandatory W8A8 head; ordinary one-token execution has an existing Ada arithmetic candidate.
- **Pack and loader:** the standard A3B Basalt pack contains the `head_i8` section. `src/models/qwen4exp/decode/native_head.cpp` (`NativeHead::load_i8`) validates the input/output dimensions and reads INT8 codes plus FP32 row scales. The standard ordinary serving callsite is confirmed: `src/models/qwen4exp/load/token_path.cpp:141-144` defines `run_head`, which calls `native_head.run(...)` when the native head is loaded. `NativeHead::run` then passes fixed `T=1` to `w8a8_head` (`native_head.cpp:187-195`).
- **Verifier callsite:** `src/models/qwen4exp/decode/verify/record_head.cpp:89-92` passes the verifier window's actual `T` to `w8a8_head`. `Verifier::run_begin` accepts a window size from 1 through `solo_max_t()` (`src/models/qwen4exp/decode/verify/execution.cpp`); it is not constrained to one token. Therefore verifier windows can cross the T=8 boundary.
- **Kernel dispatch:** `src/models/qwen4exp/kernels/dense_w8a8.cu` forwards to `i8::gemm_segmented`. In `src/prefill/i8_gemm.cu`, `gemm_segmented` sends `T <= 8` to `gemv_segmented`, which uses integer `dp4a`; `T > 8` takes the tiled GEMM route.
- **The TMA boundary:** the same `i8_gemm.cu` translation unit contains TMA tensor-map transfers, `mbarrier` handling and `fence.mbarrier_init.release.cluster` for the larger-window GEMM path. The current root build creates `prefill_i8` with `CUDA_ARCHITECTURES=${BASALT_CUDA_ARCH_A}` (`CMakeLists.txt:2519-2523`); Qwen4Exp links it as a dependency of `model_qwen4exp_kernels` (`src/models/qwen4exp/qwen4exp.cmake:4-69`). This is a 120a/121a-specialized library, not an SM89 primary target.
- **Important distinction:** the fact that the `T <= 8` branch calls a DP4A kernel does not make the containing `prefill_i8` object Ada-compilable. The TMA device body and cluster-scope fence must be separated or guarded so the SM89 build can compile and link only the short-window DP4A implementation.
- **First-port rule:** the standard ordinary generation callsite is confirmed as `load/token_path.cpp:141-144` → `NativeHead::run(T=1)`. Route that call to an Ada-built DP4A head object. Treat multi-token verifier support as a separate acceptance: verifier `T<=8` is a candidate and `T>8` must be rejected/deferred or handled by a separately validated chunked/non-TMA fallback. Verifier windows with `T<=8` are arithmetic candidates for the same DP4A object; `include/basalt/prefill/i8_gemm.hpp:57-59` fixes `kGemvMaxT=8`, and `T>8` currently enters TMA GEMM. `Verifier::run_begin` only bounds `T` by `solo_max_t()` (`execution.cpp:108-109`), so this is a real multi-token dispatch boundary. Before enabling such a window on SM89, either split it into DP4A chunks of at most eight rows or add a separately validated non-TMA INT8 GEMM. Otherwise reject/defer those verifier configurations before launch. Do not claim general verifier support merely because the single-token path works.
- **Existing validation entrypoint:** `tests/kernels/i8_gemm_epilogue_test.cpp` covers token counts including 1, 5, 8 and larger values (24, 100, 300, 1000 and 4700/5000), with output-store/epilogue and split/stream-K cases. Preserve its Blackwell TMA coverage and add Ada-specific tests for the actual ordinary serving head caller, `NativeHead::run()` fixed `T=1`, and `Verifier::WindowRecorder::head()` actual window `T`; prove `T=1..8` selects DP4A and `T=9` is rejected or chunked without reaching TMA.
- **Implication:** the standard `head_i8` storage format remains P0 and must not be requantized. The SM89 work is a build/dispatch split for its DP4A GEMV route, a fixed-T=1 ordinary decode gate, and a separate verifier-window policy/test for `T > 8`; it is not a replacement for the whole output head.

Official architecture references:
- [PTX ISA 9.5 — warp-level MMA target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/): `.e4m3` / `.e5m2` alternate floating-point MMA requires `sm_89`; `.kind` / `.block_scale` qualifiers require `sm_120a` (with the native `mxf4nvf4` / `mxf4` forms explicitly limited to `sm_120a` and `sm_121a`). This distinction is why standard per-tensor FP8 MMA remains an Ada candidate while the current block-scaled FP8/NVFP4 instructions do not.
- [PTX ISA 9.5 — fence and mbarrier target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/): `.cluster` scope and `.op_restrict` on `fence` require `sm_90`; `mbarrier.init.shared::cta` itself requires `sm_80`.
- [CUDA compute capability table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html): CC 8.9 supports at most 99 KiB opt-in shared memory per block.


## 3.22 A3B QSA prompt-union is an Ada candidate with a missing direct parity test

- **Status:** LIKELY SM89-compatible implementation; production call/shape coverage is source-confirmed, exact physical path and fallback correctness remain to be tested.
- **Sources:** `src/models/qwen4exp/prefill/qsa.cpp:245-282`; `src/models/qwen4exp/kernels/qsa_prompt_union.cu:1-15,84-114,950-1003`; `src/models/qwen4exp/kernels/qsa_prompt_attn.cu:48-55`; `src/models/qwen4exp/kernels/qsa_select.cu:844-875,911-975,1316-1422`.
- **Observed:** the A3B 16-query-head prompt path attempts the union kernel under its KV-format and rotation gates before ordinary per-query fallback. The union TU uses `cp.async` and standard FP16 `mma.sync`; the inspected file contains no TMA or Cluster instructions. It groups eight adjacent queries, builds a deterministic block union, and sends oversized unions to split-D per-query execution.
- **Selector distinction:** QSA decode top-k's cluster implementation is separately compiled only at SM90+; the ordinary register/wide CTA kernels are selected for older targets. Do not confuse that selector's Cluster fallback with the independent prompt-union kernel.
- **Test gap:** existing `qsa_prompt_attn_parity.cpp` checks the per-query batch kernel, not the union kernel, split-D route or resource-refusal fallback.
- **Implication:** the union path is a strong Ada candidate, but the active A3B prefill branch, output and fallback behavior need direct parity coverage before the QSA subsystem is accepted.



## 3.23 Unconditional Cluster/DSM kernel definitions in primary-inherited CUDA targets

- **Status:** CONFIRMED source dependency; actual SM89 ptxas result awaits an authorized build.
- **Sources:** `src/kernels/cuda/dense_ops.cu:392-403,490-506,1050-1073`; `src/models/qwen4exp/kernels/hc8_gr.cu:160-195,195-235`; P0-02 target matrix; P0-03 shared and Qwen4Exp target maps.
- **Observed shared kernel:** `dense_ops.cu` declares `gdn_gating_proj_kernel` with `__cluster_dims__(1,1,8)`. It uses `cg::this_cluster`, `cluster.sync()` and `cluster.map_shared_rank`. The exported wrappers launch a Z grid of eight blocks. No `__CUDA_ARCH__ >= 900` guard was found around the kernel body or wrapper in the inspected source.
- **Observed Qwen4Exp kernel:** `hc8_gr.cu` declares `hc8_down_kernel` with `__cluster_dims__(MAX_HC,1,1)`, and uses cluster synchronization/DSM. No SM90 compile guard was found around the kernel definition.
- **Target ownership:** `dense_ops.cu` is in the shared `kernels` target that inherits the primary architecture; `hc8_gr.cu` is in `model_qwen4exp_kernels`, which also inherits the primary architecture. Neither TU can be omitted from a complete A3B SM89 build merely because the current first-pack dispatch avoids the function.
- **Architecture rule:** NVIDIA documents compile-time `__cluster_dims__` and the Thread Block Cluster/DSM facility as CC 9.0+ features.
- **A3B call status:** the traced A3B GDN prompt/decode callsites do not use `gdn_gating_proj()`. The standard HC FP8 route is selected ahead of HC8; HC8 remains an alternate/fallback kernel, not the first-pack compute requirement.
- **Implication:** isolate/guard both kernel definitions for SM89 compilation. Separately classify all exported callers; runtime non-selection alone is not a build solution. Keep the Blackwell implementations available in their existing architecture lane.
- **Audit remainder:** this pass found these two unguarded production `__cluster_dims__` definitions in the inspected shared and Qwen4Exp TUs. A repository-wide exhaustive audit of all cluster/DSM/mbarrier symbols remains part of PH1-16; do not claim the complete source tree is closed from this sample alone.



### F04-A3B-07 — Fused HC TMA device code is in the primary-inherited Qwen4Exp target

- **Status:** CONFIRMED source-level build-boundary issue; actual SM89 assembler result remains unverified until an authorized build.
- **Sources:** `src/models/qwen4exp/kernels/hc_fused.cu:218-260,1171-1194,1357-1364,1663-1710,1903-1911,2123-2153`; `src/models/qwen4exp/kernels/hc_fused_a3b.cu:1-7`; `src/models/qwen4exp/qwen4exp.cmake:4-67`.
- **Observed:** `hc_fused.cu` defines CTA mbarrier initialization followed by `fence.mbarrier_init.release.cluster`, bulk-copy/TMA tensor-map helpers, and instantiated fused/wide global kernels. No SM90 compile guard was found around these helpers or the kernel instantiations in this source pass.
- **A3B shape:** `hc_fused_a3b.cu` defines `HC_FUSED_VARIANT`, `HC_FUSED_N=2048` and `HC_FUSED_LR=256`, then textually includes `hc_fused.cu`. The same TMA implementation is therefore instantiated for the A3B width.
- **Target ownership:** both source files are in `model_qwen4exp_kernels`, which inherits the primary architecture; only the distinct `model_qwen4exp_hc_fp8_mix` target is explicitly assigned `BASALT_CUDA_ARCH_A` in the model CMake module.
- **Runtime predicate:** the host `dev_info().ok` check requires `major == 12`, but this is executed at runtime and does not remove unsupported device code from an SM89 compiler pass.
- **Implication:** the fused HC path is optional for first A3B acceptance but its source-level TMA dependency can still block the primary-inherited CUDA object. Compile-time guard or target-split both width variants. Keep their host dispatch entrypoints stable and let the existing capability predicate reject SM89; do not substitute an unsupported stub that gets called by normal A3B HC.


### F04-A3B-08 — Compile-time guard inventory for other SM90+ kernel families

The following families were inspected as counterexamples to the unguarded definitions above. Their device-specialized bodies are excluded or stubbed for targets below SM90; they still require public dispatch validation but are not currently classified as the same source-level compile blocker.

| Source | Compile-time mechanism observed | SM89 interpretation | Remaining runtime obligation |
|---|---|---|---|
| `src/models/qwen4exp/kernels/dense_tc.cu` | Dense TC helper bodies and bulk/TMA kernels are inside `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900`; public kernels use `#elif defined(__CUDA_ARCH__) __trap()` | Device compilation does not include the SM90 TMA body, but selecting the Dense TC wrapper still traps on SM89 | Ensure all required A3B INT8 rows use Dense-SK and no unsupported shape falls through |
| `src/models/qwen4exp/kernels/dec_moe.cuh` | `DmTmaShared`, `dm_vram_tma_kernel` and its helper path are enclosed by an SM90+ device guard | TMA kernel body is excluded from the SM89 device pass | Keep the A3B `DecMoe::vram=-1` grouped route; prevent selection of the TMA mode |
| `src/models/qwen4exp/kernels/mid_chain.cu` | Persistent `k_mid` device body is enclosed in `#if __CUDA_ARCH__ >= 900`; host-side support/init gate rejects other devices | SM90 TMA persistent body is excluded on SM89 | Verify the actual A3B unfused path is complete and all dependent stages are safe |
| `src/kernels/cuda/gdn_window.cu` | `DM_REC_NO_CLUSTERS` is defined below SM90; cluster helper/body and RecK/SegK device definitions are under `#if !DM_REC_NO_CLUSTERS` | Cluster recurrence body is excluded; split recurrence remains | Change the host wrapper dispatch so every required A3B SM89 route selects split kernels |
| `src/kernels/cuda/sampler.cu` | `AM_CLUSTER` is selected only when `__CUDA_ARCH__ >= 900`; older-target stub is separately guarded | Cluster sampler body is not emitted for SM89 | Confirm wrapper rejects cluster mode and ordinary block sampler remains selected |
| `src/models/qwen4exp/kernels/qsa_select.cu` | `SEL_CLUSTER` is selected only on SM90+; cluster instruction definitions are in the guarded block | Cluster top-k body is excluded from SM89 | Confirm register/wide CTA fallback preserves the exact A3B selected block IDs |

**Interpretation:** these guards reduce the set of files that need source separation, but do not by themselves make a whole subsystem compatible. A guarded wrapper can still trap, and a host capability predicate can still choose the wrong branch. PH1-02 and the subsystem parity tasks must prove the selected path.

The unguarded/uncertain source-level blockers explicitly carried into PH1-16 are:
1. Shared `dense_ops.cu:gdn_gating_proj_kernel` — `__cluster_dims__(1,1,8)` and DSM.
2. Qwen4Exp `hc8_gr.cu:hc8_down_kernel` — `__cluster_dims__(MAX_HC,1,1)` and DSM.
3. Qwen4Exp `hc_fused.cu` and its `hc_fused_a3b.cu` include variant — TMA bulk/tensor-map operations and cluster-scope mbarrier fence, with runtime major-12 check but no observed SM90+ compile guard.

The inventory is not declared exhaustive until PH1-16's repository-wide scan covers all production CUDA translation units and textual includes.


### F04-A3B-09 — W8A8 DP4A GEMV is co-located with Blackwell-only TMA GEMM

- **Status:** CONFIRMED build-target mismatch; exact Ada extraction remains an implementation task.
- **Sources:** `src/prefill/i8_gemm.cu:1-7,108-121,185-197,315-332,576-583,651-689`; `include/basalt/prefill/i8_gemm.hpp:41-50`; `src/models/qwen4exp/kernels/dense_w8a8.cu:90-126`; root `CMakeLists.txt:2518-2521`; `src/models/qwen4exp/qwen4exp.cmake:60-66`.
- **Observed:** one translation unit contains the TMA tensor-map GEMM (mbarrier and `cp.async.bulk.tensor.2d`, including a cluster-scope mbarrier-init fence) and the short-window `gemv_kernel<T>` DP4A path. `gemm_segmented` dispatches to `gemv_segmented` for `tokens <= kGemvMaxT (8)`; larger token counts use the tiled TMA GEMM.
- **Target:** root CMake assigns `prefill_i8` to `BASALT_CUDA_ARCH_A`, and Qwen4Exp's kernel target links that library. This is correct for Blackwell, but does not provide the DP4A GEMV as an SM89 object.
- **Actual callsites:** ordinary generation is T=1 through `load/token_path.cpp:141-144` → `NativeHead::run`; verifier calls `w8a8_head` with actual window T through `record_head.cpp:89-92`.
- **Implication:** the Ada work is not a runtime-only branch fix. Extract `gemv_kernel<T>`, `gemv_segmented` and the minimum common plane/scale helpers into an Ada target or otherwise compile-guard the TMA half. Preserve the Blackwell `prefill_i8` path for T>8.
- **Test gap:** `tests/kernels/i8_gemm_epilogue_test.cpp` links the existing `prefill_i8` target; its T=1/5/8 coverage does not prove an Ada-built object. Add a separate test target linked to the Ada GEMV implementation, and assert T=9 never enters TMA.



### F04-A3B-10 — The A3B INT8 output head's DP4A kernel cannot be used from the existing Blackwell-only library on SM89

- **Status:** CONFIRMED target mismatch; extraction/dispatch is a Phase 1 task.
- **Sources:** `src/prefill/i8_gemm.cu:1-7,108-121,185-197,315-332,576-583,651-689`; `include/basalt/prefill/i8_gemm.hpp:41-50`; `src/models/qwen4exp/kernels/dense_w8a8.cu:90-126`; `src/models/qwen4exp/load/token_path.cpp:141-144`; `src/models/qwen4exp/decode/native_head.cpp:187-195`; `src/models/qwen4exp/decode/verify/record_head.cpp:89-92`; root `CMakeLists.txt:2518-2521`.
- **Observed:** `i8_gemm.cu` contains both the TMA GEMM (tensor maps, mbarrier and cluster fence) and the DP4A `gemv_segmented` path. `gemm_segmented` routes up to eight tokens into GEMV but larger windows into the TMA GEMM.
- **Target:** the full TU is in `prefill_i8`, explicitly assigned the Blackwell A-variant. The Qwen4Exp kernel library links this target, so the DP4A branch is not presently supplied as an SM89-built code object.
- **Actual A3B calls:** ordinary generation is fixed T=1 through `NativeHead::run`; verifier passes its actual window size to the same `w8a8_head` wrapper.
- **Implication:** split the DP4A GEMV implementation and minimum plane/scale helpers into an Ada-capable target (or isolate TMA code behind correct architecture guards). Provide an SM89 wrapper for T≤8 and an explicit T>8 reject/chunk policy. Keep the existing Blackwell A-variant library for full TMA GEMM.
- **Validation gap:** existing `i8_gemm_epilogue_test` links `prefill_i8` and exercises both GEMV and TMA windows. It does not demonstrate that a separately built Ada GEMV object exists. Add a dedicated SM89 GEMV test target and preserve the existing Blackwell test.


## F04-A3B-11 — Standard A3B prompt dense INT8 is TMA above eight tokens

- **Status:** CONFIRMED mandatory SM89 prompt-path gap.
- **Sources:** `docs/model-file/qwen4-35b-a3b.md:1-48`; `src/models/qwen4exp/load/qfn_run.cpp:118-132`; `src/models/qwen4exp/prefill/projection.cpp:31-63`; `src/models/qwen4exp/prefill/gemm.cu:528-543`; `src/models/qwen4exp/prefill/shared_expert.cpp:11-24`; `src/prefill/i8_gemm.cu:108-121,185-197,315-332,651-689`; root `CMakeLists.txt:2518-2523`.
- **Pack contract:** the standard A3B `dense_i8` section is the only copy of every dense layer projection, including attention, GDN, QSA and shared expert. It stores INT8 codes `[out][in]` plus one FP32 scale per output row; prompt and decode both read it.
- **Prompt caller:** `qfn_run.cpp` sets `native_dense=false` for the standard pack when `attn_output.weight` and `ssm_out.weight` are present. `prefill/projection.cpp::dense_proj` then uses `Gemm::i8_multi`; this quantizes activations into an INT8 plane and calls `prefill::i8::gemm_segmented`. Shared-expert prefill uses the same projection path for gate/up and down.
- **Kernel dispatch:** `gemm_segmented` uses `gemv_segmented` / `gemv_kernel<T>` with `__dp4a` for up to eight tokens. More than eight tokens select the tiled TMA INT8 GEMM.
- **Build boundary:** the same `src/prefill/i8_gemm.cu` translation unit contains both DP4A GEMV and the TMA GEMM, whose body uses tensor maps, TMA loads, mbarriers and `fence.mbarrier_init.release.cluster`. Root CMake builds the entire `prefill_i8` object with `BASALT_CUDA_ARCH_A` (120a/121a), not as an SM89 object.
- **Important separation:** a short-window host branch choosing DP4A does not make that code object available to the Ada build. Decode's `dense_sk()` is not a prompt substitute: it consumes Q8_1 activations, only covers K=2048/4096, and does not preserve the prompt plane/scale/epilogue contract. A3B's compiled shape defines `Shape.ff` as the routed/shared expert width and sets `kA3b.ff=512` (`include/basalt/models/qwen4exp/shape.hpp:17-29`), so the prompt shared-expert down K=512 must be covered by PH1-18.
- **Implication:** the standard A3B prompt path requires a separately built Ada INT8 implementation. A correctness-first option is to extract <=8-token DP4A GEMV and chunk longer prompts into <=8-token windows. The expected throughput option is an Ada tiled INT8 MMA kernel with CTA-local `cp.async`; both must preserve activation and row scales, multi-segment outputs and Store/Add/StoreBF16 epilogues. Keep the Blackwell TMA implementation unchanged.

### Required SM89 acceptance

- [ ] Enumerate all standard A3B dense projection names and shapes, including shared expert.
- [ ] Build the short-window DP4A path independently of the A-variant `prefill_i8` object.
- [ ] T=1, 8, 9 and larger prompt chunks run without TMA; T>8 must chunk safely or use an Ada INT8-MMA schedule.
- [ ] Cover every A3B K, including shared-expert down K=512.
- [ ] Preserve scales, split-K INT32 accumulation, segmented outputs and all epilogues.
- [ ] The selected Ada object contains no tensor-map/TMA/cluster-fence code; Blackwell TMA remains unchanged.

## F04-A3B-12 — A3B prompt HC FP8 is a three-stage path, not a single unsupported kernel

- **Status:** CONFIRMED split path; the prompt down product is the mandatory SM89 gap.
- **Sources:** `src/models/qwen4exp/prefill/layer.cpp:48-125`; `src/models/qwen4exp/prefill/kernels.cu:1-12,131-136`; `src/models/qwen4exp/prefill/kernels_body.inc:268-286,402-424,438-460,1069-1094`; `src/kernels/cuda/fp8_gemm.cu:110-178`; `include/basalt/kernels/fp8_tma/common.cuh:117-132`; root `CMakeLists.txt:2470-2498`.
- **Observed dispatch:** the standard pack's HC FP8 scales select the `f8` branch in `prefill/layer.cpp`. It calls `hc_read_f8` to create normalized E4M3 activation rows, then `fp8_a8_gemm_f32` for the down product, then `gr_up_mix_f8` for up/mix.
- **Read and up candidates:** the A3B instantiation of `kernels_body.inc` implements `hc_read_f8` as an ordinary CTA kernel and `gr_up_mix_f8` with standard per-tensor `mma.sync...e4m3.e4m3` plus `cp.async`. These are source-level Ada candidates, not yet SM89-compiled or physically tested.
- **Down gap:** `fp8_a8_gemm_f32` goes through the `fp8_tma` library. The normal wrapper chooses a TMA schedule; its helper `mma_fp8_e4m3` in `common.cuh` uses `kind::mxf8f6f4.block_scale`. The limited non-TMA launcher shares this helper, so merely switching launchers does not make the path SM89-safe. The `fp8_tma` target is an A-variant 120a/121a target.
- **Implication:** do not port or disable the whole FP8 HC path indiscriminately. Preserve the existing A3B `hc_read_f8` and `gr_up_mix_f8` candidate paths; replace the prompt down product with an Ada per-tensor E4M3 MMA helper and CTA-local `cp.async` schedule. Keep the Blackwell `fp8_tma` path untouched. The decode-side `hc_fp8_mix_read` block-scaled path is separate and remains part of PH1-04.
- **Validation distinction:** prompt read, prompt up, prompt down and decode mix need separate parity tests. Passing the existing decode HC self-consistency test does not establish prompt down GEMM correctness.

### Required SM89 acceptance

- [ ] Real A3B `hc_fp8` pack codes/scales flow through the prompt branch.
- [ ] Read/up candidates compile and pass on SM89 without TMA, cluster or block scaling.
- [ ] Down uses per-tensor E4M3 MMA and non-TMA staging.
- [ ] Row/activation scale placement and accumulation order remain unchanged.
- [ ] Prompt down/up/read and decode mix pass independent numerical references; Blackwell paths remain unchanged.
