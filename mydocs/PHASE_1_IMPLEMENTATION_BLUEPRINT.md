# Phase 1 — SM89 Implementation Blueprint

**Status:** READY FOR TECHNICAL REVIEW; implementation is not authorized by this document.  
**Depends on:** Phase 0 evidence under `mydocs/phase0/`.  
**Primary target:** RTX 4090 / SM89, Qwen4-35B-A3B (`qwen4exp`, `kA3b`).  
**Secondary target:** Qwen3.8-Flash-Next (`kFlash`) only after shared code paths are proven.  
**Detailed ticket source of truth:** [Phase 1 Kernel Task Breakdown](PHASE_1_KERNEL_TASK_BREAKDOWN.md) owns all `PH1-01` through `PH1-17` IDs; this overview uses `WP-01` through `WP-09` for broader workstreams.

## 1. Objective

Introduce native SM89 primary-GPU support without changing the behavior of the existing SM120/SM121 primary backends. The first useful milestone is **one-GPU, one-slot, text-only Qwen4-35B-A3B inference using the standard NVFP4 Basalt pack**, with expert memory tiering and ordinary decode. Vision/video and speculative drafting are separate later gates.

This blueprint intentionally describes implementation order and acceptance. It does not authorize source edits, build configuration changes, builds or tests.

## 2. Non-negotiable design rules

1. SM89 primary support is not `PEER_ADA`. It requires a first-class primary architecture selection and full target coverage.
2. Keep SM120 and SM121 architecture-specific targets and generated code paths intact. Do not reinterpret Blackwell `a-real` targets as generic CUDA targets.
3. Use runtime device capability to choose the implementation, not shape/type predicates alone.
4. A kernel that uses TMA, Thread Block Clusters, DSM, or a native Blackwell FP4 instruction must not be selected on SM89.
5. Preserve the Qwen4-A3B pack. NVFP4 expert storage support is P0; Blackwell-native FP4 acceleration is P2.
6. Make fallback choice explicit and observable. Do not silently fall back to CPU and then report the GPU path as passing.
7. Change one bounded subsystem at a time, with parity evidence before the next dependent task.
8. Preserve all memory and synchronization invariants when replacing TMA/cluster schedules with `cp.async`, ordinary copies, CTA-local work or multi-kernel decomposition.

## 3. Hardware capability contract

| Capability | SM89 | Implementation consequence |
|---|---|---|
| FP16/BF16 Tensor Core MMA | Yes | Retain compatible `mma.sync` paths |
| INT8 Tensor Core MMA | Yes | Use for dense INT8 and NVFP4 MMQ |
| FP8 Tensor Core | Yes | Retain FP8 arithmetic where scheduling is non-TMA |
| `cp.async` | Yes | Primary asynchronous global-to-shared building block |
| TMA / tensor maps / bulk async copies | No | Provide a different staging path |
| Thread Block Clusters / DSM | No | Use CTA-local or multi-kernel algorithms |
| Native block-scaled NVFP4 MMA instruction used by current FP4 path | No | Disable direct FP4 path; use NVFP4 MMQ |
| Max per-block shared-memory allocation | 99 KiB | Revisit tile size, stage count and occupancy |

The capability table is a dispatch design input. Each kernel must still prove its exact instruction, layout and resource eligibility.

## 4. Ordered implementation work packages

### WP-01 — Freeze the source and build contract

**Inputs:** P0-01, P0-02, P0-03.  
**Design output:** exact source SHA, CUDA/CMake constraints, primary-vs-peer architecture rules, effective target matrix.

Tasks:
- Keep the build target architecture and runtime device architecture as separate concepts.
- Add an SM89 primary selection without relying on `PEER_ADA`.
- Keep `BASALT_CUDA_ARCH_A` scoped to Blackwell specialized `120a/121a` targets; do not synthesize an Ada “A” target.
- Classify every CUDA target as common SM89/SM120/SM121, SM89-only, or Blackwell-specialized.
- Guard or isolate unconditional `__cluster_dims__`/DSM definitions (`dense_ops.cu`, `hc8_gr.cu`) and TMA/cluster-fence definitions (`hc_fused.cu`, `hc_fused_a3b.cu`) in primary-inherited targets even when a model path does not dispatch to them.
- Preserve the current single-architecture policy unless a separately reviewed multi-architecture need exists.
- Ensure generated code is present for every mandatory runtime path in the selected build.

**Acceptance:** configure metadata and compile-command audit show that all mandatory A3B kernels have SM89 code; no Blackwell-only target is accidentally relabelled; SM120/SM121 settings are unchanged.

### WP-02 — Add an explicit runtime capability/dispatch boundary

**Inputs:** P0-02 and P0-04.  
**Design output:** one auditable capability decision for each hardware-sensitive launcher.

Tasks:
- Trace all runtime users of `BASALT_CUDA_CC` and the selected primary CUDA device.
- Define capability predicates for FP8/INT8 MMA, TMA, cluster/DSM, native FP4 block-scaled MMA and shared-memory/resource limits.
- Make public wrappers check device capability before the launch.
- Keep model/shape/format eligibility separate from hardware eligibility.
- Add explicit unsupported-device errors where no fallback exists.
- Verify peer device predicates remain independent of primary-device predicates.

**Acceptance:** dispatch tests cover SM89, SM120 and SM121; every known SM90+/SM120-only path has a positive and negative capability test.

### WP-03 — Core Ada kernel alternatives

**Inputs:** P0-03 and P0-04.  
**Design output:** kernel-by-kernel fallback map and parity task list.

Implement in this order:

1. Reuse existing ordinary-CTA / SM80+ paths when their exact layout and geometry cover A3B.
2. Make the prompt GDN chunk kernel Ada-safe: replace/guard its SM90-only `fence.mbarrier_init.release.cluster` using a validated CTA-local mbarrier initialization/order sequence; separately route all decode and segmented recurrence callers to the split kernels. Verify state ordering and capture behavior.
3. Route Qwen NVFP4 prefill to MMQ on SM89; block direct block-scaled FP4 selection.
4. Split the W8A8 head's T<=8 DP4A GEMV into an Ada-compilable object; the current `prefill_i8` target contains a TMA GEMM and is explicitly Blackwell A-variant. The ordinary T=1 serving caller is confirmed in `load/token_path.cpp:141-144` (`run_head` → `NativeHead::run`); define the separate SM89 T>8 verifier-window fallback/defer boundary.
5. Use the A3B 2048×512 generic `native_expert_grouped` NVFP4 decode route (Q8_1 + DP4A); audit all writers of `DecMoe::vram` and guard any alternate `dec_moe_vram` mode against SM89.
6. Replace Dense TC's SM90-only A3B entrypoints with an Ada-compatible dense-SK/INT8 route where it covers the exact shape; implement missing variants only where no existing path covers it.
7. Keep A3B QSA on its regular 2048-wide `dense_proj` route (the `qsa_qproj_half` TMA gate is `N==2560`); separately track Flash-Next's 2560-wide path.
8. Keep the Qwen fused GDN middle-chain disabled on Ada; route every ordinary and segmented recurrence call through split kernels because current wrappers still select cluster RecK/SegK.
9. Split A3B HC FP8 by stage: preserve prompt `hc_read_f8` and `gr_up_mix_f8` per-tensor/CTA candidates, replace prompt down `fp8_a8_gemm_f32` with non-TMA per-tensor E4M3 MMA, and replace decode `hc_fp8_mix_read` block-scaled MXFP8 MMA.
10. Keep HC8 cluster operations behind a separate capability gate; only port a block-local HC8 algorithm if the selected pack/fallback requires it.
11. Add an Ada prompt dense INT8 object: standard A3B uses `Gemm::i8_multi`; <=8-token DP4A is co-located with >8-token TMA GEMM in the Blackwell A-variant `prefill_i8`. Extract the DP4A object and provide chunked DP4A or `cp.async`/INT8-MMA for long prompt chunks.
12. Audit sampler, expert tile and other shared paths for architecture-specific launch dependencies.

**Acceptance:** each fallback has kernel-level parity, resource/occupancy evidence and an explicit runtime dispatch test. No mandatory A3B call site can reach a Blackwell-only device body.

### WP-04 — Qwen4-A3B weight-format and loader integration

**Inputs:** P0-05.  
**Design output:** loader-to-runtime format matrix for the published pack.

Tasks:
- Load standard A3B Basalt file without rewriting NVFP4 expert blobs.
- Validate native expert offsets, dimensions, scale tails and expert counts.
- Validate dense INT8, HC FP8, PLE IQ4_NL, `head_i8` and Q8_0 embedding sections.
- Verify PLE's A3B active row width (`n_embd/16=128`), side-table metadata and Direct/RAM reader setup. The default prompt path is host `gather_rows` → FP32 staging → async H2D ping-pong; do not treat `ple_dev_gather` as the default caller without a separate call-site proof.
- Verify `NativeEmbed` Q8_0 mapped-host allocation, device alias, optional hot rows and full-VRAM fallback; record the chosen mode and memory cost.
- Keep `head_i8` codes/scales unchanged; the Ada execution object and T>8 window policy are handled by PH1-13.
- Keep MTP/DFlash2 and vision tensors loadable but do not require execution for the first text gate.
- Ensure all conversion/loader assumptions use A3B metadata and do not inherit Flash-Next geometry.

**Acceptance:** pack section inventory matches the file; expert data hashes and tail values survive host/VRAM/CPU transfers; model startup reaches the first text prompt without format mismatch.

### WP-05 — Prefill, QSA, GDN and KV path

**Inputs:** P0-06 and P0-09.  
**Design output:** A3B text prompt pipeline on SM89.

Tasks:
- Bring up embeddings and PLE.
- Bring up QSA indexer, selection, KV resolve and attention on the Ada-safe route.
- Bring up GDN projection, gate, recurrence and state update using non-cluster fallback.
- Bring up HC operations using non-TMA/non-cluster implementation.
- Establish FP16 KV baseline, then INT8 KV (Q8 group size 64, FP16 scale).
- Distinguish QSA mode 0 fully VRAM-resident from mode 1 explicit pinned-host streaming. Mode 1 uses ordinary resolve/copy kernels and a full host mirror; it is not a TMA path.
- Use the source-derived K/V floor across 10 A3B QSA layers: 20,480 B/token FP16 and 10,560 B/token INT8. A 1M FP16 cache is about 20 GiB before any weights or other allocations, so it is not a full-resident RTX 4090 target.
- Test chunked prefill and state/attention lifecycle.
- Validate pinned-host KV streaming as a distinct mode with page-miss/copy counters and host/PCIe accounting; do not silently fall back from mode 0.

**Acceptance:** layer-by-layer intermediate parity, QSA block-ID parity, GDN state parity and correct final prompt logits on the A3B geometry.

### WP-06 — Decode MoE and residency

**Inputs:** P0-07 and P0-08.  
**Design output:** one-GPU expert tier policy using the 4090's actual VRAM budget.

Tasks:
- Preserve the A3B `DecMoe::vram=-1` generic grouped route; audit every writer of this field and capability-gate any non-negative alternate mode.
- Validate the generic `native_expert_grouped` NVFP4/Q8_1/DP4A path at A3B geometry, including the expert FP32 scale tail.
- Keep `DmRing::kind` / `sink_.ext_kind` (host-tier classification) distinct from `DecMoe::vram` (GPU kernel mode).
- Validate CPU AVX2/AVX-512 NVFP4 fallback using the same expert blob/tail.
- Preserve pinned-host, bus/PCIe and CPU tier lifetimes.
- Record cache residency, CPU-served rows, copy overlap and evictions.
- Keep the shared expert's dense projections separate from routed NVFP4 expert logic.

**Acceptance:** no missing/duplicated experts; no scale-tail loss; no stale slot reuse; accurate tier accounting; deterministic greedy output under a fixed residency schedule.

### WP-07 — Single-GPU text serving

**Inputs:** WP-01 through WP-06, plus detailed-ticket acceptance for PH1-10 and PH1-13 through PH1-18.  
**Configuration:** one RTX 4090, one serving slot, no peer GPU, text-only, no speculative drafter.

Tasks:
- Start the model, load PLE and expert cache.
- Run prompt, multi-chunk prefill, ordinary decode and session continuation.
- Exercise reset/restore and verify-window paths.
- Compare fixed prompts to reference logits/output.
- Measure PLE direct vs RAM separately.

**Acceptance:** end-to-end text generation succeeds without unsupported-kernel dispatch, memory corruption, invalid tier ownership or protocol mismatch.

### WP-08 — Accuracy, safety and regression

**Inputs:** P0-10.  
**Tasks:**
- Run kernel parity and the relevant CPU/GPU test suites.
- Run Compute Sanitizer on all modified mandatory kernel paths.
- Run fixed A3B quality fixtures and record KLD/top-1/PPL.
- Run `basalt-bench` and report prefill/decode throughput, p50/p95 latency and memory/tier metrics.
- Rebuild and run the existing SM120/SM121 checks with no behavior regression.

**Acceptance:** the evidence package satisfies P0-10. Any missing hardware evidence is reported as pending, not inferred from CI.

### WP-09 — Secondary and optional capabilities

Only after PH1-08:
- Qwen3.8-Flash-Next (`kFlash`) independent compatibility/acceptance.
- MTP and DFlash2 speculative paths.
- Larger contexts up to 262K and 1M where memory allows.
- Vision and video paths.
- Dedicated Ada NVFP4 acceleration, only if MMQ performance makes it worthwhile.

These are not prerequisites for the first text-only A3B milestone.

## 5. Detailed ticket mapping and dependency graph

The following mapping prevents the broad overview workstreams from reusing the detailed ticket identifiers. The **PH1 IDs exist only in `PHASE_1_KERNEL_TASK_BREAKDOWN.md`** and are the canonical implementation tickets.

| Overview workstream | Detailed tickets | Main result |
|---|---|---|
| WP-01 — Build and compile boundary | PH1-01, PH1-16 | Primary SM89 build policy and isolation of unguarded Cluster/DSM/TMA definitions |
| WP-02 — Runtime capability | PH1-02 | Primary-vs-peer device capability and public dispatch gates |
| WP-03 — Core Ada kernel alternatives | PH1-03, PH1-04, PH1-05, PH1-06, PH1-07, PH1-13, PH1-18 | Decode Dense-SK, prompt INT8, HC FP8, GDN recurrence, NVFP4 and W8A8 Ada paths |
| WP-04 — A3B pack and loaders | PH1-09 | Standard NVFP4/dense INT8/HC FP8/PLE/head/embedding pack contract |
| WP-05 — Prompt attention and sequence | PH1-08, PH1-14, PH1-15 | QSA/KV lifecycle, BF16 prompt GDN and QSA prompt-union parity |
| WP-06 — Decode MoE and residency | PH1-07, PH1-17 | NVFP4 tier dispatch, expert profile, cache and memory budgets |
| WP-07 — One-GPU text serving | PH1-10 | One RTX 4090 / one slot / text-only generation |
| WP-08 — Validation and regression | PH1-11 | Correctness, sanitizer, quality, memory, performance and SM120/121 non-regression |
| WP-09 — Secondary models and optional features | PH1-12 | Flash-Next, draft, multimodal and long-context gates |

```text
WP-01 Build target + PH1-16 compile isolation
   |
WP-02 Runtime capability / dispatch
   |
   +--> WP-03 Ada kernel alternatives (PH1-03..08, PH1-13..16, PH1-18)
   |          |
   +--> WP-04 A3B pack / loader contract (PH1-09)
              |
          WP-05 Prompt attention / sequence
          WP-06 Decode MoE / residency / memory
              |
          WP-07 One-GPU A3B text serving (PH1-10)
              |
          WP-08 Acceptance / regression (PH1-11)
              |
          WP-09 Flash-Next and optional capabilities (PH1-12)
```

The detailed ticket dependency table is authoritative where the overview groups tasks. PH1-13 creates a shared Ada DP4A GEMV library consumed by both the W8A8 head and PH1-18 prompt dense INT8 work; do not build duplicate extraction targets. Independent kernel work may proceed in bounded branches after WP-01/02, but integration remains dependency-gated.

## 6. Phase 1 risk register

| Risk | Severity | Evidence | Mitigation |
|---|---|---|---|
| SM89 primary is mistaken for peer Ada | Critical | P0-02 root and GPU-select gates | Independent primary arch lane and runtime predicate |
| A3B prefill selects native FP4 on SM89 | Critical | `experts.hpp` and `moe_fp4.cu` | Explicit capability gate; route to MMQ |
| A3B `head_i8` links Blackwell-only `prefill_i8` library | Critical | T<=8 uses DP4A GEMV, but TU contains TMA/mbarrier.cluster and target is 120a/121a-only | Split/guard the GEMV into an Ada target; set T>8 policy |
| Decode MoE alternate TMA mode is reached on Ada | Critical | `DecMoe::vram` defaults to -1; A3B `n_ff=512` bypasses 640-wide glue; generic grouped route is selected | Audit all field writers; keep A3B grouped route and reject TMA mode on SM89 |
| Dense TC projection misses the dense-SK shape gate | High | `dense_tc()` uses `dense_sk()` only when the A3B INT8-row predicate passes; qsa half projection is not selected at N=2048 | Enumerate all A3B output shapes/alignment; prohibit SM90-only fallthrough |
| GDN normal/segmented recurrence selects cluster template | Critical | `dec_gdn_rec()` / `dec_gdn_rec_seg()` still use RecK/SegK; split APIs exist | Make SM89 dispatch use split APIs for every A3B mode |
| Standard A3B HC FP8 decode uses MXFP8 block-scaled MMA | Critical | `hc_fp8_mix` T=1 stream uses block-scale PTX | Implement per-tensor E4M3 decode mix; preserve scale order |
| Standard A3B prompt HC FP8 down uses TMA/block-scale | Critical | `hc_read_f8` and `gr_up_mix_f8` are per-tensor/CTA candidates; down enters `fp8_tma` | Preserve read/up and add an Ada non-TMA per-tensor E4M3 down GEMM |
| Standard A3B prompt dense INT8 uses TMA above T=8 | Critical | `prefill_i8` is 120a/121a-only; DP4A GEMV lives in the same TU | Add Ada DP4A object plus chunked/INT8-MMA long-prompt path |
| HC8 alternate fallback launches Cluster operations | High | `hc8_down_kernel` cluster dimensions; standard FP8 pack normally avoids it | Keep HC8 inaccessible on SM89 unless an Ada implementation is selected |
| CPU fallback masks a broken GPU path | High | Expert tier dispatcher | Report GPU/CPU row share and timing |
| NVFP4 scale tail is dropped during copy/gather | Critical | native expert and MMQ layouts | Explicit tail parity and copy-boundary tests |
| 24 GB VRAM budget is exceeded | High | model pack and memory-tier design | Bounded cache, per-category VRAM telemetry |
| PLE storage I/O dominates prompt time | Medium | A3B IQ4_NL PLE path | Measure direct vs RAM mode independently |
| A3B and Flash-Next shape evidence is conflated | High | `kA3b` vs `kFlash` | Separate acceptance manifests |
| Unconditional Cluster/DSM kernels block SM89 common target compilation | Critical | `dense_ops.cu` and `hc8_gr.cu` contain `__cluster_dims__`/DSM bodies without visible SM90 guards | Isolate/guard device code while retaining Blackwell target |
| Blackwell regression during CMake refactor | Critical | Existing SM120/SM121 specialized targets | Immutable regression matrix and target audit |

## 7. Definition of first usable SM89 release

The initial port is usable only when all of the following are true:

- Qwen4-35B-A3B standard NVFP4 Basalt pack loads without converting routed expert weights.
- SM89 is selected as a primary GPU by a documented build and runtime path, independently of `PEER_ADA`.
- Prefill uses the Ada-safe NVFP4 MMQ path and Ada prompt dense INT8 / HC FP8 down-product paths.
- The standard `head_i8` output head uses an SM89-built DP4A GEMV path for ordinary T=1 decode; no TMA GEMM is launched on Ada.
- PLE Direct/RAM and mapped-host Q8_0 embedding preserve their standard pack formats and pass row-identity/state validation.
- Decode uses the A3B `native_expert_grouped` NVFP4/Q8_1/DP4A path with parity evidence; CPU fallback remains enabled and its contribution is reported.
- QSA, GDN, HC (prompt and decode separately), PLE, KV, prompt/decode dense INT8, embedding, head and sampling paths needed for text inference are Ada-safe.
- One-GPU one-slot text serving completes end-to-end.
- Correctness, sanitizer, accuracy, performance and memory evidence is published.
- Existing SM120/SM121 behavior remains unchanged.

Vision/video, speculative drafting, 1M context and a dedicated FP4 acceleration kernel are separate post-milestone capabilities.

## 8. Authorization boundary

This document prepares implementation work but does not start it. No source, CMake, workflow, converter, model or runtime file should be changed until the repository owner explicitly authorizes Phase 1.


### W8A8 ordinary-serving caller evidence

The standard single-token A3B generation path is now traced in the pinned source baseline:

- `src/models/qwen4exp/load/token_path.cpp:141-144`: the `run_head` lambda uses `native_head.run(ss.block.mixed, ...)` when a native head is loaded.
- `src/models/qwen4exp/decode/native_head.cpp:187-195`: `NativeHead::run` quantizes one activation row and calls `w8a8_head(..., T=1, ...)` for `head_i8`.
- `src/models/qwen4exp/decode/verify/record_head.cpp:89-92`: verifier path calls `w8a8_head(..., T, ...)` with the real window length. The current W8A8 dispatcher selects DP4A GEMV through T=8 and TMA GEMM above T=8.

The ordinary serving callsite is therefore **CONFIRMED T=1**. The remaining implementation work is the SM89 object split and the independent verifier T>8 policy; no caller-trace gap remains for ordinary generation.


### W8A8 target boundary

`src/prefill/i8_gemm.cu` currently contains both the SM89-capable DP4A `gemv_segmented` path and the Blackwell TMA GEMM path. Root CMake puts the whole TU in the A-variant `prefill_i8` target. The SM89 design therefore needs an Ada-compilable GEMV object/target and a separate target selection in `qwen4exp.cmake`; merely calling `gemv_segmented` for T≤8 is insufficient because the linked object is not built for SM89. Keep T>8 verification out of the Ada path until it has an explicit chunked DP4A implementation or a new Ada non-TMA GEMM.


### A3B service profile and memory-plan dependency

A3B's ordinary serve start needs a profile. The model metadata resolves to qwen4exp-40x256; data/profiles/qwen4exp-40x256.prof is tracked and tools/package_release.py packs the entire data/profiles tree. Preserve this file in the release archive and verify the installed runtime resolves it without a manual flag.

Do not choose a hard-coded expert slot count from “24 GB VRAM / 96 GB RAM”. The current engine computes the VRAM cache from measured free bytes and reserve components, and computes the CPU resident complement from container-aware available/pinnable RAM, resident headroom and pin-tracking cost. Keep that policy for the first Ada implementation and add telemetry rather than replacing it with an estimate.

For standard A3B IQ4_NL PLE, width 128 gives 72 bytes per row. A 1,048,576-row Direct cache is 72 MiB nominal payload; the entire table is GGUF row_count × 72. Measure Direct and RAM modes separately. See P0-08 section 4.2 and PH1-17.

