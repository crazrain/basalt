# P0-11 — Phase 0 Synthesis and Exit Review

**Status:** IN_PROGRESS — working synthesis; Phase 0 is not yet closed.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Target:** SM89 primary GPU, first model Qwen4-35B-A3B (`qwen4exp`, `kA3b`).

## 1. Executive disposition

The repository is a credible SM89 port candidate. The evidence supports a path forward using Ada-capable operations and existing ordinary kernels; there is no technical basis to abandon the effort. However, the current project is not yet SM89-primary-capable, and source candidates do not establish a passing runtime.

The first usable target is deliberately narrow:

- RTX 4090 / SM89 as the **primary** CUDA device, independent of `PEER_ADA`.
- One GPU, one serving slot, text-only Qwen4-35B-A3B.
- Standard Qwen4-A3B Basalt pack; retain native NVFP4 routed-expert storage and scale tails.
- Prefill NVFP4 via MMQ (Q8_1 activations and INT8 Tensor Core).
- Decode NVFP4 via the source-confirmed A3B generic grouped route (Q8_1 + DP4A) on the 2048×512 expert geometry.
- A3B `head_i8` output head via an Ada-built DP4A GEMV. The ordinary serving caller is confirmed at `load/token_path.cpp:141-144`: `run_head` invokes `NativeHead::run()` with fixed T=1. The verifier's `WindowRecorder::head()` passes actual window T; T>8 must be chunked or rejected/deferred on SM89.
- PLE IQ4_NL via the traced host row-gather/FP32 staging/async-H2D path, and Q8_0 embeddings via mapped-host row lookup with reported VRAM hot rows or fallback.
- FP16 KV correctness baseline, then INT8 KV. Treat QSA mode 0 (fully resident) and mode 1 (pinned-host streaming) as separate configurations; no claim that the 1M K/V floor fits the RTX 4090.
- Bounded expert VRAM residency with explicit CPU-tier reporting; PLE storage mode measured separately.
- MTP/DFlash2, vision/video, peer-GPU, long-context stretch and dedicated Blackwell FP4 acceleration are separate gates.

This does not claim a working SM89 binary or a measured performance outcome.

## 2. Evidence inventory

| Work package | Current status | Primary evidence | Remaining exit work |
|---|---|---|---|
| P0-01 Repository baseline | COMPLETE | Repository baseline and build/test/bench inventories | Refresh baseline only if the port source SHA is intentionally advanced |
| P0-02 Build/architecture | COMPLETE | Primary allowlist, PEER_ADA distinction, target/CI matrix | Convert source map into a precise Phase 1 build and runtime capability design |
| P0-03 CUDA inventory | COMPLETE | All tracked CUDA TUs, device headers, subsystem and caller maps | Resolve per-kernel A3B alternatives as detailed in P0-04 through P0-09 |
| P0-04 Blackwell dependencies | PARTIAL | TMA, clusters/DSM, Dense TC, QSA/GDN/HC and NVFP4 analysis | Finish all mandatory Qwen4-A3B callsites, guard/fallback edges and common support TUs |
| P0-05 formats | IN_PROGRESS | A3B pack and loader docs; NVFP4 MMQ + grouped decode/CPU routes | Close exact loader/transfer contracts for dense INT8, HC FP8, head, embedding and PLE |
| P0-06 attention/KV | IN_PROGRESS | QSA/GDN call graph, indexer/selection and KV source families | Close every A3B launch and prove Ada alternatives/state lifecycle |
| P0-07 MoE | IN_PROGRESS | Prefill MMQ, decode grouped NVFP4 DP4A, expert tiers and CPU AVX2/AVX-512 | Verify SM89 generated code, kernel parity, expert transfer and tier reporting |
| P0-08 memory/transfers | IN_PROGRESS | VRAM/host/pinned/SSD/peer ownership and resource model | Trace residency planner, async copy completion and real capacity under the 4090 profile |
| P0-09 model/kernel matrix | IN_PROGRESS | A3B shape/format requirements mapped to core subsystems | Finish all mandatory projections/HC/QSA/GDN/KV/PLE/serving and shape instantiations |
| P0-10 validation | IN_PROGRESS | Existing build/tests, CPU references, bench and acceptance design | Freeze fixtures/tolerances and physical SM89 test matrix; no fabricated results |
| P0-11 synthesis | IN_PROGRESS | This document | Close remaining items and produce an evidence-backed exit recommendation |

## 3. Non-negotiable architecture decisions

### 3.1 Primary SM89 is a distinct target

- Add a genuine SM89 primary architecture selection and runtime device capability.
- Do not reuse `PEER_ADA` as evidence or implementation of primary support.
- Keep SM120/SM121 specialized targets and runtime paths intact.
- Build-target architecture and actual runtime primary-device capability must be checked separately.
- No Blackwell-specific target can be relabelled as a generic Ada target.

### 3.2 NVFP4 means format compatibility, not native Blackwell FP4 instructions

The standard A3B pack uses NVFP4 experts. That storage format is required for the first model-support milestone. The first SM89 routes are different from Blackwell's direct FP4 acceleration:

| Stage | First SM89 candidate | What must be proven |
|---|---|---|
| Prefill MoE | NVFP4 MMQ, Q8_1 activation, INT8 Tensor Core | SM89 selector always bypasses direct FP4; pack bytes and tail scales survive gather |
| Decode/verify MoE | A3B `native_expert_grouped`, Q8_1 activation, DP4A | `Fmt<40>` and 2048×512 specialized route compile/run on SM89; parity and tail scales |
| CPU tier | Existing AVX2/AVX-512 NVFP4 kernels | Runtime feature selection, parity, throughput and visible accounting |
| Deferred optimization | Direct block-scaled FP4 MMA / W4A4 | Reconsider only after baseline end-to-end measurements |

The TMA mode under `dec_moe_vram` is not the default A3B route under the inspected `DecMoe::vram=-1` setup. Keep it as a separate alternate-path guard requirement. Do not confuse `DecMoe::vram` with the external tier value carried by `DmRing::kind`.

## 4. Main critical path

```text
P0-04: finish architecture-specific dependencies
   |
   v
WP-01: build target / SM89 primary selection + PH1-16 compile isolation
   |
   v
WP-02: central runtime capability and dispatch boundary
   |
   v
WP-03: Ada kernel alternatives (PH1-03..08, PH1-13..16, PH1-18)
   |     - dense-SK fallback
   |     - HC FP8 per-tensor MMA
   |     - GDN prompt CTA barrier + split decode recurrence
   |     - QSA union / split-D parity
   |     - NVFP4 prefill MMQ and decode grouped DP4A
   |     - W8A8 output-head DP4A target
   |     - prompt dense INT8 and HC FP8 down products
   |
   +------> WP-04: A3B loader and pack formats (PH1-09)
                    |
                    v
             WP-05: QSA/GDN/KV/PLE + prompt sequence acceptance
                    |
                    v
             WP-06: MoE decode + expert profile/cache/RAM (PH1-07, PH1-17)
                    |
                    v
             WP-07: one-GPU, one-slot text serving (PH1-10)
                    |
                    v
             WP-08: correctness / sanitizer / quality /
                    memory / performance / SM120+121 regression (PH1-11)
                    |
                    v
             WP-09: Flash-Next and optional capabilities (PH1-12)
```

Some kernel tasks can be developed independently, but model-level acceptance must not bypass their prerequisite evidence.

## 5. Blocker and risk register

| ID | Severity | Blocker / risk | Current understanding | Closure requirement |
|---|---|---|---|---|
| R-01 | Critical | No primary SM89 build target | Existing primary architecture selection focuses on SM120/SM121 | Define explicit SM89 primary build and maintain Blackwell lane |
| R-02 | Critical | Runtime capability checks are distributed | Shape/type predicates can pass without proving hardware support | Centralize or audit capability at public launch boundaries |
| R-03 | Critical | A3B prefill may select Blackwell direct FP4 | `fp4_l` predicate lacks a visible architecture term | SM89 must force MMQ for every prompt length |
| R-04 | High | A3B NVFP4 grouped decode is not physically proven | Generic NVFP4/DP4A route exists in source | Compile/execute exact path on SM89; compare with CPU/reference |
| R-05 | Medium | A3B dense decode paths have distinct shape contracts | Dense-SK covers eligible attention/GDN/QSA K=2048/4096 projections; standard shared expert uses kNativeI8Row gate/up, I8Row SwiGLU-down T<=3, and Q8_1/native-MMVQ fallback T>3 at K=512; prompt dense_i8 is a separate TMA path (R-21) | Verify Dense-SK caller shapes and shared-expert fast/fallback window parity; validate prompt separately under PH1-18 |
| R-06 | Medium | QSA half-query fused projection is a separate 2560-wide path | A3B `N=2048` does not select `qsa_qproj_half` | Keep Flash-Next's 2560-wide path as an independent track |
| R-07 | Critical | A3B prompt GDN uses an SM90-only mbarrier-init fence scope; existing parity does not test BF16 A3B entrypoint | `gdn_prompt.cu:491` emits cluster fence after CTA-local mbarriers; `gdn_chunk_parity.cu` calls FP32 `gdn_recurrence`, while prefill calls BF16 overload | Preserve CTA-local barrier ordering without the SM90 cluster fence; add BF16 production-entrypoint parity and compile/run on SM89 |
| R-08 | Critical | GDN decode ordinary recurrence wrappers still choose cluster RecK/SegK below SM90 | Split recurrence APIs exist but are selected only in specific caller branches | Route all SM89 normal and segmented A3B decode recurrence through split kernels; verify state parity |
| R-09 | Critical | Standard A3B HC FP8 stream path uses block-scaled MXFP8 MMA even though T=1 avoids TMA | `hc_fp8_mix_read` is mandatory for the standard FP8 pack; Ada supports per-tensor but not block-scaled FP8 | Implement standard E4M3 MMA or validated fallback; preserve segment/row scales |
| R-10 | High | HC8 alternate fallback launches Cluster operations | Standard FP8 pack normally avoids HC8; fallback/alternate pack could enter it | Keep HC8 inaccessible on SM89 unless an Ada implementation is selected |
| R-11 | High | KV and PLE lifecycle not fully validated | FP16/INT8 KV; IQ4_NL PLE source paths exist | Close append/read/resolve and direct/RAM PLE correctness |
| R-12 | High | 24 GB memory fit is unknown | Tiering is source-mapped, not measured | Measure VRAM/RAM/PCIe/SSD and context/slot configuration |
| R-13 | High | Hosted CI is not a physical SM89 GPU validator | Existing CI primarily covers CPU tests and architecture packaging | Add authorized physical RTX4090 validation and retain SM120/121 regression |
| R-14 | Medium | Flash-Next and optional features can expand scope | `kFlash` and A3B have distinct model shapes and pack contracts | Keep Flash-Next, drafting, vision/video and long context outside first A3B gate |
| R-15 | Medium | A3B prompt QSA union path lacks dedicated parity coverage | Existing qsa_prompt_attn_parity covers per-query batch, not `qsa_prompt_attn_union`; union uses cp.async + FP16 mma.sync | Add union, split-D and forced-resource-fallback parity at A3B geometry before QSA acceptance |
| R-16 | Critical | A3B `head_i8` links a Blackwell-only `prefill_i8` library, so the existing DP4A GEMV is not yet in an SM89-built object | Ordinary serving caller is confirmed: `load/token_path.cpp:141-144` → `NativeHead::run(T=1)`; verifier `WindowRecorder::head` passes actual T and crosses the T=8 boundary | Split GEMV into an Ada-compilable target; route ordinary T=1 and verifier T=1..8 to DP4A; reject or chunk verifier T>8 before TMA |
| R-17 | High | W8A8 verifier windows over 8 tokens enter TMA GEMM | Current `gemm_segmented` uses DP4A GEMV only through T=8 | Implement a chunked <=8 DP4A fallback or keep >8 explicitly outside first A3B acceptance; never dispatch TMA on SM89 |
| R-18 | Medium | Q8_0 embedding depends on mapped/pinned host allocation | NativeEmbed can fall back to VRAM if mapping fails; no physical SM89 memory evidence exists | Validate device alias, hot rows, failure fallback and report pinned/RAM/VRAM usage |
| R-19 | Medium | PLE SSD/RAM behavior can dominate prompt latency or memory | Direct is default and uses PleReader; RAM locks the table; optional ple_dev uses a different mapped-host route | Verify active A3B row width and Direct/RAM identity; measure I/O, cache, staging, H2D overlap and RAM headroom |
| R-20 | Critical | SM90+ Cluster/DSM and TMA device definitions are included in primary-inherited shared and Qwen4Exp targets | `dense_ops.cu:gdn_gating_proj_kernel` and `hc8_gr.cu:hc8_down_kernel` have unguarded `__cluster_dims__`/DSM; `hc_fused.cu` and `hc_fused_a3b.cu` include TMA bulk/tensor-map code and cluster fence while only the host path checks `major==12` | Isolate/guard all definitions before SM89 build; preserve Blackwell implementations; exhaustively audit production CUDA targets |
| R-21 | Critical | Standard A3B prompt dense INT8 uses TMA GEMM for chunks above eight tokens; <=8 DP4A exists only inside the same A-variant object | `dense_proj` → `Gemm::i8_multi` → `gemm_segmented`; `prefill_i8` is 120a/121a-only | Extract an Ada DP4A target and add chunked DP4A or `cp.async`/INT8-MMA for long prompt chunks; never dispatch TMA on SM89 |
| R-22 | Critical | Standard A3B prompt HC FP8 down product enters the TMA/block-scaled A-variant path | `hc_read_f8` and `gr_up_mix_f8` are per-tensor/CTA candidates; `fp8_a8_gemm_f32` uses `fp8_tma` and block-scaled helper | Preserve read/up candidates and add an Ada per-tensor E4M3 down GEMM with non-TMA staging |

## 6. Phase 0 exit checklist

| Exit condition | Current disposition |
|---|---|
| Exact source baseline and build/test topology | COMPLETE |
| Primary vs peer architecture distinction | COMPLETE |
| CUDA translation-unit and device-header inventory | COMPLETE |
| All mandatory A3B Blackwell-only dependency/caller chains, including prompt dense INT8/HC FP8, decode HC FP8, GDN, NVFP4 and head TMA/cluster code | OPEN — P0-04 PARTIAL; PH1-04, PH1-16, PH1-18 defined |
| A3B tensor formats and loader-to-kernel contracts | OPEN — P0-05 IN_PROGRESS |
| QSA/GDN/KV prefill/decode state lifecycle, including BF16 GDN prompt barriers, split decode recurrence and QSA union/split-D branches | OPEN — P0-06 IN_PROGRESS; PH1-05, PH1-14, PH1-15 defined |
| A3B routed MoE, shared-expert native-MMVQ and expert tier end-to-end | OPEN — P0-07 IN_PROGRESS |
| A3B PLE/embedding/head loader and W8A8 Ada target split | OPEN — P0-05/P0-09 IN_PROGRESS; PH1-09, PH1-13 defined |
| Memory ownership, copy completion and capacity model, including QSA KV floors, expert cache auto-reserve, container-aware RAM headroom, PLE row cache and profile/package dependency | OPEN — P0-08 IN_PROGRESS; PH1-17 defined |
| Every mandatory A3B model operation linked to an Ada path, including prompt dense INT8 and HC FP8 down product | OPEN — P0-09 IN_PROGRESS; PH1-04/18 defined |
| Reproducible CPU/SM89/SM120/SM121 validation plan | OPEN — P0-10 IN_PROGRESS |
| Final blockers, implementation dependencies and exit recommendation | OPEN — P0-11 IN_PROGRESS |

Phase 0 is **not complete** until every remaining mandatory item is either evidenced or explicitly accepted as a known limitation in the exit review. The current Phase 1 blueprint is a detailed handoff draft, not a substitute for these exit conditions.

## 7. Evidence quality and limitations

- Source observations in this package are pinned to `03e897d4d5534075733607eddce2e04832d4c213`. The compile-time guard counterexamples and unguarded HC fused/TMA candidate are recorded in P0-04 sections 3.17–3.18.
- Model pack format statements are tied to the model and model-file docs at that same source revision.
- A source path, architecture guard, or template registration does not establish successful machine-code generation or runtime correctness on SM89.
- The RTX 4090 memory size is an input to the later measurement plan, not evidence that A3B fits or runs at a particular context.
- The old Adamant SM89 port and older SM80 ports are feasibility precedents only; they are not patch sources or proof of current Basalt compatibility.

## 8. Change-control boundary

No C/C++/CUDA source, CMake, CI workflow, packaging, model artifact or runtime setting was changed. No configure, build, test, benchmark, sanitizer or inference command was run during this investigation.

Phase 1 implementation remains **NOT AUTHORIZED** until this document is closed with an explicit Phase 0 recommendation and the repository owner authorizes the next phase.


### Additional A3B service-readiness facts

- The first A3B serve profile is present in the repository as data/profiles/qwen4exp-40x256.prof. profile_key() builds the name from GGUF architecture/block/expert metadata; tools/package_release.py packages all of data/profiles. Keep a release-archive presence test because server startup refuses a missing profile.
- A3B loader source confirms `load/vision.cpp` maps `--ple-io`, `ple_row_cache` (1,048,576 rows) and `ple_inflight` (256) into `PleIoOptions`, uses 40 ms / 60 s SSD keepalive in Direct mode, and sets lock=true for RAM. Standard A3B IQ4_NL rows are 72 bytes; the 72 MiB nominal row-cache payload is not the whole PLE table.
- Automatic GPU expert-cache capacity is computed from measured free VRAM less prompt, window, graph, draft and lazy-kernel reserve; automatic RAM capacity uses container-aware available/pinnable memory after resident headroom and pin-tracking reserve. There is no evidence that the full physical 96 GB is available to the expert tier.
- These facts are included in P0-08 and PH1-17; they improve first-run reproducibility but do not make the runtime capacity claim without an actual RTX 4090 serving run.

