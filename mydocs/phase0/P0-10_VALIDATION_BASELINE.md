# P0-10 — Validation, Accuracy and Performance Baseline

**Status:** IN_PROGRESS — test entry points and acceptance method are documented; physical SM89 measurements do not yet exist in this investigation.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`.  
**Detailed acceptance tasks:** [PH1-01..PH1-18](../PHASE_1_KERNEL_TASK_BREAKDOWN.md).

## 1. Current evidence limits

The current hosted CI configures x64 for SM120 and Arm64 for SM121. The hosted runner has no GPU; its CTest lane excludes GPU-labelled tests. A green hosted CI result therefore cannot prove SM89 device execution.

Relevant inventory: `P0-01_BUILD_TEST_BENCH_ENTRYPOINTS.md`.

No new SM89 configure/build/test/benchmark/inference command has been run in this documentation phase. Do not report any SM89 test or performance result until an actual device run produces a reproducible artifact.

## 2. Validation layers

| Layer | Purpose | Required evidence |
|---|---|---|
| Configure/build | Verify the architecture and target split | Full configure log, generated architecture list, compile commands, link result |
| CPU tests | Protect parsing, loader metadata, planners, expert layout and fallback logic | Test names, counts, results and skipped-test reasons |
| Kernel parity | Validate each replacement kernel | Exact input seed/geometry, baseline implementation, CPU/reference output, max abs/rel and RMS error |
| GPU sanitizer | Catch illegal memory, synchronization and race behavior | Compute Sanitizer memcheck, racecheck, synccheck and initcheck where applicable |
| Model loading | Validate exact A3B Basalt pack | File hash, section metadata, tensor counts, scale-tail checks, allocation report |
| Text inference | Validate full end-to-end model | Fixed prompts, tokenizer/protocol version, greedy output, logits/KLD and session results |
| Serving lifecycle | Validate prompt/decode/verify and multi-request behavior | One-slot baseline first, then concurrency and reset/restore cases |
| Performance | Quantify usefulness on RTX 4090 | Prefill tokens/s, first-token latency, decode tokens/s, per-window latency, p50/p95, VRAM/RAM and CPU-tier share |
| Regression | Preserve Blackwell behavior | Existing SM120 and SM121 build/test baselines and before/after comparisons |

## 3. Reference and parity rules

1. Compare a changed Ada kernel against the current Basalt kernel or a deliberately chosen CPU/reference implementation. State which reference applies to each operation.
2. Use the exact A3B geometry and actual data formats; synthetic shapes alone do not close model integration.
3. Keep a fixed random seed for kernel parity and store the generated input or its reproducible recipe.
4. Report maximum absolute error, maximum relative error, RMS error and a metric appropriate to the operation (for example attention output, recurrent state, expert row or logits).
5. Record reduction order, accumulation dtype and activation quantization as part of the comparison contract.
6. Compare model quality on the same pack and same tokenized prompts. Record tokenizer/chat template, KV precision, PLE mode and expert placement.
7. Do not compare different pack quantizations as if the GPU port were the only changing variable.

## 4. Qwen4-A3B initial pass criteria

### Build and device selection

- Configure a primary SM89 build without enabling peer-GPU mode.
- Runtime identifies RTX 4090 as a supported primary device.
- Runtime must reject an unsupported primary device explicitly.
- Existing SM120/SM121 architecture settings and specialized targets remain unchanged.

### Kernel correctness

- Every mandatory TMA/cluster/DSM and block-scaled FP8 dependency has an Ada path or an explicit unsupported/optional status.
- Direct Blackwell FP4 block-scaled MMA is never launched on SM89.
- NVFP4 prefill runs through MMQ and retains expert scale-tail semantics.
- NVFP4 decode exercises the A3B 2048×512 `native_expert_grouped` DP4A route; verify the loaded format/layout, scale-tail propagation and that the alternate `dec_moe_vram` TMA mode cannot be selected on SM89.
- A3B HC FP8 decode `hc_fp8_mix_read(T=1)` passes parity using the Ada FP8 MMA path; the instruction stream contains no block-scaled MXFP8 operation.
- A3B prompt dense INT8 runs at T=1,8,9 and larger chunks through a separately compiled Ada object; no SM89 execution reaches `prefill_i8`'s TMA GEMM.
- A3B prompt HC FP8 read/up candidates pass parity and the down projection uses a non-TMA per-tensor E4M3 path; no block-scaled FP8 instruction reaches SM89.
- Prompt GDN compiles and runs its CTA-local mbarrier/`cp.async` pipeline on SM89 without a cluster-scope `fence.mbarrier_init` instruction; prompt state and convolution history pass parity for full/partial chunks.
- Decode GDN ordinary and segmented recurrence use split kernels on SM89; recurrent state and output pass parity at A3B geometry.
- QSA A3B follows the 2048-wide regular projection path; the 2560-wide `qsa_qproj_half` TMA launcher is never selected.
- SM89 QSA top-k selection uses a non-cluster reference/register/wide path; the cluster launch predicate rejects major 8 before launch.
- QSA TF32/BF16 block scoring accepts compute-capability major 8 when its shared-memory opt-in succeeds; the generic scoring fallback remains tested.
- QSA prompt attention exercises the `q4_moe` A3B-head variant using FP16 `mma.sync` and `cp.async`; decode attention uses the corresponding ordinary path.
- QSA indexer/block IDs (including tie-breaking/order), prompt-union attention, FP16/INT8 KV append/gather, decode attention outputs and session state pass parity at A3B geometry.
- The SM89 top-k test proves qsa_block_topk_cluster() returns false and the normal dispatcher still matches the reference for register, wide and short-active-block cases.
- The prompt-union test covers normal union, oversized-union split-D fallback, shared-memory-opt-in refusal and the per-query batch fallback; it compares against both qsa_prompt_attn_batch and an independent FP64 host reference.
- Mode 1 pinned-host streaming separately validates resolve, page-miss selection, 16-byte uint4 copies, slot replacement and stream counters; it is not used to conceal a mode-0 failure.
- Record the K/V-only memory floor at every context test: 20,480 B/token FP16 and 10,560 B/token INT8 across A3B's 10 QSA layers.
- No sanitizer error in the tested mandatory paths.

### Model and serving correctness

- Load the exact published A3B NVFP4 pack without model-weight rewriting.
- Complete text prompt → prefill → decode → session continuation → reset.
- Ordinary decode passes with MTP/DFlash2 disabled.
- Greedy output and logits are compared against a recorded reference.
- PLE works in both direct-I/O and RAM modes, with exact A3B active row width and ordered host-to-device ping-pong uploads.
- Q8_0 token embedding row gathers work from mapped host memory and the selected hot-row/fallback allocation mode is reported.
- The standard `head_i8` ordinary serving callsite is `load/token_path.cpp:141-144` (`run_head` → `NativeHead::run`, fixed T=1). It uses the Ada DP4A GEMV object; the verifier's `WindowRecorder::head()` actual-T call is tested independently. Verifier `T=1..8` uses the Ada DP4A object; `T>8` is rejected/deferred or handled by an explicit chunked fallback. No SM89 path reaches the TMA GEMM.
- Shared-expert decode uses the I8Row SwiGLU-down kernel for K=512 at T=1..3 and Q8_1/native-MMVQ fallback at T=4+; the verifier's 320-row chunk boundary and multi-row path are covered.
- GPU/CPU expert tier transitions do not change expert identity or scale-tail values.

### Initial context and performance

- Establish a small-context correctness baseline first.
- Test 8K, 32K, 128K, 262K and larger contexts as memory permits; 1M is a separate stretch gate, not an initial promise.
- Report first-token latency, prefill throughput, steady decode throughput, window latency, p50/p95 and total wall time.
- Report peak/steady VRAM, host RAM, PLE RAM, expert residency, CPU-served rows and PCIe transfer volume.
- Performance is reported, not passed by an arbitrary cross-GPU number. A required threshold must be set from the project goal and measured baseline before optimization acceptance.

## 5. Existing test and benchmark entry points

- CTest configuration uses `BUILD_TESTING=ON`; CPU and GPU tests carry labels.
- Hosted CPU gate currently runs `ctest --test-dir build -L cpu -LE avx512 -j 4 --output-on-failure --timeout 300`.
- Server tests: `python -m pytest serve/tests -n auto --dist worksteal -q`.
- Converter tests: `python -m unittest discover -s tools/convert -p "test_*.py"`.
- Standard performance driver: `basalt-bench`.
- Quality measurement: `basalt-bench --quality ...` and the existing quality scoring tools.
- Optional kernel microbench targets are enabled separately with `BASALT_BUILD_BENCH`.

These are source-inventoried entry points, not commands executed for this report. The exact build/test command set should be frozen after the Phase 1 CMake design is known.

## 6. Required evidence package for each implementation task

Each changed kernel or dispatch item must provide:

- Task ID and commit SHA.
- Source path/symbol before and after.
- GPU name, compute capability, driver, CUDA toolkit/compiler version.
- Exact configure/build command and architecture list.
- Test command, test target, pass/fail/skip counts.
- Test fixture/model pack hashes.
- Kernel geometry, dtype/format and seed.
- Accuracy/parity metrics.
- Latency/bandwidth/throughput measurements.
- VRAM/RAM/scratch/tier measurements.
- Known limitations and fallback behavior.

## 7. P0-10 closure conditions

- [ ] Enumerate all model/kernel tests for A3B and Qwen4Exp.
- [ ] Separate tests that can run in hosted CI from physical-SM89 tests.
- [ ] Map CPU reference/parity tests to each replacement kernel.
- [ ] Freeze A3B pack and prompt fixture hashes.
- [ ] Add actual-pack PLE Direct/RAM, NativeEmbed mapped-host and head_i8 DP4A tests to the SM89-specific matrix.
- [ ] Define the supported A3B W8A8 verifier-window size on SM89 and test the T=8/T=9 boundary.
- [ ] Define numeric tolerances per operation from existing tests or a documented reference.
- [ ] Define measurement configurations for one-GPU/one-slot and memory tiers.
- [ ] Preserve SM120/SM121 regression build/test evidence.
- [ ] Do not fill missing performance values with estimates.

## 8. Evidence boundary

This document defines validation design using the current source and existing test inventory. It contains no newly executed SM89 results, no inferred benchmark numbers, and no implementation authorization.


## 9. A3B-specific existing test coverage and gaps

| Area | Existing test | Current coverage | Missing SM89 acceptance |
|---|---|---|---|
| Dense INT8 pack | tests/models/qwen4exp/dense_i8_test.cpp | Metadata, tensor geometry, code/scale offsets and placement partitioning | Dense-SK selection, alignment boundaries, output parity and no Dense-TC fallthrough |
| HC FP8 decode | tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp | Synthetic E4M3 code/scale registration; T=1..8 per-token/window self-consistency | Independent reference output, real pack loader path, Ada instruction selection and numeric errors |
| HC FP8 prompt | tests/kernels/fp8_a8_gemm_test.cu and A3B `prefill_a3b` kernels | Existing GEMM test is linked to A-variant `fp8_tma`; A3B read/up path has no independent full-prompt test identified | Add Ada down-GEMM reference test plus real-pack read/up/full-HC tests |
| Dense INT8 prompt | tests/kernels/i8_gemm_epilogue_test.cpp | Existing test covers DP4A GEMV and TMA GEMM but links only Blackwell A-variant `prefill_i8` | Add Ada GEMV extraction test and long-prompt no-TMA path tests |
| NVFP4 prefill | MMQ format tests/kernels | Quantized tile formats and MMQ operation | A3B native-expert gather/tail parity on SM89; selector around FP4_MIN_TOKENS; full prompt path |
| NVFP4 decode | Format tables and CPU native expert kernels | Source-level format support and grouped-kernel instantiations | Exact SM89 code generation, A3B output parity and expert tier movement |
| GDN prompt recurrence | tests/models/qwen4exp/prefill/gdn_chunk_parity.cu | Chunk algorithm and historical reference coverage; verify actual production-kernel linkage and coverage | SM89 production gdn_prompt.cu compile, CTA barrier ordering, full/partial chunk state parity and sanitizer results |
| GDN decode recurrence | Existing recurrence/window tests | Individual algorithms and shape cases | SM89 dispatch through split APIs for all normal/segmented/fork branches; state parity |
| QSA block selection | tests/models/qwen4exp/kernels/qsa_topk_parity.cpp, qsa_scores_parity.cpp | Dispatched selector vs reference/CPU oracle across short/long contexts, query widths, ties and equal scores; selftest covers up to 524,288-cell context | Explicit SM89 assertion that cluster launch is refused; prove one-CTA register/wide fallback preserves IDs. Do not require --cluster-512k on Ada |
| QSA prompt attention | tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp | qsa_prompt_attn_batch vs decode-batch and FP64 host reference for synthetic FP16/INT8/Q4_0 pools | Dedicated qsa_prompt_attn_union and oversized-union split-D test at A3B geometry; actual prefill/qsa.cpp dispatch and real KV pools |
| QSA decode attention | tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp, qsa_dec_fused_parity.cpp | Synthetic Q4_0/NVFP4/INT8/FP16 pools, permuted pages, fused append/post and reference parity | Run exact kA3bShape dispatch on SM89 and validate graph/verify-window/state transitions |
| QSA KV streaming | tests/models/qwen4exp/kernels/kv_stream_parity.cpp | Resident vs pinned-host pools, evictions, page-map invariants, segmented windows for FP16/INT8/Q4_0 | Physical SM89 PCIe copy ordering, slot reuse, page miss accounting and memory floors under the actual A3B configuration |
| PLE Direct/RAM | `tests/ngram/ple_reader_test.cpp`, `ple_reader_concurrency_test.cpp`, `ple_reader_ram_test.cpp`, `tests/kernels/ple_gather_pool_test.cpp`, Qwen4Exp PLE parity tests | Reader correctness/concurrency and RAM staging; PLE arithmetic parity | Run exact A3B IQ4_NL table, compare Direct vs RAM row bytes/dequant values, validate two-buffer upload/event ordering, report SSD bytes/cache and RAM/pinned RAM |
| Q8_0 embedding | Existing quantized embedding/dequant kernels; no A3B mapped-host acceptance test identified in this pass | `iq_embed_rows` / `iq_dequant_f32` ordinary CUDA row dequant | Add A3B mapped-host, hot-row and VRAM-fallback test on SM89; compare against CPU dequant and validate token-row identity |
| W8A8 head | `tests/kernels/i8_gemm_epilogue_test.cpp`; `src/models/qwen4exp/load/token_path.cpp:141-144`; `src/models/qwen4exp/decode/native_head.cpp`; `src/models/qwen4exp/decode/verify/record_head.cpp` | Ordinary token generation calls `NativeHead::run` (T=1); verifier passes actual T; DP4A GEMV accepts through T=8, T>8 currently selects TMA | Add Ada-only DP4A object/dispatch tests for ordinary `token_path.cpp` T=1 and verifier T=1,2,5,8; assert verifier T=9 rejects or chunks and never calls TMA |
| Whole model | Existing model/serve test entrypoints | CPU/model integration under configured build | Physical RTX4090 full-pack, one-slot text inference with fixed outputs |

### HC FP8 reference-test contract

1. Raw dot: compare E4M3×E4M3 MMA to scalar/FP32 decode of exact input bytes.
2. Segment accumulation: compare each partial after activation segment scale.
3. Row scale: compare after BF16 row scale and existing coefficient.
4. Final transform: compare down-path activation, up output and injection output.
5. Window consistency: retain bitwise per-token T=1..8 consistency, but do not use it as a substitute for numerical reference parity.

Run identical fixtures on Blackwell and Ada implementations. Report max absolute error, max relative error, RMS error and output checksum. At least one test must load code/scales through the real A3B `hc_fp8` metadata and section.

### QSA prompt-union reference-test contract

- Exercise qsa_prompt_attn_union at the A3B geometry (16 query heads, 2 KV heads, head dimension 256); test both FP16 and INT8 K/V pools and gated/ungated outputs.
- Include an ordinary union tile below the configured union cap, an oversized union that selects split-D per query, and a forced shared-memory opt-in refusal that drives the caller's per-query fallback.
- Compare against qsa_prompt_attn_batch and an FP64 host reference; assert selected block IDs and query-to-tile independence as well as output error.
- Add an integration-level assertion that the actual prefill/qsa.cpp A3B dispatch can use the union path on SM89, then correctly takes the fallback when the union helper declines.

### GDN prompt reference-test contract

- Exercise the production `gdn_recurrence_bf16` entrypoint from `src/kernels/cuda/gdn_prompt.cu`, not only a copied/reference kernel.
- Test token counts 1, 15, 16, 17, multiples of 16, and a partial final chunk; test value-head counts 32 and 48 where the model uses them.
- Compare FP32 recurrent state, convolution history, normalized outputs and Q8_1/output-projection inputs against an independent CPU or established reference.
- Assert the SM89 object contains no `fence.mbarrier_init.release.cluster` and that all barrier objects are initialized and consumed within their owning CTA.
- Run Compute Sanitizer synccheck and racecheck after implementation authorization.



### GDN reference-test contract

- Exercise every `record_gdn.cpp` branch: `gs_split`, batch in-place segmented recurrence, normal recurrence lambda, `pk_z`, `gdnf_fork`, and non-fork `gdnf`.
- Compare recurrent state after each layer and verify-window commit, not just final logits.
- Test 1 token, short multi-token, max supported decode window, partial final segments, fork/join event ordering, reset and session restore.
- Assert SM89 dispatch chooses split APIs for both ordinary and segmented recurrence.
- Retain the Blackwell clustered implementation as the reference; do not alter its dispatch while adding Ada.



### Additional verified gaps: GDN BF16 and QSA union

- **GDN BF16:** the source test `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu` calls `gdn_recurrence` with FP32 QKV/Z. The production A3B prefill path calls `gdn_recurrence_bf16`. Add BF16 test inputs and call the BF16 overload directly; keep the current FP32 test as a separate algorithm regression.
- **GDN barrier:** after `mbarrier.init.shared::cta` by thread 0, the production kernel uses a cluster-scope fence before `__syncthreads`. Assert that the Ada object contains no cluster-scope fence and that the CTA barrier is sufficient for the CTA-local mbarrier users.
- **QSA union:** current `qsa_prompt_attn_parity.cpp` does not call `qsa_prompt_attn_union`; add union, split-D and forced-resource-failure tests and prove the live A3B `prefill/qsa.cpp` dispatch.
- **QSA top-k:** its cluster top-k has a separate compile-time SM90 gate; assert SM89 uses the register/wide CTA fallback and preserves the same block IDs.



### W8A8 build/test target split

The current `i8_gemm_epilogue_test` is linked to Blackwell A-variant `prefill_i8`, even though it covers the DP4A branch for T≤8. The SM89-specific validation matrix therefore requires a separate executable/test target linked to the extracted Ada DP4A GEMV target. Keep the existing full `i8_gemm_epilogue_test` on Blackwell so its TMA GEMM, stream-K and large-window coverage remains intact.



### PH1-17 memory/profile acceptance checklist

- Confirm the A3B profile file qwen4exp-40x256.prof is present in the packaged release and resolved automatically by --serve.
- Capture the full cache-sizing inputs and result; do not present the 24 GB VRAM / 96 GB RAM hardware inventory as available capacity.
- Validate the production A3B PLE call path in `load/vision.cpp`: 72-byte IQ4_NL rows, 1,048,576-row Direct reader cache, 256 max inflight, 40 ms/60 s SSD keepalive; report actual table row count and occupancy. Verify RAM mode locks/stages the full table.
- Measure PLE Direct and RAM modes separately; report full-table RAM commitment only for the RAM mode.
- Report KV payload floor separately from QSA indexer state, RoPE, sessions, scratch and host mirror.
- Include container-aware available/pinnable RAM and configured resident headroom in every result.



### Prompt Dense INT8 and HC FP8 acceptance boundaries

- Standard A3B prompt dense INT8 must be tested through `dense_proj → Gemm::i8_multi → gemm_segmented`, not only through decode Dense-SK. Include every A3B projection K, especially shared-expert down K=512.
- The DP4A short-window implementation must be linked from a separate SM89 object. Exercise T=1, 8, 9 and a larger prompt chunk; T>8 must chunk safely or run the Ada INT8-MMA path, never the Blackwell TMA GEMM.
- HC FP8 prompt coverage must test `hc_read_f8`, `gr_up_mix_f8`, and the down product separately. The existing decode HC self-consistency test does not establish prompt down GEMM correctness.
- Run real pack codes/scales through the loader path and compare the full prompt HC result with an independent E4M3/FP32 reference.
