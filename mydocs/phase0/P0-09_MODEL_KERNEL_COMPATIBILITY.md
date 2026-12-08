# P0-09 — Model-to-Kernel Compatibility Matrix

**Status:** IN_PROGRESS — Qwen4-A3B target requirements and major call paths are consolidated; every A3B shape instantiation and fallback still needs closure.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`.

## 1. Model scope

| Order | Model | Basalt architecture / shape | Role |
|---|---|---|---|
| P1 | Qwen4-35B-A3B | `qwen4exp` / `kA3b` | First SM89 implementation and acceptance target |
| P2 | Qwen3.8-Flash-Next | `qwen4exp` / `kFlash` | Separate shared-engine comparison and regression track |
| Out of initial acceptance | Other `kMoe` or Qwen checkpoints | Shape/model-specific | Do not infer inclusion from a compiled shape |

GLM-5.3-Flash and DeepSeek-V4.1 remain confirmed exclusions. ERNIE-5.5, Hy4-flash and Gemma 4 are deferred, not rejected. Inkling 2 remains undecided.

## 2. Qwen4-35B-A3B subsystem matrix

| Subsystem | A3B requirement | Source evidence / current path | SM89 disposition | Status / blocking work |
|---|---|---|---|---|
| Build and device selection | A3B is primary on Ada, not a peer | Root primary allowlist is SM120/SM121; `PEER_ADA` only adds selected peer code; `dense_ops.cu` and `hc8_gr.cu` contain unguarded Cluster/DSM definitions, while `hc_fused.cu` and `hc_fused_a3b.cu` contain TMA/cluster-fence device code in the same primary-inherited target | Requires separate SM89 primary policy plus compile-time isolation/target split for all Cluster/DSM and TMA-only device code | **CONFIRMED primary gate + source-level compile blocker candidates**; PH1-01/16 |
| Model loader/pack | Standard A3B Basalt pack, NVFP4 routed experts, dense INT8, HC FP8, IQ4_NL PLE, INT8 head | A3B model/pack docs and native expert layout | Format-preserving path possible; A3B runtime not validated on SM89 | **IN_PROGRESS**; complete P0-05 |
| Prefill routed MoE | NVFP4 experts | NVFP4 MMQ path plus direct FP4 fast path | Use MMQ; prohibit direct Blackwell FP4 path on SM89 | **CONFIRMED dispatch gap**; add capability gate |
| Decode/verify MoE | Native NVFP4 expert pair and Q8_1 activation path | `dec_moe_layer_ok` → `record_moe.cpp` → `native_expert_grouped`; `Fmt<40>` uses DP4A and tail scales | A3B 2048×512 has a source-confirmed generic grouped CUDA route under `DecMoe::vram=-1`; separate TMA launcher is not the default route | **SOURCE-CONFIRMED CANDIDATE**; compile/runtime parity on SM89 pending; alternate launcher guard remains open |
| Dense projections — decode | INT8 rows for attention/GDN/QSA; shared expert has its own wrapper | `DenseI8::place()` registers `kNativeI8Row`; Dense-TC wrappers choose Dense-SK for eligible attention/GDN/QSA shapes; shared expert uses its own I8-row gate/up/down dispatch | Q8_1/INT8 DP4A candidates at K=2048/4096; shared expert K=512 uses I8Row gate/up and SwiGLU-down kernels, not Dense-SK | **SOURCE-CONFIRMED candidate routes**; validate exact format selection, predicates and physical SM89 parity |
| Dense projections — prompt | Standard pack's `dense_i8` section is the only copy of dense layer weights | `dense_proj()` → `Gemm::i8_multi()` → `gemm_segmented()`; T<=8 DP4A, T>8 TMA GEMM in A-variant `prefill_i8` | Requires an independently built Ada DP4A object plus a no-TMA large-chunk path | **CONFIRMED mandatory P0 gap**; PH1-18 |
| Hyper-connections — decode | Standard pack uses E4M3 rows and BF16 scales | `gr_read` / `fused_gr` route to `hc_fp8_mix_read(T=1)`; stream path uses block-scaled MXFP8 MMA | Replace decode mix with per-tensor E4M3 MMA | **CONFIRMED P0 gap**; PH1-04 |
| Hyper-connections — prompt | Standard pack uses E4M3 rows and BF16 scales | `hc_read_f8` + `gr_up_mix_f8` are existing CTA/per-tensor candidates; down goes through TMA/block-scaled `fp8_a8_gemm_f32` | Preserve read/up; add an Ada per-tensor E4M3 down GEMM with non-TMA staging | **CONFIRMED P0 gap**; PH1-04 |
| GDN | 30 layers, recurrent state and middle-chain; mandatory prompt and decode paths | Prompt `gdn_prompt.cu` uses `fence.mbarrier_init.release.cluster`; decode `gdn_window.cu` has cluster RecK/SegK wrappers plus split APIs; fused mid-chain probe is major==12 | Replace/guard the prompt cluster-scope mbarrier-init fence with a verified CTA-safe sequence; route all normal/segmented decode recurrence to split kernels; keep fusion disabled | **CONFIRMED P0 prompt fence + decode dispatch gaps**; prompt-state and decode-state parity pending |
| QSA | 10 layers, indexer, sparse KV selection and attention | A3B uses regular 2048-wide projections; TF32/BF16 scoring accepts CC8+; clustered top-k requires major>=9 and compatible PTX/binary, then falls back to one-CTA register/wide kernels | Prompt union/split-D attention uses FP16 MMA + cp.async; decode uses ordinary FP16 MMA; KV kernels are ordinary CUDA/pinned-host paths | **SOURCE-CONFIRMED Ada candidates**; dedicated prompt-union parity and full KV lifecycle remain pending |
| KV | FP16 baseline, INT8 target; 10 QSA layers | FP16/INT8 append and gather use ordinary CUDA kernels; INT8 uses 64-value groups and FP16 scales; mode 1 is explicit pinned-host streaming | Source-mapped Ada candidate; K/V floors are 20,480 B/token FP16 and 10,560 B/token INT8 across QSA layers | **PARTIAL**; physical append/resolve/gather/session parity and mode-1 PCIe validation pending |
| PLE | IQ4_NL table; direct SSD reads by default, RAM mode optional | Host `ngram_rows` + `PleTable::gather_rows` → FP32 staging → async H2D upload; ordinary PLE GPU ops | No Blackwell-only operation in the traced default route; active A3B row width is 128, dynamic table size and I/O need verification | **SOURCE-CONFIRMED Ada candidate**; Direct/RAM parity, event ordering and PCIe/RAM measurements pending |
| Token embedding | Q8_0 embedding table | `NativeEmbed` pinned/mapped host alias, optional VRAM hot rows, `iq_embed_rows` ordinary CUDA dequant | Ada-compatible arithmetic and memory path candidate; mapped-host and VRAM fallback must be measured | **SOURCE-CONFIRMED Ada candidate**; row parity, host registration and memory fallback pending |
| Output head | Standard `head_i8` INT8 codes + FP32 row scales | `load/token_path.cpp:141-144` ordinary `run_head` calls `NativeHead::run`; that wrapper uses fixed T=1. Verifier `WindowRecorder::head` passes actual T; `prefill_i8` uses DP4A GEMV through T=8 and TMA GEMM above 8 | Ordinary T=1 caller is **CONFIRMED**; `prefill_i8` remains 120a/121a-specialized. Verifier can cross T=8 | **CONFIRMED P0 build/dispatch gap**; split GEMV target and explicitly handle verifier T>8 |
| Sampling | Greedy/sampling | Cluster greedy path plus ordinary block argmax fallback | Ordinary fallback exists below SM90 | **LIKELY feasible**; validate A3B output parity |
| MTP / DFlash2 | Optional speculative acceleration | Included model pack | Defer until ordinary decode works | **DEFERRED first acceptance** |
| Vision / video | Pack includes vision tower and video support | Separate vision/model code paths | Independent SM89 feature work | **SEPARATE GATE** |
| One-GPU serving | One slot baseline, expert cache and PLE I/O | Existing serving and expert-tier framework | Should be retained with explicit Ada capability and resource policy | **PARTIAL**; memory and serve acceptance |
| Multi-GPU peer | Optional only | Existing peer path | Not part of primary Ada proof | **OUTSIDE first acceptance** |

## 3. Required A3B acceptance profile

The first pass should use the following controlled profile:

- GPU: one RTX 4090 as device 0; no peer GPU in the process.
- Model: exact published Qwen4-35B-A3B NVFP4 Basalt pack, recorded by file hash.
- Serving: one slot, ordinary decode, speculative drafting disabled.
- Modality: text only; vision/video disabled.
- KV: FP16 correctness baseline, then INT8.
- PLE: record separate `direct` and `ram` configurations.
- Expert placement: bounded VRAM cache with CPU fallback reporting; do not assume all experts resident.
- Context: small correctness context first, then increasing measured stages. 262K and 1M are later gates. A3B QSA K/V alone requires 5 GiB FP16 or 2.578 GiB INT8 at 262K; at 1M it requires 20 GiB FP16 or 10.3125 GiB INT8 before indexer/state/scratch. Fully resident 1M FP16 is excluded for the 24 GB RTX 4090 target.
- Outputs: fixed tokenized prompt fixtures and recorded tokenizer/chat protocol version.

The exact command and test fixture hashes belong in the validation report when implementation is authorized.

## 4. Compatibility labels

Use the following meanings consistently:

- **CONFIRMED:** exact source or documentation fact is established; it does not mean runtime validation passed.
- **LIKELY:** the primitives appear Ada-compatible, but a dependency or runtime case remains unverified.
- **UNRESOLVED:** source call chain, fallback, shape instantiation or runtime behavior has not been closed.
- **BLOCKER:** current code has no proven safe SM89 route for a required path.
- **DEFERRED:** deliberately outside first acceptance; not the same as unsupported.

A model row can be source-confirmed while still failing physical acceptance. Keep source evidence and runtime evidence in separate columns.

## 5. Qwen3.8-Flash-Next secondary matrix rule

Flash-Next has a separate `kFlash` geometry, pack format and model protocol. Shared `qwen4exp` source can be reused only after proving that a kernel template, layout, launch geometry and format contract cover both shapes. No A3B result is automatically a Flash-Next result, and no Flash-Next result is allowed to block the A3B first implementation.

## 6. P0-09 closure conditions

- [ ] Trace every A3B-specific translation unit and shape instantiation.
- [ ] Link each required tensor format to its loader, storage layout, runtime owner and kernel.
- [ ] Link every mandatory layer path to an Ada-safe dispatcher and implementation.
- [ ] Mark optional drafting and multimodal features as separate gates.
- [ ] Create independent P1 A3B and P2 Flash-Next acceptance entries.
- [ ] Verify one-GPU serving, session lifecycle and output protocol requirements.

## 7. Evidence boundary

The matrix consolidates P0-02, P0-03, P0-04 and P0-05 source evidence for `03e897d4d5534075733607eddce2e04832d4c213`. It is a compatibility plan, not a test report. No source, build, test, benchmark, or inference action was performed.
