# P0-08 — Memory Hierarchy and Transfer Inventory

**Status:** IN_PROGRESS — major tiers and ownership paths are identified; exact A3B runtime budgets and SM89 measurements remain open.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Local target hardware:** RTX 4090 (24 GB VRAM), 96 GB system RAM; these are validation-host constraints, not measured Basalt results.

## 1. Memory model

The first-port design must not assume that the entire Qwen4-35B-A3B weight set fits in 24 GB of VRAM. The A3B pack contains 256 routed experts per layer, a large PLE n-gram table, dense projection copies, HC tensors, output head and optional drafter/vision sections. Residency must be measured and managed through the existing tier design.

Required memory tiers:

1. GPU VRAM: resident model tensors, active expert cache, KV cache, scratch, attention and temporary projection buffers.
2. Pinned host RAM: expert blobs and staging buffers eligible for direct/asynchronous transfer.
3. Pageable host RAM: loaded model sections, CPU expert pool and optional PLE RAM copy.
4. NVMe/SSD: model artifact and PLE random-read backing store when direct I/O mode is selected.
5. Peer GPU memory: outside the single-GPU acceptance baseline; retain existing peer behavior but do not use it to prove SM89-primary support.

## 2. Source-backed paths

### Expert residency and scheduling

`src/models/qwen4exp/decode/expert_dispatch.cpp` maintains an expert-to-job map and assigns routed experts based on local residency, peer residency, bus/PCIe opportunity and CPU fallback. It reads the current layer's host-resident map, builds groups for VRAM-resident experts, stages eligible bus transfers and leaves remaining entries for CPU work. The scheduler also considers repeated expert IDs and per-window entry limits.

### NVFP4 blob lifetime

The expert blob includes the NVFP4 FP32 scale tail. `src/kernels/cpu/native_expert.cpp` includes the tail in the native expert byte length. Prefill's `mmq::gather_native` copies the tail into the MMQ group side buffer. VRAM, pinned-host and CPU copies must all preserve the same blob bytes and metadata.

### PLE I/O

The A3B model page says the n-gram table is IQ4_NL and is read from SSD by default; `--ple-io ram` locks it in host RAM. This is a significant host-memory and storage-I/O decision. It should remain a separate measured variable from expert residency and KV cache.

### PLE side-table path and memory ownership

The standard A3B prompt path does not pin or copy the complete IQ4_NL n-gram table to VRAM:

- The adapter declares `per_layer_token_embd.weight` as a PLE side table. `PleIoOptions` defaults to Direct; Direct mode uses a bounded `PleReader` against the source file. `--ple-io ram` creates a locked RAM-backed reader and must be measured separately.
- The prompt path computes the 16 row IDs on the host, gathers and dequantizes only the selected IQ4_NL rows into FP32 staging, then copies the current chunk to the device. Two host buffers and stream events allow the next chunk's row read to overlap current GPU work.
- The active A3B shape is 2048 wide; PLE row width is derived from `n_embd/16` (128), and row bytes must be computed from actual GGUF metadata. Do not use Flash-Next's 160-wide row-size comment as the A3B memory value.
- `ple_dev_gather` is a separate mapped-host RAM option. It is not the default path traced from the A3B prompt caller. Keep its mapped-host footprint separate if it is later enabled.

### Q8_0 token embedding path and memory ownership

- `NativeEmbed::load` attempts pinned/mapped host allocation for the Q8_0 embedding, obtains a CUDA device alias, and may retain selected hot rows in VRAM.
- The `iq_embed_rows` device kernel reads the mapped table and dequantizes selected token rows. This is ordinary global-memory access; it does not rely on TMA or cluster APIs.
- If host mapping/allocation fails, the existing loader can fall back to a VRAM copy. This is a functional fallback but may compete with model weights, experts, KV and output-head scratch for the 24 GB budget.
- Record mapped bytes, pinned bytes, hot-row VRAM bytes, fallback allocation, lookup latency and PCIe traffic. Do not silently report the fallback as mapped-host success.

### W8A8 output-head staging and build boundary

- The standard A3B `head_i8` section is loaded as INT8 codes plus FP32 row scales. The ordinary one-token `NativeHead::run` path quantizes to Q8_1 and calls W8A8.
- Current `gemm_segmented` uses a DP4A GEMV for `T<=8`; `T>8` enters a separate TMA GEMM. The containing `prefill_i8` library is currently a Blackwell A-variant target. The DP4A head arithmetic therefore needs a separately built Ada object/target; the TMA GEMM must remain outside SM89 code generation.
- First acceptance uses `T=1` ordinary decode. A verifier window over eight rows needs a chunked DP4A or another non-TMA route; until then it is outside the first Ada acceptance boundary.
- Include head activation scratch, output rows and any vocabulary/logit buffer in VRAM accounting. Do not count a source-level DP4A branch as usable until its object is present in the SM89 link graph.

### Async transfer and staging

The model uses host/device movement and asynchronous scheduling in its expert and attention paths. Any TMA-dependent staging must have a non-TMA replacement on SM89. Ada has `cp.async` and ordinary copy options, but does not have Hopper/Blackwell TMA.

## 3. SM89 resource constraints and implications

- SM89 supports asynchronous global-to-shared copy mechanisms such as `cp.async`; TMA is not available.
- SM89 does not support Thread Block Clusters or distributed shared memory.
- The documented maximum shared-memory allocation per block for compute capability 8.9 is 99 KiB. Any existing Blackwell tile/resource assumption must be checked against the actual Ada device limit and occupancy.
- A smaller tile, fewer stages, CTA-local synchronization or a multi-kernel decomposition may be required. Do not assume that replacing a TMA call with a copy instruction is sufficient: barrier lifetime, producer/consumer ownership, copy completion and launch ordering must be preserved.

Source feature references are recorded in `P0-04_BLACKWELL_FEATURE_DEPENDENCIES.md`; the hardware feature boundary must be kept consistent across all subsystem documents.

## 4. Memory budget model

No exact A3B one-card resident budget is recorded here because it depends on the chosen cache size, context, active slots, draft mode, KV precision, PLE mode and scratch/resource policy. The first implementation must report the following components separately:

`VRAM_total = weights_resident + experts_resident + embedding_hot_rows + KV + head_output + scratch + graph_pools + staging + allocator_slack`

`Host_total = model_backing + expert_pool + mapped_embedding + PLE_RAM + PLE_reader_cache + pinned_staging + tokenizer/runtime + OS_headroom`

Required measurements:
- Peak and steady-state VRAM by category.
- Resident routed experts per layer and total bytes.
- CPU-served expert count/rows and time.
- Pinned vs pageable host allocation size.
- PLE Direct-reader cache rows/bytes, SSD bytes/read throughput, page faults, CPU gather/dequant time and Direct-vs-RAM mode.
- PLE FP32 staging-buffer bytes, ping-pong buffer identity, H2D bytes/time and event overlap.
- Q8_0 embedding mapped/pinned host bytes, optional hot-row VRAM bytes, host-registration result and full-VRAM fallback bytes.
- Output-head Q8_1 activation scratch, head_i8 row scales, logit/output buffers and selected DP4A-vs-TMA dispatch mode.
- KV bytes per token, context length, active slot count, residency mode (fully resident vs pinned-host streaming) and pinned host mirror bytes.
- Scratch and graph-pool peaks during prefill, verify and decode.
- PCIe bytes, transfer count, transfer latency and overlap ratio.
- Allocation failures and cache eviction/reload behavior.

Do not publish a “fits on 24 GB” conclusion until all components have been measured in the same run.

## 4.1 A3B QSA KV-cache lower-bound calculation

The 10 QSA layers dominate a material part of long-context memory. A3B uses 2 KV heads with head dimension 256 and 10 QSA layers.

| Format | Calculation per QSA layer | Across 10 QSA layers |
|---|---|---:|
| FP16 | 2 KV heads × 256 values × 2 bytes × K/V 2 | 2,048 B/token/layer; 20,480 B/token total |
| INT8 | K/V codes: 2 × 256 bytes; scales: K/V × 2 heads × 4 groups × 2 bytes (group size 64) | 1,056 B/token/layer; 10,560 B/token total |

| Context | FP16 K/V only | INT8 K/V only |
|---:|---:|---:|
| 8K | 160 MiB | 82.5 MiB |
| 32K | 640 MiB | 330 MiB |
| 128K | 2.5 GiB | 1.289 GiB |
| 262,144 | 5 GiB | 2.578 GiB |
| 1,048,576 | 20 GiB | 10.3125 GiB |

These figures exclude indexer pooled-key state, tails/dead rows, page tables, position/RoPE arrays, attention scratch, graph pools, allocator overhead and additional active sessions. They are K/V format-size floors, not measured process allocations.

**Capacity consequence:** 1M-context FP16 with every QSA K/V page resident would consume about 20 GiB before model weights, routed-expert cache or other buffers. That is not a valid fully resident first-port configuration for a 24 GB RTX 4090. INT8 at 10.3125 GiB is also only the K/V floor and does not prove full-model fit.

### KV residency and pinned-host implications

- QsaState mode 0 is the default fully VRAM-resident mapping when no positive resident-window limit is configured.
- Mode 1 is explicit streaming: the complete logical K/V mirror is allocated in pinned mapped host RAM, while the configured resident window is held in VRAM. The source minimum is 20,480 cells per QSA layer.
- With four cells per page, the 20,480-cell minimum equals 5,120 pages per QSA layer.
- The stream resolver and data movement use ordinary CUDA resolve/copy kernels and 16-byte uint4 transfers; this is not TMA.
- For 1M context, the pinned host mirror's K/V lower bound is also 20 GiB FP16 or 10.3125 GiB INT8 across all 10 QSA layers. Include it in host RAM accounting alongside the CPU expert pool, model backing, PLE RAM mode and OS/runtime allocations.
- “Streaming is source-implemented” does not mean 1M context is feasible: PCIe throughput, pinning limits, indexer state, scratch and full model weights remain to be measured.

## 5. Initial operating sequence

1. Begin with one visible GPU and one serving slot. This isolates primary SM89 from peer behavior and avoids conflating two-device scheduling.
2. Start with a bounded expert cache and a short context. Record GPU/CPU tier split rather than attempting to pin all experts.
3. Validate NVFP4 expert blobs and tails through GPU and CPU tiers.
4. Measure PLE `direct` and `ram` as separate configurations; do not combine the results. Direct mode reports reader-cache and SSD metrics; RAM mode reports the full locked table size.
5. Validate Q8_0 `NativeEmbed` mapped-host alias and hot-row allocation independently from PLE; test host-map failure and the full-VRAM fallback.
6. Establish FP16 KV baseline, then INT8 KV; at 1M context, do not attempt fully resident FP16 on the 24 GB card.
7. Add longer contexts and more slots only after per-token KV and scratch growth are known.
8. Consider draft and vision allocations only after core text inference has passed.

## 6. Memory and transfer failure cases

| Failure | Required behavior |
|---|---|
| Expert not resident and pinned source absent | Route to CPU or explicit recoverable load path; never read an invalid alias |
| Partial asynchronous copy | Publish only completed batches; do not mark an expert resident before its bytes and tail are complete |
| Cache eviction during active use | Respect consumer completion event before slot reuse |
| PLE read miss or I/O failure | Surface an explicit error/fallback; do not silently use unrelated rows |
| PLE H2D ping-pong slot reused before copy completion | Wait on the consuming event before host overwrite; preserve row-to-token ordering |
| NativeEmbed host registration fails | Report and account for full-VRAM fallback; fail cleanly if the remaining VRAM budget is insufficient |
| KV allocation pressure | Fail or reduce capacity through an explicit policy; never corrupt state or silently truncate attention |
| Scratch exceeds SM89 shared-memory limit | Choose a smaller supported kernel or explicit fallback before launch |
| TMA/cluster-only route selected | Reject at dispatch or choose an Ada implementation before launching |
| CPU fallback dominates decode | Report tier distribution and latency; do not mark GPU path performance acceptance as passed |

## 7. P0-08 closure conditions

- [ ] Map every A3B model allocation and tier owner.
- [ ] Trace the runtime expert-cache budget and residency planner inputs.
- [ ] Trace pinned, mapped, direct-I/O and async transfer lifetimes, including the QSA mode-1 pinned mirror, PLE Direct/RAM staging and `kv_stream_resolve` copy completion.
- [ ] Trace `NativeEmbed` mapped-host allocation, hot-row residency and full-VRAM fallback.
- [ ] Trace W8A8 `head_i8` scratch/output allocations and verify the SM89 DP4A head target is separate from the Blackwell TMA GEMM.
- [ ] Include A3B's 10-layer QSA KV byte floors in context/residency budgets; do not infer 1M full-resident capacity from K/V-only math.
- [ ] Identify every TMA/cluster-dependent copy or synchronization stage.
- [ ] Record shared-memory limits for each critical Ada tile.
- [ ] Define reproducible one-GPU/one-slot measurement configurations.
- [ ] Establish per-category VRAM/RAM/SSD/PCIe measurements during authorized implementation.

## 8. Evidence boundary

The memory-tier behavior is source-mapped at `03e897d4d5534075733607eddce2e04832d4c213`; the hardware profile comes from the stated RTX 4090 development target. No exact A3B memory budget or SM89 performance is claimed. No source/build/test/benchmark/inference changes or runs were made.
