# P0-08 — Memory Hierarchy and Transfer Inventory

**Status:** IN_PROGRESS — major tiers and ownership paths are identified; exact A3B runtime budgets and SM89 measurements remain open.  
**Source baseline:** `03e897d4d5534075733607eddce2e04832d4c213`  
**Detailed acceptance work:** PH1-17 in [the Phase 1 task breakdown](../PHASE_1_KERNEL_TASK_BREAKDOWN.md) defines profile packaging, automatic expert-cache formula, RAM headroom, PLE Direct/RAM, and KV-capacity gates.  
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


## 4.2 A3B expert-cache sizing, RAM planner and required serving profile

### Profile identity and release prerequisite

- cli::profile_key(meta) reads general.architecture, <arch>.block_count and <arch>.expert_count from GGUF metadata and returns <arch>-<layers>x<experts>.
- The A3B adapter documents the qwen4exp architecture. Its 40 layers / 256 routed experts therefore map to qwen4exp-40x256.
- The repository contains data/profiles/qwen4exp-40x256.prof (Git blob 319e7dee09949cf16ede1e91b2139d6d8eebb56b). The release packager's TREES includes the complete data/profiles directory, so the matching profile is part of the package input.
- qfn_run.cpp resolves data/profiles/<profile_key>.prof when no explicit --expert-profile is given. For --serve, absence of the profile is fatal: serving's verifier assumes the VRAM expert tier has a known ranking.
- shipped_profiles(key) currently declares a mandatory shipped-profile list only for qwen4exp-48x512; the A3B profile is instead found through the generic direct path. Keep a packaging test that confirms the A3B file is present in every release archive and that startup resolves this exact filename. Do not misclassify the absence from the shipped_profiles() required-list as absence of the A3B profile file.

**Release acceptance input:** data/profiles/qwen4exp-40x256.prof must survive tools/package_release.py unchanged and be available beneath the installed root's data/profiles/ directory. A serve-start smoke test after implementation must verify profile selection and the parsed (n_layers=40, n_expert=256) geometry.

### Automatic VRAM expert-cache formula

The current cache_size.cpp does not reserve a fixed percentage of the GPU. It measures current free VRAM after prior model allocations and a cuBLAS handle preparation step, then divides the remaining budget by the expert-slot stride:

slots_raw = floor((free_vram - reserved_vram) / cache_slot_bytes)\nexpert_slots = max(0, min(slots_raw, profile_ranked_pairs)) when a profile is loaded; otherwise max(0, slots_raw)

- cache_slot_bytes is the maximum expert blob size; when a profile is present it is rounded up to 256-byte alignment so profile placement and actual slot stride agree.
- The reserve is composed from reserve_b = max(--vram-reserve, late_room + vram_floor), then adds prompt scratch (when not borrowing cache slots), draft head/logit binding and late verifier/window/graph allocations. The current source formula computes prefill scratch as 160 MiB + (prefill_chunk * 680) / 1024 MiB when applicable; when the prompt borrows expert-cache slots this term is zero.
- The head and ordinary model projections are allocated before the auto-cache measurement. For serving with a prompt chunk, the cuBLAS prompt GEMM handle is prepared before reading free_vram, so both are already reflected in free_b.
- The current default late-room allowances include 96 MiB for lazy kernel/module loading and 24 MiB for one session's solo/batch windows. When batch windows are active, additional device buffers add 6 MiB per row above the verifier segment threshold; graph capture room is reserved separately and bounded by the free bytes left after the full expert-resident case. These are current source-policy constants, not a promised fixed total for A3B.
- When mapped CPU experts are enabled for serving, the planner allocates a temporary 1 GiB mapped-host probe and measures the resulting VRAM free-byte delta. It multiplies that measured per-GiB cost by the expert complement that remains outside the GPU cache and adds the result to the reserve.
- The cache logs its measured free VRAM, reserve, any raised floor, additional late allocations and resulting slot count. These fields are required evidence for the 24 GB RTX 4090 run.

### Automatic host RAM / resident expert tier

load/resident_plan.cpp constructs the RAM plan from container-aware memory readings. weights.cpp first computes total expert bytes as the sum across layers of n_expert * expert_layout.blob_bytes(layer); when experts are copied into ordinary pageable/pinned RAM rather than mmap/resident tiering, it refuses a startup where this total exceeds the platform RAM budget.

- ram_total = total_physical_memory().
- If resident pinning is enabled, ram_available = pinnable_memory(); otherwise it uses available_memory().
- The usable floor is computed as ram_available - ram_tier_room(ram_available, max(resident_headroom, plan_reserve(ram_reserve)) + pin_tracking_bytes(host_plan_bytes), resident_pin). The auto planner then uses this floor, the expert complement, peer exclusion, swap spares, lent cache slots and file cache to choose a resident budget and CPU pool.
- The planner also considers the expert complement outside the VRAM cache, cache-lent slots and swap spares, file-read cache, peer-exclusive state, CPU topology, P/E core layout, worker count and cgroup CPU quota.
- Therefore the stated 96 GB system RAM is not all available for experts. Do not derive resident CPU expert capacity as “96 GB - model bytes”; record the planner inputs, its computed floor, allocated pool bytes and OS/container availability.

### A3B PLE reader sizing (do not reuse the generic 90-byte comment)

The model-specific shape and the actual row format give a precise PLE reader cache budget. Source locators: Qwen4Exp active PLE width in include/basalt/models/qwen4exp/kernels/ngram.hpp:34-46; row-format calculation and GGUF shape-derived row count in src/models/qwen4exp/kernels/ngram.cpp:250-337; Direct reader and RAM staging in ngram.cpp:343-377; option defaults in include/basalt/models/qwen4exp/options.hpp:20-22 and PleIoOptions defaults in ngram.hpp:133-140.

- A3B n_embd=2048; PLE row width is n_embd/16 = 128 values.
- The standard table is IQ4_NL. PleTable::open derives IQ4_NL row bytes as (head_dim/32) * 18; for A3B this is (128/32)*18 = 72 bytes per row.
- Qwen4Exp option defaults are ple_row_cache = 1<<20 rows and ple_inflight = 256 I/O requests; the PleIoOptions API default is also max_inflight=256 and cache_rows=1<<20. The A3B loader explicitly overwrites both fields from those options in load/vision.cpp:37-49, then calls PleTable::open(o.model, err, pio) at line 58. The generic header's “90 B/row” comment is a different 160-wide shape and must not be used for A3B.
- At 72 bytes/row, a 1,048,576-row Direct-reader cache has a nominal payload capacity of 72 MiB (excluding cache indexing/alignment/allocator overhead). This is the row cache, not the full PLE table.
- The full standard IQ4_NL table size is ple_rows_from_GGUF * 72 bytes. The loader verifies head_dim * PLE_N_HEADS == model n_embd before attaching the table (vision.cpp:62-66), and wires the resulting PleTable into the session (vision.cpp:136-141,200; dispatch.cpp:170-180). Use the actual per_layer_token_embd.weight tensor's shape[1] from the A3B artifact to calculate it; no total is claimed from the generic source shape.
- Direct mode does not retain the entire table in process RAM: it opens a bounded PleReader against the source file and fills the row cache. The A3B loader sets SSD keepalive to one page after 40 ms idle for a 60-second window after the last request, and disables keepalive in RAM mode (vision.cpp:49-58). RAM mode sets pio.lock=true, stages/locks the full table using the RAM-backed reader and logs whether locking succeeded (vision.cpp:42-48,72-82), so its cost is the complete table size plus alignment/reader metadata.
- The converter guide documents a Q8_0 PLE splice as an alternative pack: Q8_0 rows are (128/32)*34 = 136 bytes, versus 72 bytes for IQ4_NL, and the guide records approximately 20.3 GiB for that Q8_0 table in --ple-io ram. This is a separate non-default artifact path and is not the standard A3B IQ4_NL memory requirement.

### Required measurements (add to the existing P0-08 budget record)

- Record the actual A3B PLE n_rows, row format, 72-byte row stride, Direct cache rows/bytes, actual Direct cache occupancy, SSD read bytes and latency, and RAM mode full-table committed/locked bytes.
- Record the profile key, profile file path/hash, profile ranking size, and package archive presence.
- Record every cache-sizing input: measured free_vram, total_vram, cache_slot_bytes, expert_total_bytes, prefill_mib, mtp_bind, late_room, vram_floor_mib, user reserve, mapped-host probe penalty and final expert slots.
- Record RAM planner ram_total, ram_available, resident_headroom, ram_reserve, pin_tracking_bytes, expert complement, file cache, swap-spare bytes, resulting pool bytes and the amount held back for OS/container headroom.
- Do not mark a 24 GB / 96 GB configuration usable from formulas alone. The implementation run must collect the actual basalt serve allocation report and peak resident data.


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


### Source locator index for section 4.2

| Concern | Pinned source locator |
|---|---|
| Profile key from GGUF architecture/block/expert metadata | src/models/qwen4exp/cli/options.cpp:16-29 |
| Server profile resolve and missing-profile fatal path | src/models/qwen4exp/load/qfn_run.cpp:82-105 |
| A3B geometry marker and side-table declaration | src/models/qwen4exp/adapter.cpp:56-59 |
| Profile included in release archive | tools/package_release.py:24-27,32-48 |
| Expert total bytes and default RAM-budget refusal | src/models/qwen4exp/load/weights.cpp:20-41 |
| Expert slot stride, profile alignment and initial free-VRAM measurement | src/models/qwen4exp/load/cache_size.cpp:86-116 |
| Prompt, MTP, late-window, late-room and graph reserve | src/models/qwen4exp/load/cache_size.cpp:117-180 |
| Mapped-host probe, computed slot count and profile cap | src/models/qwen4exp/load/cache_size.cpp:180-205 |
| PLE row format, actual GGUF shape, row count and Direct/RAM open behavior | src/models/qwen4exp/kernels/ngram.cpp:250-377 |
| PLE mode, row cache, in-flight count, SSD keepalive and actual open call | src/models/qwen4exp/load/vision.cpp:37-82,135-141,200 |
| PLE mode/cache option defaults and API defaults | include/basalt/models/qwen4exp/options.hpp:20-22; include/basalt/models/qwen4exp/kernels/ngram.hpp:133-151 |
| PLE pointer handoff to session/dispatch | src/models/qwen4exp/load/vision.cpp:200; src/models/qwen4exp/load/dispatch.cpp:170-180 |
| Container-aware RAM inputs and resident floor | src/models/qwen4exp/load/resident_plan.cpp:216-260 |
| Host complement, pinning, file cache and CPU topology inputs | src/models/qwen4exp/load/resident_plan.cpp:260-290 |

