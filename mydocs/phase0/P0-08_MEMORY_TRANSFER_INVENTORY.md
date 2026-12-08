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

`VRAM_total = weights_resident + experts_resident + KV + scratch + graph_pools + staging + allocator_slack`

`Host_total = model_backing + expert_pool + pinned_staging + PLE_RAM + tokenizer/runtime + OS_headroom`

Required measurements:
- Peak and steady-state VRAM by category.
- Resident routed experts per layer and total bytes.
- CPU-served expert count/rows and time.
- Pinned vs pageable host allocation size.
- PLE resident bytes, page faults/read throughput and direct-I/O latency.
- KV bytes per token, context length and active slot count.
- Scratch and graph-pool peaks during prefill, verify and decode.
- PCIe bytes, transfer count, transfer latency and overlap ratio.
- Allocation failures and cache eviction/reload behavior.

Do not publish a “fits on 24 GB” conclusion until all components have been measured in the same run.

## 5. Initial operating sequence

1. Begin with one visible GPU and one serving slot. This isolates primary SM89 from peer behavior and avoids conflating two-device scheduling.
2. Start with a bounded expert cache and a short context. Record GPU/CPU tier split rather than attempting to pin all experts.
3. Validate NVFP4 expert blobs and tails through GPU and CPU tiers.
4. Measure PLE `direct` and `ram` as separate configurations; do not combine the results.
5. Establish FP16 KV baseline, then INT8 KV.
6. Add longer contexts and more slots only after per-token KV and scratch growth are known.
7. Consider draft and vision allocations only after core text inference has passed.

## 6. Memory and transfer failure cases

| Failure | Required behavior |
|---|---|
| Expert not resident and pinned source absent | Route to CPU or explicit recoverable load path; never read an invalid alias |
| Partial asynchronous copy | Publish only completed batches; do not mark an expert resident before its bytes and tail are complete |
| Cache eviction during active use | Respect consumer completion event before slot reuse |
| PLE read miss or I/O failure | Surface an explicit error/fallback; do not silently use unrelated rows |
| KV allocation pressure | Fail or reduce capacity through an explicit policy; never corrupt state or silently truncate attention |
| Scratch exceeds SM89 shared-memory limit | Choose a smaller supported kernel or explicit fallback before launch |
| TMA/cluster-only route selected | Reject at dispatch or choose an Ada implementation before launching |
| CPU fallback dominates decode | Report tier distribution and latency; do not mark GPU path performance acceptance as passed |

## 7. P0-08 closure conditions

- [ ] Map every A3B model allocation and tier owner.
- [ ] Trace the runtime expert-cache budget and residency planner inputs.
- [ ] Trace pinned, mapped, direct-I/O and async transfer lifetimes.
- [ ] Identify every TMA/cluster-dependent copy or synchronization stage.
- [ ] Record shared-memory limits for each critical Ada tile.
- [ ] Define reproducible one-GPU/one-slot measurement configurations.
- [ ] Establish per-category VRAM/RAM/SSD/PCIe measurements during authorized implementation.

## 8. Evidence boundary

The memory-tier behavior is source-mapped at `03e897d4d5534075733607eddce2e04832d4c213`; the hardware profile comes from the stated RTX 4090 development target. No exact A3B memory budget or SM89 performance is claimed. No source/build/test/benchmark/inference changes or runs were made.
