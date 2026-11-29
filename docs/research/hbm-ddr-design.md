# HBM and DDR placement for single-stream Llama inference

**Design baseline** · 21 November 2026 · `develop` at `60406b08c78b8dbda7f05a9fc1553c9980ad1226`

## 1. Research question and recommendation

On dual-socket Xeon Max in Flat mode, how much does explicit use of HBM improve inference within a fixed memory
budget, and can HBM and DDR serve the same inference phase concurrently enough to improve throughput? These are two
different measurements. A model completing above the HBM capacity limit demonstrates capacity extension. A faster run
than matched DDR-only demonstrates a performance benefit from retaining selected data in HBM. A speedup over an
equivalent serial mixed-placement control, accompanied by concurrent traffic in the critical phase, is evidence for
bandwidth overlap.

**Proposed design.** Keep socket-local tensor parallelism (TP), the checkpoint manifest, the direct weight access used
by GEMV/GEMM, and the contiguous FP32 KV layout within each layer. Add a startup placement plan that budgets both
tiers per socket before loading. Use that plan for strict HBM-only and DDR-only controls and for hybrid runs with
independent placement of decode weights, KV, and AMX-packed prefill weights. Begin with layer-granular placement and
no migration. Investigate in-kernel mixing only after the placement and measurement baselines pass.

The object of study is one process, one active request, with either one socket or a two-socket TP team on a
Flat/Quadrant Xeon Max node. **HBM-only** and **DDR-only** here are application placements on the same Flat-mode
hardware. They cover engine-owned weight and inference-data regions, including embeddings, scratch, and exchange.
Executable pages, OS page cache, thread stacks, and small control allocations are outside that definition, and their
footprint and traffic are reported separately where observable. Record a separate result for BIOS Cache mode if it is
available. Intel describes distinct firmware memory and clustering modes.
[Intel Xeon Max configuration guide, §§2–4](https://cdrdv2-public.intel.com/782255/354227-intel-xeon-cpu-max-series-configuration-and-tuning-guide-1.pdf)

**Evidence in this document.** *Verified in source* describes the audited checkout. *Measured in the repository*
refers to historical campaigns with their original settings. *Derived* describes byte accounting or a model for
performance. *Proposed* describes future code and experiments. There are no new cluster measurements in this design.
The [existing capacity study](hbm-capacity-study.md) supplies the initial 8B/70B context ladder and experiment ideas.
This design specifies the shared implementation, a strict baseline, and the controls needed to test bandwidth overlap.
Capacity quantities below use GiB and KiB. Rates use decimal GB/s.

## 2. Current-state audit

### 2.1 Model loading, ownership and lifetimes

| Step | Verified in source | Consequence for tiering |
| --- | --- | --- |
| CLI and engine initialization | `run` and `runq` select FP32 and Q8_0 respectively. `engine_load_context` initializes kernels and workers, calls `read_checkpoint`, resolves context (default min of checkpoint and 4096), then the prefill backend, row capacity and pack type. In 1S, `read_checkpoint` already calls `weights_open`, so it may copy weights before context validation or before later regions are sized. | Move owned data decisions after effective context and prefill configuration are known. [`src/engine.c`, load and forward dispatch](../../src/model/engine.c) |
| On-disk format | `checkpoint_map` checks a regular file, endianness, shapes, RoPE/token IDs, the byte count, and manifest agreement. V3 stores FP32 or groupwise Q8_0 with FP32 scales and norms. Legacy FP32 and Q8 v2 are readable on their respective executables. The checkpoint is little-endian and read-only mapped in every path at first. `TensorDesc` stores role, layer, dimensions, dtype, offsets, and alias. Checkpoint order is role-major across layers. | Tier membership is a runtime choice. Keep the format and manifest as the authoritative source of offsets, and avoid even the file mapping when owned loading only needs the descriptor and fd. [`src/runtime.c`, checkpoint validation](../../src/core/runtime.c), [`src/shards.c`, manifest layout](../../src/model/shards.c) |
| One socket | `file` uses the mapping directly. `ddr` and `hbm` use `WeightStore`, with `weights_plan` grouping up to `WEIGHT_SEGMENTS` contiguous ranges into a weight region and a separate untied input embedding region. The loader uses bounded `pread` on the team, protects owned copies read-only, verifies residency, then unmaps the file. `tp_create_local` binds its whole-tensor `Shard` views to those bytes. | The fixed segment layout describes two roles and cannot represent arbitrary layer placement in a role-major file. Keep the file-view path and use the existing indexed shard descriptors for the planned owned path. [`src/loader.c`, weight plans and load](../../src/model/loader.c), [`src/tp.c`, local constructor](../../src/model/tp.c), [`include/loader.h`](../../src/model/loader.h) |
| Two sockets | `shards_plan_try` duplicates FP32 RMSNorms, row-shards Q/K/V and W1/W3, column-shards Wo/W2, row-shards the vocabulary classifier and uses a global input embedding if untied. Tied input embeddings share classifier bytes via vocabulary ownership. Q8 values and scales move together on group-aligned splits. `shards_bind` currently takes one base per socket plus the global base. `shards_load` reads row/copy pieces directly and packs compact columns through up to approximately 64 MiB of scratch per socket (at least one source row), reading full source rows on each socket. Once materialized, weights and packs are protected and forward passes use pointers. `file` at 2S loads unbound shard copies whose placement depends on first touch. | Reuse logical TP sharding and copy jobs. Add a destination assignment before binding. Budget scratch and distinguish column packing and page-cache traffic during load from inference. [`src/shards.c`, TP plan, binding and loading](../../src/model/shards.c), [`src/tp.c`, TP constructor](../../src/model/tp.c) |
| Packed weights | `configure_fp32` selects opt-in BF16 prefill from an FP32 checkpoint. W8A8 batched prefill selects AMX-INT8 when enabled and compatible (group size multiple of 64), otherwise VNNI or portable Q8. W8A32 stays per-token. `plan_packing` allocates and fills a second representation of the seven projection matrices per layer. BF16 decode and the normal BF16 last-row classifier use original FP32. Q8 decode uses original Q8 values and FP32 scales, and AMX-INT8 prefill still reads original scales. BF16 all-position logits can lazily allocate a separate packed classifier. | Treat packed bytes as a separate placement and capacity class. A DDR pack can preserve AMX eligibility when originals fit in HBM. Lock the backend in placement comparisons. [`src/engine.c`, prefill selection](../../src/model/engine.c), [`src/prefill.c`](../../src/model/prefill.c), [`src/tp.c`, packing and lazy classifier](../../src/model/tp.c), [`src/gemm.c`, Q8 GEMM](../../src/kernels/gemm.c) |
| KV and work | Both K and V are FP32 even for Q8 and BF16 prefill. Each socket reserves two extents for all of its layers, heads and configured positions. Pages appear on writes. `head` is the default layout, with head-relative position strides and K/V staging after QKV and RoPE. `rows` writes projection outputs directly into cache rows. `work_bytes_for` includes per-socket residual and normalized activations, Q, FFN hidden state, RoPE, optional staging, Q8 activations/scales, a context-sized score buffer, and attention scratch sized from the heads, context, workers and batch. Logits, some BF16 panels and diagnostics are separate allocations. | Separate KV layer placement from work placement. Reuse existing intra-layer addressing and exact work/pack sizing. Distinguish reserved, active, and resident bytes. [`src/tp.c`, setup and sizing](../../src/model/tp.c), [`src/tp.c`, logits and panels](../../src/model/tp.c), [`src/attention.c`, workspace and KV helpers](../../src/kernels/attention.c), [`k_kv_strides` and `k_kv_store`](../../src/kernels/attention.c) |

### 2.2 What the workers actually access

- **Decode.** `forward_fp32` and `forward_q8` read one embedding row, then stream the original projection weights for
  every layer. QKV and W1/W3 are fused kernel calls, with the latter producing SwiGLU results. Attention reads the
  active K/V history of this socket's heads and stores one position per layer. Wo and W2 produce full-width partials
  from each socket's columns, followed by two residual exchanges per layer in TP. Classifier rows are partitioned and
  produce a common logits vector. The bandwidth-critical matrices are regularly addressed, while the embedding is a
  small indirect read. `gemv.c` already partitions rows and tunes SIMD/prefetch behavior. Its internal hybrid row
  scheduler combines work assignment strategies within a team and is independent of memory tier.
  [`src/tp.c`, forward and embedding](../../src/model/tp.c), [`src/gemv.c`, team scheduling](../../src/kernels/gemv.c)
- **Prefill.** `run_sequence` submits a microbatch at a time and normally requests only final prompt logits.
  `forward_batch` handles FP32 GEMM, BF16/AMX and W8A8 GEMM on each socket using local weight representations, appends
  K/V, and runs causal attention. Its two batched reductions exchange residual partials of `M × dim` floats per socket
  per layer. Short prompts or small batches may be weight-limited. Larger batches reuse weights and can instead be
  limited by compute, exchange, or long-context attention. The default prefill attention is tiled with
  supported-shape/backend checks and a split fallback. Decode defaults to split-K with optional GQA-group reuse. Both
  consume per-layer pointers. [`src/app.c`, run loop](../../src/app/app.c),
  [`src/tp.c`, batched forward](../../src/model/tp.c),
  [`src/attention.c`, dispatch and fallback](../../src/kernels/attention.c),
  [batched prefill results](../results/numa-tp-prefill.md)
- **Affinity and communication.** The dual-socket path uses one persistent team per socket with the caller leading
  team 0 and a coordinator leading team 1. It dispatches exchange and compute work without a thread pool per tier. The
  exchange uses socket-owned partial storage plus flags or stamped synchronization, with phase timing available.
  Weight shards and KV are designed to stay local, but the exchange, the vocabulary output, and tied or global
  embedding lookups can produce UPI traffic. In 1S without a topology override the current pool may use the whole
  allowed CPU mask while weights are bound to the first discovered socket. Oversubscribing a supplied CPU list can
  also drop pinning. A controlled local run must constrain CPUs or use explicit topology and verify actual worker and
  coordinator placement. [`src/kernels_simd.c`, backend initialization](../../src/kernels/kernels_simd.c),
  [`src/workers.c`, teams and exchange](../../src/system/workers.c), [exchange implementation](../../src/system/workers.c),
  [`src/tp.c`, coordinators](../../src/model/tp.c)

### 2.3 Current NUMA behavior and gaps

| Area | Verified behavior and gap |
| --- | --- |
| Discovery | `Topology` pairs one CPU-bearing DDR node with at most one CPU-less HBM node per package. It snapshots the allowed CPU and memory sets before pinning, selects physical-core representatives for discovered socket lists, and uses sysfs initiators and read bandwidth to identify HBM. With missing NUMA performance attributes discovery requires an explicit package/HBM/DDR map for this case. There is a deliberate far-HBM diagnostic override and a virtual topology for tests. Multiple CPU-bearing nodes per package are rejected, so this is a Quadrant design today. [`src/numa.c`, package and tier classification](../../src/system/numa.c), [discovery and allowed-set cache](../../src/system/numa.c), [`include/numa.h`](../../src/system/numa.h) |
| Placement modes | `LLAMA_PLACEMENT=file\|ddr\|hbm`. In explicit `hbm`, the untied embedding goes to the first/own socket's DDR, even in otherwise HBM-resident runs. Tied embeddings stay with the classifier. 2S with both HBM nodes available is the normal auto configuration on the target node. Explicit DDR or file suppresses auto-2S, so mode comparisons must set socket count. The 1S legacy path can warn and use unbound memory with `LLAMA_PLACEMENT_STRICT=0`. The 2S path uses strict reservation calls for a named node even when verification is relaxed. [`src/loader.c`, placement modes and node selection](../../src/model/loader.c), [`src/tp.c`, auto sockets](../../src/model/tp.c), [TP placement](../../src/model/tp.c) |
| Binding and verification | `region_reserve_try` anonymously maps, aligns and single-node `mbind(MPOL_BIND)`s before first write, optionally advising THP. `region_verify` queries pages with `move_pages` in batches. `LLAMA_VERIFY_SAMPLES=0` or unset checks all logical base pages, while positive values sample stride and extent endpoints. It can report THP and inspect `numa_maps`. Weight and packed mappings are protected. KV may have missing pages before use. Region bookkeeping is process-global and main-thread serialized, with fixed live/history limits of 1024. [`src/numa.c`, region lifecycle](../../src/system/numa.c), [binding and verification](../../src/system/numa.c), [page queries](../../src/system/numa.c), [Linux NUMA memory policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html) |
| Budgeting | Default `LLAMA_HBM_BUDGET_GIB=56` per socket. One socket claims logical weight, KV, work, and pack bytes incrementally. TP sums logical shard, full reserved KV, work, exchange, and projection pack bytes per socket, after some virtual reservations. The 2S lazy BF16 classifier bypasses that policy check. Panels, heap logits and load scratch are also outside it. The allocator checks rounded mapping capacity against that process's existing regions and the node's `MemTotal`. Physical availability and cgroup headroom can be smaller. DDR has no analogous application budget. There is no policy-driven spill in the current engine. [`src/loader.c`, `budget_claim`](../../src/model/loader.c), [`src/tp.c`, budget and lazy classifier](../../src/model/tp.c), [`src/numa.c`, node capacity check](../../src/system/numa.c) |
| Reporting | Schema v2 has topology, teams, per-region records, KV snapshots, timing and accounting. KV's top-level node represents the primary cache node (socket 0 for TP), and resident bytes can be a sample extrapolation. `region_mark_populated` accounts the extent, even for lazy KV. `app.c` reports prompt and final positions and excludes verification from selected timings. The phase report and uncore harness are useful starting points. [`src/report.c`, schema-v2 fields](../../src/app/report.c), [`src/tp.c`, KV stats](../../src/model/tp.c), [`src/app.c`, KV snapshots](../../src/app/app.c), [`tools/check_placement.py`](../../tools/check_placement.py), [`tools/xengine_cell.py`](../../tools/xengine_cell.py) |

## 3. Hardware constraints and placement alternatives

### 3.1 Evidence to carry into the design

- Intel Xeon Max provides up to 64 GB of on-package HBM2e per socket. Flat mode exposes distinct HBM and DDR memory
  targets. SNC4 gives finer CPU/memory domains and changes the access paths. Intel's own dual-socket SNC4 example uses
  eight memory domains per socket across the two tiers. Use observed affinity, `MemTotal`, distance and allowed sets,
  and calibrate locally. The thesis's approximately 128 GiB nominal HBM is an aggregate description, whereas admission
  is constrained by the weakest participating node.
  [Intel configuration guide](https://cdrdv2-public.intel.com/782255/354227-intel-xeon-cpu-max-series-configuration-and-tuning-guide-1.pdf),
  [Intel VTune Xeon Max recipe](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2025-0/profiling-hbm-performance-on-intel-max.html),
  [Ibeid et al., Aurora Xeon Max measurements](https://arxiv.org/abs/2504.03632)
- **Measured in the repository.** The Flat/Quadrant STREAM-style read ceilings are about 552 GB/s local HBM and 262
  GB/s local DDR at 56 cores on one socket. DDR was slightly higher at 28 cores (268 GB/s). Remote HBM fell from about
  111 GB/s at 28 cores to 50 GB/s at 56. Two sockets reading their own HBM reached about 1.1 TB/s combined. Earlier 8B
  Q8 decode reached 99.1 tok/s in the repository's HBM preset versus 55.9 in DDR at short depth on two sockets. These
  are prior bounds and anchors, with the historical embedding policy, layout and kernel settings attached.
  [Repository roofline §1](hbm-roofline.md#1-measured-machine-ceilings-flat-mode-per-socket),
  [cross-engine results §§1–3](../results/xengine-8b.md), [TP locality evidence](../results/tensor-parallel.md)
- Bandwidth tracks outstanding work as well as transfer rate. For latency `L` seconds, a sustained read stream of `B`
  bytes/s needs roughly `B × L` bytes in flight. Pointer-chase latency can favor DDR even when HBM wins streaming. A
  Xeon Max 9468 study observed roughly 20% higher HBM latency on its single-core pointer chase and substantial
  benefits from mixed placement in several HPC kernels, with read/write direction and concurrency affecting results.
  These are hypotheses for this engine. Hardware prefetch, independent streams and SIMD accumulators can raise
  memory-level parallelism (MLP). Too much lookahead can spend cache capacity, queue entries and memory bandwidth
  before demand.
  [McCalpin, bandwidth limits on Xeon Max](https://www.ixpug.org/images/docs/ISC23/McCalpin_SPR_BW_limits_2023-05-24_final.pdf),
  [Heterogeneous Memory Pool Tuning, §§II–V](https://arxiv.org/html/2505.14294v1)
- GQA shares K/V across query heads. For this dense causal model, old keys and values stay addressable and every
  active position is eligible for every future query in its layer. Short-context decode often streams mostly weights.
  At long context the attention history grows linearly per generated token, while full-prompt attention work grows
  approximately quadratically. Cache reuse, query tiling and GQA grouping determine how many logical K/V bytes reach
  memory. Existing engine results show sub-peak HBM utilization for attention even at long context.
  [Meta, The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783),
  [repository attention results](../results/decode-attention.md),
  [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135)

### 3.2 Alternatives and expected trade-offs

| Strategy | Mechanism and expected trade-off | Decision |
| --- | --- | --- |
| Place by access class | Keep decode matrices and small recurrent work fast, move the large untied table or prefill-only packs to DDR. Move all KV to one tier as a simple control. Small indirect embedding reads may favor local DDR, and the shared embedding may incur remote latency on socket 1. Separate packs can recover AMX prefill within an HBM budget at the cost of DDR reads and pack-time writes. | First implementation and simplest factorial experiment. Distinguish the tiny embedding spill from a genuinely mixed decode working set. |
| Split by layer within each socket | Keep a selected set of layer weights or complete K/V layer pairs in HBM, and the rest in local DDR. Both sockets make the same layer assignment. Kernels retain existing strides and contiguous access. A layer boundary is a budgeting unit inside TP, and both sockets still execute all layers. | Main capacity method. Use independent weight and KV counts. Different layers or projection/attention phases will often use the controllers in sequence. Measure that serial baseline. |
| Split by tensor or fused projection group | Place Q/K/V or individual projection shards differently to tighten budget granularity. Keeping W1/W3 together favors the fused access pattern. Independence across Q/K/V segments can expose some overlap, but their sizes differ and fused kernel scheduling may put them in separate time slices. Keep quantized values and scales co-budgeted/co-located. | Candidate if a layer unit strands meaningful HBM or measured reuse differentiates tensors. Keep dimensions, format and TP ownership intact. |
| Split rows inside the same projection or shards of KV heads inside attention | The strongest overlap experiment. Use disjoint output-row ranges of a projection (including a column-sharded Wo/W2's *local output* row ranges) or whole local GQA groups / contiguous position chunks of attention. Schedule on the same socket with worker ranges tuned for each tier. Preserve output ordering, disjoint writes and one reduction per Wo/W2 projection. HBM and DDR traffic may contend for core miss slots, LLC, mesh, prefetch queues, or memory channels shared with other work. | A later prototype, only if simultaneous local microbenchmarks have headroom. Start with one FP32 GEMV with existing row segments, then test one representative Q8 projection or attention phase before generalizing. |
| Page interleave or preferred allocation | Local HBM/DDR interleave is an experimental control. Equal page interleave biases traffic toward the slower tier. Weighted interleave can approximate a measured byte ratio but depends on kernel support and sysfs weights (since Linux 6.9). It divides by address, cannot prioritize hot objects, and makes exact cap accounting and THP behavior more difficult. Preferred-node policies fall back under pressure. Interleaving across sockets can introduce avoidable UPI traffic. | Explicit regions for the implementation. Consider page placement only as a feature-gated control with the selected local nodes and measured residency. [Linux NUMA policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html), [`mbind(2)`](https://man7.org/linux/man-pages/man2/mbind.2.html) |
| Split KV by positions or allocate blocks on demand | For real growth-driven spill, record a tier-aware list of contiguous position blocks per layer/head. Split tasks at tier boundaries and merge partial softmax states using max, denominator and weighted output. The within-layer head-major position prefix has one span per head. Spilled positions continue to incur attention traffic on subsequent tokens. Pages/blocks can save physical capacity for short requests and variable occupancy. | Defer until the static layer study quantifies its limits. Preserve causal/tile semantics and use existing softmax merge as the starting primitive. PagedAttention motivates block accounting. Its serving gains depend on workloads with dynamic requests and sharing. [`src/attention.c`, split merge](../../src/kernels/attention.c), [Kwon et al., PagedAttention](https://arxiv.org/abs/2309.06180) |
| Stage weights, migrate hot pages, or change parallelism | A repeatedly copied DDR matrix spends DDR read and HBM write bandwidth before being reused. Reading it directly from DDR avoids the copy. Double buffering can make sense if reuse or prefill compute hides transfers and the extra capacity is available. Moving layer execution between sockets can trade TP reductions for activation transfers, but serial pipeline stages underuse the second socket for a single stream. Putting one TP socket's heavy data in DDR and the other's in HBM leaves both waiting at the slow shard at each reduction. | First measure direct access with symmetric TP. Consider one-time phase-aware placement or bounded pack staging if a measured prefill case merits it. Defer OS page migration and pipeline parallelism. FlexGen illustrates phase-specific placement and staging for batched offload to a discrete accelerator, with different transfer and reuse economics. [Sheng et al., FlexGen](https://proceedings.mlr.press/v202/sheng23a.html) |

### 3.3 A testable performance model

For phase `j` on socket `s`, estimate tier-delivered bytes `D_H` and `D_D` and measure same-phase effective
throughputs `B_H` and `B_D` on pure-tier runs with the same kernels and core count. Prefill requires tracking the
actual packed or original weights plus scale reads, work writes and KV reuse. For decode, start with the original
projection values/scales and classifier once per forward plus one logical pass over the active KV prefix. Treat cache
hits, GQA re-reads, write allocation, and prefetch overfetch as residuals to be measured. For start position `p`
(zero-based), the newly written position is also visible to the query, so the unique logical history is `p + 1`.

For a memory-dominated phase, use `T_serial ≈ D_H/B_H + D_D/B_D` as a first-order serial reference and
`T_overlap,ideal ≈ max(D_H/B_H, D_D/B_D)` as an optimistic reference at the same effective rates. Neither formula
includes compute, synchronization or faults. For a compute-heavy phase, compare the larger of estimated compute time
and memory time, then account separately for non-overlapped work. In TP, the slower side of each dependent projection
or layer gates progress, with exchange added where it is exposed. A sum of separately measured STREAM ceilings cannot
predict this critical path. The nominal request balance for an overlapping stream is `D_H:D_D ≈ B_H:B_D`, but to
select worker counts, measure both rates as functions of split and active cores. A low observed aggregate rate with
long stall times warrants a check for inadequate MLP, irregular access and controller saturation.

Use the calibrated saving per allocated byte, roughly
`(expected tier-served bytes / reserved bytes) × (1/B_D − 1/B_H)`, to compare candidate placements in the workload of
interest. A byte in a reserved but inactive KV position saves no decode traffic at short depth. A byte in an AMX pack
has nearly zero decode value but can contribute throughout prefill. With full causal attention, choosing the most
recent positions cannot be justified from token age alone. The first policy is deterministic and tunable offline.
Runtime adaptation would need to amortize copy/discard cost over expected future calls, with headroom and a
synchronization boundary. The initial implementation collects the inputs to that decision without moving live objects.

The existing Q8 SIMD GEMV already uses software prefetching for short row blocks and within long W8A8 rows. Start with
those settings in every tier. In the overlap prototype, give workers contiguous, aligned ranges and bound prefetch
addresses to each range. Check whether the tier split changes LLC misses, useful bytes per read and core stalls before
changing prefetch distance. For attention, complete GQA groups preserve K/V reuse, while position splits also require a
partial-softmax merge. Use the measured cost of that merge and the changed K/V traffic when comparing them.
[`src/gemv.c`, Q8 prefetch paths](../../src/kernels/gemv.c),
[`src/attention.c`, partial-softmax merge](../../src/kernels/attention.c)

## 4. Proposed implementation

### 4.1 User controls and guarantees

Resolve requested configuration once and store the effective policy on the model. Preserve the behavior of existing
`file` and legacy `hbm` presets, including existing defaults. Use the same planner and data path for the three
controlled placements. Existing `ddr` callers can use the planner for real, strict bound runs, with their existing
permissive compatibility behavior isolated on the legacy path as needed. Set `LLAMA_SOCKETS` explicitly in all
campaign cells.

| Control | Meaning |
| --- | --- |
| `LLAMA_PLACEMENT=hbm-only` | Use HBM for all planned inference and loader regions, including untied embeddings and both original and packed weights. Reject when any selected socket cannot admit the plan. |
| `LLAMA_PLACEMENT=ddr` | Use DDR for the same planned regions. Require strict verification for research runs. Keep the same kernels, sizes and packing used by the other placements in that comparison. |
| `LLAMA_PLACEMENT=hybrid` | Use only the selected sockets' local tiers. Put untied embeddings, load scratch and prefill packs in local DDR by default, and place frequently reused work and TP exchange in HBM. Place original weights and KV under user controls and the effective caps. Socket 0 owns the shared embedding and shared logits. These are explicit exceptions to per-socket access locality, with both data sets still in the requested tier for pure runs. |
| `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS=auto\|0..L` and `LLAMA_HYBRID_KV_HBM_LAYERS=auto\|0..L` | Number of initial transformer layers assigned to HBM for each class. Remaining layers use DDR. Exact counts are commitments, identical on the two sockets. The classifier, including a tied input alias, is a separate bundle, and the replicated norms are charged with work on their local socket. Defaults are `auto`. |
| `LLAMA_HYBRID_CLASSIFIER=auto\|hbm\|ddr`, `LLAMA_HYBRID_PACKED=hbm\|ddr` | `auto` prefers the classifier in HBM for decode, after mandatory and exact placements. A forced classifier or pack tier is a commitment. The pack override covers the optional BF16 classifier pack as well. The packed knob applies only when a prefill representation is materialized. |
| `LLAMA_HBM_BUDGET_GIB`, proposed `LLAMA_DDR_BUDGET_GIB` | Per selected socket, expressed in GiB and converted with range checks. HBM keeps the default 56 GiB user cap. DDR defaults to the discovered capacity ceiling subject to the headroom checks below. Available bytes depend on each node’s headroom. |
| Proposed `--plan-only` | Read metadata and relevant configuration, calculate sizes and report the complete plan or infeasibility before any model payload read, owner-buffer first touch or coordinator dispatch. Include limiting node and incremental bytes required. |

The three controlled modes use the same reservations and data layout. For `hbm-only` and `hybrid`, disallow the legacy
unbound fallback. For DDR-only use strict `ddr`. A hybrid split decided before allocation is a normal policy decision
when an automatic group exceeds its HBM allowance. Binding, affinity, I/O, allocation, or page-verification errors
fail the cell with a reason. Keep the legacy warning paths visibly marked. A hybrid request that ends up with only one
tier in the timed working set can run, but the experiment labels it accordingly. Reject irrelevant placement overrides
so a typo or stale setting cannot produce a mislabeled cell.

### 4.2 Plan, admit, materialize

1. **Resolve inputs.** Snapshot allowed CPUs and memory nodes before pinning, validate the required tiers for each
   selected package, and resolve worker count, attention/KV layout, kernel, prefill row capacity and logits
   requirements. Pin a planned 1S team to its selected socket, even without an explicit topology override. For planned
   modes, reject thread counts exceeding available representatives and validate actual CPU affinity for all workers
   and both leaders. Capture enough configuration for sizing without launching workers in `--plan-only`, including
   backend capability versus a later hardware and OS permission check for AMX.
2. **Size all large objects from final shapes.** Use checked arithmetic and one sizing/materialization layout. Count
   base weights, Q8 scales, duplicated norms, a single untied input embedding, classifier ranges, selected packs with
   their real padded geometry, KV at **full capacity**, work, panels, exchange, logits and peak load scratch. Count a
   tied matrix once. Keep socket-0 logits as one contiguous buffer so current classifier/sampler interfaces continue
   to work. Include capacity for the optional all-position classifier/logits path at admission when enabled. If an
   internal API permits a later first `LOGITS_ALL` on a plan sized for last-row logits, admit and reserve the complete
   extra set at that point or fail before dispatch. Maintain one partial-result buffer for this path or account for
   both existing call-site buffers if they remain. Bound the small diagnostic overhead separately or exclude debug
   mode from published cells. Use phase-specific peak charges to account for disjoint lifetimes of load scratch and
   later-only buffers.
3. **Assign tier and offsets.** For hybrid, commit work, exchange, replicated norms, logits and forced tier items
   first, then reserve all exact layer counts on both sockets. The automatic classifier bundle is next, followed by
   original-weight layer bundles in order and then K/V layer pairs. For each automatic prefix choose the greatest
   count that fits all selected HBM node caps after accounting for arena padding, and put the remainder on local DDR.
   Place a paired bundle on HBM only if both sockets can fit their share. Compute the final DDR charge as well. If the
   default split exceeds a DDR cap, report the binding constraint and reject the plan with the resolved counts and
   required bytes. Support explicit counts for a KV-first or phase-specific policy. A later profile-driven search can
   rank bundles using §3.3 and use the same plan representation.
4. **Admit against effective capacity.** Compare checked, page-rounded bound extents per NUMA node with
   `min(user cap, node MemTotal)`, using `MemTotal` as the default DDR cap. Account for 2 MiB rounding when THP
   alignment is requested and separately report alignment slack in virtual mappings. Also check observed node free
   headroom with a documented reserve and the job's effective cgroup memory limit where readable. Node free is a
   snapshot and may omit reclaimable memory. Report it separately and avoid deriving a guaranteed reservation from it.
   Use the snapshot conservatively for eager allocations and use the configured full logical cap for KV even though
   its pages are lazy. Account for off-plan RSS, a budget for loader/page-cache pressure and concurrent scratch when
   evaluating job memory headroom. If the job exposes only a global cgroup limit, check a separate job-wide peak
   constraint and never infer free per-node space from it. State the limiting resource and realized charges when
   admission fails.
5. **Reserve before touching.** Reserve planned anonymous arenas with the existing single-node `region_reserve_try`.
   Bind each before any access. Reuse the same rounding routine for planning and reservation. Keep mutable, immutable
   and transient extents separate when their lifetimes or permissions differ. If a reservation fails, release all
   planned regions on the coordinator and abort. Physical allocation occurs on first touch, after a successful `mbind`.
   A first touch can still hit reclaim or OOM and cpusets can change. Run the strict experiments on exclusive nodes
   with stable cpusets, log cgroup pressure/OOM events and never treat an OOM as an implicit tier change. Before
   timing, verify actual bound regions and owning CPUs.
6. **Load and run.** Build the shard pointers from the admitted bases, then reuse parallel `pread` and column packing.
   Allocate one reusable bounded scratch arena per participating load team on its planned node, free it after load,
   and discard the checkpoint view when applicable. Materialize/protect weights and packs, prefault recurrent work and
   panels on the consuming team, and leave KV lazy for normal inference. Initialize the exchange under its planned
   bindings and retain existing synchronization. Publish the plan before the first forward. Workers consume pointers
   and perform no placement syscalls, tier selection or dynamic migration in the hot path.

Linux binds anonymous memory policy before first allocation on a write. The allowed cpuset constrains memory and CPU
policies, and `move_pages(nodes=NULL)` queries placement without migrating. A strict plan relies on both correct
policy and observed residency. Report each separately, including page-query privilege and coverage.
[Linux NUMA memory policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html),
[`mbind(2)`](https://man7.org/linux/man-pages/man2/mbind.2.html),
[`move_pages(2)`](https://man7.org/linux/man-pages/man2/move_pages.2.html),
[`cpuset(7)`](https://www.man7.org/linux/man-pages/man7/cpuset.7.html)

### 4.3 Component changes and invariants

| Source component | Proposed change |
| --- | --- |
| [`src/engine.c`](../../src/model/engine.c), [`src/runtime.c`](../../src/core/runtime.c), [`include/runtime.h`](../../src/core/runtime.h), [`src/app.c`](../../src/app/app.c) | Separate checkpoint validation/manifest creation from mapping or payload loading. Pass effective context, worker-derived workspace inputs, batch, representation and requested logits capacity to the planner. Keep the public forward contract including within-context position checks. Add plan-only reporting and bench markers with a common clock, outside timed kernel loops. |
| [`src/loader.c`](../../src/model/loader.c), [`include/loader.h`](../../src/model/loader.h), [`src/numa.c`](../../src/system/numa.c), [`include/numa.h`](../../src/system/numa.h) | Implement a small pure `PlacementPlan` calculation (logical sizing, policy, counts, per-node totals) separately from the existing `NumaRegion` reservation and verification. An arena entry needs role, owner socket, tier/node, lifetime, logical/bound sizes and region handle. Use a few arenas per socket/tier, such as weights, packs, K, V, work, exchange and scratch, with explicit shared objects for embeddings/logits. Keep the previous one-socket mapped/view path and reuse `loader_read_exact`. Use the shard index to address tier assignments. |
| [`src/shards.c`](../../src/model/shards.c), [`include/shards.h`](../../src/model/shards.h) | Separate logical shard construction from arena offset assignment. Add an arena ID and assign `q_offset`/`s_offset` from its cursor using existing alignment. `shards_bind` or an owned-path companion consumes an arena-base table. Use whole-tensor pieces for 1S and unchanged 2S row/column geometry. Pass bounded scratch into `shards_load` and keep alias, Q8 group boundaries, scale matching, compact strides and error propagation. |
| [`src/tp.c`](../../src/model/tp.c), [`include/tp.h`](../../src/model/tp.h) | Consume the plan in both owned constructors. Plan `packed_at` from the selected packed arena, and take BF16 panels, work, logits, and the exchange from admitted regions. Resolve a per-socket array of `{k, v}` layer bases from two K/V arenas per tier. Forward loops load the two pointers once per layer for FP32, Q8 and batched forward. The layer has its existing length/strides, so `rows` direct projection stores and `head` staging retain the same causal bounds and operation order. The existing attention and projection kernels require no tier-aware address arithmetic in the first release. |
| [`src/kernels_simd.c`](../../src/kernels/kernels_simd.c), [`src/workers.c`](../../src/system/workers.c), [`include/workers.h`](../../src/system/workers.h) | Expose resolved pool sizing before materialization and validate observed affinity for strict runs. Preserve the coordinator and exchange. Later mixed-phase work may supply tier-specific row ranges to a single team dispatch. Invoke full-team barriers from the full team. Keep row-ready signaling, result ordering, and exchange generation semantics intact. |
| [`src/report.c`](../../src/app/report.c), [`tools/check_placement.py`](../../tools/check_placement.py), [`tools/xengine_cell.py`](../../tools/xengine_cell.py), [`scripts/lib/cresco8-common.sh`](../../scripts/lib/cresco8-common.sh), [`scripts/lib/xengine-common.sh`](../../scripts/lib/xengine-common.sh) | Extend the JSON and checkers with requested/effective mode, layer/group assignment, capacity/limiting node, planned/logical/rounded bytes, observed residency by role/socket/tier, per-stage KV active bytes, verification coverage and fallback/rejection status. Keep existing schema-v2 fields consumable by tools or version deliberately with reader support. Report the node per arena and its layer mapping. Include page-query errors, wrong-node page counts and missing pages. Reuse the campaign harness and phase-cut logic with explicit timing markers and counter validation. |

Arena aggregation keeps region count bounded as layer count increases and reduces page rounding and VMA pressure. Each
tier has exclusive pages at the arena boundaries. Keep one read-only tier arena for original matrix shards on each
socket, one for the packs when present, and independent mutable K/V regions. A layer is a contiguous subrange within a
K or V arena. Check overlap and alignment in the planner, and budget actual padding. For KV at a partial position,
verify the written ranges for the selected layout, allowing holes outside those ranges. Head-major layout has an
active prefix per head, while row-major has one active span per layer. Use page unions to avoid double-counting
boundary pages. For large cells sample every arena and tier with stratification across layers and active spans, and
run at least one full check per configuration selected for the thesis. Exclude verification from both timing and
counter windows. Missing active pages, wrong-tier residency or unverifiable strict placement invalidate the row.

### 4.4 Roadmap and acceptance gates

| Phase | Dependencies and work | Acceptance gate |
| --- | --- | --- |
| 0. Establish references | Freeze inputs and extract paired baseline configurations from the existing scripts. Inventory topology/PMUs and effective capacity in a compute allocation when running the study. Record current 1S and 2S affinity, including actual coordinator CPUs. | Reproduce anchor timings within observed noise and verify physical pages and read-event calibration. Document which claims remain timing-only if counters are unavailable. |
| 1. Shared planner and strict pure controls | Move configuration and sizing before load. Introduce owned arenas, strict placement and preflight while leaving the legacy mode semantics intact. Extend report and checkers. | Existing tests pass. `--plan-only` rejects a synthetic cap just below the rounded allocation and admits at the boundary. Cover asymmetric capacities, zero/invalid controls, tied and untied weights, injected binding and I/O failures, alignment and optional logits. Full page evidence for strict 1S/2S on real hardware. Existing fixed-ISA, fixed-TP output logits/tokens stay bitwise placement-invariant. Investigate repeatable timing regressions above 3% relative to like-for-like owned baselines before proceeding. |
| 2. Static hybrid | Independent layer-granular original and KV placement and DDR packs. Reuse the same forwards with both KV layouts. | Cases for all/none/mid-prefix, tails and different weight/KV cuts pass with FP32, W8A8, W8A32 and supported packed prefill. Existing results match the corresponding fixed-TP pure runs. Low caps drive only the planned spill, both tiers' touched pages are verified, and failure reports name the limiting node. Exercise repeated load/free and optional logits under tight caps. |
| 3. Large-model and context gates | The 70B conversion and reference check can proceed in parallel with phases 1–2. Add a deterministic synthetic-KV decode benchmark only where real prefill is too expensive. Use exact token/position counts and direct phase markers. | 8B long-context gate first, then actual 70B short prompt and 2S Q8 correctness. Validate 70B short/edge/over-capacity plan, with strict HBM-only rejection and successful DDR/hybrid counterparts. Align real and synthetic decode measurements on shared feasible contexts before interpreting synthetic results. |
| 4. Concurrent traffic prototype | Only after controlled tier microbenchmarks show headroom. Split contiguous row ranges with equal total bytes/work, add a same-layout serialized schedule, then try a concurrent one in a single team dispatch. Tune tier core counts and prefetch at fixed total cores. | Correctness, significant same-work speedup over the serialized control, and interval-level event evidence in the same phase. Report end-to-end effect and any gap to the calibrated overlap reference. Keep the static design if these gates fail. Consider tier-aware attention or adaptive placement separately. |

Reuse `tests/manifest.c`, `tests/shards.c`, `tests/regions.c`, `tests/sizing.c`, `tests/test_numa.py`,
`tests/test_tp.py`, prefill/AMX emulation tests, and the existing reference/probe binaries. Add planner cases with
synthetic capacities and page alignments, portable tests for representation and forward paths, and hardware-only tests
for binding and counters. Virtual topology tests can establish layout and numerical invariants, but only the Linux
hardware tests can establish physical residency or locality. Compare cross-TP results using existing format-specific
tolerances because the reduction order can change. `Makefile`, tests and benches,
[NUMA tests](../../tests/integration/test_numa.py), [TP and KV layout tests](../../tests/integration/test_tp.py)

## 5. Model limits and capacity arithmetic

The current engine implements bias-free dense text Llama with SwiGLU, GQA, full rotary dimensions and supported
default/Llama 3 RoPE scaling. V3 describes the model by its dimensions and checkpoint context, so size eligibility
depends on shape, allocation and execution limits. Runtime narrows context to the requested cache capacity and rejects
requests beyond checkpoint metadata. TP is capped at two sockets and requires divisible head counts and hidden
dimensions, whole GQA groups per socket and quantization groups aligned in column slices. For 70B with `dim=8192`,
`hidden=28672`, `64/8` query/KV heads and group size 64, the TP column widths 4096 and 14336 and four KV heads per
socket satisfy those checks. Numerical execution at those shapes and 131072-position contexts is a qualification
milestone. [`src/runtime.c`, checkpoint contract](../../src/core/runtime.c),
[`src/shards.c`, TP format constraints](../../src/model/shards.c),
[`tools/export.py`, supported HF architectures](../../tools/export.py#L605),
[Meta Llama 3 architecture, Table 3](https://arxiv.org/html/2407.21783v3#S3.T3)

Let `d` be hidden size, `f` FFN intermediate width, `k = n_kv_heads × head_dim`, `L` the layer count, and `V` the
vocabulary size. The seven matrices total `L × (2d² + 2dk + 3df)` elements. Add `Vd` for the embedding and another
`Vd` for an untied classifier. The norm elements are `(2L+1)d`, counted separately at FP32 and replicated at 2S in
memory. Q8 matrices use `1 + 4/64 = 1.0625` bytes per element for group size 64. FP32 KV costs `2 × L × k × 4` bytes
per active or reserved token, split evenly in two-socket TP. Peak bytes add padded packed matrices, workspace,
persistent auxiliary regions and overlapping setup scratch. Decode nominal weight bytes exclude a full scan of the
untied embedding. [`src/runtime.c`, file sizing](../../src/core/runtime.c),
[`src/shards.c`, tensor and alias layout](../../src/model/shards.c),
[`src/tp.c`, KV and pack sizing](../../src/model/tp.c),
[Meta Llama 3.1 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md),
[Meta Llama 3.2 model information](https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_2)

| Model | Layers × KV heads × head dim | FP32 / Q8_0 v3 file (GiB, derived) | Projection packs BF16 / INT8 (GiB, approximate node total) | FP32 KV per token, total | KV at 32768 / 131072 (GiB, total) |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama 3.2 1B (tied) | 16 × 8 × 64 | 4.60 / 1.22 | 1.81 / 0.91 | 64 KiB | 2 / 8 |
| Llama 3.1 8B | 32 × 8 × 128 | 29.92 / 7.95 | 13.00 / 6.50 | 256 KiB | 8 / 32 |
| Llama 3.1 70B | 80 × 8 × 128 | 262.83 / 69.82 | 127.50 / 63.75 | 640 KiB | 20 / 80 |
| Llama 3.1 405B (scale reference) | 126 × 8 × 128 | 1511.92 / 401.62 | 748.13 / 374.06 | 1008 KiB | 31.5 / 126 |

The table models checkpoint shapes, pack payloads at the listed divisible dimensions and FP32 KV. Per-socket budget
checks use the planner's computed aligned sizes and placement. For 70B Q8, the untied embedding is about 1.04 GiB.
Strict HBM-only therefore starts near 35.43 GiB of base weights on socket 0 and 34.39 on socket 1 before KV, work and
exchange. At 65536 capacity, add 20 GiB KV per socket, making socket 0 close to the 56 GiB policy cap even with
AVX-512 prefill. With weights and KV alone, socket 0 crosses that cap at about 67k positions, and work/scratch move
the boundary earlier. At 98304 capacity, weights plus KV exceed 129 GiB before work. AMX-INT8 packing adds about 31.88
GiB per socket, so the fully HBM-resident 70B Q8 AMX run already exceeds 64 GiB/socket on weights and packs. Use
AVX-512/VNNI for the main matched 70B Q8 comparison, then add a separate AMX study with DDR packs. Under a strict 56
GiB cap, single-socket 8B FP32 with unpacked projections crosses around 107k positions on weights plus KV alone,
earlier with work. Compute the exact crossover for the chosen batch, backend, page mode, logits policy and free
headroom.

**Qualification and conversion.** The repository's capacity plan records that 70B was neither converted nor tested at
its baseline. `load_hf_model` currently loads the entire HF model in FP32 even when exporting Q8. It rejects external
quantization, and the output file uses engine-specific Q8_0 groups, ordering, FP32 scales, and Q/K permutation. For
70B allow ~282 GB decimal for FP32 tensors alone, plus PyTorch, finiteness checks, quantization/error temporaries and
filesystem headroom. A bounded-memory exporter is an independent step if whole-model conversion is impractical. Read a
pinned safetensors snapshot by tensor or aligned row blocks, apply the existing Q/K transformation and group
quantizer, write v3 header, values and scale planes at manifest-compatible offsets, validate lengths and checksums,
and publish the checkpoint atomically. Prove byte equality against the current exporter on 1B/8B before relying on it
for 70B. Compare FP32 logits against the HF reference at short prompts, and validate Q8 with the engine's accuracy
tolerances, top-k agreement and exact placement-invariance within the same kernel/TP configuration. Record model
revision, tokenizer and checkpoint digest. Check file offsets, pack/arena sizes, 32-bit loop/element limits, context
indexing and allocation overflow before committing a large experiment.
[`tools/export.py`, Q8 format and model loading](../../tools/export.py#L50),
[HF conversion path](../../tools/export.py#L605), [repository capacity plan](hbm-capacity-study.md),
[reference tests](../../tests/reference/test_reference.py)

A 70B **FP32** checkpoint provides an optional weights-alone capacity test if conversion and local DDR/cgroup headroom
qualify. Its HBM-only result is an admission failure at every context. The size of 405B excludes a pure-HBM run at
current formats. Whole-model FP32 conversion is prohibitive on a node with roughly 1 TiB of DDR, and a Q8 run still
requires separate export, runtime and reference qualification. Native BF16 weight storage/decode, lower-bit weight
formats, quantized KV, models with MoE, multimodal variants, arbitrary RoPE/attention and out-of-core paging require
independent format, kernel or architecture work. Test BF16 in this thesis as the engine's **BF16 prefill from FP32
weights** unless a future explicitly labeled storage format is implemented.
[`src/runtime.c`, recognized precisions](../../src/core/runtime.c),
[`src/engine.c`, precision selection](../../src/model/engine.c),
[`tools/export.py`, architecture gate](../../tools/export.py#L605)

## 6. Scientific evaluation

### 6.1 Campaign matrix and controls

Use an exclusive Flat-mode Slurm allocation on a fixed node within each block. Record BIOS/NUMA mode, node sizes and
distances, CPU model, microcode, PMU inventory, kernel, cgroup limit, cpuset, THP and NUMA balancing state. Also
record DIMM configuration, turbo/frequency and SMT policy, compiler/build and checkpoint hashes, and the worker and
leader CPU maps. For pure tier comparisons hold TP degree and cores per socket, allocator path, page size and fault
preparation, kernels and prefill batch rows, prompt/token IDs, `LOGITS_LAST`, KV layout, attention choice, context
capacity, retained length and generation count constant. Pin `head`, tiled prefill, and split decode for the main run.
Compare `rows` or `group` in a separate sensitivity run and record any runtime kernel fallback. Run SMT and tuning
sweeps separately. Start with base pages and verify the realized page size under the actual kernel THP policy. Add a
paired THP sensitivity run after the base-page comparisons. For socket scaling run both fixed cores per socket and a
matched total physical-core subset as separate comparisons.

| Campaign | Cells | Answer |
| --- | --- | --- |
| A. Hardware calibration | For each requesting socket measure local and remote HBM/DDR read, write and copy with arrays beyond LLC. Sweep 1/14/28/56 cores where available, independent streams and single vs concurrent local tiers. Pair with dependent pointer chase and loaded latency at stepped bandwidth, and calibrate CAS events with known read/write byte counts. Compare one and two simultaneous socket teams. | Establish rate matrices, contention, latency and usable PMUs. The remote cells are locality controls, with distinct reporting. Reuse [`bench/stream_bench.c`](../../bench/stream_bench.c) and [Intel MLC](https://www.intel.com/content/www/us/en/developer/articles/tool/intelr-memory-latency-checker.html). |
| B. Fit controls | Llama 3.2 1B and 3.1 8B, explicit 1S/2S. HBM-only, DDR-only and hybrid. Start with FP32 AVX-512 and Q8 W8A8 VNNI. Add AMX-BF16 and AMX-INT8 for prefill as separate fully matched strata. Run W8A32 at short lengths if testing activation precision. Use real prompts at 128, 2048 and 8192 tokens. Decode at retained history near 512, 8192 and 32768. | Fit-case TTFT, prefill, steady-state decode, latency, and TP scaling. Measure the normal M preset separately from an explicit M sweep (e.g. 1, 32, 64, 128, 256 where supported). |
| C. Controlled mixed placement | On 8B, sweep approximately 0/25/50/75/100% tier fractions for KV-layer pairs with weights held fixed and for original weight layers with KV fixed. Place classifier and packs explicitly. Compare equal-HBM-footprint allocations that spend bytes on weights vs KV, first at two depths and then at long context. Add a low-cap `hybrid` case with automatic placement and a matching manual split, plus separate packed-HBM/packed-DDR AMX cells. | Identify the most valuable HBM consumers for each workload and quantify the effects of HBM fraction, active depth and pack tier. Report realized bytes and phase traffic to connect layer counts to memory requests. |
| D. Natural boundary | Single-socket 8B FP32 with a capacity ladder from 98304 to 131072 around the computed 56 GiB threshold. Two-socket 70B Q8 VNNI at capacities 8192, 32768, 65536, then at nearest admissible/rejected points and 98304/131072. Use 70B strict HBM-only where feasible and record explicit rejects above the cap. At every point measure matched DDR-only and hybrid (weight-first, all KV in DDR, selected KV-first). Qualify 1S 70B Q8 DDR/hybrid at short depth if useful for TP scaling. | Separate the user budget boundary from the physical ~128 GiB boundary. Compare performance only between modes that admit the same model, precision and workload. Keep the 70B AVX-512 main comparison independent of any 70B AMX DDR-pack measurements. |
| E. Weights-alone capacity | If the FP32 70B export qualifies, test 2S hybrid direct matrix access versus DDR-only on short prompts and short decode. Choose an admitted number of HBM weight layers. List the strict HBM-only row as infeasible. | Establish performance with an immutable weight working set already larger than HBM. Distinguishes the capacity limit on weights from a long-KV limit. |
| F. Overlap prototype | Fit-sized 8B and a deliberately mixed **single projection**. Keep identical HBM and DDR row ranges, input, operations, core set, prefetch and output geometry. Run serial tier passes on the same worker subsets used by a concurrent dispatch. Also collect best all-core sequential mixed placement and all-HBM and all-DDR same-work controls. Sweep the local split and compare projection, layer and end-to-end decode. | A benefit over the matched serial control tests overlap. Beating all-DDR alone tests the value of HBM residency. If the hardware calibration or prototype shows no headroom, report the negative result. |

An optional Cache-mode run uses the same model, affinity, compiler, shapes and token counts, with node and counter
differences disclosed. It is outside the primary same-node Flat comparisons.

Use exact prompt IDs, with tokenizer and template applied consistently. For application TTFT and correctness, measure
real prefill, use greedy sampling and reject short runs with different generated lengths. For kernel/traffic
comparisons, use deterministic replay of identical decoder input IDs and exact forward counts if EOS or diverging
outputs would shorten the window. `--warm-context` is real untimed model computation today. For very deep tests, first
qualify real prefill on 8B and real/synthetic overlap at feasible 70B depths. A deterministic synthetic fill should
write finite nondegenerate FP32 values into the actual layer/head layout using the owning workers, set the start
position, perform discarded decode forwards, and time a fixed token replay. Measure synthetic decode only and label
it. Match the short-context KV fill/page fault policy within each series. For a `C`-capacity row leave room for the
timed query and all generated forwards (`retained + prompt + timed forwards ≤ C`), including the 131072-capacity row.
Keep capacity fixed while varying retained depth in one series and tie capacity to depth plus headroom in a separate
admission series. Distinguish lazy growth (faults included) from steady-state traffic (pre-touch only the measured
active/timed ranges outside the window). [`src/app.c`, generation and warm-context semantics](../../src/app/app.c),
[repository capacity plan](hbm-capacity-study.md)

### 6.2 Measurement and analysis

| Metric | Method and reporting |
| --- | --- |
| TTFT and prefill | Report wall-clock ready-to-first-token (tokenization, prefill and first sampling, with check time excluded), current CLI TTFT with its timestamp just before text emission, prefill tokens/s with actual prompt rows, and cold launch-to-first-token separately. Separate checkpoint metadata, copy, pack, warm-up, verification and initial fault times. Use real prompts for TTFT and label any first-token result measured with stdout suppressed. |
| Decode throughput and latency | Report actual decode forwards / timed decode seconds and separate inter-token latency including sampling/output if measuring user-visible generation. The first sampled token comes from prefill logits, so the count of sampled output tokens differs from decode forward count. Report median and p95 inter-token/step times where enough samples exist, plus per-phase wall time and TP reduction wait. |
| HBM/DDR traffic and bandwidth | Reuse `perf stat -a --per-socket` and event manifests. Historical reads are `ddr_cas_rd × 64` B and `hbm_cas_rd × 32` B per calibrated event on this platform. Resolve actual PMU instances/events from sysfs and `perf list` on each node, validate separately for stores, and report reads and writes separately. For each phase report bytes/token, rates, and rate divided by the corresponding measured ceiling at the same core/access pattern, with both pure-read and concurrent ceilings when relevant. Attribute a controller's count to its memory socket. Combine UPI and placement evidence to infer requester locality. |
| Latency and MLP | Measure unloaded and loaded latency for local/remote tiers with dependent pointer chase or MLC. Report ns/access (and bandwidth at load). Use supported core stall/LLC/DTLB events and optional local/remote sampled load latency to explain phase behavior, with platform/sample caveats. Keep profiled samples separate from primary timing. |
| UPI and TP | Count UPI Rx/Tx data flits per link/socket and per decode forward, using validated commands and consistent directions. Keep raw flits unless the deployed event contract supports a byte conversion. Avoid counting the same transfer twice across sending/receiving endpoints. Compare against owned local-tier, remote memory, and TP control cells. Expected cross-socket payload for the two reductions is approximately two full-width FP32 partial transfers per layer **per direction** (multiply by batch rows for prefill). Coherence metadata, polling, cache state, embeddings and logits add traffic. Compare trends and exchange wait against the control cells. |
| Residency and memory | Save report, per-region page checks and `numa_maps`/`numastat -p`. Record reserved logical and rounded bytes, resident by node at start/prompt/final, active KV, THP, peak RSS/cgroup memory, page cache versus anonymous where observable, faults and pressure/OOM status. Measure load/pack scratch peak separately. Use tier residency to verify placement and phase traffic to measure bytes delivered. |

Repository event aliases and the 32-byte HBM calibration are in the cross-engine harness and validation. Intel event
descriptions and the VTune recipe can be used as cross-checks. Counter support, usable PMUs and privilege must be
verified in the active environment. [Campaign events](../../scripts/lib/xengine-common.sh#L35),
[CAS calibration](../results/xengine-8b.md#validation-record),
[Intel Sapphire Rapids uncore events](https://perfmon-events.intel.com/platforms/sapphirerapids/uncore-events/uncore/),
[Intel VTune Xeon Max profile](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2025-0/profiling-hbm-performance-on-intel-max.html),
[`perf stat`](https://man7.org/linux/man-pages/man1/perf-stat.1.html)

Uncore counts are system-wide. Collect an idle baseline under the same node/PMU configuration, exclude background
steps and logging, and record counter enabled/running ratios and lost/unsupported events. Separate event groups or use
matched repeats when multiplexing is substantial. Set up phase windows before measurement, preferably with
synchronized enable/disable or shared-clock markers and intervals entirely inside the measured phase. The existing
cross-engine scripts infer phase boundaries and may have approximately 0.1 s edge uncertainty. For short windows use
repeated isolated forwards or projections to obtain several complete interior bins. Collect wall-clock timing with
instrumentation off as well. Seeing HBM and DDR in one process-wide or phase-wide average is compatible with serial
alternation. For the overlap claim use an isolated projection, identical-work serialized and concurrent variants,
per-tier traffic within the projection, and an aggregate rate/time inconsistent with calibrated serial service within
uncertainty. Where permissions or PMU coverage prevent that test, publish timing and placement only and leave the
overlap hypothesis unevaluated. [`tools/xengine_cell.py`, timing anchors](../../tools/xengine_cell.py#L29),
[`perf stat`, interval and control modes](https://man7.org/linux/man-pages/man1/perf-stat.1.html)

Randomize or interleave mode order within each node block and use at least five paired timing repeats for main claims,
with repetitions for counters and separate untimed correctness/residency runs. Measure one anchor per node/day. Keep
cold and warm filesystem cache conditions in separate blocks when studying startup. Report medians and spread, plus
paired-run effect sizes and confidence intervals for the main comparisons. Resample whole paired runs within node
blocks. Increase repeats when the interval straddles the practical margin. Pre-register a minimum practical margin,
e.g. 5% on decode or TTFT for the primary speedup claim, as well as the confidence criterion. Preserve manifests, raw
output and explicit infeasible or invalid rows. Mark runs with early termination, unexpected kernels, misplaced pages,
throttling or inadequate event coverage as invalid before aggregation. Plot decode time per forward against retained
depth and against HBM allocation share, annotate the admissible boundary, and pair each curve with observed bytes per
tier. For overlapping traffic show per-tier bandwidth in the same projection window and the two schedule timings.

### 6.3 Hypotheses and interpretation

| Hypothesis | Prediction and falsification |
| --- | --- |
| H1. Pure-tier gap is workload dependent | Short-depth 8B GEMV decode should favor local HBM materially at high thread counts. Lower occupancy, small models, batch compute and KV bottlenecks may narrow the gap. If rates differ at low controller utilization, check kernel, prefetch, affinity, core latency and stalls before attributing the gap to bandwidth. |
| H2. Allocation value changes with context | With short histories and large matrices, keeping decode weights in HBM should buy more than reserving fast bytes for inactive KV. At high retained depth, a byte-matched KV-first policy may win, depending on attention's effective tier throughput. Test matched HBM footprints and fit the serial model to the phase-level residuals. Report crossover only if the measurements support it. |
| H3. Packed replicas affect prefill more than decode | Moving an AMX pack to DDR should preserve its compute path and yield similar steady-state decode placement/traffic when originals and KV are fixed. TTFT may rise if the AMX kernel spends longer waiting for packed data or scales. The counterfactual with AVX-512 and no packed copy is a separate backend study. |
| H4. TP needs both locality and balance | Symmetric socket-local ownership should avoid bulk weight/KV traffic across UPI. Deliberate remote control or asymmetric tier timing should increase UPI traffic or wait respectively. An imbalance can increase exchange wait even with local pages on both sockets. |
| H5. Same-phase overlap is possible but bounded | A favorable row/core split improves a bandwidth-dominated projection over the matched serial control, with substantial traffic from both local controllers in its timed window. If core pipelines or the fabric saturate early, observed performance may track the serial baseline or fall below it. Judge separately whether the projection gain transfers to complete decoding. |
| H6. Hybrid enables capacity with a measurable cost curve | Under a fixed admission budget, HBM-only rejects a planned over-limit working set, while hybrid and all-DDR can run the same model/context. At fixed workload hybrid speedup over DDR is attributable to tier use after placement and traffic checks. An admitted run by itself measures capacity. An all-HBM speedup ratio is undefined when the all-HBM plan is infeasible. |

## 7. Unresolved research questions

- Which data-class split yields the best latency/footprint trade-off once the measured attention rates for DDR and HBM
  are available, and does that trade-off transfer between 8B and 70B?
- How much simultaneous **local** HBM/DDR service remains at the core budget that already saturates one tier? Does
  dedicating cores or using the same cores with interleaved streams control MLP and fabric pressure better?
- How much of the end-to-end prefill loss from DDR packs is attributable to packed matrix traffic, original Q8 scale
  reads, attention or exchange? Could one-time phase-specific admission recover that time within the same peak HBM
  cap?
- Do layer-granular KV splits leave meaningful capacity unused, or does the need for finer placement come mostly from
  variable request lengths? Use the measured active/resident gap to decide whether position blocks, smaller KV dtype
  or adaptive placement deserve a follow-up.
- Would SNC4's smaller locality domains and possible gains justify changing the engine's one-pair-per-package topology
  and work partitioning? Qualify the Flat/Quadrant design first, then use a separate topology and scheduling study.
