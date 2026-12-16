# Quadrant and SNC4: design of the memory-domain engine

**Design, accepted** · 4 December 2026 · `develop` at `b227bf5`

**Status (12 December 2026): implemented on `feat/snc4-domains` and measured on node E, a Flat/SNC4 node (engine
`3391d46`, 9-10 December 2026); results in [snc4-quadrant.md](../results/snc4-quadrant.md).** On node E the capture agreed
with the modelled fixture, the gates passed (logits of 8 domain ranks and 2 socket ranks against one rank; pages verified
on the per-domain and the interleaved node sets), and the comparison with Quadrant ran: at the engine's defaults, domain
ranks decode 10-18% faster than the pre-maintenance Quadrant reference where the weights are in HBM, prefill does not win,
and socket ranks on SNC4 decode slower than Quadrant (section 8). Still open from the node work: the Q8 stagger and team
fan-out re-checks and the questions of section 9 marked open. Everything in
sections 4 to 6 exists in the tree: discovery of memory domains, the rank layout (`LLAMA_TP_UNIT`,
`LLAMA_DOMAINS_PER_SOCKET`), up to 16 ranks in the shard engine, the N-rank exchange in four forms, per-rank budgets in the
three construction paths, the additive report fields, `tools/capture_sysfs.py` and the bring-up job. Before the node it was
checked on synthetic sysfs trees, virtual topologies and a Quadrant comparison against a `develop` build (section 7; tests
`test_numa.py`, `test_tp.py`, `test_plan.py`, `test_report.py`, `tests/unit/workers.c`, `test_bringup.py`). The design
differs from the implementation in the places listed under [Deviations from this design](#deviations-from-this-design).
`LLAMA_TP_UNIT=socket` on an SNC4 node runs with `hbm`, `ddr`, `hybrid` and `hbm-only` placement, as section 4.3
describes: each of a socket rank's regions is interleaved (`MPOL_INTERLEAVE`) over the allowed nodes of that tier of its
socket's domains and verified against that node set, the rank's budget is the sum of those nodes' budgets, and the
per-rank report records carry `hbm_budget_bytes` and the node sets. One rank that is a whole SNC4 socket
(`LLAMA_SOCKETS=1`, `LLAMA_DOMAINS_PER_SOCKET` unset) interleaves the same way. On an SNC4 node the unit does not change
the defaults (`LLAMA_SOCKETS` unset is 1, and with two sockets set `LLAMA_PLACEMENT` unset is `file`), so a run of two
socket ranks sets both.

Original status: design, written before any SNC4 node was available to the project. The CRESCO8 HBM nodes are being reconfigured
from Flat/Quadrant to Flat/SNC4. Everything stated about SNC4 below comes from vendor and published measurements, not
from this repository; every such fact is marked *(literature)* and is checked against the first capture of the real
node (section 8). The Quadrant facts come from this repository's own results. Section 3 records what a reading of the
code at `b227bf5` added to or corrected in the first draft; section 5 records the configuration decisions.

## 1. The two clustering modes on a Xeon Max 9480 node

Clustering is a BIOS setting that is independent of the memory mode (Flat, Cache, HBM-only). It decides how the four
compute tiles of a socket, their memory controllers and the four HBM stacks are presented to the OS.

| | Flat/Quadrant (today) | Flat/SNC4 (new) |
| --- | --- | --- |
| NUMA nodes on the dual-socket node | 4: DDR 0/1 with 56 cores each, HBM 2/3 without CPUs | 16: DDR 0-7 with CPUs, HBM 8-15 without CPUs *(literature: Intel tuning guide section 5.2.1; OSC Cardinal)* |
| Cores per CPU-bearing node | 56 | 14, one compute tile *(literature: EPFL Xeon Max study)* |
| HBM per node | 64 GB | 16 GiB (`numactl -H` shows 16384 MB per HBM node) *(literature: Intel community, Xeon Max SNC4 node)* |
| DDR per node | the whole socket's DIMMs | one quarter of the socket's DIMMs (two channels per tile) |
| Single-socket STREAM Triad, HBM | 680 GB/s | 840 GB/s for the whole socket, 210 GB/s for one quadrant *(literature: Aurora, Ibeid et al. Table I)* |
| Single-socket STREAM Triad, DDR | 235 GB/s | 245 GB/s socket, 60 GB/s quadrant *(same)* |
| Idle latency HBM / DDR | 134.9 / 112.9 ns | 121.1 / 96.3 ns *(same, Table II)* |
| Measured here | about 552 GB/s local HBM read per socket, 1.1 TB/s both sockets ([hbm-roofline.md](hbm-roofline.md)) | nothing yet |

What the numbers mean for this engine:

- **SNC4 is faster only for NUMA-aware software.** The bandwidth and latency gains (+24% HBM Triad per socket, about
  10% lower latency) come from every core reading the HBM stack of its own tile. Intel describes a single SNC4 socket as
  analogous to a four-socket system and recommends at least one MPI rank per NUMA node; Lenovo reports more than 25%
  more bandwidth than Quadrant *with proper CPU and memory binding*. Software that ignores the domains reads three
  quarters of its data from other tiles.
- **The unit of locality moves from the socket (56 cores, 64 GB HBM) to the tile (14 cores, 16 GiB HBM).** Everything
  the engine does today to never read across UPI must now be done to never read across a tile.
- **Capacity per domain is a quarter.** Admission is bounded by the smallest node a rank uses, not by the 128 GB the
  node has in aggregate. A two-socket shard of 70B Q8 (about 37 GB) fits no single SNC4 HBM node.
- **The Aurora paper also notes SNC4's drawbacks**: decomposition imbalance and one quarter of the capacity and
  bandwidth per quadrant. Those are exactly the constraints the design below has to respect.

The SNC4 latency and bandwidth between tiles of one socket (cross-tile, over EMIB) are not in the sources read for this
document; they are measured on day one (section 8).

## 2. What happens on an SNC4 node today

| Where | What happens in SNC4 |
| --- | --- |
| `read_packages` (`src/system/numa.c`) | Fails with "package 0 has more than one CPU-bearing node (0 and 1): sub-NUMA clustering is not supported". It walks every online node, not only the job's allowed ones, so `numactl --cpunodebind=0` does not avoid it |
| Defaults with no knob set | The engine **starts**, degraded and without an error: `kernels_backend_init` ignores the discovery failure, `tp_hbm_pair` returns 0, so `LLAMA_SOCKETS` resolves to 1 and `LLAMA_PLACEMENT` to `file`: one team over every allowed CPU of both sockets, weights read from the file mapping, `topology: null` and a `topology_error` in the report (checked on the synthetic SNC4 tree). `LLAMA_SOCKETS=2`, `LLAMA_PLACEMENT=hbm` and any explicit map fail |
| `classify_numaperf` | One HBM node per socket. With HMAT data, the four HBM nodes of a package are four candidates: "more than one candidate HBM node: ambiguous" |
| `classify_explicit` | `explicit:C/H/D` accepts at most two triples, one per package |
| `Topology`, `SocketTopo` (`numa.h`) | `socket[2]`, one DDR and one HBM node per socket |
| Regions | One region is bound to one node. A socket's shards on one SNC4 HBM node would make 42 of its 56 cores read another tile's HBM and cap the socket at one stack's bandwidth (about 210 GB/s *(literature)* against 840); a 70B socket shard does not even fit 16 GiB |
| Budgets | Three places check HBM: the one-socket loader (`budget_claim` in `loader.c`, a flat `LLAMA_HBM_BUDGET_GIB`), the default two-socket `hbm` path (`check_budget` in `tp.c`, the same flat value per socket) and the planner of `hbm-only`, `hybrid` and strict `ddr` (`placement_plan`, the smaller of the budget and the node's MemTotal). The default of 56 GiB per socket assumes a 64 GB node |
| Execution | `PoolConfig` holds at most two teams; `Exchange` is a two-party protocol (`ready[2]`, `consumed[2]`, the flag and block forms); one coordinator thread for socket 1; `ShardSet.region_bytes[2]`, `shards_bind(..., socket_base[2])`; the sequence-parallel residual splits rows in two. `kernels_pool_config` (`src/kernels/kernels_simd.c`) maps the topology's sockets to teams |
| `tp_sockets_requested`, `tp_hbm_pair` | Defaults decided per socket. A non-`auto` `LLAMA_TOPOLOGY` suppresses the two-socket default, so a job that sets the explicit map must also set `LLAMA_SOCKETS` |
| Scripts | `check_flat_mode` asserts exactly nodes 0-3 with 60-70 GB HBM; `cresco8.sbatch` hard-codes `explicit:0/2/0,1/3/1`; the `hw` test tier runs under `numactl --cpunodebind=0 --membind=0`, which in SNC4 is 14 cores |
| Tests | `test_numa.py` asserts that SNC is rejected (the same test also checks that more than two packages are rejected, which stays); `sysfs_fixtures.snc4` has four CPU nodes per package but no HBM nodes |
| Report and tools | Topology is reported per socket; `tools/check_placement.py` expects one node per socket and tier |

## 3. Facts from the code that shape the design

1. **Three construction paths.** `tp_create_local` (one rank, the loader's placement), `tp_create` (the default
   multi-rank `file|ddr|hbm` path) and `tp_create_planned` (`hbm-only`, `hybrid`, strict `ddr`). Ranks, budgets and
   the `socket` unit are implemented in all three.
2. **`--plan-only` is a planner feature.** It refuses the default `hbm` placement (`engine.c`). Planning checks without
   the node therefore run with `hbm-only` (the planner's equivalent of `hbm`, which also places an untied input
   embedding in HBM) and `hybrid`.
3. **Packed copies in DDR exist only in the planner.** `hybrid` places them in DDR by default (`LLAMA_HYBRID_PACKED`);
   the `hbm` path puts them next to the weights.
4. **The existing reduction forms are flat.** The barrier form, the per-row flag form (decode) and the block form (the
   interleaved batched W8A8 reduction) each read every peer's whole partial. A two-level reduction is a new protocol,
   not a generalization of these.
5. **The split residual falls back, it does not refuse.** For one socket, FP32, the barrier reduction and row-split
   Wo/W2 it logs an INFO line and keeps the full residual (`residual_setup`).
6. **Team fan-out.** With the default `LLAMA_TEAM_FANOUT=8` a team of more than nine members uses relay groups: a
   14-member team has one (worker 8 relays to 9-13). The fan-out is re-checked on SNC4 (`0` against `8`).
7. **Synthetic checkpoints.** `tests/support/fixtures.py` writes every weight value; planning checks with the real 1B,
   8B and 70B shapes need a checkpoint whose header is real and whose tensor bytes are a sparse hole.

## 4. The design: memory domains

### 4.1 The domain

A **domain** is one CPU-bearing NUMA node together with its allowed physical cores, its DDR (the node itself) and its
nearest HBM node, and the package it belongs to.

- Flat/Quadrant: 2 domains, one per socket. A domain is exactly today's `SocketTopo`.
- Flat/SNC4: 8 domains, 4 per package.
- Cache mode or no HBM (Quadrant or SNC4): 2 or 8 DDR-only domains.
- SNC2 falls out of the same model (4 domains); it is not a target and is not tested on hardware.

`Topology` keeps its per-socket view (package, cores, the socket's domains) for reports and for the socket unit of 4.3,
and adds `domain[]` (up to 16) plus the clustering, derived as CPU-bearing nodes per package: `quadrant` (1), `snc2`,
`snc4`.

### 4.2 Discovery and pairing

The repository's rule stays: a node is never classified as HBM merely because it has no CPUs; that takes numaperf
(HMAT) data or an explicit map.

1. **Explicit map.** The existing triple syntax, with one triple per domain and several per package:
   `explicit:0/8/0,0/9/1,0/10/2,0/11/3,1/12/4,1/13/5,1/14/6,1/15/7` (package/HBM node/DDR node). Two triples on a Quadrant
   node mean what they mean today. Each triple's DDR node must be CPU-bearing and in that package; each HBM node CPU-less,
   used once, and each domain's DDR node nearer (SLIT) to its own HBM node than to any other domain's HBM node
   (`dist[D_i][H_i] < dist[D_i][H_j]` for every other domain j; the check of today's per-socket map, generalized).
2. **numaperf.** A CPU-less node whose access0 initiators are exactly one CPU-bearing node and whose read bandwidth exceeds
   that node's is that domain's HBM. Initiators spanning several domains of one package (a firmware that publishes
   socket-level HMAT in SNC4) are paired by SLIT distance within the package; a tie is an error that asks for the
   explicit map. Initiators in two packages stay an error.
3. **Never assume `HBM = DDR + 8`.** The 0-7/8-15 numbering is what the literature shows; the pairing is still derived,
   and a fixture with a permuted numbering proves it.

The allowed sets keep their meaning: a job confined to some nodes (`numactl`, Slurm) sees only the domains whose cores it
may use; a domain whose HBM node is not in the allowed memory set has no HBM for this job.

### 4.3 Execution: the tensor-parallel rank becomes a domain

Today one shard engine runs on S ranks, S = 1 or 2, and a rank is a socket. The design makes S any divisor-compatible
count up to the number of domains, and makes the rank a domain by default:

| TP unit | Ranks on Quadrant | Ranks on SNC4 | Locality |
| --- | --- | --- | --- |
| `domain` (default) | 1 or 2, identical to today | 1, 2, 4 or 8; each rank = 14 cores + its own 16 GiB HBM + its DDR | every weight, K/V and activation read is tile-local |
| `socket` (control) | 1 or 2, identical to today | 1 or 2; each rank's regions interleaved over its socket's allowed HBM (or DDR) nodes | three quarters of reads cross a tile; the "Quadrant-style software on an SNC4 node" baseline |

Domain TP is what Intel recommends for SNC4 (a rank per NUMA node): cores bound to their local HBM, tensor parallelism
across the sub-nodes. It reuses the whole shard engine; the work is to lift the hard two-party limits.

The `socket` unit binds each region with an interleave policy over the socket's allowed nodes of the tier, checks every
page against that node set (and records the pages per node), and budgets the sum of those nodes' per-rank budgets. It
is the only same-node control for what domain TP gains, since a `develop` build refuses SNC4 with an explicit map or
`hbm`. It is the last item of the placement work and can be dropped without blocking the rest.

Shard divisibility at S = 8 for the supported models (n_kv_heads = 8 in all of them):

| Model | Q heads / rank | KV heads / rank | hidden / rank | dim / rank (Wo, W2 column shards) | gs 64 and gs 32 |
| --- | --- | --- | --- | --- | --- |
| 3.2-1B (dim 2048, hidden 8192, 32 heads) | 4 | 1 | 1024 | 256 | divide |
| 3.2-3B (dim 3072, hidden 8192, 24 heads) | 3 | 1 | 1024 | 384 | divide |
| 3.1-8B (dim 4096, hidden 14336, 32 heads) | 4 | 1 | 1792 | 512 | divide |
| 3.1-70B (dim 8192, hidden 28672, 64 heads) | 8 | 1 | 3584 | 1024 | divide |

The planner already rejects what does not divide; S = 8 is the largest count these models allow (one KV head per rank).
The classifier's vocabulary rows split N ways as they split two ways today (the last rank takes a remainder; 128256
rows divide by 8).

### 4.4 The N-rank reduction

Both residual copies are bitwise identical today because both sockets compute `residual += p0 + p1` in the same order.
With N ranks every rank must add the N partials in one fixed order. Two volumes decide the protocol (arithmetic, 8B,
FP32 partials):

| | Decode (one row) | Prefill microbatch (M = 1024 rows) |
| --- | --- | --- |
| One partial | 16 KiB | 16 MiB |
| Today, 2 sockets: UPI traffic per reduction | 32 KiB | 32 MiB |
| 8 ranks, flat all-to-all add (each rank reads 7 partials, 4 across UPI) | 512 KiB | 512 MiB (64 reductions per microbatch: 32 GiB) |
| 8 ranks, two-level: reduce-scatter in the socket, exchange slice sums across UPI, all-gather in the socket | 32 KiB | 32 MiB, as today |

**The order.** Ranks are numbered socket-major (rank = socket x D + domain). Each socket's partials are added left to
right, then the socket sums:

    s_k = ((p_k,0 + p_k,1) + p_k,2) + p_k,3        residual += s_0 + s_1

with as many terms as the configuration has. For two ranks this is today's `residual += p0 + p1` bit for bit, whether
the two ranks are two sockets of one domain (Quadrant) or one socket of two domains. Every form of the reduction uses
this one order, so a later change of protocol moves data differently but never changes a bit.

**The protocol, in two steps.**

1. The three existing forms (barrier, per-row flags, blocks) generalize to N ranks, flat: each rank waits for the rows
   or blocks of every rank and adds them in the order above. Decode is latency-bound and tiny, so the flat flag form is
   the right protocol there.
2. The batched path then gets the two-level reduction (reduce-scatter of the socket sums inside each socket, exchange of
   the slice sums across UPI, all-gather inside the socket), with the same order. The flat batched reduction at S = 8
   moves 16 times today's cross-socket volume and would eat a large part of the prefill time; if the two-level form is
   not merged by the first SNC4 job, prefill at S = 8 is measured flat and labelled so. (It is merged: it is the default
   at more than two ranks with several per socket, and `LLAMA_TP_BATCH_REDUCE=interleaved|barrier` give the flat forms
   for the comparison.)
   Decode got the same form later (`LLAMA_TP_DECODE_REDUCE`, 15 December 2026, the default at more than two ranks with
   several per socket since 16 December; measured in
   [snc4-follow-ups.md](../results/snc4-follow-ups.md#the-two-level-decode-reduction)).

The sequence-parallel residual (`LLAMA_TP_RESIDUAL=split`) stays restricted to S = 2. Asked for with S > 2 it is refused
with a message as soon as the engine has its rank layout, before any shard is planned or any region reserved or loaded,
in the default and the planned path (`--plan-only` included); the existing fallbacks (one socket, FP32, the barrier
reduction, row-split Wo/W2) are unchanged.

### 4.5 Threads

N teams (14 workers each on SNC4) and N - 1 coordinator threads, each pinned to its team's first core
(`team_adopt_leader`); the command broadcast that today starts the socket-1 coordinator reaches all of them. A team of
14 uses one relay group of the dispatch tree (section 3).

### 4.6 Placement and budgets

- Each rank's regions bind to its own domain's HBM or DDR node, verified page by page as today.
- `hybrid` with `LLAMA_HYBRID_SPLIT=rows`: a rank's DDR rows go to its own domain's DDR node; `LLAMA_HYBRID_DDR_CORES`
  scales to the 14-member team as it already scales.
- **Budgets are per rank**, in all three construction paths. The default is 56 GiB when the rank's HBM node has a
  MemTotal of at least 60 GB (the bound `check_flat_mode` already asserts for a Quadrant HBM node), so every Quadrant
  plan is bitwise today's; on a smaller node it is 7/8 of the node's MemTotal (about 14 GiB of 16). An explicit
  `LLAMA_HBM_BUDGET_GIB` is per rank.
- **70B Q8 gs64 at S = 8**: about 8.7 GiB of weights per rank fit; the AMX-INT8 packed copy (another 8.7 GiB) does not fit
  beside them. The default `hbm` path keeps packed copies beside the weights, so it refuses this configuration with a
  message that names `LLAMA_PLACEMENT=hybrid`; under `hybrid` the packed copies go to the rank's DDR (its existing
  default). There is no new automatic placement. 8B fits whole (about 1 GiB of weights and 1 GiB of packs per rank).

## 5. Configuration

| Knob | Decision |
| --- | --- |
| `LLAMA_TP_UNIT=domain\|socket` | new; default `domain`. Identical on Quadrant |
| `LLAMA_SOCKETS=1\|2` | unchanged meaning: sockets used. Ranks = sockets x domains per socket (unit `domain`) or = sockets (unit `socket`) |
| `LLAMA_DOMAINS_PER_SOCKET=1\|2\|4` | new; default all of the socket's allowed domains; the first D allowed domains of each socket in node order; for scaling studies (1 = one tile per socket) |
| Defaults on SNC4 Flat | 2 sockets x 4 domains = 8 ranks, `hbm`, when every domain has an allowed HBM node; on Quadrant exactly today's rule |
| `LLAMA_HBM_BUDGET_GIB` | per rank; default 56 when the HBM node's MemTotal is at least 60 GB, 7/8 of MemTotal otherwise |
| `LLAMA_TOPOLOGY=virtual:PxDxT` | new form for tests: P packages x D domains x T threads, unpinned, portable regions. `virtual:SxT` keeps its meaning (D = 1) |
| Report | additive fields: `topology.clustering`, `topology.domains[]`, `ranks`, per-rank team, budget and region records; `sockets` keeps meaning sockets (on Quadrant it equals today's value); `schema_version` stays 2 |

## 6. Invariants

1. **Quadrant is untouched.** On the Quadrant fixture and with `virtual:SxT`, the branch produces the same logits
   (bitwise), the same `--plan-only` JSON (apart from added fields) and the same region plan as `develop`. Existing
   tests pass unmodified, except the test that asserts SNC is rejected, which is replaced (its more-than-two-packages
   half stays).
2. **Every faster path keeps its gate** (architecture.md section 9): S = 4 and S = 8 against S = 1 under the FP32 gate
   (1e-3, argmax 100%) and the W8A8 statistical gate; `LLAMA_TP_CHECK=1` finds every rank's residual identical.
3. **No silent fallback.** A missing pairing, a budget that does not fit or an unknown clustering fails with a message
   that names the explicit map or the knob to set.

## 7. What can be verified before the node is back

| Check | How, without the cluster |
| --- | --- |
| Discovery, pairing, allowed sets, defaults | synthetic sysfs trees (`tests/support/sysfs_fixtures.py`) through `numa_probe`: SNC4 Flat with numaperf, without numaperf, with socket-level initiators, with a permuted HBM numbering, with SMT, a job confined to one socket and to one node, SNC4 Cache mode |
| Planning and budgets | `LLAMA_SYSFS_ROOT=<fixture> run --plan-only` with `hbm-only` and `hybrid` on sparse checkpoints with the 1B, 8B and 70B shapes |
| The N-rank execution and reduction | `LLAMA_TOPOLOGY=virtual:2x4x2` and `virtual:1x4x2` on macOS and Linux; gates against S = 1; ThreadSanitizer on the exchange |
| Quadrant invariance | the same runs against a `develop` build |
| Scripts | `DRY_RUN=1` of the bring-up job |

Binding (`mbind`) and page verification on more than one real node, pinning, bandwidth and every performance claim need
the node.

## 8. Day one on the SNC4 node

1. **Capture.** Snapshot `/sys/devices/system/node` (cpulist, meminfo, distance, access0 and access1, memory-side caches)
   and the CPU topology files, plus `numactl -H` and `lscpu`, into the job's output; convert it into a committed fixture
   (no host names). Run `numa_probe` on the live machine and on the captured tree; both must agree with the modelled
   fixture, or the fixture and this document are corrected first.
2. **Mode check.** `check_flat_mode` becomes a check that records the clustering (Quadrant or SNC4) and asserts what the
   job asked for.
3. **Bandwidth.** Per-domain local HBM and DDR read, cross-tile in one socket, cross-socket, all 8 domains at once: the
   numbers section 1 lacks.
4. **Gates.** The hardware test tier; `tools/compare_engines.py` S = 8 and S = 2 (socket unit) against S = 1;
   `tools/check_placement.py` on per-domain nodes.
5. **First measurements.** 8B and 70B Q8 decode and prefill at S = 8 (domain) and S = 2 (socket unit) on SNC4, against
   the Quadrant results of [tensor-parallel.md](../results/tensor-parallel.md) and [hbm-ddr-70b.md](../results/hbm-ddr-70b.md).
   The Q8 decode GEMV stagger was tuned to the 2 MiB stripe aliasing of Quadrant HBM ([gemv-stagger.md](../results/gemv-stagger.md));
   it is re-checked on SNC4, as is the team fan-out.

### 8.1 What day one found on node E (9-10 December 2026)

Steps 1 to 5 ran on node E ([snc4-quadrant.md, Validation record](../results/snc4-quadrant.md#validation-record)): the
capture (job 6040941, re-run 6040943), the gates (jobs 6041872 and 6041882), the bandwidth stage (job 6042495) and the
comparison (jobs 6042773 and 6054715 to 6054719). The capture against the design's literature-based expectations
(measured from sysfs unless stated):

| Item | Expected (section 1, *literature*, and the modelled fixture) | Found on node E |
| --- | --- | --- |
| NUMA nodes | 16: DDR 0-7 with CPUs, HBM 8-15 without | as expected: DDR nodes 0-7 with 14 cores each (CPUs 0-13, 14-27, ..., 98-111), CPU-less HBM nodes 8-15, four of each per socket |
| Numbering and pairing | 0-7 / 8-15, the pairing derived, never assumed (section 4.2) | HBM node 8 + d is the HBM of DDR node d; derived from HMAT by `numa_probe`, and the live discovery equals the modelled fixture's (clustering, classification, all eight domains) |
| HMAT | unknown whether published per domain | published per domain: the access0 initiator of each HBM node is exactly its own CPU node (8 -> 0, ..., 15 -> 7), so pairing needs no SLIT tie-break. Firmware read bandwidth: 869,100 MB/s per HBM node, 262,100 MB/s for DDR node 0 (firmware values, not measurements) |
| SLIT | not in the sources | from a CPU node: own DDR 10, other DDR of the socket 12, DDR of the other socket 21; own HBM 13, other HBM of the socket 14, HBM of the other socket 23. HBM to HBM: 14 in the socket, 23 across. Identical to the modelled fixture; the explicit-map check of section 4.2 holds (13 < 14 < 23) |
| HBM per node | 16 GiB (16384 MB in `numactl -H`) | MemTotal 16,777,216 kB, exactly 16 GiB, on all eight HBM nodes: the default budget per rank is 7/8 of it, 14 GiB |
| DDR per node | one quarter of the socket's DIMMs (the modelled fixture had 64 GiB) | 134.4-135.3 GB per DDR node (MemTotal 131,246,720-132,116,776 kB, not all equal); the model's 64 GiB was wrong |
| SMT | unknown | off: one thread per core (SMT control on) |
| Kernel | not checked for SNC4 | 5.14.0-427.13.1.el9_4, the string the Quadrant nodes ran before the maintenance |
| Single-socket HBM bandwidth | 840 GB/s Triad per socket, 210 per quadrant *(literature)* | decode-derived, 14 workers, 8B gs64 (modelled: measured tok/s x 7.97 GB): 172-178 GB/s per domain alone, 133-141 per domain with all eight at once (551 per socket); not a STREAM measurement |
| Cross-tile and cross-socket | not in the sources | the same method: cross-tile HBM 105-134 GB/s (0.61-0.77 of local, differing by tile although the SLIT gives 14 for each), cross-tile DDR equal to local (65 GB/s); cross-socket HBM 34-40 GB/s, DDR 58 GB/s |

The live probe agreed with the captured tree in every field except the `/proc` allowed-memory list, which a captured tree
cannot have (a script artefact, fixed in `848463b`; the re-run passed 4 of 4). Where the modelled fixture differed
(DDR MemTotal, HMAT read bandwidth of 60,000 and 200,000 MB/s), it now takes the captured values, and the capture itself
is committed as a fixture that the SNC4 tests also run on (`tests/support/captured/snc4-flat/`).

The first measurements (step 5) compared domain ranks and socket ranks on node E with the Quadrant reference of the same
machine before the maintenance, not with the results of tensor-parallel.md and hbm-ddr-70b.md: decode with domain ranks
gains 10-18% where the weights stream from HBM and little or nothing from DDR; prefill does not win; socket ranks decode
12-32% slower than Quadrant ([snc4-quadrant.md](../results/snc4-quadrant.md#answer)). The Q8 GEMV stagger and the team
fan-out were not re-checked.

## 9. Open questions

- The real SLIT matrix and whether the firmware publishes HMAT per domain in SNC4. **Answered:** the SLIT is
  10/12/21 to DDR and 13/14/23 to HBM, and HMAT is per domain (section 8.1).
- Cross-tile bandwidth and latency within a socket, which decide how much the `socket` unit loses. **Bandwidth answered,
  latency open:** cross-tile HBM 0.61-0.77 of local per domain (modelled, section 8.1); socket ranks decode at 0.68-0.88 of
  Quadrant, and why is not settled ([snc4-quadrant.md, the socket-rank deficit](../results/snc4-quadrant.md#the-socket-rank-deficit-three-hypotheses)).
  No latency was measured.
- Whether a Quadrant node stays available for the A/B, or the comparison has to rely on the recorded Quadrant results.
  **Answered:** the comparison relies on the recorded Quadrant results of the same machine before the maintenance; no
  Quadrant node was used, so the two-socket references are class B and the invariance A/B stays open
  ([snc4-quadrant.md, Confounds](../results/snc4-quadrant.md#confounds)).
- Whether SMT was enabled together with SNC4 (the engine takes one CPU per core either way; the SMT study is separate).
  **Answered:** off, one thread per core.
- The real MemTotal of an SNC4 HBM node, which sets the default per-rank budget. **Answered:** 16 GiB exactly, so the
  default budget per rank is 14 GiB.

## Deviations from this design

Each item is checked against the code of `feat/snc4-domains`.

1. **The explicit-map check (4.2).** The code checks, for every domain k and every other domain j, that the DDR node of k
   is nearer to k's HBM node than to j's HBM node (`dist[D_k][H_k] < dist[D_k][H_j]`, in `classify_explicit`), which is
   today's two-socket row check generalized. The first draft's wording, "HBM nearer to its own DDR than to any other
   DDR", is a different condition (the same distance seen from the HBM node); section 4.2 is corrected above. Other
   checks of the map: one triple per domain, each DDR node CPU-bearing and in the triple's package, each HBM node
   CPU-less, no node in two triples, and a count equal to the machine's CPU-bearing nodes.
2. **The default D (5).** `LLAMA_DOMAINS_PER_SOCKET` unset means all allowed domains of each socket only when two sockets
   are used (their counts must be equal, else the layout is refused and names the knob), and 1 with one socket, so one
   socket is exactly today's one-rank engine on the process affinity. `LLAMA_SOCKETS=1 LLAMA_DOMAINS_PER_SOCKET=4` gives
   four ranks on one socket; `LLAMA_DOMAINS_PER_SOCKET=1` makes the one rank a single domain.
3. **Unsupported machines are refused (4.1).** A package with 3 CPU-bearing nodes, or two packages with different counts,
   is refused with a message; so is an explicit map in which two domains share a node. `develop` accepted
   `explicit:0/2/0,0/3/0` (package 0 twice, one DDR node) with undefined behaviour; on a Quadrant node the message is "the
   two sockets share a node".
4. **The two-level reduction is not overlapped (4.4).** It runs after the projection; it is not interleaved with the
   GEMM as the interleaved form is. The group leader returns only after every rank of its group has copied its residual
   slice (published `consumed`), which the draft did not state: without it the caller could write the residual while a
   peer still copied. It applies to every checkpoint format and to row-split Wo/W2 shards, not only to W8A8: FP32, BF16 and
   row-split projections reduce after the projection in any case. An explicit `two-level` with two ranks, or one rank per
   group, logs an INFO line and runs `interleaved` (same arithmetic).
5. **Budgets (4.6).** On a Quadrant layout (Quadrant, one socket, `virtual:SxT`, an explicit map of one triple per
   socket) every message is `develop`'s, word for word, budget refusals included: the one-rank loader, the planner and
   the two-socket `hbm` path name sockets as before. The rank, its domain and its node are named only off Quadrant: a
   domain rank, more than two ranks, or a socket rank of a sub-NUMA node. The two-socket `hbm` path now checks every
   rank's budget before it reserves any region (on Quadrant with `develop`'s message, before the first reservation
   instead of at it). A planned plan's budget per rank is the smaller of the rank's budget and its node's MemTotal.
6. **Plan JSON and the metadata arrays.** On Quadrant, `memory_bytes.model_metadata_allocated_peak` and
   `memory_bytes.explicit_allocations_peak` are 140,608 B larger than at `develop` with one rank and 141,552 B larger with
   two, because the per-rank arrays are sized for 16 ranks (one rank: 164,724 B of metadata here against 24,116 B at
   `develop`). Measured with `--json` on a macOS release build of each tree, `run` and
   `runq` on two synthetic fixtures (`tests/support/fixtures.py`, dim 16 and dim 512), `LLAMA_SOCKETS=1` and
   `LLAMA_SOCKETS=2 LLAMA_TOPOLOGY=virtual:2x2`; the difference is the same for both fixtures and both checkpoint
   formats, and repeated runs give the same bytes. `placement_plan.nodes[]` and `placement_plan.arenas[]` carry a `rank`
   key next to `socket`.
7. **Report (5).** The per-rank record has `rank`, `socket`, `domain`, `threads`, `cpus`, `ddr_node`, `hbm_node`,
   `bound_nodes` and `planned_nodes`. The budget it was to carry is `hbm_budget_bytes`; an interleaved rank also has the
   node sets of its tiers. There is no per-rank region record: `regions[]` keeps its own `socket` and `node`.
   `topology.sockets[]` has node ids -1 on an SNC4 socket (placement is per domain).
8. **The bandwidth stage measures decode (8).** The repository has no raw STREAM tool: the bring-up job measures the
   engine's own decode over a checkpoint staged on one node, and derives GB/s from the weight bytes per token (7.97 GB of
   8B Q8_0, from `tools/hybrid_limits.py`), plus the uncore counters where perf is allowed. The clustering check accepts an
   SNC4 HBM node of 14 to 18 GB until the real MemTotal is known, and the `hw` test tier runs bound to socket 0's four
   nodes, not node 0 (section 2 noted the one-node binding).
9. **Sockets still follow the topology knob (2).** A non-`auto` `LLAMA_TOPOLOGY` still suppresses the two-socket default,
   as section 2 describes for `develop`: a job that sets an explicit map or a virtual topology also sets `LLAMA_SOCKETS`
   (the bring-up job does).
10. **Pairing by numaperf (4.2).** The HBM node must have a read bandwidth above that of every one of its initiator nodes
    (the draft says "that node's", for one initiator); initiators spanning several domains of a package are paired by SLIT
    distance, and a tie is an error that asks for the explicit map and shows one as an example.
11. **Kernel widths and batch defaults.** AMX-INT8 prefill of a per-channel or gs 32 checkpoint needs dim and hidden_dim to
    be multiples of 64 x max(ranks, 2) (128 on two ranks, as before; 512 at 8). The FP32 default prefill batch is 64 for any
    layout of several ranks (it was 64 on two sockets).
12. **ThreadSanitizer.** The `tsan` preset ran `tests/unit/workers.c` (its default run, which includes the N-rank and
    two-level exchange units and the barrier stress, and the exchange stress on 8 ranks in groups of 4 and of 2 and on
    4 ranks in groups of 2) and the two-level reduction integration tests (`TwoLevelReductionTests` of
    `tests/integration/test_tp.py` against the `tsan` build), on macOS with `virtual` topologies: no report. Not
    verified: the exchange under ThreadSanitizer with pinned teams on Linux, and what section 7 leaves to the node.
13. **Refusals name the layout's knobs (5).** When the ranks are memory domains and the model does not split over them,
    the shard refusal adds the `LLAMA_DOMAINS_PER_SOCKET` (1, 2 or 4, within what both sockets have) that gives a rank
    count the model splits over, if one does, and `LLAMA_TP_UNIT=socket`; otherwise it says that one rank runs. Two
    sockets with different domain counts are refused with the largest of 4, 2 and 1 that both have. Above two ranks, an
    AMX-INT8 prefill that the widths of item 11 rule out is logged at INFO with the knobs that give fewer ranks.
14. **`--plan-only` reports the reduction form.** The plan-only report's `build.tp_batch_reduce` is the form a run of the
    same layout takes (`two-level` for the default SNC4 layout), resolved before the plan returns; the draft did not say.

## Sources

- Intel, *Xeon CPU Max Series Configuration and Tuning Guide* (354227, rev. 3): SNC4 is the default clustering, Flat
  SNC4 enumerates 8 DDR nodes with cores and 8 HBM nodes without, NUMA-aware software is required.
  https://cdrdv2-public.intel.com/787743/354227-intel-xeon-cpu-max-series-configuration-and-tuning-guide-rev3.pdf
- H. Ibeid et al., *Performance Analysis of HPC applications on the Aurora Supercomputer: Exploring the Impact of
  HBM-Enabled Intel Xeon Max CPUs*, arXiv:2504.03632, Tables I and II. https://arxiv.org/abs/2504.03632
- Intel, *Enabling High Bandwidth Memory for HPC and AI Applications* (SNC4 as a four-socket system, one rank per NUMA
  node). https://community.intel.com/t5/Blogs/Products-and-Solutions/HPC/Enabling-High-Bandwidth-Memory-for-HPC-and-AI-Applications-for/post/1335100
- Lenovo Press LP1738, *Implementing High Bandwidth Memory and Intel Xeon Processors Max Series*.
  https://lenovopress.lenovo.com/lp1738-implementing-intel-high-bandwidth-memory
- Ohio Supercomputer Center, *High Bandwidth Memory* (Cardinal, Flat SNC4: nodes 0-7 DDR, 8-15 HBM, 16 GB each).
  https://osc.edu/node/6376
- Intel community, *Advisor Roofline for HBM* (a Xeon Max SNC4 `numactl -H`: HBM nodes of 16384 MB).
  https://community.intel.com/t5/Analyzers/Advisor-Roofline-for-HBM/m-p/1532161
- EPFL, *High-Bandwidth Memory, Accelerators, and Native Half-Precision* (Xeon Max SNC-4: 56 cores per socket in four
  tiles of 14, each with its own HBM node). https://infoscience.epfl.ch/bitstreams/9320397e-3c91-45e6-bb95-54a805549a28/download
- Linux kernel documentation, *NUMA Locality* (numaperf, access0 initiators). https://docs.kernel.org/admin-guide/mm/numaperf.html
