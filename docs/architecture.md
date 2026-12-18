# Engine architecture

This document describes the engine as it is in the tree: what it supports, how a token flows through it, where memory
lives, and why each performance technique exists. Measured numbers are quoted with the results document they come from;
everything here was measured on CRESCO8 Flat-mode nodes (2 x Xeon Max 9480, 56 cores and 64 GB HBM2e per socket, NUMA
nodes 0/1 = DDR, 2/3 = HBM). Flat/SNC4 nodes (eight memory domains of 14 cores, DDR nodes 0-7, HBM nodes 8-15) are
supported by the same code but have not run on the cluster: what this document says of them is the design
([snc4-design.md](research/snc4-design.md)) and the off-node tests, not a measurement. The knob reference is [configuration.md](configuration.md); the cluster workflow is [cluster.md](cluster.md); the cleanup audit that produced
this document is [audit-2026-11.md](history/audit-2026-11.md). How to build and test it is in
[building-and-testing.md](building-and-testing.md).

## 1. What the engine is

A dependency-free C11 inference engine for Llama 3.x text models (1B, 3B, 8B and 70B, see the
[README](../README.md#supported-models); GQA, RoPE scaling of 3.1/3.2, tied or untied embeddings), derived from llama2.c. It runs one request at a time (single-stream generate or chat) on CPUs, and is tuned for
dual-socket Sapphire Rapids with HBM in Flat mode. It builds and passes its tests on macOS (arm64, scalar kernels and
emulated AVX-512/AMX) and on Linux x86-64.

Two executables share every source file except the forward pass:

| Executable | Checkpoint | Weights | Activations |
| --- | --- | --- | --- |
| `run` (`src/model/format_fp32.c`, `src/model/engine.c`) | FP32 v3 (`tools/export.py`) | FP32; optional BF16 packed copy for prefill | FP32 |
| `runq` (`src/model/format_q8.c`, `src/model/engine.c`) | Q8_0 v3 | int8 with one FP32 scale per group of `gs` inputs | int8 per group (W8A8, default) or FP32 (W8A32) |

The checkpoint format, tokenizer format and chat template are specified in [section 11](#11-model-formats); the build
modes are the CMake presets of [building-and-testing.md](building-and-testing.md).

## 2. Status of every feature

**Default** runs without any knob. **Opt-in** is supported, tested and measured, and selected by a knob. **Diagnostic**
exists for tests and measurements only and is never a deployment setting.

| Feature | Status | Evidence |
| --- | --- | --- |
| Scalar reference kernels (original llama2.c operation order) | Default where AVX-512 is absent | `tests/unit/kernels.c` (double-precision references) |
| AVX-512 GEMV / attention / norm kernels | Default on AVX-512 + VNNI CPUs | [section 10](#10-kernels); measured in [simd-kernels.md](results/simd-kernels.md) |
| Persistent worker teams | The only backend | [F2](results/phase-checks.md#f2-persistent-worker-teams): decode +4% to +11% against OpenMP; one-socket A/B in [audit-2026-11.md](history/audit-2026-11.md) §6 |
| Batched prefill (`LLAMA_PREFILL_BATCH=M`) | Default where the batched GEMM runs (AVX-512, AMX): section 2.1 | [batched-prefill.md](results/batched-prefill.md): 8B 2048-token TTFT 121 s to 10.5 s |
| AMX-INT8 prefill for Q8_0 (`LLAMA_KERNELS=amx`, `runq`) | Default for W8A8 batched prefill where AMX can run | [numa-tp-prefill.md](results/numa-tp-prefill.md) §7: 3.4x AVX-512 Q8 |
| AMX-BF16 prefill for FP32 (`LLAMA_PRECISION=bf16`, on AMX under `auto`) | Opt-in by user decision (BF16 never silent) | same, 3.6x the AVX-512 FP32 GEMM |
| Engine-owned, verified placement (`LLAMA_PLACEMENT=hbm\|ddr`) | Opt-in on one socket; two sockets always own their shards, in HBM by default on an HBM node | [numa-placement.md](results/numa-placement.md) |
| Two-socket tensor parallelism (`LLAMA_SOCKETS=2`) | Default on a node whose two sockets each have an HBM node | [tensor-parallel.md](results/tensor-parallel.md): 8B decode 1.87-1.99x one socket |
| Memory-domain ranks (`LLAMA_TP_UNIT=domain`, 2, 4 or 8 ranks) | Default on a Flat/SNC4 node whose domains each have an allowed HBM node (8 ranks); the same code is the two-socket engine on Quadrant. Not run on an SNC4 node | [snc4-design.md](research/snc4-design.md); gates against one rank on virtual and fixture topologies (`tests/integration/test_tp.py`, `test_rank_gate_matrix`, `test_two_level_matrix`) |
| Two-level batched reduction (`LLAMA_TP_BATCH_REDUCE=two-level`) | Default above two ranks with several per socket; opt-in elsewhere. Bitwise the flat forms; on node E the fastest prefill form at 4 and 8 ranks ([snc4-follow-ups.md](results/snc4-follow-ups.md#prefill-reduction-forms)) | section 8; `tests/unit/workers.c`, `test_two_level_is_bitwise_the_flat_forms` |
| Two-level decode reduction (`LLAMA_TP_DECODE_REDUCE=two-level`) | Default above two ranks with several per socket; flat elsewhere | [snc4-follow-ups.md](results/snc4-follow-ups.md#the-two-level-decode-reduction): 8B decode +7.2% at 8 domain ranks, parity at 4; `test_two_level_is_bitwise_flat` |
| Fused tiled prefill attention (`LLAMA_ATTN=tiled`) | Default for FP32 and BF16 batched prefill | [prefill-attention.md](results/prefill-attention.md): 1.55x TTFT at 8B/8192 |
| Split-K prefill attention (`LLAMA_ATTN=split`) | Opt-in (reproduces runs before E4) | same |
| Split-K decode attention (`LLAMA_ATTN_DECODE=split`) | Default | [decode-attention.md](results/decode-attention.md) |
| GQA-group decode attention (`LLAMA_ATTN_DECODE=group`) | Opt-in, value gates missed; candidate for long contexts | same, §7 |
| W8A32 Q8 decode (`LLAMA_Q8_ACTIVATIONS=fp32`) | Opt-in | [section 10](#10-kernels); [simd-kernels.md](results/simd-kernels.md) |
| Transparent huge pages for owned regions (`LLAMA_THP=on`) | Opt-in; measured neutral | [numa-placement.md](results/numa-placement.md) |
| Profile (`LLAMA_PROFILE=1`), JSON report (`--json`), `LLAMA_TP_CHECK=1` | Diagnostic | section 9 |
| Head-major K/V cache (`LLAMA_KV_LAYOUT=head`) | Default since E5.4 (owner decision 2026-11-20); `rows` is opt-in and bitwise equal | [decode-attention.md](results/decode-attention.md) §8, §9: 1B decode at 32768 one socket, head alone with the default `split` 1.19x FP32, 1.36x W8A8; `(head, group)` against `(rows, split)` 1.34x, 1.65x |
| AMX prefill attention (`LLAMA_ATTN=amx`) | Default for W8A8 batched prefill (decision record 24); not bitwise equal to `tiled`, passes the W8A8 and Hugging Face gates | [prefill-gap.md](results/prefill-gap.md), [decisions.md](history/decisions.md) |

Removed after measurement (setting their knobs is an error, see [audit-2026-11.md](history/audit-2026-11.md)): the packed4 FP32 decode
layout, the unfused and two-barrier decode reductions, the counter team join, the reduction trace, the OpenMP backend
(`LLAMA_BACKEND=omp`, the former OpenMP build), and the knobs of finished sweeps (GEMV schedule, attention row block, tiled queries
and order, attention workspace, GEMM K block; F5).

### 2.1 How the defaults are resolved

The defaults follow the decisions of the final campaign ([numa-tp-prefill.md](results/numa-tp-prefill.md) §7),
set on 20 November 2026. Each rule applies only while its own knob is unset, and the report records what was chosen.

| Choice | Rule when unset |
| --- | --- |
| Sockets | 2 when the discovered topology has two sockets with allowed CPUs, each with an HBM node in the job's allowed memory (Flat mode on a Xeon Max; on an SNC4 node every memory domain the layout would use, with equal domain counts on the two sockets), and neither `LLAMA_TOPOLOGY` nor `LLAMA_PLACEMENT=file\|ddr` is set; else 1. A job bound to one socket (`numactl --cpunodebind`, a one-socket allocation) therefore keeps one |
| Ranks | sockets x domains per socket: on Quadrant the sockets (2 or 1); on SNC4 with two sockets every allowed domain of each (8), with one socket 1. `LLAMA_TP_UNIT`, `LLAMA_DOMAINS_PER_SOCKET` change it ([configuration.md](configuration.md#ranks-and-memory-domains)) |
| Placement | `hbm` with two sockets on such a node (each rank's shards in its own HBM node, verified), `file` otherwise |
| Batched reduction | `interleaved` up to two ranks or one rank per socket, `two-level` above two ranks with several per socket (section 8) |
| Prefill batch | where the batched GEMM runs (AVX-512 or AMX, or `LLAMA_PREFILL_GEMM=on`): 128 rows for FP32 on one rank, 64 on several, 1024 for W8A8 on AMX-INT8, 256 for the other W8A8 kernels and for AMX-BF16; 1 on the scalar kernels, with `LLAMA_PREFILL_GEMM=off`, and for W8A32 |
| Kernels | `auto`: AVX-512 where available, scalar otherwise. Batched prefill then takes AMX where it can run: AMX-INT8 for `runq` W8A8 (group size a multiple of 64, or 32 when dim and hidden_dim are multiples of 128, or of 64 x ranks above two ranks), AMX-BF16 when `LLAMA_PRECISION=bf16` was asked for. An FP32 checkpoint without it never gets AMX or asks for the tile permission (BF16 stays a user decision) |

To reproduce a run made before these defaults, set `LLAMA_SOCKETS=1 LLAMA_PREFILL_BATCH=1 LLAMA_KERNELS=avx512` (and
`LLAMA_ATTN=split` for runs before E4, `LLAMA_KV_LAYOUT=rows` for runs before E5.4; the layout changes speed, never results). The campaign scripts at tag `campaigns-2026-11` did this job-wide; `scripts/cresco8.sbatch` runs at the defaults. Runs made
on OpenMP now run on worker teams of the same size: decode is 5-8% faster there and prefill within 2% (6.5% slower for 1B
FP32), see [audit-2026-11.md](history/audit-2026-11.md) §6.

## 3. Source map

```
src/app/app.c                  CLI: options, prompt handling, prefill/decode loop, --warm-context, chat
src/app/report.c               the schema-v2 JSON performance report (--json)
src/model/engine.c             the engine API of both formats: checkpoint mapping, the prefill policy of each format,
                               the per-token prefill loop; drives the shard engine
src/model/format_fp32.c        the format of the FP32 executable (run): engine_q8 = 0
src/model/format_q8.c          the format of the Q8_0 executable (runq): engine_q8 = 1
src/model/tp.c                 the shard engine, the one forward pass (per token, batched GEMM; FP32, BF16, Q8) on 1 to
                               16 ranks (the rank layout: LLAMA_TP_UNIT, LLAMA_DOMAINS_PER_SOCKET), packing (BF16,
                               AMX-INT8), the rank coordinators and reductions, per-rank budgets and plans
src/model/prefill.c            prefill policy shared by both engines (batch size, GEMM on/off, precision guard)
src/model/shards.c             tensor manifest (file offset of every tensor) and the per-rank shard planner/loader
src/model/loader.c             weight placement (file|ddr|hbm), run-state arena, packed-weight store, per-rank HBM budget
src/core/runtime.c             checkpoint validation and mapping, logging, fail(), accounted allocator
src/core/profile.c             LLAMA_PROFILE phase timers
src/system/numa.c              topology discovery from sysfs (memory domains, clustering), bound regions (mmap+mbind),
                               page verification (move_pages)
src/system/workers.c           persistent pinned worker teams (up to 16), barriers, the N-rank exchange
src/kernels/kernels_simd.c     ISA selection, team setters, row segments, norm/RoPE kernels (scalar + AVX-512)
src/kernels/gemv.c             GEMV and Q8 matmul drivers and kernels, row scheduling (static/hybrid), quantization
src/kernels/attention.c        attention kernels and dispatch (split, group, tiled), K/V cache layout
src/kernels/kernels_internal.h private to the three kernel files: ISA macros, current team, row partitioning
src/kernels/kernels.c          scalar reference rmsnorm/softmax/RoPE used by tests and the scalar path
src/kernels/gemm.c             batched GEMMs: FP32 (AVX-512), BF16 and INT8 on AMX tiles, Q8 VNNI, packing
src/text/tokenizer.c           Llama 3 BPE tokenizer (PCRE2 pre-tokenization, on by default), chat template
src/text/sampler.c             temperature / top-p sampling
```

`src/` is the single include root (`-Isrc`). A public header is written `"module/name.h"` (for example
`"core/runtime.h"`) and documents its contract; a private header (`kernels_internal.h`, `simd_exp.h`, the two emulation
headers) is written bare and only from its own directory. `src/kernels/testing.h` declares the hooks only tests call
(portable references, forced schedules).

## 4. Execution paths

### 4.1 Load

`engine_load_context` (in `engine.c`; `run` and `runq` differ only in `engine_q8`, the checkpoint format):

1. `kernels_init` reads the ISA and attention knobs and refuses retired knobs; `kernels_backend_init` discovers the
   topology, resolves the socket count and the rank layout (section 2.1; `tp_layout`) and, for `teams` (the default),
   starts the pinned worker pool (one team per rank). `prefill_configure` then sets the prefill batch, and `runq` takes AMX-INT8 for it where it can.
2. `checkpoint_map` validates the header and maps the file read-only; `manifest_build` records the byte offset of every
   tensor. Every later view of a weight (mapped, owned, sharded, packed) is derived from this manifest.
3. One socket: `weights_open` either keeps the mapping (`file`) or copies the tensors into engine-owned regions bound to a
   NUMA node (`ddr`/`hbm`). `tp_create_local` then plans one whole-tensor shard per tensor as a view into that store
   (nothing is copied), carves the run state from the loader's run memory and the KV caches from its cache regions
   (heap in `file` mode), and with AMX-INT8 or BF16 packs the seven per-layer matrices into the loader's packed store.
4. Several ranks (two sockets, or a rank per memory domain): `tp_create` plans the shards for N ranks, checks every
   rank's HBM budget, reserves each rank's regions on its own nodes, starts the coordinator threads of ranks 1 to N - 1,
   and all ranks load (and pack) their shards in parallel with `pread`; the file mapping is then dropped. The planned
   placements (`hbm-only`, `hybrid`, strict `ddr`) go through `tp_create_planned` with the same per-rank nodes.

### 4.2 Prompt and generation

`run_sequence` in `app.c` splits the prompt into microbatches of at most `LLAMA_PREFILL_BATCH` tokens and calls
`engine_forward_batch` for each, asking for logits only on the last one; then it samples and calls `engine_forward` once
per generated token. `--warm-context N` first fills N positions untimed, so decode can be measured at a long context.

### 4.3 The forward pass

Every path computes the same Llama block: `x += Wo · attn(rope(Wq·n(x)), rope(Wk·n(x)), Wv·n(x))`, then
`x += W2 · (silu(W1·n(x)) * W3·n(x))`, with RMSNorm `n` and the K/V rows appended to the cache. The cache is head-major
(`[layer][kv_head][position][head_dim]`, section 6 item 8): the projections write K/V rows to a staging buffer, RoPE runs
on it, and `k_kv_store` copies each head's slice into place (`PHASE_KV_STORE`); attention goes through `k_attention_kv` /
`k_attention_batch_kv`. With `LLAMA_KV_LAYOUT=rows` (`[layer][position][kv_head][head_dim]`) the projections write
straight into the cache, as before E5.4.

| Path | `tp.c` | Projections | Attention | When |
| --- | --- | --- | --- | --- |
| Per token | `forward_fp32` / `forward_q8` | GEMV `k_matmul_*` (fused QKV, fused W1/W3+SwiGLU) on the socket's shards; Wo/W2 add into the residual on one socket, fused projection + flag reduction on two | `k_attention_kv` (split-K), per socket its own heads | every decode step; prefill when M = 1, W8A32 or the GEMM is off (the classifier only on rows whose logits are wanted) |
| Batched | `forward_batch` | GEMM: FP32 `k_gemm_f32`, BF16/AMX `k_gemm_bf16`, Q8 `k_gemm_q8` (portable, VNNI, AMX-INT8); Wo/W2 `GEMM_ADD` on one socket, M x dim partials and a barrier reduction on two | `k_attention_batch_kv` | prompt microbatches with M > 1 (and M = 1 in BF16 mode) |

Both paths are written once for every rank count: one rank is S = 1 of the shard planner, where every shard is the
whole tensor (F3 step 2, [audit-2026-11.md](history/audit-2026-11.md)).

The per-token path is also the numerical oracle: the batched reference path (scalar kernels) is bitwise identical to it,
and every faster path is gated against it (section 9).

## 5. Memory management

**Accounting.** Every heap allocation goes through `memory_alloc(count, size, kind)` (zeroed, overflow-checked, tagged with a
`MemoryKind`), and every bound region is accounted with `memory_track`; the JSON report lists current and peak bytes per
kind. Only the coordinator thread allocates; workers never touch the accounting.

**Bound regions (`numa.c`).** A `NumaRegion` is one anonymous `mmap` that is bound to exactly one node with `mbind`
*before any page is touched*, so first touch cannot place a page elsewhere; a bind failure is fatal, never a silent
fallback. The team that will use the region writes it first (pages are created by the right socket's threads), weights are
then made read-only, and `region_verify` asks the kernel where every page lives (`move_pages` in query mode, full or
sampled). Under `LLAMA_PLACEMENT_STRICT` (default for `ddr`/`hbm`) a page on the wrong node fails the run. A registry
releases every region at exit, including on `fail()` paths. Off Linux the same API uses plain `mmap` (node -1).

**Weights.** `WeightStore` answers "where does the byte at file offset X live now": the mapping (`file`), or up to four
owned segments that keep each tensor's alignment modulo 64 (`ddr`, `hbm`; an untied input embedding stays in DDR to save HBM:
it is read one row per token). Several ranks always own their shards (`shards.c`): row shards of Wq/Wk/Wv/W1/W3 (each rank's
heads and hidden channels), column shards of Wo/W2 (packed to a dense stride through bounded scratch), copies of the norm
weights, and the vocabulary rows of the classifier (which also serve the embedding lookup when tied; the last rank takes the
remainder).

**Run state and KV cache.** In `file` mode activations and caches are heap allocations. In an owned mode `RunMemory`
sizes all activation buffers in a first pass, carves them from one `ROLE_WORK` region, and gives each KV cache its own
region; the socket's team writes the caches once at load (`setup_socket`), so every page exists before the first prompt
and the prefill's K/V store does not fault pages in. Several ranks keep everything per rank: its share of the KV
heads (whole heads: n_kv_heads divides by the rank count), its activations, and its exchange buffers. A rank binds every
region to its own nodes: its socket's on a Quadrant node, its memory domain's HBM and DDR node on an SNC4 node, so no
weight, K/V or activation read of a rank leaves its tile except the exchange.

**HBM budget.** The budget is per rank, in all three construction paths (one rank, the two-socket `hbm` path, the planner
of `hbm-only`, `hybrid` and strict `ddr`). Before reserving anything, the `hbm` path checks that each rank's shards,
packed copies, KV caches, work and exchange regions fit its budget, and refuses with the rank, its node and the knob.
The default is 56 GiB when the rank's HBM node has a MemTotal of at least 60 GB (a Quadrant node: every Quadrant plan is
what it was), else 7/8 of the node's MemTotal; `LLAMA_HBM_BUDGET_GIB` sets it for every rank. A Llama 3 70B Q8 shard at
8 ranks does not fit beside its packed copies on the default path, which refuses and names `LLAMA_PLACEMENT=hybrid`
(packed copies on the rank's DDR node).

## 6. Maximizing HBM bandwidth (decode)

Single-stream decode reads every weight once per token, so tokens/s is HBM bandwidth divided by model bytes. The machine
ceilings ([hbm-roofline.md](research/hbm-roofline.md) §1): ~550-600 GB/s of local HBM read per socket with all 56 cores, ~1.1 TB/s
for both sockets reading their own HBM, and only 50-110 GB/s when a socket reads the other socket's HBM. Every technique
below follows from those three numbers.

1. **Weights in local HBM.** Either stage the checkpoint in `/dev/shm` under `numactl --membind=<hbm node>` (`file`), or
   let the engine own and verify it (`LLAMA_PLACEMENT=hbm`). Owned HBM equals staged HBM within 2.4% (A6); DDR halves decode
   (8B FP32 8.4 against 16.1 tok/s).
2. **Use the whole socket, one thread per physical core.** HBM bandwidth scales nearly linearly to 56 cores (DDR saturates
   at 28). Teams pin one worker per allowed physical core and verify the affinity; the report records it.
3. **Never read across UPI: one socket per half of the model.** Adding the second socket's threads to one model is
   *slower* (8.2 tok/s against 14.9 on one socket for 8B FP32) because half the reads go remote. Tensor parallelism gives
   each socket its own shards in its own HBM, so both sockets stream locally and the only cross-socket traffic is two
   `dim`-sized partial sums per layer (each socket reads 32 KiB from its peer per layer and token for 8B). Result: 8B FP32 30.6 tok/s against 16.4
   (1.87x), about 980 GB/s of weights, 82% of the 2 x 600 GB/s stream ceiling ([tensor-parallel.md](results/tensor-parallel.md)).
   On an SNC4 node the unit of locality is the tile, not the socket: the same rule makes a rank a memory domain (14
   cores, its own HBM node), so that no read leaves its tile. Nothing has been measured there: the SNC4 bandwidth
   figures of the design are literature values ([snc4-design.md](research/snc4-design.md) section 1).
4. **GEMV kernels shaped for streaming.** Each worker takes one contiguous row range so the hardware prefetcher sees long
   sequential streams; four rows share every load of `x` and run independent FMA chains (`dots_f32_avx512`). Q8 kernels,
   which do more work per byte, add software prefetch at a measured distance (`q8_ahead`). QKV and W1/W3 run as one fused
   job, so `x` is read once and there is one dispatch instead of three.
5. **Absorb stragglers on big matrices.** For FP32 jobs of at least 96 MiB (the hybrid split) each member
   first streams a contiguous three quarters share and then claims small chunks of the rest, so a member slowed by a busy
   memory channel does not hold the whole team (+14% on 8B FP32 two sockets). Smaller jobs and Q8 stay static, where
   claiming measured 4-25% slower.
6. **Make synchronization nearly free.** A decode token runs several team jobs per layer (QKV, attention, Wo, W1/W3,
   W2: about 160 per 8B token), so dispatch and join costs multiply. Teams dispatch through a fan-out tree of group heads (`LLAMA_TEAM_FANOUT`, default 8), join through one flag
   line per member, and the two-socket Wo/W2 projection is fused with its reduction: every member flags its finished rows and
   adds its share of both sockets' partials as soon as those rows are ready, with no barrier. Together these took 8B Q8 two
   sockets from 87.3 to 95.5 tok/s; the reduce and wait time left is at most 0.022 ms per token
   ([tensor-parallel.md](results/tensor-parallel.md)).
7. **Pin each rank's leader to its own cores.** The thread that calls `team_run` is worker 0; `team_adopt_leader` pins
   the coordinator of every rank but the first to its team's first CPU (socket 1's on a Quadrant node). Before this fix both leaders shared one CPU and two sockets were slower than one.
8. **Give long-context attention contiguous K/V streams.** At long contexts the K/V cache, not the weights, dominates
   the bytes a decode token reads. In the head-major cache each KV head's positions are one contiguous run of
   `position x head_dim` floats, so a split-K chunk streams a dense range instead of one `head_dim` slice (256 or 512 bytes) per position
   strided by the whole row of KV heads. Same bytes and same cache size, bitwise equal results; 1.49-2.86x in the
   attention microbenchmark at 8192 and 32768 tokens. For 1B decode at 32768 on one socket, `(head, group)` reaches 1.34x
   (FP32) and 1.65x (W8A8) of `(rows, split)`; head alone with the default `split` gives 1.19x and 1.36x
   ([decode-attention.md](results/decode-attention.md) §8, §9).

The packed4 layout (four rows interleaved into one stream) reached 612 GB/s in a microbenchmark but only +3.2% end to end at
context 512 for 14 GB more HBM per socket; it was removed.

## 7. Batched prefill and AMX

Prefill processes M prompt tokens per weight pass, which turns each GEMV into a GEMM and moves prefill from
bandwidth-bound to compute-bound. The precision ladder (user decision: each rung explicit and gated):

| Rung | Kernel | Selected by |
| --- | --- | --- |
| AVX-512 FP32 GEMM | `k_gemm_f32`: register-blocked microkernel, K blocks of 1024 | `LLAMA_PREFILL_BATCH>1` on AVX-512 (`LLAMA_PREFILL_GEMM=auto`) |
| AMX-BF16 | `k_gemm_bf16`: activations converted to BF16 (round to nearest even) into an aligned panel; weights pre-packed in VNNI pairs; FP32 sums | `LLAMA_PRECISION=bf16 LLAMA_KERNELS=amx` (`run`) |
| AVX-512 VNNI Q8 | `k_gemm_q8` tiled VNNI, per-group int32 dots scaled into FP32 | `runq`, W8A8, `gs % 64 == 0` |
| AMX-INT8 | `k_gemm_q8` on weights packed in VNNI quads: exact int32 group dots on tiles, same Q8_0 semantics; at `gs = 32` (the Q8_0 GGUF block) half-shape tiles (K-steps of 32 bytes, [gs32-amx.md](results/gs32-amx.md)) | `runq`, W8A8, `LLAMA_KERNELS=amx`, `gs % 64 == 0` or `gs = 32` |

AMX specifics (`gemm.c`): the tile-data permission is requested once with `arch_prctl(ARCH_REQ_XCOMP_PERM)` before any
worker can execute a tile instruction; each thread configures its tiles (16 rows x 64 bytes) and releases them on exit.
Weights are zero-padded to 16-row tiles and K to 32 (BF16) or 64 (INT8). The microkernel computes up to 32 x 32 outputs from
2 x 2 tiles. Packing runs on the worker team at load, into a bound region on the weights' node, and is counted in the HBM
budget; decode keeps reading the original FP32 or int8 weights. `LLAMA_KERNELS=amx` on an FP32 checkpoint without
`LLAMA_PRECISION=bf16` is refused, so FP32 never changes precision silently. The AMX code is compiled only on x86-64 with a
compiler that has the AMX intrinsics (GCC 11 or later); `src/kernels/amx_emul.h` is a software tile model that runs the same code everywhere in tests.

Attention becomes the next cost at long prompts (41% of the 8B AMX forward at 2048 tokens, 74% at 8192). The tiled kernel
(`LLAMA_ATTN=tiled`) computes 16 query vectors per task against transposed key blocks in registers and streams V once per
block, merging chunks with a stable log-sum-exp; it cut 8B 8192-token TTFT from 25.1 s to 16.2 s on AMX-BF16.

Measured 8B prefill at a 2048-token prompt (time to first token): FP32 per token 121 s, AVX-512 GEMM 10.5 s, AMX-BF16 2.9 s on
one socket and 1.6 s on two; Q8 per token 41 s, AMX-INT8 2.8 s and 1.6 s ([numa-tp-prefill.md](results/numa-tp-prefill.md)).

### 7.1 The batched forward C API

`engine_forward_batch(model, tokens, count, pos0, want)` (`src/core/runtime.h`) appends `count` tokens at positions
`pos0..pos0+count-1`. The caller must have populated the preceding KV prefix. All input tokens and the complete range are
validated before any KV write; `count` may not exceed the model's maximum batch (`LLAMA_PREFILL_BATCH`, capped at the
allocated context).

| Request | Return |
| --- | --- |
| `LOGITS_NONE` | `NULL`; only activations and KV are updated |
| `LOGITS_LAST` | One vocabulary-sized vector for the final row |
| `LOGITS_ALL` | `count × vocab_size` floats in row order |

Output storage is model-owned and must not be retained across another forward call. `LOGITS_ALL` can be requested
irrespective of the environment setting. Activations and RoPE tables are allocated for M rows, while KV does not grow with
M. All allocations use the tracked allocator and are released by `engine_free`. Planned placement admits the storage of
every row's logits only with `LLAMA_PREFILL_LOGITS=all` ([configuration.md, Planned placement](configuration.md#planned-placement)).

## 8. Threads and scheduling

Kernels never create threads. A kernel describes its work as row ranges or segments and calls `parallel_rows` /
`kernels_parallel_segments`, which run it either on the calling thread's worker team (`kernels_set_team`,
`kernels_set_thread_team`) or, without a team (the unit tests), serially on the calling thread.

A team (`workers.c`) is a set of persistent threads created at load; the caller of `team_run` is worker 0 and does its own
share. Workers wait on a generation counter (spin for a bounded time, then `sched_yield`), run the job, and set their done
flag. With N ranks there are N teams (at most 16; `LLAMA_SOCKETS=2` on a Quadrant node is N = 2); the main thread drives team 0 and
N - 1 coordinator threads drive the others, each pinned to its team's first CPU. The coordinators run the same forward
function on their own shards (`run_all` broadcasts the command) and meet only in the exchange. A team of more than nine
members uses relay groups of the dispatch tree (`LLAMA_TEAM_FANOUT`, default 8): a 14-member team, the SNC4 rank, has one.

**The exchange** combines the N ranks' partial Wo/W2 outputs; every rank adds all N partials to its own residual in one
fixed operand order, so every residual copy stays bitwise identical (`LLAMA_TP_CHECK=1` verifies this for every rank
against rank 0 after every layer). Ranks are numbered socket-major and form groups of D, the ranks of one socket (D = 1
where a rank is a socket). With `s_k = ((p_k0 + p_k1) + p_k2) + p_k3` for the group k, `residual += s_0 + s_1`; for two
ranks this is `residual += p_0 + p_1`, bit for bit what two sockets did, whether the ranks are two sockets or two domains
of one socket. Partials are double-buffered by generation, so a rank can write the next partial while the others still
read the previous one. The forms of the exchange, all in that order:

| Form | Used for | Reads |
| --- | --- | --- |
| Per-row flags | decode (section 6, item 6) | every rank's partial rows, as soon as their flags are set |
| Barrier | batched prefill with `LLAMA_TP_BATCH_REDUCE=barrier`; also what `interleaved` does for FP32 and BF16 checkpoints and row-split Wo/W2 shards | every rank's whole partial, after the projection |
| Block flags (interleaved) | batched prefill, `interleaved`, overlapped with the projection | every rank's stored blocks |
| Two-level | batched prefill (every checkpoint format) and decode above two ranks with several per socket (the default there); prefill after the projection, decode inside the projection's team job | a slice of the group's partials, then one slice sum per other group |

The three flat forms read N - 1 whole partials per rank, 4 of them across UPI at 8 ranks on two sockets; the design
computes 512 KiB per decode reduction and 512 MiB per 1024-row microbatch and reduction, 16 times the two-socket
volume ([snc4-design.md](research/snc4-design.md) section 4.4). The two-level form moves the two-socket volume across UPI
(computed there: 32 KiB and 32 MiB): the ranks of a socket reduce-scatter (rank j of the group adds slice j of the group's
partials, left to right, into its own partial), each rank then adds the slice sums of the same slice of the other
groups into its residual slice (the only cross-socket read, once per element), and the group all-gathers the
residual slices. It adds after the projection rather than during it, and the group leader returns only once its group has
copied its residual slice, so the caller may write the residual again. Decode uses the flat flag form on two ranks or
one rank per socket; above two ranks with several per socket (`LLAMA_TP_DECODE_REDUCE` unset or `two-level`) it runs the
same three steps per decode step, each member of a rank on its own part of
the slice (boundaries rounded to 16 floats), with per-member counters in place of team barriers. On node E it is the
faster prefill form at 4 and 8 ranks and gains 7.2% in 8B decode at 8 ranks
([snc4-follow-ups.md](results/snc4-follow-ups.md)).

**The sequence-parallel residual** (`LLAMA_TP_RESIDUAL=split`, two-rank batched W8A8 with the interleaved reduction, refused with more ranks; the
default `full` is the form above) keeps each residual row on one socket: socket 0 the rows before the multiple of 32 nearest
M / 2, socket 1 the rest. Each socket embeds, normalizes and quantizes only its rows, and the same team job writes their
int8 values and scales into the other socket's buffers too (an all-gather by push, non-temporal stores on x86-64, ordered
by generation counters), so QKV and W1/W3 see the full input on both sockets.
Wo and W2 still produce full partials; each socket adds only the blocks of its own rows (a reduce-scatter). At the end the
owners of the rows the classifier needs write them into the other socket's residual. Each row gets the same arithmetic as
with the full residual, so the logits are bitwise equal; `LLAMA_TP_CHECK=1` then compares the gathered W1/W3 inputs of the
two sockets.

`fail()` sets a process-wide abort flag before exiting, which releases every spin-wait of the teams and the exchange, so a
failure on one thread cannot hang the others.

## 9. Correctness gates and tests

Every faster path is compared with a slower reference, and the gate depends on what may legitimately change:

| Comparison | Gate |
| --- | --- |
| Placement-only changes, batched reference path, packing, row-parallel norm/RoPE, scheduling variants | bitwise |
| SIMD kernels against double-precision references | `2e-5 * sum|w*x| + 1e-6` per output |
| FP32 GEMM, two sockets against one, against Hugging Face FP32 | max abs logit difference 1e-3, argmax 100% |
| BF16 against FP32 per token | max 2.0, rms 0.05, argmax 0.97 |
| W8A8 against W8A8 (any change of FP32 order requantizes) | statistical: rms 0.2, argmax 0.9, max 16 |

The test tiers (`ctest --preset quick`, `full`, `hw`, `reference`), what each runs, the sanitizer builds and the reference
and probe comparisons are in [building-and-testing.md](building-and-testing.md). The Python suites run the real
executables on synthetic checkpoints (`tests/support/fixtures.py`) with virtual topologies (`LLAMA_TOPOLOGY=virtual:2xT`)
and fake sysfs trees, so the two-socket and placement logic is exercised on any machine.

## 10. Kernels

The numerical hot paths of both executables live in [src/kernels/kernels_simd.c](../src/kernels/kernels_simd.c) (ISA
selection, norm, RoPE), [src/kernels/gemv.c](../src/kernels/gemv.c) (GEMV, Q8 matmul, quantization),
[src/kernels/attention.c](../src/kernels/attention.c) (attention, K/V layout) and [src/kernels/gemm.c](../src/kernels/gemm.c)
(the batched GEMMs of section 7), declared in [src/kernels/kernels.h](../src/kernels/kernels.h) and
[src/kernels/gemm.h](../src/kernels/gemm.h); test-only hooks are in [src/kernels/testing.h](../src/kernels/testing.h). The
engine (`src/model/engine.c`) and its shard engine `src/model/tp.c` only lay out weights, caches and the order of
operations. The roofline behind each kernel is in [hbm-roofline.md](research/hbm-roofline.md); the measurements of the
first AVX-512 kernels, the Q8_0 tuning and the decode profile are in [simd-kernels.md](results/simd-kernels.md).

### 10.1 Instruction set selection

`kernels_init()` runs once at model load and selects:

- `avx512`: AVX-512 F/BW/DQ/VL + VNNI + FMA, when CPU and OS support it (Xeon Max 9480 / Sapphire Rapids and later).
- `scalar`: the original loops with their original operation order.
- `amx`: AVX-512 for everything but the batched prefill GEMMs, which run on AMX tiles (section 7).

`LLAMA_KERNELS=auto|scalar|avx512|amx` overrides the choice ([configuration.md, Kernels and precision](configuration.md#kernels-and-precision)).
Requesting `avx512` or `amx` on a CPU without it fails rather than falling back silently. Reports record the active set as
`build.kernels` and the prefill kernel as `runtime.kernels_prefill`. No compiler flag is required: AVX-512 functions use
`target` attributes and are dispatched at run time, so the default binary is portable (`TINYLLAMA_NATIVE` only adds
`-march=native`). The parallel drivers are plain C and call one ISA-specific function per row block.

SIMD reductions change FP32 summation order. Agreement with the scalar reference is therefore within tolerance, not
bitwise. The exceptions are RoPE and activation quantization, which are bitwise identical by construction.

### 10.2 Decode kernels

| Kernel | Scalar path | AVX-512 path |
| --- | --- | --- |
| FP32 GEMV `k_matmul*` | original row loop | 4 rows per pass sharing each `x` load, 8 independent zmm FMA chains, masked tails |
| Fused GEMV variants | – | `_qkv` (Wq/Wk/Wv in one region), `_swiglu` (W1 and W3 with the SiLU gate as epilogue), `_add` (Wo/W2 accumulate into the residual) |
| Q8_0 W8A8 `k_matmul_q8*` | original grouped int32 loop | VNNI `vpdpbusd` on \|x\| and sign-adjusted w; per-group FP32 scaling in register accumulators (group size a multiple of 64, or 32 with the pair kernel of [gs32-amx.md](results/gs32-amx.md)); software prefetch of weights |
| Q8_0 W8A32 | grouped FP32 loop | int8 widened in registers, two FMA chains per row against FP32 activations (group size multiple of 16); prefetch for short rows only |
| Quantization `k_quantize` | original | vector max/divide/clamp; `roundf` reproduced exactly (bitwise equal) |
| RMSNorm `k_rmsnorm` | `rmsnorm_eps` | 4 accumulators, masked tail |
| RoPE `k_rope_table` + `k_rope_apply` | table, original arithmetic | pair swap with `vpermilps`, no FMA (bitwise equal) |
| Attention `k_attention` | original per-head loop | GQA group per task; positions split into 32–256-position chunks merged with a stable softmax; vectorized `exp` |

Work distribution: each GEMV gives every team member one contiguous row range (section 6, items 4 and 5), so each member
streams weight rows sequentially and the hardware prefetchers stay effective. QKV and W1/W3 run as one fused team job
each.

RoPE frequencies and `cosf`/`sinf` are computed once per position, not once per layer and head. For 8B, that replaces
65,536 `powf`+`cosf`+`sinf` evaluations per token with 64.

Attention runs one task per (KV head, position chunk), so the 3–4 query heads of a group read K/V once, from L2. The
number of tasks scales with the thread count instead of stopping at the head count.

### 10.3 W8A32

`LLAMA_Q8_ACTIVATIONS=fp32` makes `runq` multiply dequantized weights by FP32 activations instead of quantizing
activations per matmul. The weight bytes streamed per token are the same; activation quantization error disappears. The
report's `model.precision` becomes `int8_q8_0_w8a32`. The default remains the repository's W8A8 Q8_0 rule. W8A32 never
uses the batched GEMM: its prefill runs per token.

### 10.4 Kernel tests

`tests/unit/kernels.c` (`test-kernels`, and `test-kernels-emul` on the emulated AVX-512 and AMX) checks every available
instruction set against double-precision references:

- matmul variants, Q8 (both modes, group sizes 4–128, ties for `roundf`, an all-zero group), RMSNorm (including in
  place), RoPE (both scaling types), attention up to 4,096 positions, GQA ratios 1–4 and head sizes 2–128
- bitwise equality of RoPE and quantization between `scalar` and `avx512`

## 11. Model formats

### 11.1 Architecture and limits

The FP32 and the repository's Q8_0 engines share validated metadata, RMSNorm epsilon and the RoPE implementation. Adjacent
Q/K rotary pairs, causal attention, GQA, SwiGLU and the matrix operation order of llama2.c are preserved. Hugging Face Q/K
projection rows are unpermuted separately using query and KV head counts. Tied embeddings are stored once; independent
classifiers remain separate.

Code paths supporting an architecture are distinct from validation of an actual released checkpoint (the checkpoints run
so far are in the [README](../README.md#supported-models)). No vision, bias-bearing, partially rotary,
independent-head-dimension, externally quantized or tool-calling architecture is certified. Unknown RoPE types and
incompatible shapes fail.

The runtime requires `hidden_size = num_attention_heads * head_dim`, an even head dimension, and a query head count
divisible by the KV head count. Every extent is checked before weight views or activation allocation. The INT8 group size
must divide both matrix input dimensions and keep scales aligned; this is the repository's weights-and-activations Q8_0
implementation, not GGUF, GPTQ, AWQ or another framework's INT8 format.

`--context-length N` controls KV capacity independently of the supported model context. The default capacity is
min(model context, 4096); larger capacities must be requested explicitly and cannot exceed the metadata. The context does
not change RoPE parameters.

### 11.2 RoPE

For pair dimension j and head size H, f = theta^(-j/H), wavelength w = 2*pi/f. Default scaling keeps f. Llama3 scaling uses
the checkpoint's factor F, low/high factors L/U and original context C:

- w < C/U: f is unchanged.
- w > C/L: f becomes f/F.
- Otherwise, s = (C/w - L)/(U-L), and f becomes (1-s)*f/F + s*f.

The same angle position*f rotates Q and K. The scaling factor is read from metadata; it is not assumed to be 8 for every
model. No dynamic context-dependent scaling or change to theta substitutes for this algorithm. Reference implementation:
[Transformers v4.57.1 RoPE utilities](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/modeling_rope_utils.py).

### 11.3 Checkpoint v3 (little endian)

The header is exactly 256 bytes. Integer/float fields are 32 bits unless noted; no C structure is dumped to disk. Payload
size must match exactly, unlike legacy files, which tolerate trailing bytes with a warning.

| Byte offset | Field |
| --- | --- |
| 0, 4 | magic 0x616b3432, version 3 |
| 8..32 | dim, FFN dim, layers, query heads, KV heads, vocabulary, max context |
| 36, 40, 44 | precision (0 FP32 / 1 Q8_0), shared classifier (0/1), group size (0 for FP32) |
| 48, 52, 56 | RMSNorm epsilon, theta, RoPE type (0 default / 1 llama3) |
| 60, 64, 68, 72 | factor, low factor, high factor, original context |
| 76, 80 | max context repeated for consistency, head dimension |
| 84, 88, 92, 96 | BOS, EOS, EOT, EOM IDs; optional EOT/EOM use -1 |
| 100..227 | NUL-terminated model identifier, at most 127 UTF-8 bytes |
| 228..255 | reserved zeros, rejected if nonzero |

The FP32 payload follows v0 ordering: embedding; all attention norms; all Wq, Wk, Wv, Wo by tensor kind/layer; all FFN
norms; all W1, W2, W3; final norm; optional classifier. The obsolete legacy frequency tables are omitted.

The Q8_0 payload follows v2 ordering: attention norms, FFN norms, final norm in FP32; then embedding, Wq/Wk/Wv/Wo/W1/W2/W3
by kind/layer, optional classifier. Each matrix stores flat int8 bytes followed by FP32 per-group scales, without padding.
Zero groups use zero scales/values. Activations are quantized during inference. `tools/export.py --int8` writes groups of
64.

Version 4 is the v3 header for per-channel INT8 weights (precision 1, group size 0: one scale per output row), written by
`tools/export.py --int8 --per-channel` or imported from a compressed-tensors W8A8 snapshot (`--hf-w8a8`); it runs only on
`runq`. Legacy v0 FP32 and v2 Q8_0 files still load, with their historical theta, epsilon and special IDs.

The format checks shape, header semantics, precision and total extent. It does not contain a payload checksum; arbitrary
finite weight bit flips cannot be recognized solely from shape checks. Preserve hashes/manifests with artifacts and never
change files while mapped.

### 11.4 Tokenizer and chat

Versioned tokenizers use the exact Llama 3 regex and smallest-rank adjacent byte pair merging, with leftmost tie breaking
and no cross-piece merges. The regex pre-tokenizer needs PCRE2 (`TINYLLAMA_PCRE2`, on by default); a build without it
rejects versioned tokenizers. Binary lengths support every byte, including zero. Decoded pieces are written with their
lengths, preserving UTF-8 split across tokens. Prompt inputs must be valid UTF-8 without NUL. Literal special-token
spellings in user text are ordinary bytes; only the chat formatter inserts special IDs.

The Hugging Face tokenizer.json conversion (`tools/tokenizer.py`) reverses the ByteLevel alphabet and reads special IDs
from added_tokens. Unsupported normalizers/pretokenizers and chat templates fail. A v3 model requires a matching versioned
tokenizer; a legacy vocabulary with the same size cannot silently substitute for it.

Tokenizer header: magic 0x336b6f74, version, vocabulary count, base rank count, max token byte length, BOS, EOS, EOT, EOM,
start-header, end-header, and prefix length (12 little-endian 32-bit words). Version 2 adds the prefix UTF-8 bytes
immediately after the header; version 1 is accepted with zero prefix length. Then each token in ID order stores an FP32
rank equal to its ID, a uint32 byte length and the raw bytes. Base IDs are contiguous. Duplicate pieces or missing byte
ranks fail. The unversioned tokenizer reader is retained only for old checkpoints.

`--chat-template` provides one noninteractive instruct request, including in benchmark mode. `-m chat` supports
interactive turns. Role names and separators are encoded with the selected vocabulary; special IDs come from its header.
The converter renders the official Hugging Face template for a basic system/user exchange and stores its system prefix, so
Llama 3.1/3.2 knowledge/date headers match that snapshot. For reproducibility, the exported date defaults to
`26 Jul 2024`; `tools/tokenizer.py --chat-date` changes it, and the same date goes to `tools/validate.py --chat-date`. This
is prompt data, not the runtime wall clock.

Content is stripped according to Python's Unicode whitespace set. Empty system messages are omitted unless the exported
template supplies a prefix. EOS/EOT/EOM terminate a response; interactive chat caches EOT before the next turn and exits on
other stop markers. Tool execution and advanced chat schemas are excluded. Meta's
[tokenizer reference](https://github.com/meta-llama/llama-models/blob/main/models/llama3/tokenizer.py) provides the base
regex and message format; Hugging Face snapshot templates define the actual model-specific system prefix.
