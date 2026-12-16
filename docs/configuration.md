# Configuration reference

Command-line options select the request; environment variables select how the engine executes it. Most variables are
validated at load (a bad value fails with a message; `LLAMA_THP`, `LLAMA_VERIFY_SAMPLES` and `LLAMA_KV_VERIFY` accept any value), and every execution choice is recorded in the `--json` report. With
no variable set, the engine runs the default path of [architecture.md](architecture.md) §2; the defaults that depend on
the machine (sockets, placement, prefill batch, AMX) are resolved as in its §2.1.

## Command line (`run` and `runq`)

`run CHECKPOINT [options]` (FP32) or `runq CHECKPOINT [options]` (Q8_0); `-h` prints the list.

| Option | Meaning |
| --- | --- |
| `-z PATH` | tokenizer (`tokenizer.bin` by default; must match the model) |
| `-m generate\|chat`, `-i\|--prompt TEXT`, `--prompt-file PATH`, `-y TEXT`, `--chat-template` | mode and prompt |
| `-t FLOAT`, `-p FLOAT`, `-s\|--seed INT` | temperature (default 1; 0 = greedy), top-p (default 0.9; 0 or 1 disables), seed |
| `--context-length INT` | KV-cache capacity (default min(model context, 4096)) |
| `-n INT`, `--generation-length INT` | caps on forward passes and generated tokens |
| `--benchmark`, `--no-text`, `--json PATH` | non-interactive run, silent output, performance report |
| `--warm-context INT` | fill INT positions untimed before the prompt (measure decode at a long context) |
| `--plan-only` | validate and print the placement plan without loading weights ([planned placement](#planned-placement)) |
| `--log-level LEVEL` | `error`, `warn`, `info` (default), `debug`, `trace` |

`-n` is a maximum number of **forward passes including prompt processing**, not an output length; 0 selects the
checkpoint context length. A short `-n` may process only part of the prompt and produce no output. `--generation-length`
caps non-stop output tokens separately; 0 tokenizes but executes no forward passes. Context and `-n` still take priority.
The final prompt position can emit one output token even at the context limit.

`--benchmark` is non-interactive, defaults to the prompt `Once upon a time`, seed 1 and 128 output tokens (unless an
explicit `-n` or generation length overrides that default). It preserves EOS/EOT stopping and never pads a completed
response. Temperature 0 gives greedy decoding. Nonzero temperatures are reproducible with the same
seed/build/environment; cross-platform bitwise equality is not promised. Seed 0 maps to state 1 because xorshift cannot
use an all-zero state.

`--prompt-file` reads a whole file, including newlines; it cannot be combined with `-i`/`--prompt`. Embedded NUL bytes are
rejected. `--no-text` suppresses stdout. Diagnostics and interactive labels go to stderr. Stdout contains the prompt echo
and generated text in generate mode, and the response text in chat. The prompt echo is excluded from generated token
counts.

`--warm-context N` (generate mode) forwards N untimed tokens before the prompt, so that the timed prefill and decode start
from a retained context of N positions: the prompt tokens repeated, in microbatches of `LLAMA_PREFILL_BATCH`, with no
logits. The warm-up is outside `prefill`, `time_to_first_token`, `total_inference` and the profile; the report records
`parameters.warm_context` and `timing_seconds.warm_context`, and `kv.after_prompt` counts the warm positions. N must be
smaller than the context (`-n`, `--context-length`).

Chat (`-m chat`) keeps the Llama 3 system/user/assistant token template and stops cleanly on EOF or `exit`. End-of-turn
markers are cached between turns. Counts and timings aggregate turns; interactive wait time is excluded from
`total_inference` but included in `end_to_end`. Use generate or benchmark mode for comparable latency experiments. The
template and tokenizer formats are in [architecture.md, 11.4 Tokenizer and chat](architecture.md#114-tokenizer-and-chat).

## Execution knobs

### Kernels and precision

| Variable | Values (default first) | Meaning |
| --- | --- | --- |
| `LLAMA_KERNELS` | `auto`, `scalar`, `avx512`, `amx` | instruction set; `auto` picks AVX-512 when available, and AMX for batched prefill where it can run: AMX-INT8 for `runq` W8A8, AMX-BF16 with `LLAMA_PRECISION=bf16` (never for plain FP32); `amx` keeps AVX-512 for everything but the prefill GEMMs |
| `LLAMA_PRECISION` (`run` only) | `fp32`, `bf16` | `bf16` runs batched prefill on BF16-packed weights, on AMX where it can run (needs a batch of 2 or more, the default on AVX-512); decode stays FP32 |
| `LLAMA_Q8_ACTIVATIONS` (`runq` only) | `int8`, `fp32` | W8A8 (Q8_0 rule) or W8A32; W8A32 never uses the batched GEMM |
| `LLAMA_SWIGLU_EXP` (`runq` only) | `vector`, `libm` | exponential of the batched W8A8 GEMM's SwiGLU epilogue: `vector` (default) is the AVX-512 polynomial of the attention kernels (about 2 ulp; not bitwise against the per-token GEMV, judged by the W8A8 gate); `libm` is `expf` per element, the previous default and the way back ([prefill-gap.md](results/prefill-gap.md)) |
| `LLAMA_Q8_GEMM` (`runq` only) | `skewed`, `chunk` | AMX-INT8 batched GEMM kernel: `skewed` (default) quantizes the activations straight into tile order, packs the weight scales transposed (6% more packed bytes), overlaps each group's FP32 rescale with the next tile instructions and issues each tile store after the next half-step's tile products. Bitwise equal to `chunk`, the previous kernel, kept as the way back (decision tables in [prefill-gap.md](results/prefill-gap.md) and [gs64-gemm.md](results/gs64-gemm.md)) |
| `LLAMA_Q8_KB_ORDER` (`runq` only) | `rows` | Order of the blocks of the tiled AMX-INT8 GEMM within each K-block: `rows`, the only order, runs each row block over all the worker's channel chunks of the piece, so its activation slice stays in L2 ([gs64-gemm.md](results/gs64-gemm.md)) |
| `LLAMA_Q8_ACC` (`runq` only) | `zeroed`, `fresh` | Accumulators of the tiled AMX-INT8 GEMM: `zeroed` (default) clears two 4 KiB FP32 accumulators per 32 x 32 block before its first K-block (the second is SwiGLU's gate, cleared for every kind); `fresh` clears nothing (the first group's fused multiply-add takes a +0 register where `zeroed` loads the +0 it stored) and keeps one accumulator per block, two only for SwiGLU. Bitwise equal, signed zeros included (an A/B knob until measured) |
| `LLAMA_Q8_PIECE` (`runq` only) | `64`, `fit` | Pieces of the K-blocked tiled AMX-INT8 GEMM (K > 2048), the blocks a worker carries across the K-blocks together: `64` (default) is 64 consecutive blocks of the worker's range; `fit` cuts the range into the fewest near-equal pieces whose working set per K-block (accumulators, the weight slices of the chunks a piece covers, one activation slice) fits `LLAMA_Q8_L2_KIB`, with cuts moved onto channel chunk boundaries where the budget allows (8B on one socket at M = 1024 and 1280 KiB with `LLAMA_Q8_ACC=fresh`: QKV, Wo and W2 one piece per worker, W1/W3 four of 64; with `zeroed` QKV takes two). The worker split, the block order within a K-block and each output's group order are unchanged: bitwise equal. On two sockets the Wo/W2 products with the interleaved reduction keep `64`, whose per-piece block flags feed the overlapped add (an A/B knob until measured) |
| `LLAMA_Q8_L2_KIB` (`runq` only) | `1280` | the per-core working-set budget of `LLAMA_Q8_PIECE=fit` in KiB, 64..65536 (of 2 MiB L2 on Sapphire Rapids); read and reported always, used only with `fit`. A large value raises each worker's accumulator buffer, which is held until the thread exits: up to 512 blocks x 8 KiB = 4 MiB per worker with `zeroed` or SwiGLU at the top of the range |
| `LLAMA_GEMV_STAGGER` (`runq` only) | `1` | the only setting (default since 25 November 2026): team member w of the Q8 decode GEMV starts its row share at block w (4 rows) and wraps, so simultaneous members stream addresses that differ by w blocks instead of by multiples of 2 MiB (stripe aliasing of 2 MiB pages, [gemv-stagger.md](results/gemv-stagger.md)). Same blocks, same outputs, same order inside each row: bitwise equal |
| `LLAMA_TP_BATCH_REDUCE` | unset, `interleaved`, `barrier`, `two-level` | multi-rank batched prefill. `interleaved` adds each stored 32-row block of the Wo and W2 partial sums into the residual while the projection still runs; `barrier` reduces after the whole projection, the previous form (and what `interleaved` does for FP32 and BF16 checkpoints and row-split Wo/W2 shards, which reduce after the projection in any case); both are flat: every rank reads every other rank's partial. `two-level` runs after the projection, not overlapped with the GEMM: the ranks of a socket first reduce-scatter their partials (each adds one slice of the group's partials), then each rank adds the slice sums of the other sockets into the residual, then the group all-gathers the residual slices; only the middle step crosses sockets. Unset: `two-level` when there are more than two ranks and several ranks per socket (the default SNC4 layout), else `interleaved` (every Quadrant and two-rank layout). An explicit `interleaved` or `barrier` stays flat at any rank count; an explicit `two-level` where there is no group to reduce first (two ranks, or one rank per socket) logs one INFO line and runs `interleaved`, which has the same arithmetic. Bitwise the same residual and logits in every form, whatever the rank count (the order is fixed, [architecture.md §8](architecture.md#8-threads-and-scheduling); [prefill-gap.md](results/prefill-gap.md) section 10 for the first two) |
| `LLAMA_TP_DECODE_REDUCE` | unset, `flat`, `two-level` | multi-rank decode (one token per step): how the Wo and W2 partial sums reach the residual inside the fused projection-and-reduction step. `flat` waits for every rank's partial rows by row flag and adds all of them; `two-level` applies the batched two-level form per step: the members of each rank sum their part of their group's partials, add the other groups' sums of the same part, then copy the parts the other ranks of their group finished, so only one sum per element crosses sockets. Unset: `two-level` when there are more than two ranks and several ranks per socket (the default SNC4 layout), else `flat` (every Quadrant and two-rank layout). An explicit `two-level` where there is no group to reduce first (two ranks, or one rank per socket) logs one INFO line and runs `flat`. Bitwise the same residual and logits in both forms. On node E: 8B decode at 8 domain ranks 7.2% faster, 70B `hybrid` 3.6%, parity at 4 ranks ([snc4-follow-ups.md](results/snc4-follow-ups.md#the-two-level-decode-reduction)) |
| `LLAMA_TP_RESIDUAL` | `full`, `split` | two-socket batched W8A8 prefill: `full` keeps every residual row on both sockets (each socket normalizes and quantizes all M rows, and adds both Wo/W2 partials into all of them); `split` is the sequence-parallel residual: socket 0 owns the rows before the multiple of 32 nearest M / 2, socket 1 the rest, each embeds, normalizes and quantizes only its own rows and, in the same pass, writes their int8 values and scales into the other socket's buffers too (an all-gather by push, with non-temporal stores on x86-64), so both sockets have the full input of QKV and W1/W3, and adds only its own rows of the Wo and W2 partials (a reduce-scatter); the owners of the rows the classifier needs write them into the other socket's residual at the end. Bitwise the same logits in both modes. `split` needs `LLAMA_TP_BATCH_REDUCE=interleaved`; with `barrier`, row-split Wo/W2 shards (`LLAMA_HYBRID_SPLIT=rows`), FP32 or BF16 checkpoints or one socket the full residual runs (logged at load). Decode, the K/V caches and attention are unchanged. `split` is a two-rank protocol: with more than two ranks it is refused when the engine is created, before any shard is planned or any region reserved or loaded, in the default path and the planned one (`--plan-only` included): `LLAMA_TP_RESIDUAL=split runs on two ranks, this model runs on N: set LLAMA_TP_RESIDUAL=full`. The other cases above fall back to `full` with an INFO line. Default `full` |
| `LLAMA_ATTN` | `tiled`, `split`, `amx` | batched prefill attention; default `amx` for W8A8 (`runq`), `tiled` otherwise; `LLAMA_ATTN=tiled` is the way back for W8A8 (`tiled` falls back to `split` without AVX-512); `amx` is flash attention with AMX-BF16 tile products (Q, K, P, V in BF16, FP32 online softmax; not bitwise, judged by the W8A8 gate; falls back to `tiled` without AMX; each socket keeps a persistent BF16 copy of its K/V, packed once per position, in its work region: 2 x local KV heads x head_dim x 2 bytes per position and layer, half the FP32 cache (8B: 128 KiB per token on one socket, 64 KiB per token and socket on two); decode still reads the FP32 cache; [prefill-gap.md](results/prefill-gap.md)) |
| `LLAMA_ATTN_DECODE` | `split`, `group` | decode attention |
| `LLAMA_KV_LAYOUT` | `head`, `rows` | K/V cache layout: `head` is `[kv_head][position][head_dim]` per layer (default since E5.4), `rows` is `[position][kv_head][head_dim]`; results are bitwise equal, `head` is faster at long contexts |

### Prefill

| Variable | Values | Meaning |
| --- | --- | --- |
| `LLAMA_PREFILL_BATCH` | M | prompt tokens per forward pass (capped at the context). Default where the batched GEMM runs: 128 for FP32 on one socket, 64 on two, 1024 for W8A8 on AMX-INT8, 256 for the other W8A8 kernels and BF16; otherwise (scalar kernels, `LLAMA_PREFILL_GEMM=off`, W8A32) 1, token by token |
| `LLAMA_PREFILL_GEMM` | `auto`, `on`, `off` | batched GEMM (`auto`: on where AVX-512 or AMX runs) or the per-row reference |
| `LLAMA_PREFILL_LOGITS` | `last`, `all` | logits of the last prompt row only, or every row (diagnostic) |

Unset or empty values select the defaults; invalid nonempty values fail at model initialization. The batch also respects
the remaining prompt and the `-n` limit. A truncated prompt produces no sampled output. The prompt echo emits the same
bytes, but flushes after each microbatch. Decode and the chat EOT caching use single-token forward calls. Unused prompt
classifiers are skipped (`last`); `all` restores the per-row classifier of the per-token path for timing comparisons,
and the all-row logits are not emitted in the report.

With `LLAMA_SOCKETS=2` the FP32 engine runs each microbatch through the two-socket batched forward when the GEMM is on,
and so does the Q8 engine for W8A8 (W8A32 stays per token, as on one socket). `LLAMA_PRECISION=bf16` and AMX-INT8 also run
on two sockets: each socket packs its own shards (a `packed` region per socket in the report).

### Threads, sockets and placement

| Variable | Values | Meaning |
| --- | --- | --- |
| `LLAMA_BACKEND` | `teams` | the only backend: persistent pinned worker teams. Any other value is an error; the OpenMP backend (`omp`) was removed ([audit](history/audit-2026-11.md) F2) |
| `LLAMA_THREADS` | N | team size, one team per rank (default: every allowed CPU for one team; each rank's allowed physical cores otherwise: a socket's with two ranks on a Quadrant node, a domain's with a rank per memory domain) |
| `LLAMA_TOPOLOGY` | `auto`, `virtual:SxT`, `virtual:PxDxT`, `explicit:C0/H0/D0,...` | socket/NUMA map: discovered; fake unpinned sockets (tests): `virtual:SxT` is S sockets of T threads, `virtual:PxDxT` P sockets of D memory domains (1, 2 or 4) of T threads each, and `virtual:SxT` is `virtual:Sx1xT`; or explicit package/HBM/DDR nodes, one triple per memory domain: two on a Quadrant node (`explicit:0/2/0,1/3/1`), eight on an SNC4 node (`explicit:0/8/0,0/9/1,0/10/2,0/11/3,1/12/4,1/13/5,1/14/6,1/15/7`). The map is checked against the machine: every triple names a CPU-bearing DDR node of its package and a CPU-less HBM node, no node appears twice (two triples sharing a node are refused), and each domain's DDR node is nearer in the SLIT matrix to its own HBM node than to any other domain's. See [ranks and memory domains](#ranks-and-memory-domains) |
| `LLAMA_SOCKETS` | `2` on a dual-socket HBM node, else `1` | sockets used: tensor parallelism over two sockets. Unset, 2 is chosen only on a discovered topology whose two sockets each have an allowed HBM node for every rank the default layout would use, with auto topology and `LLAMA_PLACEMENT` unset or `hbm`. It still means sockets: the number of ranks is `LLAMA_SOCKETS` times the domains per socket |
| `LLAMA_TP_UNIT` | `domain`, `socket` | what a tensor-parallel rank is: a memory domain (one CPU-bearing NUMA node with its DDR and its nearest HBM node) or a whole socket. On a Quadrant node the two are the same and the knob changes nothing. See [ranks and memory domains](#ranks-and-memory-domains) |
| `LLAMA_DOMAINS_PER_SOCKET` | `1`, `2`, `4` | memory domains used per socket with `LLAMA_TP_UNIT=domain`: the first N allowed domains of each socket in node order, for scaling studies. Unset: every allowed domain of each socket when two sockets are used (the counts must be equal), 1 with one socket. Refused when a used socket has fewer allowed domains, and with `LLAMA_TP_UNIT=socket` when above 1 |
| `LLAMA_TEAM_FANOUT` | `8`, `0`, N <= 64 | group size of the dispatch tree (0 = flat) |
| `LLAMA_PLACEMENT` | `file` (one socket), `hbm` (two sockets on an HBM node) | `file\|hbm\|ddr\|hbm-only\|hybrid`. See [planned placement](#planned-placement) for strict and mixed configurations. |
| `LLAMA_PLACEMENT_STRICT` | `1` for explicit tier placement, else `0` | require page-placement verification. `hbm-only` and `hybrid` require strict placement. |
| `LLAMA_HBM_BUDGET_GIB` | unset: 56, or 7/8 of a small node | HBM budget of each rank, checked before reserving. Unset, a rank whose HBM node has a MemTotal of at least 60 GB (a Quadrant HBM node, 64 GB) gets 56 GiB, as before; a rank on a smaller node gets 7/8 of its node's MemTotal (14 GiB of a 16 GiB node, to be confirmed on the node, [snc4-design.md](research/snc4-design.md) section 9). A set value applies to every rank and replaces both rules |
| `LLAMA_THP` | unset (`auto`), `off`, `on`, `never` | transparent huge pages for owned regions: `on` asks for them (`MADV_HUGEPAGE`, regions aligned to 2 MiB); `off` leaves the system's choice (a node with THP `[always]` backs the weights with 2 MiB pages anyway: `thp_bytes` in the report); `never` forces 4 KiB pages (`MADV_NOHUGEPAGE`; [gemv-stagger.md](results/gemv-stagger.md)). Unset (`auto`, the default): 4 KiB pages for a region interleaved over several nodes, which only a socket rank on a Flat/SNC4 node has, and the system's choice for every other region; on node E such socket ranks decode 30-36% faster with 4 KiB pages, domain ranks are unchanged ([snc4-follow-ups.md](results/snc4-follow-ups.md#the-socket-rank-deficit-page-size)). `off` is the way back. Any other value reads as `off` |
| `LLAMA_VERIFY_SAMPLES` | `0` (every page) or N | pages sampled per region by the placement check |
| `LLAMA_KV_VERIFY` | `1`, `0` | verify KV-cache page placement in the report |

### Ranks and memory domains

A **memory domain** is one CPU-bearing NUMA node with this job's cores in it, its DDR (the node itself), its nearest HBM
node and its package. A Flat/Quadrant node has two domains, one per socket, and a domain is then the socket. A Flat/SNC4
node has eight, four per socket, each of 14 cores with its own HBM node. Discovery derives the pairing from the HMAT data
(or the explicit map), never from node numbers; packages with 1, 2 or 4 CPU-bearing nodes are supported, a package with
3, or two packages with different counts, is refused. Design: [snc4-design.md](research/snc4-design.md) section 4.

A **rank** of the shard engine is a domain (`LLAMA_TP_UNIT=domain`, the default) or a socket (`socket`). Ranks are numbered
socket-major, `rank = socket x D + domain of the socket`, with D the domains per socket in use; each rank has its own
worker team, K/V caches and exchange buffers, and binds its regions to its own domain's nodes. The ranks add the
partials of Wo and W2 in one fixed operand order, so every residual copy is bitwise the same
([architecture.md §8](architecture.md#8-threads-and-scheduling)). At most 16 ranks are supported. The model must divide
by the rank count (whole KV heads per rank, and the shard planner's other divisibility checks); 8 is the largest count the
Llama 3 models allow, one KV head per rank. When the ranks are memory domains and the model does not divide, the refusal
also names the `LLAMA_DOMAINS_PER_SOCKET` (1, 2 or 4, within the domains both sockets have) that gives a rank count it
divides by, if one does, and `LLAMA_TP_UNIT=socket`; otherwise it says that `LLAMA_SOCKETS=1` runs one rank. On a Quadrant
layout the refusal is the one it always was. AMX-INT8 prefill of a per-channel or gs 32 checkpoint also needs dim and
hidden_dim to be multiples of 64 x max(ranks, 2), whole 64-byte k-steps per rank (128 on two ranks, as before); above two
ranks, a checkpoint that does not meet it runs the prefill without AMX-INT8 and an INFO line names the widths and the
knobs that give fewer ranks.

| Choice | Flat/Quadrant | Flat/SNC4 |
| --- | --- | --- |
| Memory domains | 2, one per socket | 8, four per socket |
| Sockets (`LLAMA_SOCKETS` unset) | 2 when both sockets have an allowed HBM node | 2 when every allowed domain of both sockets has an allowed HBM node and the two sockets have equal counts; else 1 |
| Ranks (`LLAMA_TP_UNIT=domain`) | 2 | 8 (2 sockets x 4 domains); `LLAMA_DOMAINS_PER_SOCKET=1\|2` gives 2 or 4; `LLAMA_SOCKETS=1 LLAMA_DOMAINS_PER_SOCKET=4` gives 4 ranks on one socket |
| One socket (`LLAMA_SOCKETS=1`, `LLAMA_DOMAINS_PER_SOCKET` unset) | 1 rank over the process affinity, as before | 1 rank over the process affinity, weights from the file mapping (`file`); with `hbm`, `ddr` or a planned placement the rank is a whole socket and interleaves its regions over the socket's nodes of the tier, as a socket rank does (below); `LLAMA_DOMAINS_PER_SOCKET=1` makes it one domain of 14 cores |
| Placement (`LLAMA_PLACEMENT` unset) | `hbm` with two sockets, else `file` | `hbm` with two sockets, else `file` |
| Team size | 56 per rank | 14 per rank |
| HBM budget per rank | 56 GiB | 7/8 of the HBM node's MemTotal (to be confirmed on the node) |
| `LLAMA_TP_BATCH_REDUCE` (unset) | `interleaved` | `two-level` with more than two ranks |
| `LLAMA_TP_DECODE_REDUCE` (unset) | `flat` | `two-level` with more than two ranks |
| `LLAMA_THP` (unset) | the system's choice (no region spans several nodes) | socket ranks: 4 KiB pages (their regions interleave over the socket's nodes); domain ranks: the system's choice |
| `LLAMA_TP_RESIDUAL` | `full`; `split` allowed | `full`; `split` refused above two ranks |

The SNC4 column is what the code resolves on the modelled node (`tests/integration/test_numa.py`,
`tests/integration/test_tp.py`); node E's runs at these settings are in [snc4-quadrant.md](results/snc4-quadrant.md) and
[snc4-follow-ups.md](results/snc4-follow-ups.md).

`LLAMA_TP_UNIT=socket` is the control that keeps the Quadrant-style rank (a whole socket) on an SNC4 node. With `hbm`,
`ddr`, `hbm-only` or `hybrid` placement each of a socket rank's regions is interleaved (`MPOL_INTERLEAVE`) over the allowed
nodes of that tier of its socket's domains and verified page by page against that node set; the rank's HBM budget is the
sum of those nodes' budgets, and the per-rank records of the report carry `hbm_budget_bytes` and the node sets. On an SNC4
node the unit does not change the defaults: `LLAMA_SOCKETS` unset resolves to 1 and, with two sockets set, `LLAMA_PLACEMENT`
unset is `file`, so a run of two socket ranks sets both (the bring-up job does). On a Quadrant node the unit changes
nothing.

Per-rank budgets apply to all three construction paths (one rank, the default `hbm` path, the planned
`hbm-only`/`hybrid`/`ddr` placements). A refusal names the rank, its node and the knob: on the `hbm` path of a domain
rank it also names `LLAMA_PLACEMENT=hybrid`, which puts the packed copies (and, as needed, layers) on the rank's DDR node;
there is no automatic placement. 70B Q8 gs 64 at 8 ranks needs about 8.7 GiB of weights and as much of packed copies per
rank (computed from the 75 GB checkpoint and its AMX-INT8 packs, [snc4-design.md](research/snc4-design.md) section 4.6)
and is refused on the default path for that reason. The two-socket `hbm` path checks every rank's budget before it
reserves any region.

### Diagnostics and tuning

| Variable | Meaning |
| --- | --- |
| `LLAMA_PROFILE=1` | per-phase times (and per socket, with the exchange split) at log level `info` and in the report; with `LLAMA_TP_RESIDUAL=split` the per-socket line adds `gather` (the all-gather of the quantized rows, counted inside `quantize`: the norm and quantize job of the own rows, which also pushes them, plus the waits for the other socket) and `gather_wait` (those waits), and the `wo`/`w2` exchange components cover the socket's own rows |
| `LLAMA_TP_CHECK=1` | compare both sockets' residual copies after every layer (bitwise); with `LLAMA_TP_RESIDUAL=split` a batch compares the gathered W1/W3 inputs (int8 rows and scales) instead, since each residual row lives on one socket; that catches ordering errors in the gather but not arithmetic errors in the reduce-scatter (the split-against-full logits test is the guard for those) |
| `LLAMA_TOKENS_OUT=FILE` | write prompt and generated token ids as JSON (generate mode) |
| `LLAMA_BENCH_PREWARM_SECONDS=S` | `0` (off). Only with `--benchmark`; S from 0 through 3600. Before the timed work, runs untimed forward passes of the first min(prompt, 1,024) tokens from position 0 until S seconds of compute have passed, so the once-per-process kernel-mode stall of the node (6 to 14 s, early in compute; [hbm-ddr-70b.md, Fidelity correction](results/hbm-ddr-70b.md#fidelity-correction-26-november-2026)) does not land in the timed prefill or decode. The timed run is unchanged (same token trace; position, caches and metrics start as without it). A TTFT measured with it is a warm-process TTFT; a cold first request in a fresh process can include the stall. S = 30 is a margin over the longest stall seen. The report has `parameters.bench_prewarm_seconds` and `timing_seconds.bench_prewarm` |
| `LLAMA_SYNTHETIC_KV=1`, `LLAMA_SYNTHETIC_KV_PRIME=N` | only in a `-DTINYLLAMA_SYNTHETIC_KV=ON` build (the default build ignores them): fill the `--warm-context` prefix of every K/V cache with a fixed pattern instead of forwarding tokens, after N real primer positions (0 through the warm context). Needs `--benchmark`, a positive generation length and `LLAMA_KV_LAYOUT=head`; works with every placement and keeps the BF16 K/V copy of `LLAMA_ATTN=amx` consistent (repacked by the next batch). The report has `parameters.synthetic_kv`, the token trace `synthetic_kv`; `tools/compare_generation.py` refuses such traces. For decode measurements at depths a real warm-up cannot reach in a job. `LLAMA_SYNTHETIC_KV_MIN_SECONDS=S` (default 30, `0` off; the same builds only) keeps repeating the primer until S seconds of real compute have passed before the fill: a node-wide kernel-mode stall of about 1.5 s (8B) to 14 s (70B) starts about 8.6 s after the first forward pass, and a decode window that overlaps it loses up to 46% of its rate (job 5950121). The earlier "up to about 3% low" held only for windows that ended before the stall; short real runs can hit it too ([hbm-ddr-70b.md, Fidelity correction](results/hbm-ddr-70b.md#fidelity-correction-26-november-2026)). The report has `synthetic_primer_seconds` and `synthetic_slowest_decode_step_seconds` |
| `LLAMA_LOADER_CHUNK`, `LLAMA_LOADER_MAX_READ` | test-only: `pread` sizes of the owned loader, so the tests reach the multi-chunk and short-read paths on small fixtures |
| `LLAMA_SYSFS_ROOT`, `LLAMA_NUMA_FAULT` | test-only: fake sysfs tree, injected syscall errors |

### Retired

These selected experimental paths whose code was removed after measurement; setting any of them is an error, so an old
script cannot silently measure the default path under an old label. See [audit-2026-11.md](history/audit-2026-11.md).

| Variable | Why it was removed |
| --- | --- |
| `LLAMA_FP32_LAYOUT` | packed4 decode layout: +3.2% at context 512 only, for 14 GB more HBM per socket (B7, D2: not adopted) |
| `LLAMA_TP_FUSED`, `LLAMA_TP_REDUCE`, `LLAMA_TEAM_JOIN` | slower synchronization variants, superseded by the fused flag reduction and flag join (B7) |
| `LLAMA_TP_TRACE` | per-worker reduction trace of the finished B7 investigation |
| `LLAMA_BF16_DROP_FP32` | reserved for a BF16 decode that does not exist |
| `LLAMA_BACKEND` other than `teams` | the OpenMP backend; worker teams were faster or equal (F2) |
| `LLAMA_GEMV_SCHED` | finished sweep: FP32 GEMV is hybrid on jobs of 96 MiB or more and static below, Q8 is static (F5) |
| `LLAMA_ATTN_ROW_BLOCK`, `LLAMA_ATTN_TILED_QUERIES`, `LLAMA_ATTN_TILED_ORDER` | finished E0/E2 sweeps: 4 rows per split task, 16 query vectors per tiled task, plan order (F5) |
| `LLAMA_ATTN_WORKSPACE_MIB`, `LLAMA_GEMM_KC` | fixed at 32 MiB and the 1024 K block (F5) |
| `LLAMA_TOPOLOGY_ALLOW_FAR_HBM` | accepted an explicit map that points a socket at the other socket's HBM, for the A6 remote-HBM control only ([numa-placement.md, Validation record](results/numa-placement.md#validation-record)) |
| `LLAMA_TP_BATCH_REDUCE=wo` | the intermediate step that interleaved the Wo reduction only; `interleaved` does Wo and W2, `barrier` stays the way back ([prefill-gap.md](results/prefill-gap.md) section 10) |
| `LLAMA_GEMV_STAGGER=0` | the unstaggered Q8 decode GEMV: bitwise equal, and exposed to the HBM stripe aliasing of 2 MiB pages ([gemv-stagger.md](results/gemv-stagger.md)) |
| `LLAMA_Q8_KB_ORDER=chunks` | channel chunk outer order: bitwise equal to `rows`, which keeps the activation slice in L2 instead of re-reading it from LLC for every chunk ([gs64-gemm.md](results/gs64-gemm.md)) |
| `LLAMA_Q8_GEMM=pipelined` | the tiled kernel without the later tile store: bitwise equal to `skewed` and slower ([gs64-gemm.md](results/gs64-gemm.md)); `chunk` stays the way back |

## Planned placement

On Linux Flat nodes (Quadrant, or SNC4 with a rank per memory domain), `LLAMA_PLACEMENT=hbm-only|ddr|hybrid` uses the same owned loader and startup planner.
`hbm-only` binds all planned data to the rank's local HBM (its socket's on Quadrant, its domain's on SNC4), including an untied input embedding. Strict `ddr` binds the
same arenas to DDR. Use `LLAMA_SOCKETS=1|2` explicitly for controlled comparisons. The `file` and `hbm` presets
retain their legacy behavior. Setting `LLAMA_PLACEMENT_STRICT=0` on `ddr` selects the legacy fallback behavior.

`hybrid` keeps work, logits, exchange, and norms in HBM and defaults untied embeddings, loader scratch, and packed
prefill weights to DDR. The two layer controls accept `auto` or an exact count of initial layers in HBM:

- `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS`
- `LLAMA_HYBRID_KV_HBM_LAYERS`

`LLAMA_HYBRID_CLASSIFIER=auto|hbm|ddr` controls the original classifier and its tied embedding if applicable.
`LLAMA_HYBRID_PACKED=hbm|ddr` applies only with packed prefill. Auto commits exact layer counts first, then prioritizes
the classifier, original weights, and KV in that order. Each layer choice is symmetric across TP ranks.

`LLAMA_HYBRID_SPLIT=layers|rows` (default `layers`, today's serial layer split) chooses what `hybrid` splits. With `rows`
(Q8 checkpoints; [concurrent-tiers.md](results/concurrent-tiers.md)) every layer's weights are in HBM except the last rows of each
large matrix (Wq, Wk, Wv, Wo, W1, W3, W2), which sit in the socket's DDR arena, and the decode GEMV serves both tiers
at once inside one team job. Output is bitwise that of the unsplit weights.

- `LLAMA_HYBRID_DDR_FRACTION=auto|x`: the share of each matrix's per-socket output rows in DDR, `0 <= x <= 0.9` (rounded
  down to 32 rows per matrix). `auto` (default with `rows`) takes the smallest fraction at which HBM fits its budget, and
  0.2 (the measured balance of the P1 study) when everything fits anyway.
- `LLAMA_HYBRID_DDR_CORES=n`: the last `n` members of each socket's team serve the DDR rows (default 14 of 56, scaled to
  the team, at least 1; `1 <= n < threads`).
- With `rows`, `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS` is refused, the classifier defaults to HBM, and `auto` KV layers stay all
  in HBM when the fraction is `auto`. `rows` needs `LLAMA_PLACEMENT=hybrid` and a Q8 checkpoint; the two other knobs need
  `rows`. The plan and report carry `split`, `ddr_fraction`, `ddr_fraction_auto` and `ddr_cores`.

`LLAMA_HBM_BUDGET_GIB` is per rank and defaults as in [ranks and memory domains](#ranks-and-memory-domains); a plan also bounds each rank's budget by its node's MemTotal. `LLAMA_DDR_BUDGET_GIB` optionally lowers the DDR ceiling. Both
tiers account for rounded arena bytes and full configured KV capacity. Use `--plan-only` to print the plan as JSON
without reading weight payloads, starting teams, or loading a tokenizer. With `--json PATH`, the plan is in the report's
`placement_plan` field, and `build.tp_batch_reduce` names the batched reduction form a run of the same layout takes
(`two-level` for the default SNC4 layout, `interleaved` on Quadrant), not only the one asked for. Real executions record
each arena's requested node and page-query result and verify active KV ranges. Use
`python3 tools/check_placement.py REPORT --planned` to check that evidence. A nonzero `LLAMA_VERIFY_SAMPLES` permits
stratified sampling. For active KV, at least the first and last page of every span
are checked, even when that exceeds the requested sample count. Add `--allow-sampled` to accept sampled reports.

With `LLAMA_ATTN=amx` (the W8A8 default on AMX hosts) the persistent BF16 copy of K and V is planned as its own arenas
(role `kv.bf16`, one copy per layer, half the size of the layer's FP32 caches), in the tier of the layer's caches
(`LLAMA_HYBRID_KV_HBM_LAYERS` places both), charged to the same budgets, verified over its active prefix with the caches,
and reported as `placement_plan.kv_bf16_layer_bytes` and `kv.bf16_copy`. `scripts/hbm-ddr.sbatch` applies the engine's own
defaults; `KERNELS`, `PREFILL_BATCH`, `ATTN`, `ATTN_DECODE`, `KV_LAYOUT`, `PREFILL_LOGITS`, `THP` select a value and
`LEGACY=1` restores the AVX-512, M = 64, tiled-attention settings of the first pilot. Design and checks:
`docs/results/hbm-ddr-placement.md`.

Planned execution requiring every prompt position's logits must set `LLAMA_PREFILL_LOGITS=all` so the planner can
admit its output buffers and any BF16 classifier pack. An explicit `LLAMA_TOPOLOGY=virtual:2x3` can exercise the
same layouts and kernels without physical NUMA binding. Those reports carry `simulated: true`.

The generate-mode report includes `phase_epoch_ns` for aligning interval counters with prefill and decode. The
prefill window starts after any retained-context warm-up and ends before the prompt's KV verification. The decode
window begins just before the first decode forward and ends before final KV verification and teardown.

## The `--json` report

`--json PATH` writes a separate file (`src/app/report.c`). It must not alias the checkpoint, tokenizer or prompt file
(hardlinks and symlinks included), and its parent directory must exist. The report is JSON with `schema_version` 2 and a
UTC timestamp. Ordinary fatal errors produce `status: "error"` with the message when a usable `--json` path was given, and
exit nonzero; signals, abrupt termination and failures writing the report cannot guarantee one. Unavailable or unmeasured
values are `null`, never invented zeros or nonfinite numbers. UTF-8 is preserved, invalid bytes are escaped as U+00xx. The
prompt is included for reproducibility. No checkpoint hash is computed (that would read every weight at startup).

| Section | Content |
| --- | --- |
| `status`, `error`, `stop_reason` | `completed` or `error`; why generation stopped (`stop_token`, `generation_limit`, `step_limit`, `user_exit`, `plan_only`) |
| `model` | checkpoint path, `precision` (`fp32`, `bf16_from_fp32`, `int8_q8_0`, `int8_q8_0_w8a32`), `checkpoint_format`, `quantization_group_size`, the header `configuration`, `name`, `parameter_count` (stored parameters, scales and legacy tables excluded, a tied classifier counted once) |
| `system` | OS, host name, kernel, architecture, online CPUs, the reporting thread's affinity mask, online NUMA nodes |
| `build` | compiler, `mode` (the preset), `flags`, `kernels`, `attention`, `attention_decode`, `kv_layout`, `q8_gemm`, `q8_kb_order`, `q8_acc`, `q8_piece`, `q8_l2_kib`, `gemv_stagger`, `swiglu_exp`, `tp_batch_reduce`, `tp_residual`, `amx_permission`; `q8_acc`, `q8_piece` and `q8_l2_kib` are reported as set even where they have no effect (`LLAMA_Q8_GEMM=chunk`, no AMX-INT8, or `fit` for single-pass GEMMs, K <= 2048) |
| `parameters` | the request: mode, sampling, limits, prompt, `prefill_batch`, `prefill_logits`, `bench_prewarm_seconds`, `warm_context` (and the synthetic K/V fields in a synthetic build) |
| `tokens` | `input_prompt`, `processed_prompt`, `generated_output`, `forward_passes`, `decode_steps`, `sampled`, `sampled_stop` |
| `timing_seconds` | the boundaries below |
| `throughput_tokens_per_second` | `prefill` = processed_prompt / prefill, `decode` = decode_steps / decode, `overall_forward` = forward_passes / total_inference, `output` = generated_output / total_inference; null unless both count and time are positive |
| `profile_seconds` | with `LLAMA_PROFILE=1`, per stage (`prefill`, `decode`): forward time, forward pass count, wall time per forward-pass phase, and `other` (forward time outside every phase); otherwise null |
| `runtime` | `backend` (`teams`), `sockets`, `placement`, `thp`, `precision_mode`, `prefill_batch`, `prefill_logits`, `kernels_prefill` |
| `topology`, `topology_error` | per socket: package, CPUs, DDR and HBM node and whether each is allowed (the node ids are -1 for a socket of an SNC4 node, where placement is per domain), classification; `clustering` (`quadrant`, `snc2`, `snc4`); `domains[]`, one record per memory domain with its package, socket, DDR and HBM node (-1 when absent), CPU count and CPUs, node sizes in bytes and whether each node is allowed; allowed memory nodes and CPUs |
| `ranks` | one record per tensor-parallel rank, null before the shard engine exists: `rank`, `socket`, `domain` (an index into `topology.domains`, null when the rank is a whole socket), `threads`, `cpus`, `ddr_node`, `hbm_node`, `bound_nodes` (the rank's own nodes that at least one region was bound to) and `planned_nodes` (the nodes of its arenas in a planned placement). `runtime.sockets` keeps meaning sockets; on a Quadrant node every existing field is what it was |
| `teams` | per team: threads, pinned CPUs, `affinity_verified` |
| `regions` | every bound region: role, socket, node, bytes, THP requested and backed, verification (`full`, `sampled`, `unverified`) and page counts |
| `kv` | reserved, resident and active bytes of the K/V caches, node, page verification, the BF16 copy if any, and the same at `after_prompt` |
| `placement_plan` | the planned placement (null for the legacy modes); each entry of `nodes[]` and `arenas[]` carries its `rank` next to its `socket` |
| `phase_epoch_ns` | `prefill_start`, `prefill_end`, `decode_start`, `decode_end` on the monotonic clock, for aligning interval counters ([planned placement](#planned-placement)) |
| `prefill` | `microbatches`, `tokens`, `seconds`, `logits_rows` |
| `phase_seconds` | always null (a placeholder of schema 2) |
| `memory_bytes` | file and mapping size, per-category allocation peaks (KV cache, activations, dequantized embedding, metadata, tokenizer, sampler, prompt buffers, owned weights, packed weights), `explicit_allocations_peak`, `peak_resident` |

All durations use `CLOCK_MONOTONIC`. No warm-up pass is discarded (except the explicit `LLAMA_BENCH_PREWARM_SECONDS` and
`--warm-context`, which are timed apart). Mapping is lazy: first-touch and page-fault cost belongs to the operation that
incurs it.

| Field under `timing_seconds` | Boundary |
| --- | --- |
| `checkpoint_load` | open, stat, read, validate and map, plus the construction of weight views (and owned placement) |
| `tokenizer_init` | vocabulary file parsing and allocations, excluding lazy lookup sorting |
| `runtime_init` | activation, KV and scratch allocation plus sampler initialization |
| `prompt_tokenization` | token buffer allocation and encode, including first-use vocabulary sort; chat includes template assembly |
| `prefill` | sum of the forward-call durations of the prompt microbatches, including the last prompt position |
| `decode` | sum of the forward-call durations of previously sampled tokens; chat includes the stop-marker cache pass. Sampling and printing are excluded |
| `total_inference` | from tokenization start through generation completion, including sampling and text output; chat sums active turns, excluding input waits |
| `end_to_end` | main entry through final runtime cleanup before report serialization; includes file prompt reading and chat input waits |
| `time_to_first_token` | tokenization start to the availability of the first non-stop output token, before printing it; null if none. Excludes model and tokenizer setup |
| `average_time_per_generated_token` | total_inference / non-stop output count |
| `average_decode_step` | decode / decode forward passes |
| `bench_prewarm`, `warm_context` | the untimed prewarm and retained-context fill, when asked for |
| `weight_pack`, `placement_populate`, `placement_verify` | BF16 or AMX-INT8 packing, and the copy into and verification of owned regions |

Timing components are nested: do not add `total_inference` to its subcomponents, or `end_to_end` to anything. Token
counts always satisfy `forward_passes = processed_prompt + decode_steps` and `sampled = generated_output + sampled_stop`.
The first output uses the final prompt logits, so a three-token completion normally has two decode steps; stops are not
output tokens. Decode throughput is based on executed passes, not the output count. `forward_passes` counts tokens, not
calls; `prefill.microbatches` counts the calls.

Memory category fields are simultaneous per-category allocation peaks; `explicit_allocations_peak` is the maximum
simultaneous total, not the sum of category peaks. Allocator headers, libc, stdio, PCRE2 internals and stack memory are
excluded. `peak_resident` is getrusage's process-wide high-water mark (bytes on macOS, KiB converted to bytes on Linux).
Mapping size is not resident memory.

A small report can be produced without a model download, from the synthetic fixtures of the tests:

```sh
python3 tests/support/fixtures.py build/fixtures
build/release/run build/fixtures/fp32.bin -z build/fixtures/tokenizer.bin \
  --benchmark -i A -t 0 --generation-length 3 --no-text --json build/fixtures/synthetic.json
```
