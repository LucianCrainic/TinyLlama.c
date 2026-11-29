# Concurrent HBM and DDR reads on one socket: does combined bandwidth exceed HBM-only?

Measurements on CRESCO8 Flat/Quadrant nodes (dual Xeon Max 9480; per socket 56 cores, 64 GB HBM = NUMA nodes 2 and 3,
about 512 GB DDR5 = NUMA nodes 0 and 1). Program: `bench/stream_bench.c` in `--exp` mode; job script
`scripts/concurrent-tier.sbatch`; analysis, tables and figure `tools/concurrent_tier.py`. Evidence, job ids and checks are in
[concurrent-tier-bandwidth-validation.md](concurrent-tier-bandwidth.md#validation-record). GB/s means 1e9 bytes per second. Every
number is labelled **measured**, **derived** (arithmetic on measured numbers), **modelled** or **estimated**. "Median [min-max]" is over
7 repetitions (the base sweep uses 3). The reference for every gain is the best timed HBM-only measurement made with the same kind of data
(pseudo-random bytes).

## 1. Answer

Scope: core-issued loads (ordinary and prefetched AVX-512 loads) on this node, whose sockets run at a package power limit of about 350 W; nothing here says what a DMA engine or a node with a higher power limit would do. "Node A" is the node on which everything was measured, "node B" a second Flat node used for shuffled replications.

1. **Splitting the cores between the tiers or sharing every core across them never exceeded HBM-only; interleaving pages gains a small 1-3%, and only in a replicated but fragile way.** Reference (per socket, measured, 7 repetitions): the best timed HBM-only window is **569.1 [554.2-571.2] GB/s**
   (2 MiB pages, 56 cores, one stream per core, 16 KiB software prefetch); a barrier-synchronised variant in which the 56 workers read stripes staggered by 1 MiB + 4 KiB reads **578.3 [562.1-595.6]** and is the highest HBM-only figure measured (section 3). None of the extended prefetch, hint, non-temporal or stripe variants of the timed read exceeds 569.1.
   Mixed configurations (2 MiB pages unless stated; p = one-sided exact permutation p-value that the median is above the reference by chance, shown only when the median is higher):
   * E1 split teams: best 562.4 [553.9-568.0] (54 HBM + 2 DDR cores) = 1.2% below 569.1; none is above it, with contiguous or spread DDR cores and with staggered HBM stripes (best 568.9 at 48 + 8 spread); combined falls to 501 at 28+28.
   * E2 shared cores: best 561.2 [555.0-568.5] (line interleave 4:1) = 1.4% below.
   * E3 interleaved pages, node A: 8:1 573.4 [567.0-577.4] (+0.8%, p = 0.029), 4 KiB 4:1 570.1 [565.9-581.2] (+2.1% over the 4 KiB HBM-only 558.5, p = 0.006). Node B, shuffled: 8:1 576.5 [562.6-582.4] against its own 1:0 570.1 (+1.1%, p = 0.017); 4 KiB 4:1 578.4 [563.4-580.8] against 563.4 (+2.7%, p = 0.017).
   * E4 both sockets (node totals): interleaved 8:1 1167.8 [1113.1-1180.2] against 1127.8 [1102.1-1148.8] HBM-only (+3.5%, p = 0.029) on node A; node B 1162.8 [1149.4-1177.0] against 1148.4 [1125.1-1155.1] (+1.3%, p = 0.006), 4 KiB 1151.3 against 1134.1 (+1.5%, p = 0.006).
   Read plainly: the interleaved-page forms show a positive excess of about +1 to +3% over a same-process all-HBM region on both nodes, the split-team and shared-core forms do not, and against the best HBM-only figure (578.3) nothing is above. With the reference's own run-to-run spread of 3% and a few dozen comparisons this is a **small, partly replicated, not robust** effect:
   "no gain beyond about 1-3%".
2. **The engine's decode GEMV (an upper bound for the weight-stream part of decode, section 5) gains about 1-4% from a row split.** Over the 70B per-socket shard, gs64, 4 KiB pages: node A best all-HBM 447.2 [440.6-451.7] and 459.0 [449.7-463.3] GB/s in two shuffled runs, best split (r = 0.2, 14 DDR workers) 453.4 [442.5-459.8] (+1.4%) and 469.8 [460.4-471.8] (+2.3%, p = 0.006);
   node B 453.3 [447.3-457.8] against 470.9 [459.0-475.4] (**+3.9%**, p = 0.006; r = 0.1 with 6 workers +2.9%). By the wall-clock timer (section 2) the same comparisons are +1.0%, +3.0% (node A) and +3.3% (node B). gs32: +2.1% (node A), +2.9% (node B). In tok/s-equivalent: 12.44 to 12.73 on node A, 12.28 to 12.76 on node B, i.e. 0.3-0.5 tok/s.
   The best-of-11 caveat: p = 0.006 is the smallest the test can give; with 11 splits per scan it is 0.066 after a Bonferroni correction (a Welch test on the means gives 0.0004, 0.004 after the correction, node A, +2.5% mean gain). The gain needs the right worker split (12 or 16 DDR workers lose 3-5%).
3. **Why** (section 6): the socket that runs the workers sits at its power limit in every run (348-355 W, measured, including DDR-only; the idle other socket draws 160-200 W; both sockets draw 350-355 W in E4), and
   the average core clock falls from 2.28 GHz (DDR only) to 1.4-1.7 GHz as soon as cores read HBM while the uncore clock rises with the DDR
   share (1.7 to 2.1 GHz). DDR itself saturates at 28 cores (266 GB/s) and adds latency (up to 366 ns under load). The data are consistent with a
   power-limited rather than a controller-limited socket; they do not prove it, because no frequency or power knob could be set, and the clock difference between
   data contents is not resolved (section 6).
4. **Side findings that matter for bandwidth work:** (a) all-zero memory reads 6% faster than pseudo-random data under the same power cap (565.8 against 600.9 GB/s HBM-only);
   (b) with 2 MiB pages, simultaneous streams whose addresses differ by multiples of 2 MiB lose bandwidth: the engine's Q8 GEMV loses 8-10% at 56 and 28 workers (411 against 447.5 GB/s once the workers are staggered by 4 KiB), and a raw 56-stream lockstep read loses 27-34% (379-403 against 547-578 GB/s): the tests support a stripe-aliasing explanation (section 5.1);
   (c) the NTA prefetch hint halves HBM bandwidth.

![combined, HBM and DDR bandwidth against DDR share, and the E5 GEMV](../figures/concurrent-tier-bandwidth.png)

Figure (measured, medians with min-max bands, node A): E1 against DDR cores, E2 and E3 against the DDR share of the bytes, E5 as
tok/s-equivalent against the DDR row fraction r with the best all-HBM level of each group size. The black line is the best timed HBM-only
reference (569.1). Page-interleaved (E3) HBM and DDR parts are the combined rate split by the share of the counter bytes seen on each tier.

### G1 summary table (per socket, GB/s, median [min-max], 7 reps)

| | node A | node B |
|---|---|---|
| best HBM-only, timed | 569.1 [554.2-571.2] (E1) | 570.1 [561.4-575.2] (E3 region 1:0); E1 key point 566.5 |
| best HBM-only, lockstep and staggered | 578.3 [562.1-595.6] | - |
| best split teams | 562.4 [553.9-568.0] (54+2) | E1 54+2 not repeated; key points within -1.6..+0.9% of node A |
| best shared cores | 561.2 [555.0-568.5] (4:1) | - |
| best interleaved pages | 573.4 [567.0-577.4] (8:1); 4 KiB 570.1 (4:1) | 576.5 [562.6-582.4] (8:1); 4 KiB 578.4 (4:1) |
| both sockets (node) | HBM-only 1127.8; interleaved 8:1 1167.8 [1113.1-1180.2] | 1148.4; 1162.8 [1149.4-1177.0] |
| E5 gs64 all-HBM (4 KiB, 56 workers) | 447.2 / 459.0 | 453.3 |
| E5 gs64 best split | 453.4 (+1.4%) / 469.8 (+2.3%); wall-clock +1.0% / +3.0% | 470.9 (+3.9%); wall-clock +3.3% |
| E5 gs32 all-HBM -> best split | 445.6 -> 449.0 (+0.7%); 455.3 -> 465.0 (+2.1%) | 454.8 -> 467.9 (+2.9%) |

## 2. Method

* **Windows.** Every measurement is a window in which all workers of a socket start at a shared absolute time, run 0.2 s unmeasured,
  then 1.0 s measured (the base sweep 0.15 + 0.5 s). Each worker counts the bytes it read and its own duration; a tier's rate is the
  sum over its workers of bytes / duration, so for the timed windows both groups are active for the whole measured period and the combined
  rate is the whole-window rate. For a fixed-volume window (`e1v`) every worker reads the same volume (6 GiB); then the
  total volume / total time (last finisher) and the rate over the interval in which all workers were still running are reported
  separately. GEMV windows are 2 warm-up and 16 measured passes over 40 layers (18.2 GB at gs64, 19.3 GB at gs32 per tier copy).
* **Memory.** (The content of every region is pseudo-random unless stated; for the last job this is the code default and the job script default, see the validation document, section 5, for what is and is not recorded.) Each socket's HBM region and DDR region are 20 GiB (above the 16 GiB floor), bound to the local nodes before first
  touch and filled with pseudo-random bytes by the socket's own workers. Two page sizes: 2 MiB (THP, madvise) and 4 KiB (THP
  disabled for the region). Every page was verified with `move_pages` at setup and again at the end (5.1e9 page queries, all on the intended node;
  validation document). E3 regions (32 GiB) are built page by page with `set_mempolicy` and verified page by page; the kernel (5.14) has
  no weighted interleave.
* **Read kernel.** AVX-512 64-byte loads, `S` lockstep streams per core, software prefetch distance, hint and optional non-temporal loads,
  all swept in the base stage. The GEMV is the engine's `k_matmul_q8_ld_worker` (VNNI W8A8), called by each worker for its share of rows
  of its tier's copy, with the engine's phase structure (qkv | wo | w1,w3 | w2) and a team barrier after each. Weights are int8 in
  [-127, 127] from a linear congruential generator, scales 0.002 + 0.0001 x ((row + group) mod 7).
* **Which clock defines GB/s.** A worker's rate is its bytes counted between its first block boundary after the warm-up and its stop, divided by its own
  monotonic-clock duration; tier and combined rates are sums of these (a GEMV rate is bytes per pass divided by the mean measured pass time of the team leader). This is not the same as total bytes
  divided by the wall time between the window's start and end events, which includes the 0.08 s start lead, the 0.2 s warm-up and the final join: for e4-hbm56 the two are 1127.8 and 1137.9 GB/s (0.9%), and
  other windows differ by up to 1-3%. All tables use the worker-clock rates.
* **Counters.** `perf stat -a --per-socket -I 100` ran during every process: DDR CAS reads (x 64 B), HBM CAS reads (x 32 B), UPI
  data flits, RAPL package and DRAM energy, cycles and reference cycles. Each window is a burst of traffic between idle gaps; the
  measured bytes of a window are the counter bytes of its burst, to be compared with the bytes the workers issued (validation document).
* **Order and interleaving.** Repetitions loop outside the process and the two page sizes alternate, so page sizes and repetitions
  are interleaved in time. Inside one process the configurations ran in fixed file order in the first jobs (E1, E2, E6, latency, the first E3, E4 and E5 runs) and in a shuffled order inside each process (seeded by the repetition) in all later ones (the data comparison, the E3/E4/E5 reruns, the second-round checks and the replications).
* **Nodes.** All headline numbers were measured on one node (node A); the key E1 points, and in shuffled order E3, E4 and E5, were repeated on a second Flat node (node B) and agree within 1.6% for the E1 points (section 8).
* **Pinning.** Every worker is pinned to its own core; since the second round the program reads each worker's affinity back after pinning, records it in the `pinning` event of every process (3136 of 3136 workers on their assigned CPU in the shuffled jobs analysed) and aborts on a mismatch. `perf` is moved off the pool leader's core (the last core of the idle socket in a one-socket run).

## 3. Reference: best HBM-only and DDR-only

Base sweep (3 repetitions, 214 configurations, both page sizes): cores x streams x prefetch distance x hint x non-temporal.

| quantity (measured, per socket) | median [min-max] GB/s |
|---|---|
| best HBM-only, 56 cores, S=1, pf 16 KiB, 2 MiB pages (base, 3 reps) | 575.5 [563.7-579.9] |
| same, 7 reps in E1 | 569.1 [554.2-571.2] |
| same, 4 KiB pages, 7 reps | 558.5 [547.8-570.0] |
| HBM-only at the same settings, E6 (7 reps) | 565.1 [557.4-586.7] |
| best DDR-only, 28 cores, no prefetch | 266.4 [265.3-268.1] (base); 265.8 [264.8-266.4] (E1) |
| DDR-only, 56 cores | 262.5 [262.1-262.8] |

HBM-only against cores (E1 reference points, 2 MiB pages, measured): 16 cores 219.6, 24 312.5, 28 354.0, 32 395.9, 40 460.3, 44 489.4,
48 514.7, 52 542.6, 56 569.1 GB/s. Per core (derived) that is 13.7 GB/s at 16 cores falling to 10.2 GB/s at 56, and the curve is still
rising at 56 cores. DDR-only: 16 cores 202.7, 24 249.6, 28 265.8, 32 263.2, 40 262.0 (derived per core 12.7 at 16, 9.5 at 28): DDR saturates at
about 28 cores, as the earlier controller measurements say.

E6 sensitivity of the HBM-only rate (2 MiB pages, 7 reps; measured): one stream per core is best (563 against 542 with 4 streams and
515 with 8); a longer prefetch is slightly better (16 KiB 563-566, 8 KiB 566, none 542-550); non-temporal loads 568 against 560, no effect; the T1 hint loses 6%
(531) and the NTA hint halves the rate (231 GB/s, and the counters show 1.45 times the bytes the program asked for, so the hardware fetches each line
twice). Spreading the DDR cores across the team (`alt`) instead of a block makes no difference. Hardware prefetchers and the uncore
frequency cannot be changed with this account (sudo is limited to `perf stat`, `turbostat` and `ipmitool sensor`; no MSR tools;
uncore limits not writable): not tested.

**Extended HBM-only sweep and E6 at real splits** (shuffled order inside each process, 7 reps, per socket). Software prefetch distance 32, 64 and 128 KiB with one stream: 526.7 [519.0-564.6], 532.4 [528.9-545.9], 529.5 [526.3-554.2]
(2 MiB), worse than 16 KiB (561.7 [528.6-567.1] in that run); the T1 hint 533.3, the NTA hint 238.2 (the counters read 1.45 times the requested bytes in every one of these windows, in both page sizes and every repetition: the hardware fetches each line twice; it is not an attribution artefact);
non-temporal loads 567.3 [562.0-582.6] (4 KiB 560.1). No variant exceeds the e1-cd0 median of 569.1, so it remains the reference. At real splits (cd = 4, 8, 16; 2 MiB pages) spreading the DDR cores over the team instead of giving them a contiguous block gains 1-2%
(cd 4: 566.2 [550.9-576.1] against 556.0 [550.7-558.6]; cd 8: 563.5 [558.6-569.5] against 558.0 [554.7-563.7]; cd 16: 544.2 against 542.2) and stays at or below the HBM-only reference; the DDR group's streams (1, 2, 4), prefetch distance (0, 4 KiB, 16 KiB) and non-temporal loads change nothing (all within 1%);
a 64 KiB prefetch on the HBM group costs 5% (cd 8: 531.0 against 558.0); 4 KiB pages behave the same.

**Staggered stripes** (node A, shuffled, 7 reps; the 56 HBM workers each read their own 360 MiB stripe, a multiple of 2 MiB, started `stag` x i bytes into it). Timed windows, 2 MiB pages: 560.7 [553.5-571.7] (stag 0), 562.9 [558.2-576.7] (4 KiB), 560.3 [554.5-564.5] (1 MiB + 4 KiB), against 568.8 [560.6-570.6] when the region is sliced evenly as in E1:
no difference beyond the spread (4 KiB pages: 556.6-559.3 against 563.0 sliced). In **lockstep** (all workers read the same number of 1 MiB blocks and meet at a team barrier after each), 2 MiB pages: stag 0 **379.2 [370.2-384.8]** (a first run gave 403.4 [397.4-411.1]), 4 KiB 547.4 [532.6-570.4] (553.6 in the first run), 1 MiB + 4 KiB **578.3 [562.1-595.6]** (576.7 in the first run); 4 KiB pages: 577.5 [498.2-598.8],
571.0, 565.1. So two-megabyte-aligned simultaneous streams lose up to a third in lockstep and nothing in timed windows, and the staggered lockstep read is the highest HBM-only rate measured. The lockstep reads are a different measurement (fixed blocks, barrier per block, no warm-up phase after the first quarter), so the mixed configurations, which can only
be timed windows, are compared with the timed reference 569.1 and, for completeness, with 578.3 (nothing mixed exceeds it). Splits with the HBM stripes staggered (cd = 4, 8, 16, spread DDR cores) read 561-567, 560-569 and 541 GB/s: no gain over the same splits sliced evenly (567.0, 568.9, 541.4).

## 4. Results of the mixing experiments (per socket, measured)

### E1 split teams (c_h cores read HBM, c_d cores read DDR, c_h + c_d = 56)

| HBM + DDR cores | HBM GB/s | DDR GB/s | combined 2 MiB | combined 4 KiB | fixed-volume run: total volume / total time (2 MiB) | core GHz | package W (socket 0) |
|---|---|---|---|---|---|---|---|
| 56 + 0 | 569.1 | 0 | 569.1 [554.2-571.2] | 558.5 [547.8-570.0] | 549.1 [524.8-564.3] | 1.68 | 354 |
| 54 + 2 | 542.1 | 20.3 | 562.4 [553.9-568.0] | 557.5 [544.6-562.3] | 550.6 [528.7-556.6] | 1.62 | 353 |
| 52 + 4 | 518.7 | 37.0 | 555.9 [551.8-557.5] | 546.5 [542.2-551.0] | 535.9 [514.8-543.0] | 1.44 | 353 |
| 48 + 8 | 479.3 | 75.5 | 554.8 [548.2-556.8] | 550.8 [545.5-554.6] | 515.7 [488.6-523.7] | 1.42 | 351 |
| 44 + 12 | 442.3 | 95.4 | 537.1 [530.9-543.9] | 529.4 [526.3-534.8] | 453.4 [439.7-464.4] | 1.43 | 354 |
| 40 + 16 | 407.6 | 135.5 | 542.2 [535.9-552.4] | 527.9 [524.4-538.6] | 492.1 [469.6-495.4] | 1.41 | 352 |
| 36 + 20 | 363.5 | 156.9 | 521.2 [513.6-529.1] | 510.8 [504.4-514.1] | 461.4 [451.9-464.9] | 1.36 | 353 |
| 32 + 24 | 301.1 | 180.4 | 483.4 [442.7-491.4] | 477.8 [467.5-487.2] | 440.5 [437.3-443.5] | 1.21 | 353 |
| 28 + 28 | 283.3 | 219.7 | 501.1 [496.9-505.4] | 488.4 [485.0-494.8] | 455.0 [450.0-457.4] | 1.36 | 353 |
| 24 + 32 | 210.7 | 224.3 | 434.7 [425.9-442.2] | 432.3 [430.1-435.5] | 407.7 [400.6-414.2] | 1.17 | 352 |
| 16 + 40 | 123.7 | 251.4 | 375.1 [372.8-381.2] | 376.2 [374.3-379.6] | 355.3 [354.1-359.1] | 1.75 | 352 |
| 0 + 56 | 0 | 262.5 | 262.5 [262.1-262.8] | 261.7 [260.9-261.8] | 260.8 [260.2-261.2] | 2.28 | 352 |

HBM and DDR columns are 2 MiB pages. Core GHz is the median over repetitions of cycles / reference cycles x 1.9 GHz over the interior
intervals of each window, all 56 cores of the socket (including idle spinning workers), so it is an average over cores, not the clock of one core.
Best split: 56 + 0, i.e. no DDR at all; the best window with DDR is 54 + 2, 1.2% below the HBM-only median (ranges overlap). The
fixed-volume column is lower than the fixed-time column wherever the two groups finish at different times (28 + 28: 455 against 501 GB/s);
during the interval in which both were running the groups read at the fixed-time rates (for 28+28, 287.9 HBM and 223.2 DDR GB/s in the
common interval of the volume run). The doc's reported combined value is the fixed-time one.

### E2 shared cores (all 56 cores read both tiers in a fixed byte ratio)

| HBM:DDR bytes | DDR share | combined, line interleave | combined, chunks of 128 lines (8 KiB) | HBM part / DDR part (chunks) |
|---|---|---|---|---|
| 1:0 | 0 | 544.9 [543.5-547.9] | 553.9 [545.7-576.3] | 553.9 / 0 |
| 8:1 | 0.11 | 558.2 [553.7-566.1] | 561.8 [555.5-563.9] | 499.4 / 62.4 |
| 4:1 | 0.20 | 561.2 [555.0-568.5] | 557.2 [555.5-560.5] | 445.7 / 111.4 |
| 3:1 | 0.25 | 560.1 [555.9-565.4] | 556.6 [554.1-569.0] | 417.5 / 139.2 |
| 2:1 | 0.33 | 534.5 [532.7-539.4] | 513.4 [508.1-519.2] | 342.2 / 171.1 |
| 3:2 | 0.40 | 497.6 [495.8-502.2] | 478.9 [473.6-484.3] | 287.3 / 191.5 |
| 1:1 | 0.50 | 444.3 [440.1-447.2] | 435.8 [431.8-439.1] | 217.9 / 217.9 |
| 1:2 | 0.67 | 368.0 [365.8-370.2] | 367.4 [361.6-369.1] | 122.5 / 244.9 |
| 0:1 | 1 | 264.3 [264.0-264.4] | 262.2 [261.9-262.4] | 0 / 262.2 |

Chunk sizes of 8, 32 and 512 lines give the same combined rate at 3:1 (544.9, 551.5, 554.1) and 1:1 (440.9, 439.4, 433.7). 4 KiB pages: maximum 559.0
(4:1 line). The HBM-only reference is exceeded by none (561.2 against 569.1 [554.2-571.2]).

### E3 page-interleaved region (one 32 GiB region, pages placed HBM:DDR; all cores read it uniformly; pseudo-random data)

| HBM:DDR pages | page share on DDR | DDR share of the counter bytes | combined 2 MiB | combined 4 KiB |
|---|---|---|---|---|
| 1:0 | 0 | 0.002 | 562.1 [555.3-568.5] | 561.0 [551.2-566.2] |
| 8:1 | 0.111 | 0.113 | 573.4 [567.0-577.4] | 565.1 [556.1-571.6] |
| 4:1 | 0.200 | 0.202 | 565.5 [561.2-570.2] | 570.1 [565.9-581.2] |
| 3:1 | 0.250 | 0.252 | 547.3 [543.4-550.7] | 568.6 [566.2-574.3] |
| 2:1 | 0.333 | 0.335 | 512.1 [506.1-521.7] | 539.1 [536.2-543.4] |
| 1:1 | 0.500 | 0.501 | 434.7 [430.7-440.6] | 451.8 [448.6-454.9] |
| 0:1 | 1 | 0.999 | 261.7 [261.6-262.1] | 260.9 [260.5-261.0] |

The counters confirm the placement (the DDR share of the bytes equals the page share). The best point (8:1, 2 MiB: 573.4 [567.0-577.4]) is 0.7% above the E1
HBM-only median and 2% above this region's own all-HBM point; its range overlaps the HBM-only range (554-571), so it is not
a demonstrated gain. The first E3 run (job B) used a region whose pages were touched but never written (all zeros): it read
602.7 GB/s all-HBM and 611.7 at 8:1; those numbers are **not comparable** with the E1 reference and are only used in section 7.

### E4 both sockets at once (each socket reads only its own HBM and DDR; node totals; 7 reps)

| config | 2 MiB node GB/s | 4 KiB node GB/s |
|---|---|---|
| HBM-only, 56 + 56 cores | 1127.8 [1102.1-1148.8] | 1120.3 [1096.4-1140.3] |
| best E1 split (the E1 optimum is 56+0, so identical) | 1141.4 [1120.8-1234.4] | 1119.4 [1106.8-1128.9] |
| shared 8:1 | 1131.7 [1114.5-1146.1] | 1119.1 [1093.2-1135.7] |
| interleaved pages 8:1 | 1167.8 [1113.1-1180.2] | 1130.4 [1108.2-1151.6] |
| DDR-only | 524.8 [524.5-525.6] | 523.8 [522.9-524.3] |

Per node the best HBM-only is 1127.8 GB/s (2 x 563.9, derived from two sockets running together: 0.99 of 2 x 569.1), and the best mixed point 1167.8
(+3.5%, ranges overlapping). UPI traffic is 17-29 Mflit/s of data flits received plus transmitted (socket 0, per second of burst; with the assumed 64/9 bytes of payload per data flit that is 0.12-0.21 GB/s, an estimate: the
flit size is recalled from Intel's tools, not verified on this part) for HBM-only, DDR-only and shared runs, and 220 Mflit/s (1.6 GB/s, 0.13% of the node's memory traffic) in the interleaved 2 MiB runs: essentially zero cross-socket traffic. Both sockets draw 352-355 W package power in E4.

## 5. E5: the engine's Q8 decode GEMV over the 70B per-socket shard

**Scope.** This is the weight-stream part of a decode step only: the engine's `k_matmul_q8_ld_worker` on the seven matrices of a layer (W1 and W3 as two separate GEMVs, not the fused
SwiGLU pair), with a team barrier after each phase, over 40 layers per tier copy. There is no attention, KV cache, classifier, norm or cross-socket reduction. Every tok/s-equivalent below is therefore an **upper bound**
on what a decode token can gain, not a decode speed.

Shard (per socket, 2-socket tensor parallel): Wq 4096x8192, Wk and Wv 512x8192, Wo 8192x4096 (column shard), W1 and W3 14336x8192, W2 8192x14336, 40 layers per tier copy (18.2 GB gs64,
19.3 GB gs32). Rows of every matrix are split between an HBM copy and a DDR copy in the ratio r (DDR fraction); a group of workers streams each part. tok/s-equivalent (derived) = GB/s / 36.9 GB (gs64) or / 39.1 GB (gs32) per socket per token.

### 5.1 All-HBM GEMV and the 2 MiB page effect

All-HBM against workers (measured, 7 reps, gs64, GB/s): 14 workers 157, 28 272-277, 32 317, 40 363, 42 367, 48 398-403, 52 418-428, 56 401-411 with 2 MiB pages; with 4 KiB pages 326, 373, 405, 433, 444-459. With 4 KiB pages the rate rises
to 56 workers; with 2 MiB pages it **drops** at 56 workers (and at 28) by 8-10% (411 against 444-447 at 52-55 workers). The kernel reaches 11.2 GB/s per worker at 14 workers and 7.3-8.2 at 56 (derived), i.e. 72-80% of the stream rate, at 350-353 W
and 1.86-1.99 GHz (counters), while the stream at 52-56 cores runs at 1.4-1.7 GHz.

**Stripe aliasing (a hypothesis that the data support).** With 56 (or 28) workers, W1 and W3 give every worker exactly 256 (or 512) rows of 8192 bytes = 2 MiB (4 MiB), so all workers read at addresses that differ by multiples of 2 MiB at the same time, and with
2 MiB pages the physical addresses are as contiguous as the virtual ones. Tests (2 MiB pages, all-HBM, shuffled order, 7 reps, GB/s):

| test | gs64 | gs32 |
|---|---|---|
| 53 / 54 / 55 workers | 436.7 / 443.9 / 446.4 | 438.2 / 442.5 / 447.4 |
| 56 workers | **411.1 [410.2-415.0]** | **414.3 [413.1-416.9]** |
| 56 workers, worker i reads 4 KiB x i higher | **447.5 [443.1-452.3]** | **443.1 [439.8-450.5]** |
| 56 workers, 64 KiB x i higher | 441.8 [441.2-447.9] | 437.4 [432.1-440.9] |
| 27 / 28 / 29 workers | 292.9 / **277.3** / 309.6 | 278.4 / **272.4** / 295.5 |
| 56 workers, 4 KiB pages (no skew) | 456.7 [451.7-462.6] | 454.3 [452.4-462.1] |

The dip at 56 and 28 workers disappears when the workers' addresses are staggered by 4 KiB, and does not occur with 4 KiB pages. A raw read confirms it with no arithmetic: 56 workers each stream their own 360 MiB stripe (a multiple of 2 MiB) in barrier lockstep, one 1 MiB block per barrier:
stripes aligned (all start at the stripe base) **403.4 [397.4-411.1] GB/s**, started 4 KiB x i in **553.6 [518.2-562.2]**, started (1 MiB + 4 KiB) x i in **576.7 [541.8-586.6]**; without barriers (time-based) the aligned case reads 559.2 [546.3-567.9]; sliced evenly like E1 554.8. With 4 KiB pages the aligned lockstep case is 543.6 [537.4-575.6].
So 2 MiB-aligned simultaneous streams lose 27-30% in the raw read and 8-9% in the GEMV, and only when the workers advance in lockstep on 2 MiB pages. The mechanism (the address interleave across HBM channels and banks) was not examined; this is an inference from where the loss appears and disappears.
The earlier test that shifted all workers by the same offset did not change this (it shifted every address equally, which keeps the 2 MiB relations between workers). **This is a finding beyond this study: an engine that keeps its weights on 2 MiB pages and runs 56 (or 28) workers over such shapes loses about 8-10% of the weight-stream bandwidth, and a per-worker stagger of 4 KiB recovers it** (estimate: not tried in the engine).

### 5.2 Row split against the best all-HBM point

The reference is the best all-HBM point over both page sizes and all worker counts in the same shuffled run (4 KiB pages, 56 workers). Two independent shuffled runs on node A (the first scanned r and the DDR worker count; the second repeated the neighbourhood of the best point, DDR worker count +-2):

| gs64, 4 KiB pages | run 1 GB/s | vs all-HBM (p) | run 2 GB/s | vs all-HBM (p) |
|---|---|---|---|---|
| all-HBM, 56 workers | 447.2 [440.6-451.7] | 0 | 459.0 [449.7-463.3] | 0 |
| r = 0.20, 12 DDR workers | - | - | 436.6 [434.8-440.3] | -4.9% |
| r = 0.20, 14 DDR workers | 453.4 [442.5-459.8] | +1.4% (0.017) | **469.8 [460.4-471.8]** (12.73 tok/s-eq.) | **+2.3% (0.006)** |
| r = 0.20, 16 DDR workers | - | - | 446.1 [438.7-449.1] | -2.8% |
| r = 0.25, 16 DDR workers | - | - | 464.0 [456.0-476.6] | +1.1% (0.047) |
| r = 0.25, 18 DDR workers | 453.4 [442.7-456.5] | +1.4% (0.017) | 460.8 [458.5-472.1] | +0.4% (0.238) |
| r = 0.30, 21 DDR workers | 446.7 [443.0-458.1] | -0.1% | 455.3 [447.7-464.6] | -0.8% |

gs32: all-HBM 4 KiB 445.6 [442.3-446.7] (run 1) and 455.3 [452.7-459.0] (run 2); best split run 1 449.0 (+0.7%); run 2 r = 0.20 with 14 DDR workers 465.0 [459.4-468.5] (+2.1%, p = 0.006) and r = 0.25 with 16 DDR workers 466.1 [462.0-469.7] (+2.4%, p = 0.006). With 2 MiB pages the best split (456.8-461.2) is within +-1.3% of the best all-HBM point, but 11% above the 2 MiB all-HBM point at 56 workers
(410.2), which the aliasing explains. p is the one-sided exact permutation p-value of the difference of the medians over the 7 + 7 repetitions; the smallest value this test can give is 0.0058. Fewer than 14 or more than 16-18 DDR workers loses (r = 0.2 with 12 workers -4.9%, 16 workers -2.8%): the gain exists only when the DDR group's finishing time matches the HBM group's.

**Node B (shuffled replication, 7 reps, gs64, 4 KiB pages; wall-clock rate in brackets):** all-HBM 56 workers 453.3 [447.3-457.8] (454.6); r = 0.1 with 6 DDR workers 466.5 [457.4-480.1] (+2.9%, p = 0.006; wall +3.1%); r = 0.2 with 14 DDR workers **470.9 [459.0-475.4]** (+3.9%, p = 0.006; wall +3.3%); r = 0.25 with 18 DDR workers 459.1 (+1.3%, p = 0.017). With 2 MiB pages: all-HBM 56 workers 409.2, 52 workers 434.6, r = 0.2 with 14 workers 468.0 (+3.3% over the best all-HBM point, p = 0.006).
gs32: all-HBM 454.8 [444.8-455.8]; r = 0.1 461.6 (+1.5%); r = 0.2 with 14 workers 467.9 [460.1-472.3] (+2.9%, p = 0.006). The best split is again r = 0.1 - 0.2 with 6-14 DDR workers.

**Two timers.** The rates above are the worker-clock rates: each worker's counted bytes over its own monotonic-clock duration, summed (a GEMV rate is the bytes of one pass over the mean measured pass time of the team leader), counting only the measured interval (after the warm-up). The alternative, wall-clock, rate uses the same measured bytes and the same
starting point but divides by the wall time from the common start of the measured interval to the end of the whole window (the join of the team), so it includes the tail in which the fastest workers wait for the slowest. The worker-clock rate is the one used in all tables because it does not depend on the join latency; the two agree within about 1% for most configurations (ratio wall / worker: median 1.002 over the GEMV configurations, per-configuration medians 0.95-1.01; median 1.000 over the raw reads). A rate that instead divides all bytes issued, warm-up included, by the wall time of the whole window differs from the worker rate by up to 1-3% per window
(e5c2 best split +3.1% that way against +2.3%), mostly because the warm-up runs at another clock; it is not used. Headline gains under both definitions (gs64, 4 KiB, best split against all-HBM 56 workers): node A shuffled run 2 +2.3% (worker) / +3.0% (wall), run 1 +1.4% / +1.0%; node B +3.9% / +3.3%; gs32 +2.1% / +1.6% (node A) and +2.9% / +2.7% (node B).

**Reading.** A row split at r = 0.1 - 0.25 with 6-18 DDR workers gains **about +1.4% to +3.9%** of weight-stream bandwidth at 4 KiB pages in three independent shuffled runs on two nodes (p = 0.006-0.017 for the pre-chosen point; best of 11 splits, so 0.066 after Bonferroni for the smallest, though three runs agree in sign and size), as an upper bound on the gain for a decode token (about 0.3-0.5 tok/s).
It is small, depends on the worker split (a window of a few workers: 12 or 16 workers instead of 14 lose 3-5%), and sits on a baseline that the 2 MiB aliasing lowers by 8-10% on the page size the engine actually uses.

All-DDR reads 250-253 GB/s (6.8 tok/s-eq.). Rows split in the E2 style (every worker reads both parts) is 2-7% worse than the best worker split.

## 6. Why the curve has this shape

Everything below is supported by counters measured in the same windows.

1. **The active socket is at its power limit in every window.** RAPL package power of the socket that runs the workers is 348-355 W (measured; the part's TDP is 350 W) in
   HBM-only, every E1 split, DDR-only and the GEMV runs, with DRAM power rising from 22 W (HBM-only) to 74 W (DDR-only). In the single-socket runs the other socket has no workers
   and draws 160-200 W (measured; node about 530 W), so it is not at its limit. In E4, where both sockets run, both draw 352-355 W. Turbostat on the long windows gives 349 W.
2. **The core clock falls when HBM is read, and the uncore clock rises with the DDR share.** Method (exact): the per-socket perf counters `cycles` and `ref-cycles`
   (fixed counters, 100% running, no multiplexing) of socket 0 summed over the interior intervals of the window's burst (all 0.1 s intervals except the first and the last; this
   includes the 0.2 s warm-up and the measured second); clock = cycles / ref-cycles x 1.9 GHz, which equals cycles / (56 x time) because ref-cycles / (56 x time) is 1.895 GHz. All 56 cores of
   the socket count, spinning idle workers included (they never halt), so this is an average over cores. The edge intervals are left out because there the spinning workers run at other
   clocks: an average over the whole burst gives higher values (a check over whole bursts gives about 2.1 GHz for HBM-only random data where the interior gives 1.4-1.7).
   Turbostat (job with long windows, same configurations, `Bzy_MHz` of cpu 0 and `UncMHz` of package 0, median of the seconds inside the window) agrees with the counters:
   HBM-only 1.69 GHz (counters 1.68), 48+8 1.47 (1.42), 28+28 1.36 (1.36), DDR-only 2.19 (2.28), differences up to 0.09 GHz (4%). The uncore clock is 1.7 GHz [1.5-1.9] HBM-only,
   1.9 [1.3-2.0] at 48+8, 2.0 [1.9-2.2] at 28+28 and 2.1 [2.0-2.3] DDR-only. The drop is large (2.28 to 1.4-1.7 GHz, 25-40%) but it is one window averaged over 56 cores and it moves from window to window by up to
   0.3 GHz depending on what ran before it, so it is an association with the traffic mix, not a demonstrated cause of the lower bandwidth.
3. **Data content changes bandwidth at the same package power; the clock does not explain it.** Over all-zero regions the HBM-only rate is 600.9 [595.7-609.3] against 565.8 [559.6-573.6] GB/s
   over pseudo-random regions (+6.2%, non-overlapping ranges), at 351 and 352 W; the 4:1 shared point 598.5 against 559.0, the 48+8 split 584.9 against 555.5, the all-HBM GEMV about 5%
   (52 workers: 444.1 against 421.8). The medians of the core clock are 1.75 (zero) against 1.64 GHz (random), +6.7%, but the per-repetition values overlap (random 1.41-1.73, zero 1.58-1.90 GHz;
   shuffled order), so the data do not show that the clock carries the effect. What they show is that a content-dependent quantity changes the bandwidth of a part
   whose package power is pinned at its limit, which a purely controller-bound ceiling would not do; the most plausible reading is memory-interface power, an estimate.
4. **HBM is not saturated at 56 cores and is not limited by the controllers.** HBM-only still gains 5% from 52 to 56 cores (542.6 to 569.1) with
   per-core rates falling from 13.7 to 10.2 GB/s: a mix of per-core request concurrency and the clock. Loaded latency (one core chasing pointers while the others stream,
   measured): HBM 156 ns idle, 206 ns with 55 cores streaming HBM; DDR 132 ns idle, 160 ns with 55 cores streaming HBM, 366 ns with 55 cores streaming DDR (DDR saturated),
   241-271 ns with 8-28 DDR streamers. A DDR access costs more queueing than an HBM one and DDR gives at most 262-266 GB/s.
5. **Mixed configurations lose on both sides.** At 48 + 8, the 8 DDR cores read 75.5 GB/s (9.4 GB/s per core) and the 48 HBM cores 479.3 GB/s (10.0 per core), against 12.7 GB/s per core for
   DDR at 16 cores alone and 10.2 per core for 56 HBM cores; the combined rate is the sum of two reduced streams. Fixed-volume runs show the second effect: the group with fewer cores
   per byte finishes last, so total volume / total time falls up to 16% below the fixed-time rate (44+12: 453 against 537 GB/s; 28+28: 455 against 501).
6. **The GEMV is limited by something else as well, and gains little.** It uses 72-80% of the stream rate with 56 workers at 1.9-2.0 GHz, and with 2 MiB pages it loses another 8-10% to the stripe aliasing of section 5.1. DDR workers added to the HBM workers
   draw their share of the same package budget; the best row split is 1.4-2.4% above the best all-HBM point (4 KiB pages).

Whether the limit is power or bandwidth: the constant package power, the lower clocks under HBM traffic, the rising uncore clock with the DDR share and the data-content effect are all
consistent with a package power budget being the binding quantity; the DDR ceiling (262-266 GB/s at 28 cores) bounds the DDR side only. This is an interpretation: no
counterfactual (the same run at a fixed higher clock or a higher power limit) is possible with this account, so a controller or mesh limit that happens to move with data
content is not excluded.

## 7. Modelled 70B decode speed implied (per socket, 36.9 GB per token at gs64)

From the E1 per-tier rates measured under concurrency (random data). t_concurrent = max(B_hbm / BW_hbm(c_h), B_ddr / BW_ddr(c_d)) with the byte
fraction f = BW_ddr / (BW_hbm + BW_ddr) at which both groups finish together; t_serial = B_hbm / BW_hbm(56 cores, HBM-only) + B_ddr / BW_ddr(56 cores, DDR-only); all-HBM is B / 569.1 GB/s (modelled; the engine's kernel reaches 447 GB/s, i.e. 12.1 tok/s, in E5).

| HBM + DDR cores | DDR byte fraction f | tok/s concurrent | tok/s serial tiers | tok/s all-HBM |
|---|---|---|---|---|
| 54 + 2 | 0.036 | 15.24 | 14.81 | 15.42 |
| 52 + 4 | 0.067 | 15.06 | 14.32 | 15.42 |
| 48 + 8 | 0.136 | 15.03 | 13.33 | 15.42 |
| 44 + 12 | 0.177 | 14.57 | 12.81 | 15.42 |
| 40 + 16 | 0.250 | 14.72 | 11.98 | 15.42 |
| 36 + 20 | 0.301 | 14.10 | 11.45 | 15.42 |
| 28 + 28 | 0.437 | 13.63 | 10.26 | 15.42 |
| 16 + 40 | 0.670 | 10.17 | 8.71 | 15.42 |

Concurrent reading is always better than reading the tiers one after the other (the current hybrid placement keeps whole layers in one tier, so it reads them
serially): +2.9% at 54+2 up to +33% at 28+28 (modelled). It is always worse than all-HBM, so it is only useful when part of a model does not fit in HBM: if a
fraction f = 0.25 of the bytes must live in DDR, the concurrent model gives 14.72 tok/s against 12.00 tok/s when the tiers are read one after the other (modelled, both
for gs64 and bytes per token 36.9 GB; the engine's real kernel reaches about 79% of these rates, 12.1 tok/s all-HBM).

## 8. Replication and energy

* Replication on a second Flat node (node B). E1, file order, 7 reps: cd 0, 4, 8, 16, 28, 56 and the fixed-volume point at both page sizes differ from node A by -1.6% to +0.9%
  (56+0: 566.5 against 569.1; 28+28: 493.2 against 501.1; DDR only 262.4 against 262.5). Shuffled replication (7 reps; one process per repetition and page size): E3 1:0 570.1 [561.4-575.2], 8:1 576.5 [562.6-582.4] (+1.1% over 1:0, p = 0.017), 4:1 564.3; 4 KiB 1:0 563.4, 8:1 570.2, 4:1 578.4 [563.4-580.8] (+2.7%, p = 0.017);
  E4 node totals HBM-only 1148.4 [1125.1-1155.1], interleaved 8:1 1162.8 [1149.4-1177.0] (+1.3%, p = 0.006), 4 KiB 1134.1 against 1151.3 (+1.5%, p = 0.006); E5 as in section 5.2. The package power of the two sockets is 350-355 W in E4 on both nodes.
* Energy per byte (socket 0, measured RAPL package + DRAM over the interior intervals of the window): HBM-only 569 GB/s at 354 + 22 W = 0.66 J/GB; DDR-only 263 GB/s at 352 + 74 W = 1.62 J/GB; 48+8 0.71 J/GB; 28+28 0.84 J/GB (derived; J per GB read, package + DRAM of one socket, not
  corrected for the 348 W and 22 W that socket draws with the worker teams spinning and no traffic, so the figures are dominated by the pinned package power and say little about the cost of a byte of either tier).

## 9. Limits and uncertainties

* Scope: core-issued loads on this node's ~350 W-per-socket power limit, reads only (writes, attention and KV traffic were not mixed in). The GEMV is the weight stream of decode only (separate W1 and W3, no attention, KV cache or classifier): an upper bound.
* Run-to-run spread of the HBM-only reference is 3% (7 reps). Same-sign excesses of +0.7 to +3.9% (E3, E4, E5) have nominal one-sided permutation p-values of 0.006-0.05 and replicate in sign and size on a second node, but they come from a few dozen comparisons, depend on the worker split, and are small against that spread; they are reported as "no gain beyond about 1-4%, small and fragile".
* Core clock is an average of 56 cores of the socket including spinning idle workers; turbostat uncore values are one-second samples of package 0.
* The power-cap explanation is consistent with every counter but unproven (no frequency or power control), and the clock difference between zero and random data is not resolved.
* The stripe-aliasing mechanism is inferred from where the loss appears and disappears; the address-interleave mechanism was not examined, and the stagger fix was not tried inside the engine.
* Open: (a) the UPI traffic of the E4 interleaved 2 MiB runs (median 0.75 GB/s, range 0.14-1.0, against 0.15 elsewhere): the spike sits in the intervals adjacent to the window (allocation and release of the 32 GiB regions), but inside interior intervals some repetitions still show it; (b) 11 of 14 E4 4 KiB interleaved
  windows have no counters (the window's burst merged with the allocation burst); (c) the delivered bandwidth of the NTA hint.
* UPI bytes use an assumed 64/9 bytes per data flit (flits per second are given).

## Validation record

Companion of [concurrent-tier-bandwidth.md](concurrent-tier-bandwidth.md). It lists the jobs, where the raw files are, the placement proof, the counter-against-computed-bytes
checks (with every exception), and what is and is not recorded about the data content. No host names or cluster paths are given; a "results directory" is the per-job directory
the job script creates on the cluster's results file system.

### 1. Jobs

All jobs ran `scripts/concurrent-tier.sbatch` exclusively on one Flat/Quadrant node of the HBM partition, from a staged copy of the tracked files of the commit named below
(a `COMMIT` file in the staged tree holds the full hash; the job copies the built binary and its sha256 into its results directory).

| job id | node | commit | stages | repetitions | elapsed |
|---|---|---|---|---|---|
| 5916187 | node A | 7953fb7 | smoke (failed: a GEMV-shaped region was only 90% populated; fixed) | 1 | seconds |
| 5916190 | node A | ae356d4 | smoke (passed, one and two sockets, both page sizes) | 1 | 0:03 |
| 5916193 | node A | 7b63bc4 | frequency check with turbostat | 1 | 0:03 |
| 5916195 | node A | 5968de4 | smoke, base (3 reps), e1, e2, e6, lat, freq, e5hbm | 7 | 1:29:08 |
| 5916213 | node B | 87f99a7 | rep, rep-e5 (the replication points) | 7 | 0:11:21 |
| 5916429 | node A | 87f99a7 | e3, e4, e5, e5hbm (the e3 and e4 regions of this job were zero-filled) | 7 | 0:50:23 |
| 5923181 | node A | fb50e13 | fillcmp, e3, e4, e5c, e5off, shuffled order inside every process | 7 | 0:32:34 |
| 5923755 | node A | 67de476 | freq (turbostat over HBM-only, 48+8, 28+28, DDR-only windows) | 1 | about 0:03 |
| 5924010 | node A | 6c24146 | hbmx, e6b, e5alias, e5c2 (second-round checks: baseline extension, real splits, stripe aliasing, row-split worker count), shuffled, observed pinning recorded | 7 | 0:39:58 |
| 5924011 | node B | 6c24146 | repe3, repe4, repe5 (shuffled replication of E3, E4, E5) | 7 | 0:13:02 |
| 5925935 | node A | 5cb0b8f | e1g, e3g (staggered HBM stripes in splits and interleaved regions), shuffled | 7 | 0:11:46 |
| 5923753, 5923807 | node A | 84ac941, 67de476 | pooled summary step (tables and figure) | - | seconds |

Node time used by these jobs is about 4.5 node-hours, against the 30-hour limit. Node A is the node on which every headline number was measured; node B repeated the key points.
(The node names are in the job logs, not here.) The committed tree at the end of the work is the branch `perf/concurrent-tier-bandwidth`.

### 2. Raw files

Each results directory holds: `environment.txt` (date, kernel 5.14, lscpu, numactl, THP and NUMA-balancing settings, perf version, sudo rights, uncore frequency limits, job description), `build.log`,
`executables.sha256`, `source-*.sha256` (every source file of the tree), `cfg/<stage>.cfg` (the configurations of each stage, one per line), `raw/<label>.jsonl` (stdout of one process:
a `start` event, `placement` events, one line per window and socket, and, from commit 1042c61 on, an `args` event with the command line, the fill and the shuffle option),
`raw/<label>.perf.csv` (the perf interval series, 100 ms, per socket), `raw/<label>.stderr`, `process-status.tsv` (exit status of every process), `job.stdout`, `exit-status.txt`
and, after the analysis step, `summary/{tables.md,summary.json,concurrent-tier-bandwidth.png}`. Labels are STAGE-PAGE-rN (page 2m or 4k, repetition N).

### 3. Placement proof

Every tier region (20 GiB per tier and socket) was queried page by page with `move_pages(2)` (no migration) after it was populated (stage `setup`) and again at the end of the process
(`end`; for 4 KiB regions the end check is sampled, 996480 pages per region: first and last page of every 2 MiB extent plus a stride). Every interleaved E3/E4 region was queried
page by page against the pattern it was built with (event `window`).

* Events: 1356 `placement` events over the first five analysed results directories (536 setup, 536 end, 284 interleaved) and 665 more over jobs 5924010, 5924011 and 5925935.
* Pages queried 5,145,765,632 (first five directories) + 2,190,440,448 (second round); pages on the intended node: all of them; on another node 0; missing 0; query errors 0.
* **Pinning.** From the second round on every process prints a `pinning` event with the CPU each worker's affinity mask was read back as: 133 events, 7448 workers, 7448 on the CPU assigned to them (a mismatch aborts the process). `perf` was started on a different core from the pool leader's in these jobs (the last core of the idle socket in one-socket runs). The first five directories predate this record; their pinning was checked by the same read-back at pool start (`team_affinity_verified`) but is not printed. No run was accepted with a failed check: the program aborts on any mismatch.
* Transparent huge pages: for every 2 MiB region the THP-backed bytes were at least 95% of the region (all of them in practice, 20 GiB); for every 4 KiB region THP-backed bytes were 0
  (`madvise(MADV_NOHUGEPAGE)`, with THP set to `always` on the node).
* NUMA balancing was off (`numa_balancing=0`); the kernel is 5.14.0 and has no weighted-interleave sysfs, so E3 used `set_mempolicy(MPOL_BIND)` per page before the first touch.

### 4. Counter bytes against computed bytes

**Conversion.** DDR CAS reads x 64 B, HBM CAS reads x 32 B (calibrated earlier on this part). Computed bytes of a window are the bytes the workers issued, warm-up included, per tier
(GEMV: exact rows x row bytes per pass x passes; page-interleaved region: the window total split by the page ratio, because the program books all of its bytes under one tier).

**Attributing counters to windows.** The perf series is cut into bursts of consecutive 100 ms intervals whose memory traffic exceeds 2 GB/s; windows are separated by idle gaps of 0.6 s, so a window is one
burst and its counters are the sums over the burst's intervals (the first and last interval hold the idle edges, so partial intervals at the window edges are counted whole but contain only the
traffic that really happened). This method does not depend on the perf clock origin. When a process had as many bursts as windows (5138 of 5455 socket-0 windows) the k-th burst is the k-th window. When it had more
(the kernel zeroing and touching the 32 GiB E3/E4 regions made extra bursts: 306 windows), each window is paired with the burst whose start is closest to its expected start on the perf clock (the perf origin precedes the
`start` event by 0.87 s, the median of 4590 order-attributed windows, range 0.56-0.95 s because bursts begin on a 0.1 s grid), within 0.6 s; 11 windows (E4, 4 KiB) had no burst and have no counters. A check that instead slices
the series at the window's wall-clock times depends on that origin: shifting it by 0.1 s moves per-window ratios by 3-5%, and slices that reach into a neighbouring window's traffic produce DDR ratios of 1.18-1.24 for E4 and fillcmp,
which the burst attribution does not show (below: absolute excess at most 3 GB per window).

**Per window and tier** (ratio = counter bytes / computed bytes; only tiers with at least 0.5 GB computed in the window are compared):

| stage | tier | windows | min | median | max | outside +-5% |
|---|---|---|---|---|---|---|
| base | ddr | 594 | 0.996 | 0.999 | 1.449 | 6 |
| base | hbm | 690 | 0.997 | 0.998 | 1.466 | 6 |
| e1 | ddr | 224 | 0.998 | 1.002 | 1.071 | 7 |
| e1 | hbm | 266 | 0.997 | 0.999 | 1.001 | 0 |
| e1g | ddr | 168 | 1.002 | 1.008 | 1.035 | 0 |
| e1g | hbm | 266 | 0.997 | 0.998 | 1.000 | 0 |
| e1v | ddr | 154 | 0.998 | 1.004 | 1.071 | 7 |
| e1v | hbm | 154 | 0.998 | 0.999 | 1.001 | 0 |
| e2 | ddr | 308 | 0.999 | 1.003 | 1.023 | 0 |
| e2 | hbm | 322 | 0.998 | 1.000 | 1.001 | 0 |
| e3 | ddr | 84 | 1.002 | 1.009 | 1.034 | 0 |
| e3 | hbm | 84 | 0.999 | 1.000 | 1.000 | 0 |
| e3g | ddr | 42 | 1.005 | 1.010 | 1.023 | 0 |
| e3g | hbm | 63 | 0.999 | 0.999 | 1.000 | 0 |
| e4 | ddr | 72 | 0.999 | 1.004 | 1.024 | 0 |
| e4 | hbm | 100 | 0.998 | 0.999 | 1.000 | 0 |
| e5 | ddr | 1092 | 0.999 | 1.007 | 1.092 | 56 |
| e5 | hbm | 1036 | 0.998 | 1.000 | 1.001 | 0 |
| e5alias | hbm | 350 | 0.956 | 0.998 | 1.000 | 0 |
| e5c | ddr | 196 | 0.999 | 1.007 | 1.062 | 14 |
| e5c | hbm | 280 | 0.997 | 0.999 | 1.001 | 0 |
| e5c2 | ddr | 252 | 0.998 | 1.005 | 1.014 | 0 |
| e5c2 | hbm | 308 | 0.998 | 1.000 | 1.001 | 0 |
| e5hbm | hbm | 308 | 0.997 | 0.998 | 1.000 | 0 |
| e5off | hbm | 140 | 0.998 | 0.999 | 0.999 | 0 |
| e6 | ddr | 56 | 1.004 | 1.014 | 1.023 | 0 |
| e6 | hbm | 420 | 0.998 | 0.999 | 1.458 | 14 |
| e6b | ddr | 462 | 1.002 | 1.008 | 1.038 | 0 |
| e6b | hbm | 462 | 0.998 | 0.999 | 1.000 | 0 |
| fcrandom | ddr | 35 | 0.999 | 1.002 | 1.012 | 0 |
| fcrandom | hbm | 70 | 0.998 | 0.999 | 1.000 | 0 |
| fczero | ddr | 35 | 0.999 | 1.002 | 1.011 | 0 |
| fczero | hbm | 70 | 0.998 | 0.999 | 1.000 | 0 |
| freq | ddr | 4 | 0.999 | 1.000 | 1.003 | 0 |
| freq | hbm | 5 | 0.998 | 0.998 | 1.000 | 0 |
| hbmx | hbm | 98 | 0.998 | 0.999 | 1.458 | 14 |
| lat | ddr | 140 | 0.999 | 1.003 | 1.022 | 0 |
| lat | hbm | 168 | 0.998 | 1.000 | 1.037 | 0 |
| smoke | ddr | 58 | 0.997 | 1.004 | 1.019 | 0 |
| smoke | hbm | 64 | 0.993 | 0.999 | 1.002 | 0 |
| zfill | ddr | 158 | 0.999 | 1.008 | 1.033 | 0 |
| zfill | hbm | 186 | 0.998 | 0.999 | 1.000 | 0 |


Aggregate per run (244 processes): HBM counter/computed bytes min 0.9929 median 0.9992 max 1.0311; DDR min 0.9975 median 1.0075 max 1.1695.

Processes with an aggregate ratio outside +-2%: [('e1g-4k-r1', 19, 0.998784934704142, 1.022841988834883), ('e1g-4k-r2', 19, 0.9987919101748984, 1.0226746522851853), ('e1g-4k-r3', 19, 0.9988069991933037, 1.022762682708761), ('e1g-4k-r4', 19, 0.9987857134442493, 1.0226292092486897), ('e1g-4k-r5', 19, 0.9987812994958973, 1.0226419879822215), ('e1g-4k-r6', 19, 0.9988007607419698, 1.0227332736781907), ('e1g-4k-r7', 19, 0.9987724456562006, 1.0227648779497243), ('e3g-2m-r2', 9, 0.9994652844317915, 1.0204076882931805), ('e6-2m-r1', 30, 1.0052027890044297, 1.03039096116712), ('e6-2m-r2', 30, 1.0047478464323034, 1.0307490972002122), ('e6-2m-r3', 30, 1.0050350990988168, 1.029032152918297), ('e6-2m-r4', 30, 1.0048844991534895, 1.028735378047813), ('e6-2m-r5', 30, 1.0050370271718756, 1.030515503641219), ('e6-2m-r6', 30, 1.0049472274217672, 1.028519903484194), ('e6-2m-r7', 30, 1.0051794593771473, 1.0282631682535601), ('e6-4k-r1', 30, 1.0067662765112164, 1.1672899323904489), ('e6-4k-r2', 30, 1.0067100677961434, 1.1660668696186827), ('e6-4k-r3', 30, 1.0067885035431794, 1.1662680433526331), ('e6-4k-r4', 30, 1.006765849905249, 1.1683161299203946), ('e6-4k-r5', 30, 1.006804635452403, 1.1694987687449858), ('e6-4k-r6', 30, 1.0067569048349942, 1.1680062213572122), ('e6-4k-r7', 30, 1.0067889328835113, 1.1681857354828962), ('hbmx-2m-r1', 7, 1.0276811015821232, None), ('hbmx-2m-r2', 7, 1.0290060150403748, None), ('hbmx-2m-r3', 7, 1.029401514863013, None), ('hbmx-2m-r4', 7, 1.0294600719768092, None), ('hbmx-2m-r5', 7, 1.0290203822259705, None), ('hbmx-2m-r6', 7, 1.02862087893884, None), ('hbmx-2m-r7', 7, 1.0286491518281637, None), ('hbmx-4k-r1', 7, 1.0306619926102516, None), ('hbmx-4k-r2', 7, 1.0307767466885551, None), ('hbmx-4k-r3', 7, 1.0307283391815794, None), ('hbmx-4k-r4', 7, 1.0308708926598764, None), ('hbmx-4k-r5', 7, 1.031120394473258, None), ('hbmx-4k-r6', 7, 1.0306048430843946, None), ('hbmx-4k-r7', 7, 1.0305567524817212, None)].

**Closure in absolute GB** (the same windows; for the page-interleaved E3/E4/fillcmp windows the computed split follows the page ratio, so the HBM CAS ratio is about 1, and the sum of both tiers closes to 1.000-1.003.
The ratio 0.72 obtained by comparing the HBM counter with all interleaved bytes booked under "HBM" is an accounting artefact: 0.72 is 1 - the DDR share of the E3 mix at the ratios tested; the sum (HBM+DDR CAS) / total closes at 1.002):

| config or stage | sockets | windows | computed HBM GB | HBM CAS GB | computed DDR GB | DDR CAS GB | DDR excess GB median | DDR excess GB max | (HBM+DDR CAS)/(computed total) |
|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 1284 | 74.2 | 74.0 | 0.0 | 0.9 | +0.11 | +34.77 | 1.000 |
| e1 | 1 | 350 | 427.4 | 426.6 | 116.2 | 117.7 | +0.31 | +1.75 | 1.000 |
| e1g | 1 | 266 | 588.2 | 587.1 | 49.3 | 50.3 | +0.34 | +1.72 | 1.000 |
| e1v | 1 | 168 | 244.8 | 244.6 | 116.0 | 116.5 | +0.33 | +0.93 | 1.001 |
| e2 | 1 | 350 | 432.1 | 431.9 | 205.7 | 207.0 | +0.44 | +1.86 | 1.001 |
| e3-0-1 | 1 | 28 | 0.0 | 0.2 | 312.8 | 314.2 | +1.63 | +2.35 | 1.006 |
| e3-1-0 | 1 | 28 | 689.6 | 689.4 | 0.0 | 1.8 | +1.76 | +2.69 | 1.002 |
| e3-1-1 | 1 | 28 | 274.8 | 274.8 | 274.8 | 276.8 | +1.83 | +2.28 | 1.003 |
| e3-2-1 | 1 | 28 | 435.7 | 435.5 | 217.8 | 219.6 | +1.65 | +2.56 | 1.002 |
| e3-3-1 | 1 | 28 | 521.7 | 521.6 | 173.9 | 175.9 | +1.70 | +2.68 | 1.002 |
| e3-4-1 | 1 | 28 | 567.4 | 567.3 | 141.9 | 143.9 | +1.67 | +2.66 | 1.002 |
| e3-8-1 | 1 | 28 | 623.3 | 623.0 | 77.9 | 79.5 | +1.69 | +2.70 | 1.002 |
| e3g | 1 | 63 | 612.4 | 611.9 | 76.5 | 77.7 | +1.49 | +1.73 | 1.002 |
| e4-ddr56 | 2 | 56 | 0.0 | 0.1 | 313.7 | 314.0 | +0.07 | +0.53 | 1.001 |
| e4-hbm56 | 2 | 56 | 678.8 | 678.1 | 0.0 | 1.0 | +1.01 | +1.79 | 1.000 |
| e4-inter-8-1 | 2 | 34 | 631.5 | 631.1 | 78.9 | 80.0 | +0.81 | +1.89 | 1.001 |
| e4-shared-8-1 | 2 | 56 | 604.6 | 604.0 | 75.6 | 76.5 | +1.04 | +1.84 | 1.001 |
| e4-split-cd0 | 2 | 56 | 682.1 | 680.7 | 0.0 | 1.0 | +1.03 | +1.78 | 1.000 |
| e5 | 1 | 1120 | 245.5 | 245.3 | 86.6 | 87.2 | +0.67 | +1.59 | 1.002 |
| e5alias | 1 | 350 | 346.5 | 331.5 | 0.0 | 0.4 | +0.36 | +1.73 | 1.000 |
| e5c | 1 | 280 | 285.9 | 285.8 | 50.0 | 50.6 | +0.56 | +1.07 | 1.001 |
| e5c2 | 1 | 308 | 259.9 | 259.9 | 81.8 | 81.8 | +0.48 | +0.98 | 1.001 |
| e5hbm | 1 | 308 | 336.9 | 336.3 | 0.0 | 0.6 | +0.57 | +0.99 | 1.000 |
| e5off | 1 | 140 | 336.9 | 336.5 | 0.0 | 0.6 | +0.62 | +1.05 | 1.001 |
| e6 | 1 | 420 | 658.6 | 657.7 | 0.0 | 1.6 | +0.60 | +1.76 | 1.001 |
| e6b | 1 | 462 | 581.8 | 581.1 | 91.8 | 93.0 | +0.97 | +1.70 | 1.001 |
| fcrandom-ddr56 | 1 | 7 | 0.0 | 0.1 | 314.6 | 314.3 | -0.34 | -0.32 | 0.999 |
| fcrandom-gemv32-act52 | 1 | 7 | 346.5 | 345.9 | 0.0 | 0.3 | +0.29 | +0.30 | 0.999 |
| fcrandom-gemv32-act56 | 1 | 7 | 346.5 | 346.1 | 0.0 | 0.3 | +0.29 | +0.33 | 1.000 |
| fcrandom-gemv64-act52 | 1 | 7 | 327.3 | 326.6 | 0.0 | 0.3 | +0.28 | +0.33 | 0.999 |
| fcrandom-gemv64-act56 | 1 | 7 | 327.3 | 326.8 | 0.0 | 0.3 | +0.26 | +0.27 | 0.999 |
| fcrandom-hbm56 | 1 | 7 | 680.9 | 679.7 | 0.0 | 0.3 | +0.32 | +0.36 | 0.999 |
| fcrandom-inter-1-0 | 1 | 7 | 684.6 | 684.2 | 0.0 | 1.7 | +1.72 | +1.76 | 1.002 |
| fcrandom-inter-4-1 | 1 | 7 | 550.9 | 550.7 | 137.7 | 139.3 | +1.49 | +1.59 | 1.002 |
| fcrandom-shared-4-1 | 1 | 7 | 537.1 | 536.5 | 134.3 | 134.6 | +0.33 | +0.36 | 1.000 |
| fcrandom-split28-28 | 1 | 7 | 338.7 | 338.5 | 265.8 | 266.0 | +0.25 | +0.28 | 1.000 |
| fcrandom-split48-8 | 1 | 7 | 580.2 | 579.4 | 91.1 | 91.4 | +0.32 | +0.36 | 0.999 |
| fczero-ddr56 | 1 | 7 | 0.0 | 0.1 | 315.1 | 314.8 | -0.35 | -0.33 | 0.999 |
| fczero-gemv32-act52 | 1 | 7 | 346.5 | 345.9 | 0.0 | 0.3 | +0.29 | +0.29 | 0.999 |
| fczero-gemv32-act56 | 1 | 7 | 346.5 | 346.1 | 0.0 | 0.3 | +0.29 | +0.32 | 0.999 |
| fczero-gemv64-act52 | 1 | 7 | 327.3 | 326.6 | 0.0 | 0.3 | +0.27 | +0.33 | 0.999 |
| fczero-gemv64-act56 | 1 | 7 | 327.3 | 326.8 | 0.0 | 0.3 | +0.26 | +0.27 | 0.999 |
| fczero-hbm56 | 1 | 7 | 720.9 | 719.6 | 0.0 | 0.3 | +0.31 | +0.38 | 0.999 |
| fczero-inter-1-0 | 1 | 7 | 735.5 | 735.1 | 0.0 | 1.6 | +1.65 | +1.69 | 1.002 |
| fczero-inter-4-1 | 1 | 7 | 578.8 | 578.6 | 144.7 | 146.3 | +1.57 | +1.62 | 1.002 |
| fczero-shared-4-1 | 1 | 7 | 581.4 | 580.9 | 145.3 | 145.7 | +0.34 | +0.38 | 1.000 |
| fczero-split28-28 | 1 | 7 | 353.7 | 353.6 | 276.9 | 277.1 | +0.26 | +0.30 | 1.000 |
| fczero-split48-8 | 1 | 7 | 612.2 | 611.3 | 97.9 | 98.2 | +0.33 | +0.34 | 0.999 |
| freq | 1 | 7 | 4150.9 | 4144.0 | 650.2 | 652.3 | +2.02 | +2.08 | 0.999 |
| hbmx | 1 | 98 | 644.1 | 643.4 | 0.0 | 0.6 | +0.56 | +1.70 | 1.001 |
| lat | 1 | 196 | 326.4 | 326.6 | 162.6 | 163.9 | +0.64 | +2.17 | 1.002 |
| smoke | 1 | 22 | 216.6 | 216.4 | 72.2 | 72.6 | +0.29 | +1.13 | 1.001 |
| smoke | 1 | 4 | 176.1 | 174.9 | 88.6 | 88.4 | -0.09 | +0.42 | 0.996 |
| smoke | 2 | 44 | 222.6 | 222.4 | 74.2 | 74.9 | +0.29 | +1.28 | 1.001 |

The DDR excess over the computed bytes is 0.1-1.8 GB per window in the median and at most 3 GB (apart from the exceptions below); it is the same size in windows with 0 computed DDR bytes (E3 1:0: 1.8 GB, E4 HBM-only: 1.0 GB per window, e6: 1.6 GB)
as in windows with 300 GB (DDR-only: -0.3 to +0.1), so it is a roughly constant background of about 1-2 GB per window (the kernel work around the window, `perf` and the shell, other traffic of the node, and for E3/E4 the page zeroing
of the 32 GiB region built just before the window), not hardware over-fetch proportional to the volume.

**Exceptions (outside 0.95-1.05) and reasons.**

1. NTA prefetch hint (config `base-*-h2-*` and `e6-hint2`): HBM and DDR counter bytes 1.44-1.47 times the computed bytes in 40 windows (26 of the base and e6 stages, 14 of the extended sweep). These are real extra reads (the hardware fetches the line a second time; the delivered
   bandwidth halves: 231 GB/s): not an error of the accounting, an effect of the hint (explanation inferred from the 1.45 factor and the halved rate; not examined further).
2. E1 split 54+2 at 4 KiB (`e1-cd2`, `e1v-cd2`), DDR tier: 1.07 (computed 12.9-24.7 GB, excess 1.0-1.7 GB): the constant background above, large against a small DDR volume.
3. E5 and E5c with r = 0.05 (DDR volume 16.4 GB gs64, 17.3 GB gs32), DDR tier: 1.055-1.091, excess 0.9-1.5 GB: the same background on a small volume.
Nothing else is outside 5%.

Runs without counters: 6 [('e4-4k-r1', 'no burst near the window'), ('e4-4k-r2', 'no burst near the window'), ('e4-4k-r3', 'no burst near the window'), ('e4-4k-r4', 'no burst near the window'), ('e4-4k-r5', 'no burst near the window'), ('e4-4k-r6', 'no burst near the window')]

**Aggregate per process** (all attributed windows of a process, no alignment between windows involved): see the first lines above. The DDR maximum of 1.17 belongs to the e6 processes, which contain the NTA-hint windows.

**All 152 windows outside +-5%:**

| run | config | socket | tier | ratio | computed GB | attribution |
|---|---|---|---|---|---|---|
| base-2m-r1 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.466 | 156.1 | order |
| base-2m-r1 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.448 | 71.6 | order |
| base-2m-r2 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.466 | 155.3 | order |
| base-2m-r2 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.448 | 70.5 | order |
| base-2m-r3 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.466 | 156.2 | order |
| base-2m-r3 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.449 | 71.3 | order |
| base-4k-r1 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.449 | 161.1 | order |
| base-4k-r1 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.440 | 79.1 | order |
| base-4k-r2 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.449 | 161.0 | order |
| base-4k-r2 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.441 | 78.6 | order |
| base-4k-r3 | base-hbm-c56-S2-pf4096-h2-nt0 | 0 | hbm | 1.449 | 161.6 | order |
| base-4k-r3 | base-ddr-c28-S2-pf4096-h2-nt0 | 0 | ddr | 1.440 | 78.8 | order |
| e1-4k-r1 | e1-cd2 | 0 | ddr | 1.071 | 24.2 | order |
| e1-4k-r1 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r2 | e1-cd2 | 0 | ddr | 1.070 | 23.8 | order |
| e1-4k-r2 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r3 | e1-cd2 | 0 | ddr | 1.071 | 23.5 | order |
| e1-4k-r3 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r4 | e1-cd2 | 0 | ddr | 1.070 | 24.7 | order |
| e1-4k-r4 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r5 | e1-cd2 | 0 | ddr | 1.070 | 24.0 | order |
| e1-4k-r5 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r6 | e1-cd2 | 0 | ddr | 1.071 | 24.2 | order |
| e1-4k-r6 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e1-4k-r7 | e1-cd2 | 0 | ddr | 1.070 | 24.6 | order |
| e1-4k-r7 | e1v-cd2 | 0 | ddr | 1.071 | 12.9 | order |
| e6-2m-r1 | e6-hint2 | 0 | hbm | 1.455 | 276.4 | order |
| e6-2m-r2 | e6-hint2 | 0 | hbm | 1.458 | 256.0 | order |
| e6-2m-r3 | e6-hint2 | 0 | hbm | 1.455 | 278.1 | order |
| e6-2m-r4 | e6-hint2 | 0 | hbm | 1.456 | 272.9 | order |
| e6-2m-r5 | e6-hint2 | 0 | hbm | 1.456 | 270.3 | order |
| e6-2m-r6 | e6-hint2 | 0 | hbm | 1.456 | 275.1 | order |
| e6-2m-r7 | e6-hint2 | 0 | hbm | 1.455 | 284.8 | order |
| e6-4k-r1 | e6-hint2 | 0 | hbm | 1.446 | 299.1 | order |
| e6-4k-r2 | e6-hint2 | 0 | hbm | 1.446 | 299.5 | order |
| e6-4k-r3 | e6-hint2 | 0 | hbm | 1.446 | 299.7 | order |
| e6-4k-r4 | e6-hint2 | 0 | hbm | 1.446 | 299.2 | order |
| e6-4k-r5 | e6-hint2 | 0 | hbm | 1.446 | 299.3 | order |
| e6-4k-r6 | e6-hint2 | 0 | hbm | 1.446 | 299.5 | order |
| e6-4k-r7 | e6-hint2 | 0 | hbm | 1.446 | 300.0 | order |
| e5-4k-r1 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r1 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.057 | 16.4 | order |
| e5-4k-r1 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.054 | 16.4 | order |
| e5-4k-r1 | e5-gs64-r0.05-shared | 0 | ddr | 1.087 | 16.4 | order |
| e5-4k-r1 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r1 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.057 | 17.3 | order |
| e5-4k-r1 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.054 | 17.3 | order |
| e5-4k-r1 | e5-gs32-r0.05-shared | 0 | ddr | 1.088 | 17.3 | order |
| e5-4k-r2 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.060 | 16.4 | order |
| e5-4k-r2 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r2 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.056 | 16.4 | order |
| e5-4k-r2 | e5-gs64-r0.05-shared | 0 | ddr | 1.091 | 16.4 | order |
| e5-4k-r2 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r2 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r2 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r2 | e5-gs32-r0.05-shared | 0 | ddr | 1.091 | 17.3 | order |
| e5-4k-r3 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.060 | 16.4 | order |
| e5-4k-r3 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.058 | 16.4 | order |
| e5-4k-r3 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.055 | 16.4 | order |
| e5-4k-r3 | e5-gs64-r0.05-shared | 0 | ddr | 1.090 | 16.4 | order |
| e5-4k-r3 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r3 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5-4k-r3 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r3 | e5-gs32-r0.05-shared | 0 | ddr | 1.090 | 17.3 | order |
| e5-4k-r4 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.060 | 16.4 | order |
| e5-4k-r4 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r4 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.055 | 16.4 | order |
| e5-4k-r4 | e5-gs64-r0.05-shared | 0 | ddr | 1.091 | 16.4 | order |
| e5-4k-r4 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r4 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5-4k-r4 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r4 | e5-gs32-r0.05-shared | 0 | ddr | 1.091 | 17.3 | order |
| e5-4k-r5 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.061 | 16.4 | order |
| e5-4k-r5 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r5 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.056 | 16.4 | order |
| e5-4k-r5 | e5-gs64-r0.05-shared | 0 | ddr | 1.091 | 16.4 | order |
| e5-4k-r5 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r5 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5-4k-r5 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r5 | e5-gs32-r0.05-shared | 0 | ddr | 1.091 | 17.3 | order |
| e5-4k-r6 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.061 | 16.4 | order |
| e5-4k-r6 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r6 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.056 | 16.4 | order |
| e5-4k-r6 | e5-gs64-r0.05-shared | 0 | ddr | 1.090 | 16.4 | order |
| e5-4k-r6 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r6 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r6 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r6 | e5-gs32-r0.05-shared | 0 | ddr | 1.091 | 17.3 | order |
| e5-4k-r7 | e5-gs64-r0.05-cdw2 | 0 | ddr | 1.060 | 16.4 | order |
| e5-4k-r7 | e5-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5-4k-r7 | e5-gs64-r0.05-cdw4 | 0 | ddr | 1.056 | 16.4 | order |
| e5-4k-r7 | e5-gs64-r0.05-shared | 0 | ddr | 1.091 | 16.4 | order |
| e5-4k-r7 | e5-gs32-r0.05-cdw2 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r7 | e5-gs32-r0.05-cdw3 | 0 | ddr | 1.059 | 17.3 | order |
| e5-4k-r7 | e5-gs32-r0.05-cdw4 | 0 | ddr | 1.056 | 17.3 | order |
| e5-4k-r7 | e5-gs32-r0.05-shared | 0 | ddr | 1.092 | 17.3 | order |
| e5c-4k-r1 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.062 | 17.3 | order |
| e5c-4k-r1 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.057 | 16.4 | order |
| e5c-4k-r2 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.058 | 16.4 | order |
| e5c-4k-r2 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5c-4k-r3 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5c-4k-r3 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.056 | 16.4 | order |
| e5c-4k-r4 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.061 | 17.3 | order |
| e5c-4k-r4 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.057 | 16.4 | order |
| e5c-4k-r5 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.059 | 16.4 | order |
| e5c-4k-r5 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.059 | 17.3 | order |
| e5c-4k-r6 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.058 | 16.4 | order |
| e5c-4k-r6 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| e5c-4k-r7 | e5c-gs64-r0.05-cdw3 | 0 | ddr | 1.061 | 16.4 | order |
| e5c-4k-r7 | e5c-gs32-r0.05-cdw3 | 0 | ddr | 1.058 | 17.3 | order |
| hbmx-2m-r1 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.458 | 276.9 | order |
| hbmx-2m-r2 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.457 | 287.6 | order |
| hbmx-2m-r3 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.457 | 286.9 | order |
| hbmx-2m-r4 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.456 | 289.0 | order |
| hbmx-2m-r5 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.457 | 281.8 | order |
| hbmx-2m-r6 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.457 | 280.5 | order |
| hbmx-2m-r7 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.457 | 279.5 | order |
| hbmx-4k-r1 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.447 | 299.3 | order |
| hbmx-4k-r2 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.448 | 299.3 | order |
| hbmx-4k-r3 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.447 | 298.4 | order |
| hbmx-4k-r4 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.448 | 298.2 | order |
| hbmx-4k-r5 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.448 | 298.5 | order |
| hbmx-4k-r6 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.448 | 299.1 | order |
| hbmx-4k-r7 | hbmx-S1-pf16384-hint2 | 0 | hbm | 1.448 | 297.4 | order |

### Content of the regions: pseudo-random against all-zero data (same reads, 2m pages, per-socket GB/s)

| config | combined GB/s | core GHz | package W | reps |
|---|---|---|---|---|
| fcrandom-ddr56 | 262.3 [262.1-262.6] | 2.28 [2.17-2.36] | 352 | 7 |
| fczero-ddr56 | 262.8 [262.6-262.9] | 2.40 [2.37-2.56] | 354 | 7 |
| fcrandom-gemv32-act52 | 423.3 [411.9-428.8] | 1.92 [1.84-2.03] | 355 | 7 |
| fczero-gemv32-act52 | 444.4 [443.2-450.0] | 1.99 [1.97-2.07] | 353 | 7 |
| fcrandom-gemv32-act56 | 406.0 [404.3-406.9] | 1.99 [1.99-2.02] | 352 | 7 |
| fczero-gemv32-act56 | 419.1 [415.0-422.5] | 2.16 [2.13-2.20] | 351 | 7 |
| fcrandom-gemv64-act52 | 421.8 [410.1-439.1] | 1.88 [1.86-2.17] | 354 | 7 |
| fczero-gemv64-act52 | 444.1 [439.0-452.7] | 2.04 [1.96-2.08] | 351 | 7 |
| fcrandom-gemv64-act56 | 402.3 [400.5-406.8] | 1.97 [1.95-2.04] | 352 | 7 |
| fczero-gemv64-act56 | 416.7 [415.3-423.8] | 2.17 [2.14-2.20] | 353 | 7 |
| fcrandom-hbm56 | 565.8 [559.6-573.6] | 1.64 [1.61-1.73] | 352 | 7 |
| fczero-hbm56 | 600.9 [595.7-609.3] | 1.75 [1.59-1.95] | 351 | 7 |
| fcrandom-inter-1-0 | 565.2 [551.3-572.9] | 1.80 [1.59-2.00] | 348 | 7 |
| fczero-inter-1-0 | 609.0 [604.7-613.1] | 1.84 [1.78-1.91] | 348 | 7 |
| fcrandom-inter-4-1 | 566.2 [556.8-572.0] | 1.69 [1.54-1.82] | 348 | 7 |
| fczero-inter-4-1 | 598.6 [593.4-605.4] | 1.77 [1.60-1.87] | 347 | 7 |
| fcrandom-shared-4-1 | 559.0 [554.4-564.5] | 1.61 [1.53-1.73] | 351 | 7 |
| fczero-shared-4-1 | 598.5 [591.9-612.0] | 1.70 [1.62-1.74] | 351 | 7 |
| fcrandom-split28-28 | 497.1 [494.2-501.4] | 1.32 [1.23-1.45] | 351 | 7 |
| fczero-split28-28 | 519.4 [513.1-524.8] | 1.40 [1.34-1.51] | 351 | 7 |
| fcrandom-split48-8 | 555.5 [550.3-558.5] | 1.47 [1.41-1.61] | 352 | 7 |
| fczero-split48-8 | 584.9 [578.6-591.0] | 1.47 [1.41-1.58] | 352 | 7 |

### 5. Data content (what is and is not recorded)

* Jobs A, B and C (commits 5968de4 and 87f99a7) have no `--fill` option: the tier regions of E1, E2, E5, E6 and the latency runs were always filled by the socket's own workers with a pseudo-random pattern
  (`mix64(i) & 0x7f7f...`), and the GEMV shard with int8 values in [-127, 127] from a linear congruential generator and scales 0.002 + 0.0001 x ((row + group) mod 7). The interleaved E3/E4 region of job B was only touched (one byte per page), i.e. zero-filled.
* From commit 1042c61 on, every process prints an `args` event with its command line, the fill and the shuffle option: all 119 processes of jobs 5924010, 5924011 and 5925935 recorded `fill = random` and a shuffled configuration order. Job D (commit fb50e13) took `--fill` from the job script (`FILL`, default `random`) for every process, and `fillcmp` overrode it per process (`--fill random` or `--fill zero`). The exported job environment and
  `environment.txt` of job D do not record `FILL`, and the process command line is not in its files: **the fill of the E3, E4 and E5c runs of job D is therefore not recorded in the results.**
  What supports it: the code default (`fill = 0`, random, at that commit and the script default), and the data: the all-HBM point of the rerun E3 (562.1 [555.3-568.5] GB/s, 2 MiB) equals
  `fcrandom-inter-1-0` (565.2 [551.3-572.9]) and differs from `fczero-inter-1-0` (609.0 [604.7-613.1]) and from the zero-filled E3 of job B (602.7 [598.3-633.3]); the E4 HBM-only points (1127.8 [1102.1-1148.8])
  equal twice the random-data E1 rate. Commit 1042c61 added the `args` event; the second-round jobs have it.
* The GEMV runs of every job use random weights (zero only in the `fczero-gemv*` points).

### 6. Other checks

* **Which timer.** GB/s in all tables are the sums of per-worker bytes / worker duration (documented in the main document); bytes / (real_end - real_begin) differs by up to 1-3% because it includes the start lead, warm-up and the join.
* **Package power per socket** (counters): single-socket runs: socket 0 348-355 W, socket 1 160-200 W (no workers); E4: socket 0 / socket 1 352-355 W each. DRAM power per socket 22 W (HBM-only) to 74 W (DDR-only).
* **Core clock**: cycles / reference cycles x 1.9 GHz over the interior intervals of the burst, socket 0 (details and the reconciliation with turbostat in the main document, section 6). Turbostat data are in the results directory of the frequency job (`raw/freq.turbostat.txt`,
  every line prefixed by its wall-clock second).
* **UPI**: flits are counted as `unc_upi_rxl_flits.all_data` and `unc_upi_txl_flits.all_data`; the conversion to bytes assumes 64/9 bytes of payload per data flit (not verified on this part); the main document gives flits per second as well.
* **Replication**: node B (job 5916213, file order) E1 points differ from node A by -1.6% to +0.9%; its E5 all-HBM points agree within 2% (405.7 against 401-405 at 2 MiB, 444.1 against 443.6-447.2 at 4 KiB). The shuffled replication (job 5924011) is in the main document, sections 1, 5 and 8; its counters close at 0.998-1.001 (HBM) and 1.00-1.01 (DDR) with the same attribution method.
* **Which timer** (see the main document, section 5.2): worker-clock rates are in all tables; the wall-clock rate uses the same measured bytes and starting point over the wall time to the end of the window. For old results the measured bytes are rate x mean worker duration and the start offset is the warm-up (two warm-up passes for the GEMV).
* **e5alias HBM CAS ratio**: median 0.998 per window and tier. Two configurations read 2-4% fewer bytes from HBM than the GEMV counted: the 64 KiB-skew windows (0.977 gs64, 0.957 gs32), because the shifted ranges of neighbouring workers overlap and the overlap hits in the L3; their bandwidth is therefore slightly overestimated. The 4 KiB-skew windows close at 0.998.
* **NTA windows**: the 1.45 counter ratio of the NTA-hint windows is the same in 26 windows of the base and E6 processes and 14 of the extended sweep, in both page sizes and every repetition and in processes with different neighbouring windows, so it is not a burst mis-attribution.
* **E4 interleaved UPI**: in the 2 MiB runs the median UPI traffic is 0.75 GB/s (node B 0.39 GB/s) against 0.12-0.2 GB/s for the other configurations. The spike (up to 2242 Mflit/s in one interval) sits in the intervals next to the window, where the 32 GiB regions are built and released (that phase has less than 6 GB/s of memory traffic and is not part of the window's burst), but some repetitions still contain it in the interior; this is unresolved. 11 of 14 E4 4 KiB interleaved windows (node A) have no counters because the window's burst merged with the allocation burst.
* **Alignment test** (`e5off`): 2 MiB medians span 0.4%, 4 KiB medians 2.2% (gs64) and 1.8% (gs32) with the 4 KiB offset lowest; ranges overlap.

### 7. Reproduction

`ROOT=<staged tree> OUT=<new dir> PYTHON=<python> STAGES="smoke base e1 ..." sbatch scripts/concurrent-tier.sbatch` (see the header of the script; `DRY_RUN=1` prints the commands). Summaries:
`python3 tools/concurrent_tier.py summarize DIR [DIR...] [--zero-fill DIR] -o OUT`; replication: `tools/concurrent_tier.py replicate-check DIR_A DIR_B`.
