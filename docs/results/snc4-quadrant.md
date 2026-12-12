# SNC4 against Quadrant: domain-aware tensor parallelism on a Flat Xeon Max node

**Status: run (9-10 December 2026, jobs 6042773 and 6054715 to 6054719, engine `3391d46` on `feat/snc4-domains`, node E in
Flat/SNC4).** The Quadrant reference is the same machine before the maintenance of 4 December 2026 (node B in the earlier
documents, then Flat/Quadrant), measured on 2-4 December with engine `b227bf5`. Gates, launches and checks:
[the validation record](snc4-quadrant.md#validation-record). Design: [snc4-design.md](../research/snc4-design.md). Data:
[data/snc4-quadrant.tsv](data/snc4-quadrant.tsv) (one row per cell and metric).

Every number is labelled **measured** (recorded by the benchmark harness or the engine: a request, a run's median over its
measured requests, a counter or a sysfs value), **derived** (arithmetic on measured values: medians of launches, ratios,
ranges), **modelled** (arithmetic that uses a model figure, such as the 7.97 GB of weights per 8B gs64 token of
`tools/hybrid_limits.py`, or that combines two different processes) or **estimated** (a prediction or an unverified
factor). A range is [min-max].

Three arms per cell, all Llama 3.1 Q8_0 gs32 checkpoints at the engine's default settings:

| Arm | Node mode | Ranks | Placement of a rank's regions |
| --- | --- | --- | --- |
| Quadrant (`Q`) | Flat/Quadrant | 1 per socket (56 cores) | the socket's HBM (or DDR) node; the hardware interleaves addresses over the four HBM stacks |
| SNC4 socket ranks (`sock`) | Flat/SNC4 | 1 per socket (56 cores), `LLAMA_TP_UNIT=socket` | page-granular `MPOL_INTERLEAVE` over the socket's four HBM (or DDR) nodes: about 3/4 of the pages on other tiles |
| SNC4 domain ranks (`dom`) | Flat/SNC4 | 4 per socket (14 cores each), `LLAMA_TP_UNIT=domain` | the rank's own domain's HBM (or DDR) node |

Placements: 8B `hbm-only` and `ddr`; 70B `hybrid` (planner HBM/DDR split, packed copies in DDR) and `ddr`. One socket (1S)
and two sockets (2S). A cell is named model, placement, sockets and shape (prompt x generated tokens); `prefill N` is an
N-token prompt with one generated token.

## Answer

**On node E, a dual-socket Xeon Max 9480 in Flat mode, SNC4 run by domain-aware tensor parallelism beats Quadrant in
decode wherever the weights stream from HBM, at the engine's default settings, and does not win in prefill.** Decode by
context (measured medians, derived ratios domain / Quadrant): 8B HBM on one socket 57.81 against 49.22 tok/s (1.175) at a
128-token prompt and 1.163 at 8192 tokens; on two sockets 1.103 and 1.106 (class B reference); 70B hybrid 1.117 on one
socket and 1.154 / 1.134 at 128 / 8192 tokens on two (class B). Where the bytes come from DDR the gain is small or absent:
8B DDR one socket 1.054 and 1.047; 8B DDR two sockets at 32768 tokens (1.016) and every 70B DDR cell (0.990-1.005) are
parity, not resolved. Energy per output token follows decode speed, because every active package runs at its 350 W limit:
Quadrant / domain J/token 1.178 on 8B HBM one socket (15% less energy), 1.122 on 70B hybrid one socket, parity on 70B
DDR. Prefill and TTFT (the TTFT ratio equals the prefill ratio in the prefill cells): on one socket, 8B HBM prefill is 5.3%
and 3.8% faster at 2048 and 8192 prompt tokens (resolved, but about twice the only known Quadrant prefill repeat spread
of 1.9% and the size of the tree and firmware confound: a small gain, weak); 70B hybrid, 70B DDR and 8B DDR at 8192
tokens are parity, not resolved; a 512-token 8B DDR prompt is 11% slower (0.885). On two sockets prefill is 7-15% slower
in most cells, but the SNC4 socket-rank arm, which has Quadrant's rank count, loses too, and the engine's two-rank prefill
reduction changed between the two trees, so that loss is not attributable to SNC4. The gain exists only with domain
ranks: SNC4 run by socket ranks decodes 12-32% slower than Quadrant (socket / Quadrant 0.68-0.88). Main confounds: the
Quadrant reference is one pre-maintenance measurement series on an older engine tree (`b227bf5` against `3391d46`;
microcode and BIOS before the maintenance unrecorded), mostly one launch per cell; the two-socket references are class B
(no invariance run of the changed two-rank exchange); neither "hardware" (socket ranks against Quadrant) nor "software"
(domain against socket ranks) isolates what its name says; and against the best Quadrant configuration on file the 70B
hybrid one-socket margin largely closes (1.016 against the row split). The decode effects (10-18%) are much larger than
these confounds; effects below about 3-5% are not.

## Headline cells

Decode tok/s and gross J per output token (RAPL package + DRAM, both sockets) of the four headline cells, five launches per
SNC4 arm. Values are medians of the launch medians [min-max of the launch medians] (derived from measured per-launch
medians); a Quadrant cell with one launch has the min-max of its own measured requests, a narrower kind of spread, so
every call against it is weaker. Ratios are derived and oriented so that above 1 means the first-named arm is better
(throughput arm / Quadrant, J/token Quadrant / arm). "Beyond var." is yes when the two ranges do not overlap; "Resolved"
adds that an effect below 3% against a single-launch Quadrant reference, or in a prefill-type metric, is parity, not
resolved ([Method](snc4-quadrant.md#method)). The software ratio's range is the min-max of the per-launch ratios of the
same job (paired); its beyond-variability flag uses the unpaired launch ranges.

| Cell | Class | Metric | Quadrant (launches) | SNC4 socket | SNC4 domain | Total: domain / Quadrant | Beyond var. | Resolved | Hardware: socket / Quadrant | Beyond var. | Resolved | Software: domain / socket (paired) | Beyond var. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8B hbm-1s 128x512 | A | decode tok/s | 49.22 [49.08-49.26] (5) | 34.36 [34.17-34.45] | 57.81 [57.70-57.89] | 1.175 [1.171-1.180] | yes | yes | 0.698 [0.694-0.702] | yes | yes | 1.683 [1.679-1.691] | yes |
| 8B hbm-1s 128x512 | A | J/token | 11.22 [11.20-11.25] (5) | 16.35 [16.33-16.50] | 9.528 [9.517-9.551] | 1.178 [1.173-1.182] | yes | yes | 0.686 [0.679-0.689] | yes | yes | 1.716 [1.714-1.731] | yes |
| 8B hbm-2s 128x512 | B | decode tok/s | 84.13 [83.99-84.26] (2) | 61.54 [61.30-61.65] | 92.79 [92.37-92.86] | 1.103 [1.096-1.106] | yes | yes | 0.731 [0.727-0.734] | yes | yes | 1.508 [1.498-1.511] | yes |
| 8B hbm-2s 128x512 | B | J/token | 8.820 [8.805-8.836] (2) | 12.06 [12.04-12.11] | 8.000 [7.988-8.030] | 1.102 [1.096-1.106] | yes | yes | 0.731 [0.727-0.734] | yes | yes | 1.508 [1.500-1.512] | yes |
| 70B hybrid-1s 128x128 | A | decode tok/s | 4.863 [4.862-4.884] (1) | 3.293 [3.268-3.297] | 5.430 [5.421-5.444] | 1.117 [1.110-1.120] | yes | yes | 0.677 [0.669-0.678] | yes | yes | 1.649 [1.647-1.662] | yes |
| 70B hybrid-1s 128x128 | A | J/token | 119.0 [119.0-119.0] (1) | 174.6 [174.3-175.8] | 106.1 [105.7-106.2] | 1.122 [1.120-1.126] | yes | yes | 0.682 [0.677-0.683] | yes | yes | 1.645 [1.643-1.657] | yes |
| 70B hybrid-2s 128x128 | B | decode tok/s | 10.23 [10.19-10.23] (1) | 7.561 [7.537-7.570] | 11.81 [11.77-11.81] | 1.154 [1.151-1.159] | yes | yes | 0.739 [0.737-0.743] | yes | yes | 1.562 [1.558-1.566] | yes |
| 70B hybrid-2s 128x128 | B | J/token | 72.70 [72.59-72.81] (1) | 98.24 [98.07-98.54] | 62.97 [62.89-63.10] | 1.155 [1.150-1.158] | yes | yes | 0.740 [0.737-0.742] | yes | yes | 1.560 [1.557-1.567] | yes |

Class A: a 1S cell; its one-rank path is unchanged between the trees except for the struct layout and one branch per
barrier (diff review), so the reference is like for like. Class B: a 2S cell; the two-rank exchange changed between the
trees and no invariance run was made on a Quadrant node, so no verdict rests on 2S cells alone ([Confounds](snc4-quadrant.md#confounds)).
70B hybrid-1s: the domain arm held 60 weight layers in HBM against 61 for the socket arm (`placement_report.json`), which
biases the comparison against the domain arm. For the 70B hybrid-2s Quadrant reference, the protocol-matched launch is
used; with all three Quadrant runs of that cell the decode ratio is 1.156 [1.151-1.160] (derived).

## Full results

Every cell, metric and arm is in [data/snc4-quadrant.tsv](data/snc4-quadrant.tsv) (columns: the three medians with min and
max, the three ratios with their ranges, the beyond-variability and resolved flags, class, label and note). The tables
below give decode tok/s of every decode-type cell and prefill tok/s with TTFT of every prefill cell, with the same columns
as the headline table ("B.v." = beyond variability, "Res." = resolved).

### Decode tok/s

The decode, depth and shape cells: decode at about 128-640 positions (128-token prompts), at 8192 and at 32768 positions.

| Cell (prompt x generated) | Class | Quadrant (launches) | SNC4 socket | SNC4 domain | Total | B.v. | Res. | Hardware | B.v. | Res. | Software (paired) | B.v. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8B hbm-1s 128x512 | A | 49.22 [49.08-49.26] (5) | 34.36 [34.17-34.45] | 57.81 [57.70-57.89] | 1.175 [1.171-1.180] | yes | yes | 0.698 [0.694-0.702] | yes | yes | 1.683 [1.679-1.691] | yes |
| 8B hbm-1s 8192x128 | A | 36.91 [36.90-37.08] (1) | 26.82 [26.67-26.83] | 42.94 [42.85-42.95] | 1.163 [1.156-1.164] | yes | yes | 0.727 [0.719-0.727] | yes | yes | 1.601 [1.597-1.610] | yes |
| 8B hbm-2s 128x512 | B | 84.13 [83.99-84.26] (2) | 61.54 [61.30-61.65] | 92.79 [92.37-92.86] | 1.103 [1.096-1.106] | yes | yes | 0.731 [0.727-0.734] | yes | yes | 1.508 [1.498-1.511] | yes |
| 8B hbm-2s 8192x1024 | B | 63.25 [63.01-63.35] (1) | 47.39 [47.37-47.42] | 69.94 [69.81-70.24] | 1.106 [1.102-1.115] | yes | yes | 0.749 [0.748-0.753] | yes | yes | 1.476 [1.474-1.481] | yes |
| 8B ddr-1s 128x512 | A | 27.68 [27.57-27.79] (2) | 24.35 [24.22-24.39] | 29.19 [29.17-29.23] | 1.054 [1.049-1.060] | yes | yes | 0.880 [0.872-0.884] | yes | yes | 1.199 [1.196-1.205] | yes |
| 8B ddr-1s 8192x1024 | A | 21.55 [21.49-21.58] (1) | 18.83 [18.80-19.00] | 22.57 [22.57-22.57] | 1.047 [1.046-1.050] | yes | yes | 0.874 [0.871-0.884] | yes | yes | 1.199 [1.188-1.201] | yes |
| 8B ddr-2s 32768x128 | B | 24.92 [24.83-24.92] (1) | 20.12 [20.06-20.20] | 25.31 [25.27-25.37] | 1.016 [1.014-1.022] | yes | no | 0.808 [0.805-0.814] | yes | yes | 1.258 [1.251-1.265] | yes |
| 70B hybrid-1s 128x128 | A | 4.863 [4.862-4.884] (1) | 3.293 [3.268-3.297] | 5.430 [5.421-5.444] | 1.117 [1.110-1.120] | yes | yes | 0.677 [0.669-0.678] | yes | yes | 1.649 [1.647-1.662] | yes |
| 70B hybrid-2s 128x128 | B | 10.23 [10.19-10.23] (1) | 7.561 [7.537-7.570] | 11.81 [11.77-11.81] | 1.154 [1.151-1.159] | yes | yes | 0.739 [0.737-0.743] | yes | yes | 1.562 [1.558-1.566] | yes |
| 70B hybrid-2s 8192x128 | B | 9.022 [8.861-9.023] (1) | 6.832 [6.806-6.842] | 10.23 [10.23-10.26] | 1.134 [1.133-1.158] | yes | yes | 0.757 [0.754-0.772] | yes | yes | 1.498 [1.495-1.508] | yes |
| 70B ddr-1s 128x128 | A | 3.197 [3.196-3.198] (1) | 2.294 [2.292-2.295] | 3.214 [3.024-3.216] | 1.005 [0.946-1.006] | no | no | 0.718 [0.717-0.718] | yes | yes | 1.401 [1.318-1.402] | yes |
| 70B ddr-2s 128x128 | B | 5.967 [5.962-5.971] (1) | 5.036 [5.030-5.039] | 5.906 [5.904-5.913] | 0.990 [0.989-0.992] | yes | no | 0.844 [0.842-0.845] | yes | yes | 1.173 [1.173-1.174] | yes |
| 70B ddr-2s 8192x128 | B | 5.337 [5.320-5.343] (1) | 4.595 [4.592-4.598] | 5.319 [5.313-5.326] | 0.997 [0.994-1.001] | no | no | 0.861 [0.859-0.864] | yes | yes | 1.158 [1.157-1.158] | yes |

The 70B ddr-1s domain range reaches down to 3.024 because one launch had two slow requests (3.024 and 2.931 against 3.215
in the other launches, measured); that is why its total ratio is not beyond variability. Scaling side row (not in the
table above): two domain ranks of 14 cores on one socket (`LLAMA_DOMAINS_PER_SOCKET=2`) against Quadrant on 28 cores,
8B HBM 128x512: 36.45 [36.42-36.63] against 33.95 tok/s, 1.074 [1.071-1.083] (class A, one Quadrant launch). It is not like
for like in memory: the two domain ranks read two of the socket's four HBM stacks, Quadrant on 28 cores all four.

![Decode tok/s by cell and arm](../figures/snc4-quadrant-decode-by-context.svg)

### Prefill tok/s and TTFT

The prefill cells (one generated token): prefill tok/s = prompt tokens / TTFT, so the TTFT ratio is the same number.
TTFT values are medians in seconds (measured per launch, derived median).

| Cell | Class | Quadrant (launches) | SNC4 socket | SNC4 domain | TTFT s, Q / sock / dom | Total | B.v. | Res. | Hardware | B.v. | Res. | Software (paired) | B.v. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8B hbm-1s prefill 2048 | A | 1134 [1133-1166] (1) | 1128 [1124-1146] | 1194 [1180-1201] | 1.807 / 1.815 / 1.715 | 1.053 [1.013-1.060] | yes | yes | 0.995 [0.965-1.012] | no | no | 1.058 [1.030-1.068] | yes |
| 8B hbm-1s prefill 8192 | A | 961.9 [961.8-964.1] (1) | 940.2 [939.8-943.2] | 998.4 [984.0-1002] | 8.516 / 8.713 / 8.205 | 1.038 [1.021-1.042] | yes | yes | 0.977 [0.975-0.981] | yes | no | 1.062 [1.047-1.066] | yes |
| 8B hbm-2s prefill 512 | B | 2145 [2077-2167] (1) | 2033 [1909-2044] | 2004 [1932-2061] | 0.2387 / 0.2519 / 0.2555 | 0.934 [0.891-0.992] | yes | yes | 0.948 [0.881-0.984] | yes | yes | 0.986 [0.945-1.049] | no |
| 8B hbm-2s prefill 2048 | B | 2113 [2014-2138] (1) | 1950 [1927-1980] | 1944 [1917-1970] | 0.9691 / 1.050 / 1.053 | 0.920 [0.897-0.978] | yes | yes | 0.923 [0.902-0.983] | yes | yes | 0.997 [0.982-1.022] | no |
| 8B ddr-1s prefill 512 | A | 1216 [1129-1256] (1) | 1191 [1170-1196] | 1077 [1016-1102] | 0.4210 / 0.4300 / 0.4754 | 0.885 [0.809-0.976] | yes | yes | 0.979 [0.932-1.060] | no | no | 0.904 [0.853-0.921] | yes |
| 8B ddr-1s prefill 8192 | A | 935.1 [931.6-935.5] (1) | 909.0 [908.8-912.9] | 929.6 [926.3-930.7] | 8.761 / 9.012 / 8.812 | 0.994 [0.990-0.999] | yes | no | 0.972 [0.971-0.980] | yes | no | 1.023 [1.019-1.023] | yes |
| 8B ddr-2s prefill 512 | B | 2077 [1973-2098] (1) | 1758 [1710-1819] | 1757 [1676-1768] | 0.2466 / 0.2912 / 0.2914 | 0.846 [0.799-0.896] | yes | yes | 0.847 [0.815-0.922] | yes | yes | 1.000 [0.921-1.028] | no |
| 8B ddr-2s prefill 8192 | B | 1603 [1597-1606] (1) | 1541 [1538-1550] | 1489 [1481-1490] | 5.110 / 5.315 / 5.502 | 0.929 [0.922-0.933] | yes | yes | 0.962 [0.958-0.970] | yes | yes | 0.966 [0.962-0.966] | yes |
| 70B hybrid-1s prefill 2048 | A | 134.7 [133.8-134.8] (1) | 133.3 [131.0-133.4] | 137.6 [123.6-140.4] | 15.20 / 15.37 / 14.88 | 1.021 [0.917-1.049] | no | no | 0.989 [0.972-0.997] | yes | no | 1.033 [0.927-1.052] | no |
| 70B hybrid-2s prefill 2048 | B | 248.0 [247.9-248.5] (1) | 238.5 [220.3-240.1] | 223.5 [209.9-227.2] | 8.258 / 8.586 / 9.163 | 0.901 [0.845-0.916] | yes | yes | 0.962 [0.887-0.969] | yes | yes | 0.937 [0.937-0.953] | no |
| 70B hybrid-2s prefill 8192 | B | 204.1 [203.3-204.3] (1) | 213.6 [204.0-214.1] | 206.7 [194.2-208.7] | 40.14 / 38.35 / 39.64 | 1.013 [0.951-1.027] | no | no | 1.047 [0.999-1.053] | no | no | 0.968 [0.952-0.977] | no |
| 70B ddr-1s prefill 2048 | A | 133.6 [133.5-134.0] (1) | 129.0 [128.8-130.2] | 131.5 [130.5-132.7] | 15.33 / 15.88 / 15.58 | 0.984 [0.974-0.994] | yes | no | 0.966 [0.961-0.975] | yes | yes | 1.020 [1.010-1.031] | yes |
| 70B ddr-2s prefill 2048 | B | 239.2 [238.0-240.2] (1) | 225.8 [201.3-226.2] | 212.5 [196.6-213.6] | 8.564 / 9.071 / 9.635 | 0.889 [0.818-0.898] | yes | yes | 0.944 [0.838-0.950] | yes | yes | 0.941 [0.941-0.976] | no |

SNC4 prefill launches have single outliers of 5-12% (measured; for example the second launch of the 70B hybrid-1s domain
arm, 123.6 against a median of 137.6 tok/s); all are kept. TTFT and prefill tok/s of the decode-type cells are in the data
file but no conclusion is drawn from them: at a 128-token prompt TTFT is bimodal in both modes (the Quadrant 8B hbm-2s
128x512 reference spans 1006-1966 prefill tok/s within one run, measured), and the 70B hybrid-2s 128x128 TTFT ratio changes
sign with the choice of Quadrant launches (1.048 protocol-matched, 0.954 with all three, derived).

![Prefill tok/s by prompt](../figures/snc4-quadrant-prefill-by-prompt.svg)

![TTFT by prompt](../figures/snc4-quadrant-ttft-by-prompt.svg)

## Decomposition: total, hardware, software

The campaign brief defined three comparisons, and the tables keep its names:

- **total** = SNC4 domain ranks against Quadrant;
- **hardware** = SNC4 socket ranks against Quadrant;
- **software** = SNC4 domain ranks against SNC4 socket ranks, in the same job.

For the central ratios total = hardware x software exactly (ratios of the same medians). Derived ranges over the cells:

| Workload | Total (domain / Q) | Hardware (socket / Q) | Software (domain / socket) |
| --- | --- | --- | --- |
| Decode, HBM-resident weights (8B HBM, 70B hybrid) | 1.103-1.175 | 0.677-0.757 | 1.476-1.683 |
| Decode, DDR-resident weights | 0.990-1.054 | 0.718-0.880 | 1.158-1.401 |
| Prefill, 1S (class A) | 0.885-1.053 | 0.966-0.995 | 0.904-1.062 |
| Prefill, 2S (class B) | 0.846-1.013 | 0.847-1.047 | 0.937-1.000 |

SNC4 with socket ranks is slower than Quadrant in every decode cell; domain ranks are 1.16-1.68 times faster than socket
ranks in the same job. The net SNC4 gain exists only with domain ranks.

![Decomposition of every cell](../figures/snc4-quadrant-decomposition.svg)

### What each comparison contains

The arms differ in more than one thing, and no arm of this campaign isolates the clustering mode. The missing arm is a
socket rank whose rows are first-touched on each thread's own domain.

- **Socket ranks against Quadrant ("hardware")** contains (1) the clustering mode; (2) the memory placement: the socket
  rank's pages are interleaved by the OS (`MPOL_INTERLEAVE`, 4 KiB pages or 2 MiB transparent huge pages) over the socket's
  four HBM nodes (8B HBM: nodes 8-11) or four HBM and four DDR nodes (70B hybrid), where Quadrant interleaves in hardware at
  fine granularity over the four stacks; (3) the engine tree (`3391d46` against `b227bf5`) and the harness commit; (4) the
  firmware (after against before the 4 December maintenance); (5) the date, one week apart. It is not "the hardware": it
  contains a placement choice a socket-rank engine on SNC4 need not make.
- **Domain ranks against socket ranks ("software")**: same job, tree and firmware, launches interleaved; they differ in
  (1) the rank split (4 ranks of 14 cores per socket against one of 56); (2) memory locality (each domain rank reads its
  own tile's memory, the socket rank 3/4 remote-tile pages); (3) the reduction (two-level for 4 and 8 ranks against none
  on 1S and the interleaved two-rank reduction on 2S); (4) the team size per barrier (14 against 56). Locality is the
  point of SNC4, so this comparison contains most of SNC4's hardware benefit, not only software.
- **Domain ranks against Quadrant ("total")**: all of the above. Mitigating evidence for the tree and firmware confounds:
  the domain arm on one socket and Quadrant on one socket run at the same busy clock and package power (1.84 GHz, 507-508 W
  for both sockets, measured), and the decode effects (10-18%) are much larger than the tree difference the diff review
  expects ("decode within noise", estimated). For effects below about 5% (the 1S prefill gains) the confound is as large
  as the effect.

Bytes moved per token are the same in all three arms (measured, [Memory traffic](snc4-quadrant.md#memory-traffic)).

## Bandwidth (gate G3) and energy

### Per-domain bandwidth

Bring-up job, `STAGE=bandwidth` (job 6042495, engine `3391d46`): 8B Q8_0 gs64 decode with 14 workers bound to one CPU node
and the checkpoint on one NUMA node (`file` placement), three repeats per cell. GB/s is **modelled**: the measured decode
tok/s times the 7.97 GB of weights per token. It is not a STREAM-type memory bandwidth. In the all-eight stages the first
repeat did not run concurrently (its eight decode windows were staggered by 4-9 s, measured), so those stages use repeats 2
and 3 only (concurrent for 7.1-7.3 s on HBM and 15.7 s on DDR).

| Stage | CPU node | Memory node | Decode tok/s, median [min-max] (measured, derived) | GB/s per domain (modelled) | Of local (derived) |
| --- | --- | --- | --- | --- | --- |
| Local HBM, each domain | 0-7 | 8-15 | 21.59-22.34 (medians of the eight nodes) | 172.1-178.1 | 1 |
| Local DDR, each domain | 0-7 | 0-7 | 8.172-8.207 | 65.1-65.4 | 1 |
| Cross-tile HBM | 0 | 9 | 16.81 [16.81-16.81] | 134.0 | 0.77 |
| Cross-tile HBM | 0 | 10 | 13.96 [13.95-13.96] | 111.2 | 0.64 |
| Cross-tile HBM | 0 | 11 | 13.18 [13.17-13.18] | 105.0 | 0.61 |
| Cross-tile DDR | 0 | 1 | 8.150 [8.149-8.153] | 65.0 | 1.00 |
| Cross-socket HBM | 0 | 12 | 4.975 [4.968-4.984] | 39.7 | 0.23 |
| Cross-socket HBM | 0 | 15 | 4.241 [4.239-4.267] | 33.8 | 0.20 |
| Cross-socket DDR | 0 | 4 | 7.281 [7.280-7.289] | 58.0 | 0.89 |
| All eight HBM at once (repeats 2-3) | 0-7 | 8-15 | 16.71-17.65 | 133.2-140.7; sum 1102, 551 per socket | 0.79 of the sum of local |
| All eight DDR at once (repeats 2-3) | 0-7 | 0-7 | 8.055-8.107 | 64.2-64.6; sum 516 | 0.99 of the sum of local |

"Of local" for the cross-tile and cross-socket rows is against node 0's own local value (HBM node 8: 173.0, DDR node 0:
65.3 GB/s). The SLIT gives 14 for all three other-tile HBM nodes, but the modelled rates differ by tile (0.61-0.77).
HBM per domain loses about a fifth when all eight domains stream at once; DDR per domain does not degrade. For scale:
Quadrant's measured HBM read rate in the 8B 1S decode reference is 416 GB/s per socket (harness monitor, five runs
415-417, measured), and the published SNC4 literature value is 840 GB/s Triad per socket
([snc4-design.md](../research/snc4-design.md) section 1).

### Energy per token

Gross J per token (RAPL package + DRAM, both sockets summed; per output token in the decode-type cells, per prompt token
in the prefill cells), median [min-max] of launch medians (derived from measured per-launch values). The R3 launches carry
energy on two of their three measured requests (the third runs without perf), the R5 launches on all five.

| Cell | Class | Quadrant (launches) | SNC4 socket | SNC4 domain | Quadrant / domain | B.v. | Res. | Quadrant / socket | B.v. | Res. |
|---|---|---|---|---|---|---|---|---|---|---|
| 8B hbm-1s 128x512 | A | 11.22 (5) | 16.35 [16.33-16.50] | 9.528 [9.517-9.551] | 1.178 [1.173-1.182] | yes | yes | 0.686 [0.679-0.689] | yes | yes |
| 8B hbm-1s 8192x128 | A | 15.09 (1) | 20.91 [20.89-21.03] | 13.00 [12.95-13.01] | 1.161 [1.157-1.169] | yes | yes | 0.722 [0.716-0.724] | yes | yes |
| 8B hbm-2s 128x512 | B | 8.820 (2) | 12.06 [12.04-12.11] | 8.000 [7.988-8.030] | 1.102 [1.096-1.106] | yes | yes | 0.731 [0.727-0.734] | yes | yes |
| 8B hbm-2s 8192x1024 | B | 11.77 (1) | 15.67 [15.67-15.72] | 10.63 [10.59-11.27] | 1.107 [1.042-1.113] | yes | yes | 0.751 [0.747-0.752] | yes | yes |
| 8B ddr-1s 128x512 | A | 22.48 (2) | 25.49 [25.48-25.64] | 21.23 [21.20-21.24] | 1.059 [1.054-1.064] | yes | yes | 0.882 [0.873-0.885] | yes | yes |
| 8B ddr-1s 8192x1024 | A | 29.64 (1) | 32.55 [32.25-32.69] | 27.35 [27.35-27.35] | 1.084 [1.080-1.087] | yes | yes | 0.911 [0.904-0.922] | yes | yes |
| 8B ddr-2s 32768x128 | B | 33.27 (1) | 40.39 [40.31-40.41] | 32.68 [32.66-32.83] | 1.018 [1.012-1.021] | yes | no | 0.824 [0.822-0.827] | yes | yes |
| 70B hybrid-1s 128x128 | A | 119.0 (1) | 174.6 [174.3-175.8] | 106.1 [105.7-106.2] | 1.122 [1.120-1.126] | yes | yes | 0.682 [0.677-0.683] | yes | yes |
| 70B hybrid-2s 128x128 | B | 72.70 (1) | 98.24 [98.07-98.54] | 62.97 [62.89-63.10] | 1.155 [1.150-1.158] | yes | yes | 0.740 [0.737-0.742] | yes | yes |
| 70B hybrid-2s 8192x128 | B | 83.05 (1) | 108.8 [108.7-109.2] | 72.63 [72.50-72.66] | 1.143 [1.133-1.156] | yes | yes | 0.763 [0.754-0.771] | yes | yes |
| 70B ddr-1s 128x128 | A | 194.0 (1) | 265.0 [264.9-265.2] | 192.6 [192.4-205.8] | 1.008 [0.943-1.009] | no | no | 0.732 [0.732-0.733] | yes | yes |
| 70B ddr-2s 128x128 | B | 140.3 (1) | 163.6 [163.5-163.8] | 141.6 [141.4-141.7] | 0.991 [0.990-0.992] | yes | no | 0.858 [0.856-0.858] | yes | yes |
| 70B ddr-2s 8192x128 | B | 156.3 (1) | 179.0 [178.8-179.1] | 156.7 [156.5-156.8] | 0.997 [0.996-1.000] | no | no | 0.873 [0.871-0.875] | yes | yes |
| 8B hbm-1s prefill 2048 | A | 0.4845 (1) | 0.4900 [0.4849-0.4932] | 0.4572 [0.4545-0.4638] | 1.060 [1.043-1.067] | yes | yes | 0.989 [0.981-1.001] | no | no |
| 8B hbm-1s prefill 8192 | A | 0.5658 (1) | 0.5877 [0.5868-0.5889] | 0.5422 [0.5406-0.5509] | 1.044 [1.026-1.048] | yes | yes | 0.963 [0.960-0.965] | yes | yes |
| 8B hbm-2s prefill 512 | B | 0.3570 (1) | 0.3797 [0.3747-0.3905] | 0.3776 [0.3636-0.3953] | 0.945 [0.888-0.998] | yes | yes | 0.940 [0.899-0.968] | yes | yes |
| 8B hbm-2s prefill 2048 | B | 0.3606 (1) | 0.3877 [0.3777-0.3899] | 0.3862 [0.3854-0.3873] | 0.934 [0.903-0.964] | yes | yes | 0.930 [0.897-0.984] | yes | yes |
| 8B ddr-1s prefill 512 | A | 0.4699 (1) | 0.4992 [0.4809-0.5074] | 0.5243 [0.5201-0.5652] | 0.896 [0.804-0.934] | yes | yes | 0.941 [0.895-1.010] | no | no |
| 8B ddr-1s prefill 8192 | A | 0.5944 (1) | 0.6164 [0.6153-0.6165] | 0.6064 [0.6054-0.6098] | 0.980 [0.973-0.983] | yes | no | 0.964 [0.963-0.968] | yes | yes |
| 8B ddr-2s prefill 512 | B | 0.3748 (1) | 0.4321 [0.4192-0.4335] | 0.4504 [0.4384-0.4601] | 0.832 [0.812-0.858] | yes | yes | 0.868 [0.862-0.897] | yes | yes |
| 8B ddr-2s prefill 8192 | B | 0.4734 (1) | 0.4932 [0.4891-0.4935] | 0.5202 [0.5177-0.5215] | 0.910 [0.906-0.916] | yes | yes | 0.960 [0.958-0.969] | yes | yes |
| 70B hybrid-1s prefill 2048 | A | 4.072 (1) | 4.127 [4.125-4.199] | 3.946 [3.864-4.412] | 1.032 [0.919-1.058] | no | no | 0.987 [0.965-0.991] | yes | no |
| 70B hybrid-2s prefill 2048 | B | 3.019 (1) | 3.141 [3.120-3.389] | 3.385 [3.295-3.574] | 0.892 [0.844-0.916] | yes | yes | 0.961 [0.890-0.968] | yes | yes |
| 70B hybrid-2s prefill 8192 | B | 3.671 (1) | 3.498 [3.492-3.678] | 3.588 [3.578-3.859] | 1.023 [0.949-1.028] | no | no | 1.050 [0.996-1.053] | no | no |
| 70B ddr-1s prefill 2048 | A | 4.136 (1) | 4.311 [4.264-4.313] | 4.238 [4.206-4.266] | 0.976 [0.968-0.985] | yes | no | 0.959 [0.957-0.972] | yes | yes |
| 70B ddr-2s prefill 2048 | B | 3.177 (1) | 3.357 [3.353-3.761] | 3.607 [3.601-3.897] | 0.881 [0.812-0.886] | yes | yes | 0.946 [0.841-0.951] | yes | yes |

- **Power limit.** Every active package runs at its package power limit in every arm (348.9-349.6 W RAPL in the
  profiled runs, measured; the 350 W limit is the earlier record, not read from the MSRs in this campaign). So energy per
  token follows time per token: the Quadrant / domain energy ratio is within 5% of the decode ratio in all 13 decode
  cells (at most 3.5%) and within 2.1% of the prefill ratio in every prefill cell (derived). SNC4 socket ranks cost more energy per output
  token than Quadrant in every decode cell (0.68-0.91).
- **The idle socket.** On one socket, J/token includes the idle second package (RAPL is summed over both sockets), so
  the absolute value is not the active socket alone. Its draw differs by arm (package power of socket 1 in the decode
  window, derived from measured RAPL; Quadrant from the same reference runs):

| 1S decode cell | Socket 1, W: Q / socket / domain | Q - domain, as a share of Q's gross power |
| --- | --- | --- |
| 8B hbm-1s 128x512 | 159.2 / 170.5 / 158.5 | +0.7 W, +0.1% |
| 8B hbm-1s 8192x128 | 165.7 / 168.0 / 163.9 | +1.8 W, +0.3% |
| 8B ddr-1s 128x512 | 182.3 / 186.8 / 178.1 | +4.2 W, +0.7% |
| 8B ddr-1s 8192x1024 | 198.7 / 179.1 / 176.3 | +22.4 W, +3.5% |
| 70B hybrid-1s 128x128 | 168.1 / 168.7 / 162.1 | +6.0 W, +1.0% |
| 70B ddr-1s 128x128 | 177.0 / 176.9 / 175.3 | +1.7 W, +0.3% |

  Gross power is J/token x tok/s of the arm (derived). Against Quadrant the idle-socket difference is below 1% of it
  except in 8B ddr-1s 8192x1024 (3.5%) and 70B hybrid-1s 128x128 (1.0%), always in the domain arm's favour; against
  socket ranks it favours the domain arm by up to 2.1% (8B hbm-1s 128x512; in the profiled runs 171 W against 158 W,
  about 2.5% of the 8B 1S total). The cause is not known. Net J/token (minus an idle
  baseline) is in the campaign's energy table but not used here: the idle baselines come from different campaigns, dates
  and clustering modes.

![Decode J per output token](../figures/snc4-quadrant-energy-decode.svg)

![Prefill J per prompt token](../figures/snc4-quadrant-energy-prefill.svg)

## Why

Profiled runs, job 6054719: the engine CLI `runq` from the same tree, three cells (8B HBM decode 128x512, 8B HBM prefill
2048, 70B hybrid decode 128x128) x four arms (`sock-1s`, `dom-1s`, `sock-2s`, `dom-2s`) x two passes x two repeats, plus an
8-run side check. The profile pass (`LLAMA_PROFILE=1`) gives rank 0's wall time per phase and the per-rank exchange
components; the counters pass gives uncore CAS, UPI and RAPL from `perf stat` (200 ms decode, 100 ms prefill) and clocks
from `turbostat` (0.5 s). Values are means of the two repeats. Two repeats give a spread, not a confidence interval.

### Phase times

Rank 0's forward time (measured, profile pass):

| Cell | sock-1s | dom-1s | dom-1s / sock-1s | sock-2s | dom-2s | dom-2s / sock-2s |
| --- | --- | --- | --- | --- | --- | --- |
| 8B HBM decode 128x512, ms per token | 28.6 | 17.0 | 0.595 | 15.3 | 10.0 | 0.655 |
| 70B hybrid decode 128x128, ms per token | 303 | 183 | 0.606 | 126 | 82.3 | 0.652 |
| 8B HBM prefill 2048, s per prefill | 1.79 | 1.71 | 0.956 | 0.996 | 1.00 | 1.01 |

In decode every weight-streaming GEMV phase gets faster with domain ranks by about the same factor (8B 1S: QKV x0.496,
W1/W3 + SwiGLU x0.625, W2 x0.553, classifier x0.627); together the GEMV phases go from 26.6 to 15.1 ms per 8B token on 1S
and from 12.0 to 7.74 ms on 2S (measured). The domain arms pay part of it back in the reduction: Wo and W2 time outside
the leader's own projection rows is 0.602 ms per token in 8B dom-1s (none in sock-1s); on 2S it is 1.25 ms for dom-2s
against 1.73 ms for sock-2s. Prefill is nearly unchanged: dom-1s is 4.4% faster (QKV, attention and W2 faster, Wo slower
because the two-level reduction runs after the GEMM); on 2S the two arms are at parity, the two-level reduction (0.148 s
per prefill outside the GEMMs) cancelling the faster W1/W3, QKV and attention.

![8B decode phases](../figures/snc4-quadrant-phases-8b-decode.svg)

![70B hybrid decode phases](../figures/snc4-quadrant-phases-70b-decode.svg)

![8B prefill phases](../figures/snc4-quadrant-phases-8b-prefill.svg)

### Exchange wait against the rank count

Decode uses the per-token flag form, which records no straggler, peer or add time; the decode exchange is therefore derived
as the Wo and W2 time outside the leader's projection rows plus the buffer wait, per rank. It includes the team join inside
the rank, so it is an upper bound on the cross-rank cost. Prefill uses the measured `exchange` components (Wo + W2).

| Cell | sock-1s (1 rank) | sock-2s (2) | dom-1s (4) | dom-2s (8) |
| --- | --- | --- | --- | --- |
| 8B HBM decode 128x512 | 0 | 1.90 ms/token, 12.4% | 0.737 ms/token, 4.3% | 1.53 ms/token, 15.3% |
| 70B hybrid decode 128x128 | 0 | 14.7 ms/token, 11.7% | 3.30 ms/token, 1.8% | 9.53 ms/token, 11.5% |
| 8B HBM prefill 2048 | 0 | 0.0620 s, 6.2% (overlapped) | 0.111 s, 6.5% | 0.149 s, 14.8% |

Decode (derived): the exchange roughly doubles from 4 to 8 ranks, the second socket putting UPI into every reduction,
while the step shrinks, so its share grows 3.5 times on 8B. Two socket ranks already spend more per token than eight
domain ranks. Prefill (measured): the two-level form at 4 ranks waits for 2.0% of the step (the rest is adds and copies)
and at 8 ranks 5.5%; the interleaved form of two socket ranks lies inside the GEMM job and does not add to the step.

![Exchange share against ranks](../figures/snc4-quadrant-exchange-share.svg)

### Memory traffic

Counters pass, decode window. HBM bytes = CAS x 32 B, DDR = CAS x 64 B; UPI bytes = data flits x 64/9 B (an unverified
factor: estimated). Per domain = the active socket's total / 4 (for socket ranks, per HBM stack served).

| Cell, arm | HBM read GB/token | DDR read GB/token | UPI rx GB/token (estimated) | HBM GB/s per active socket | per domain | Read GB/s per socket in GEMV phases (modelled) |
| --- | --- | --- | --- | --- | --- | --- |
| 8B sock-1s | 8.47 | 0.00709 | 0.000531 | 292 | 73.0 | 319 |
| 8B dom-1s | 8.44 | 0.00546 | 0.000327 | 488 | 122 | 557 |
| 8B sock-2s | 8.34 | 0.00644 | 0.0167 | 266 | 66.6 | 347 |
| 8B dom-2s | 8.30 | 0.00617 | 0.0293 | 404 | 101 | 537 |
| 70B hybrid sock-1s | 60.0 | 18.5 | 0.0106 | 198 | 49.5 | 266 |
| 70B hybrid dom-1s | 59.0 | 19.3 | 0.00349 | 321 | 80.1 | 445 |
| 70B hybrid sock-2s | 78.2 | 0.0574 | 0.0679 | 307 | 76.6 | 373 |
| 70B hybrid dom-2s | 78.2 | 0.0407 | 0.136 | 482 | 120 | 551 |

The Quadrant reference, read from the harness monitor of the reference runs (measured, same 32 B per CAS factor, different
protocol from `runq`):

| Cell | Decode tok/s | HBM read GB/s per socket | DDR read GB/s per socket | HBM GB/token | Runs |
| --- | --- | --- | --- | --- | --- |
| 8B HBM 1S (class A) | 49.2 | 416 | 0.283 | 8.46 | 5 |
| 8B HBM 2S (class B) | 84.1 | 350 | 0.256 | 8.32 | 2 |
| 70B hybrid 1S (class A) | 4.86 | 291 | 89.8 | 59.9 | 1 |
| 70B hybrid 2S (class B) | 10.2 | 398 | 0.602 | 78.0 | 3 |

- **Bytes per token do not depend on the arm.** 8B reads 8.30-8.47 GB of HBM per token in every arm (the weights); 70B
  hybrid reads 60.0 + 18.5 GB (HBM + DDR, sock-1s) and 59.0 + 19.3 GB (dom-1s, one layer fewer in HBM), and all of its
  78 GB from HBM on 2S. The socket ranks move the same data at a lower rate: on 8B 1S, 292 GB/s per socket against 488
  for domain ranks and 416 for Quadrant (measured). Socket / Quadrant read rate (derived): 0.702 (8B 1S), 0.761 (8B 2S,
  class B), 0.679 (70B 1S, HBM part), 0.770 (70B 2S, class B); domain / Quadrant 1.17, 1.15, 1.10, 1.21.
- **No arm reads weights across the sockets.** UPI carries at most 0.0293 GB per 8B token and 0.136 GB per 70B token
  (estimated), under 0.4% of the bytes read; the 1S arms show essentially none. Cross-tile reads cannot be seen in the
  memory-side counters (they do not record the requesting core, and the PMU does not name the node of an HBM box); by
  placement the socket rank reads about 3/4 of its pages from other domains, each domain rank only its own.
- **Against the gate.** The domain arms run near the all-eight-concurrent gate while streaming weights: 8B dom-1s 122
  GB/s per domain over the decode window and 139 inside the GEMV phases (modelled), against 133-141 for all eight
  concurrent and 172-178 local solo; 8B dom-2s 101 and 134. The gap to the window average is the non-GEMV time
  (exchange, attention, quantize). The socket arm's per-stack rate inside the 8B GEMV phases (79.8-86.8 GB/s, modelled) is
  below the cross-tile gate (105-134 per domain), but the gate measures 14 workers on one domain, not 56 workers over four.
  Prefill reads 26.4-65.9 GB of HBM per prefill at 5.24-15.5 GB/s per domain: compute-bound.
- **Consistency of the factors.** In every decode arm the HBM read bytes per token equal the modelled weight bytes within
  1.8%, and the 70B hybrid DDR bytes equal the DDR weight bytes within 1%. That supports 32 B per HBM CAS and 64 B per DDR
  CAS for streamed weights; it is not an independent calibration.

![Achieved bandwidth per domain against the gate](../figures/snc4-quadrant-bandwidth-vs-gate.svg)

### Frequency and power

Counters pass, decode window (prefill window for the prefill cell); measured.

| Cell, arm | Core busy MHz pkg 0 / pkg 1 | Uncore MHz pkg 0 / pkg 1 | Package W, S0 / S1 | J per token (both packages) |
| --- | --- | --- | --- | --- |
| 8B decode sock-1s | 2153 / 803 | 1778 / 1747 | 349 / 171 | 15.1 |
| 8B decode dom-1s | 1855 / 803 | 1562 / 1517 | 349 / 158 | 8.77 |
| 8B decode sock-2s | 2354 / 2446 | 1745 / 1791 | 349 / 349 | 10.9 |
| 8B decode dom-2s | 2035 / 2129 | 1582 / 1611 | 349 / 349 | 7.19 |
| 70B decode sock-1s | 2339 / 801 | 1772 / 1732 | 349 / 170 | 157 |
| 70B decode dom-1s | 2111 / 802 | 1620 / 1590 | 349 / 163 | 94.3 |
| 70B decode sock-2s | 2197 / 2293 | 1689 / 1700 | 349 / 349 | 89.2 |
| 70B decode dom-2s | 1929 / 1963 | 1525 / 1586 | 350 / 350 | 56.8 |
| 8B prefill sock-1s | 2040 / 801 | 1612 / 1512 | 349 / 158 | 0.445 |
| 8B prefill dom-1s | 2090 / 804 | 1383 / 1396 | 349 / 152 | 0.423 |
| 8B prefill sock-2s | 2017 / 2040 | 1700 / 1775 | 349 / 348 | 0.340 |
| 8B prefill dom-2s | 2109 / 2122 | 1575 / 1725 | 349 / 349 | 0.345 |

Every active package in every arm sits at 348.9-349.6 W: decode and prefill are power-limited in all arms. Within that
budget the domain arms run lower core and uncore clocks than the socket arms (8B 1S: 1855 against 2153 MHz core, 1562
against 1778 MHz uncore) and produce 1.7 times the tokens. A hypothesis, not measured (no split of package power between
cores and uncore, no count of spin time): more of the budget goes into moving bytes and less into cores spinning on slow
loads or barriers. Busy MHz counts spinning cores as busy, so it is not a measure of useful work.

### The socket-rank deficit: three hypotheses

The socket arm moves the same bytes per token as Quadrant at 0.68-0.77 of its rate. Quadrant also sends about 3/4 of a
socket's reads to other quadrants' stacks (its hardware address interleave; reasoning, not measured here) and still
sustains 416 GB/s per socket, so the cross-tile fraction alone does not explain the deficit. Three explanations remain;
this campaign tested none of them:

- **A, interleave granularity.** The OS places whole pages (2 MiB on transparent huge pages, which hold at least 99.8% of
  the weight bytes; 4 KiB otherwise) round-robin over nodes 8-11, where Quadrant interleaves at sub-page granularity in
  hardware. At any instant a worker streaming its rows reads one 2 MiB stripe from one stack, so the 56 workers' streams
  can pile onto a subset of stacks (short-term hot spots, and aliasing between the stripe and the Q8 GEMV stagger). The
  per-box totals are balanced to under 0.7% over 200 ms intervals, which rules out a static imbalance, not a short-term one.
- **B, the SNC4 cross-domain path.** Under SNC4 a read of another domain's memory is homed by that domain's CHAs and LLC
  slices and crosses the mesh between tiles, where Quadrant hashes homes over the whole die (Intel's general description of
  SNC, not measured on this platform). The gate shows the cross-domain path costs per domain (cross-tile 105-134 against
  local 172-178 GB/s, modelled); if it saturates (CHA, mesh, directory) below what Quadrant's cross-quadrant path sustains,
  the socket arm is limited there.
- **C, differences other than memory.** The engine tree, the post-maintenance firmware and a different power split
  (sock-1s runs 2.15 GHz core and 1.78 GHz uncore at 349 W; the Quadrant record was 1.85 GHz core at 349 of 350 W, its
  uncore clock not recorded). Less likely on 1S, not excluded.

What would separate them:

1. On SNC4, one 14-thread rank on one domain reading (a) its local node, (b) one remote node, (c) all four nodes
   page-interleaved, each with and without transparent huge pages. If (c) falls below the mix of (a) and (b), or depends on
   the page size, A is involved. G3 measured (a) and (b) only.
2. Per-box HBM counters at about 10 ms, or per layer, to see transient stack imbalance in the socket arm (A).
3. Mesh and CHA counters (TOR inserts and occupancy split local/remote, mesh stall events) in socket-rank, domain-rank and
   Quadrant runs (B).
4. The missing arm: a socket rank whose threads' rows are first-touched on each thread's own domain (an engine change).

### Reduction form, side check

Profile pass, 8B HBM prefill 2048, `LLAMA_TP_BATCH_REDUCE` unset (resolves to `two-level`) against `interleaved`, two
repeats each (measured; absolute times include the profiler):

| Arm | Form | TTFT s | Prefill s | Exchange s per prefill | Exchange share | Waiting share | Wo s | W2 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dom-1s (4 ranks) | two-level | 1.76 | 1.70 | 0.108 | 6.4% | 1.9% | 0.174 | 0.418 |
| dom-1s (4 ranks) | interleaved | 2.00 | 1.94 | 0.335 | 17.3% | 3.1% | 0.270 | 0.582 |
| dom-2s (8 ranks) | two-level | 1.09 | 1.03 | 0.179 | 17.4% | 8.2% | 0.140 | 0.293 |
| dom-2s (8 ranks) | interleaved | 3.47 | 3.41 | 2.55 | 74.8% | 3.7% | 1.36 | 1.48 |

The default is the faster form at both rank counts: interleaved / two-level TTFT 1.14 at 4 ranks and 3.19 at 8 (derived).
The interleaved form is flat (every rank adds every other rank's whole partial: 7 partials, 4 across UPI, at 8 ranks), and
its time is almost all adds (waiting 3.7%). The `barrier` form was not measured.

### Profiler overhead

The profile pass and the counters pass agree: decode tok/s ratios 0.984-1.01 (all but one within 1%; the exception, 70B
dom-2s, comes from one slow profiled repeat whose extra time is waiting in Wo/W2), 8B prefill time ratios 0.988-0.998
(derived). Both passes are perturbed (clock reads in one, `perf` and `turbostat` on the engine's CPUs in the other), so the
safe statement is that they perturb throughput by the same amount within about 1%. Both run faster than the timed launches
in the 2S decode arms (profile / timed 1.06 and 1.08 for 8B sock-2s and dom-2s) and within 0.4-1.8% on 1S: a protocol
difference (one request per process after a 30 s prewarm against the harness's warm-up plus three or five requests), not
profiler overhead. The profiled absolute numbers are therefore not the campaign's throughput; the phase and exchange
shares are the robust output.

## Predictions

Eighteen predictions were frozen on 9 December 2026, before any SNC4 benchmark run (estimated). Rule: the measured central
ratio (derived, rounded to 3 decimals) against the predicted range; margin = distance to the nearer bound inside the range,
or the miss outside it. Categories: held; held, marginal (smallest margin < 0.005, the predictions being stated to two
decimals); qualified hold (holds only with a stated qualification); failed; failed, marginal (every decisive miss
< 0.005). Multi-cell predictions are decided by the class-A cells; class-B misses turn a hold into a qualified hold; a
prediction about 2S cells only is marked tentative.

**Count: 4 held, 1 held marginal, 2 qualified holds, 9 failed, 2 failed marginal (of 18).**

| # | Prediction (frozen) | Measured (derived) | Outcome | Margin |
| --- | --- | --- | --- | --- |
| P1 | 8B HBM decode 128x512, dom-1S / Q: 1.07 [1.00-1.15] | 1.175 | failed | miss 0.025 |
| P2 | same, sock-1S / Q: 0.97 [0.92-1.02] | 0.698 | failed | miss 0.222 |
| P3 | 8B HBM decode 128x512, dom-2S / Q: 1.03 [0.95-1.10] | 1.103 | failed, marginal (class B only, tentative) | miss 0.003 |
| P4 | same, sock-2S / Q: 0.97 [0.92-1.02] | 0.731 | failed (class B only, tentative) | miss 0.189 |
| P5 | 8B HBM decode at 8192 context, dom / Q within 5 points of P1/P3 | 1.163 (1S), 1.106 (2S) | qualified hold | within 0.05 of the measured 128x512 ratios (margin 0.038); not of the predicted centrals 1.07 / 1.03 |
| P6 | 8B HBM prefill 2048 and 8192, dom-1S / Q: 0.92 [0.85-1.00] | 1.053, 1.038 | failed | miss 0.053 (faster, not slower) |
| P7 | 8B HBM prefill 512 and 2048, dom-2S / Q: 0.88 [0.78-0.98] | 0.934, 0.920 | held (class B only, tentative) | margin 0.046; the socket arm loses almost as much |
| P8 | 8B prefill, any placement, sock / Q: 1.00 [0.95-1.03] | 1S 0.972-0.995; 2S 0.847-0.962 | qualified hold | held on 1S (margin 0.022); failed in 3 of 4 2S cells |
| P9 | 8B DDR decode, dom / Q: 1.04 [0.98-1.10] | 1.054, 1.047, 1.016 | held | margin 0.046 |
| P10 | 8B DDR decode, sock / Q: 0.99 [0.94-1.03] | 0.880, 0.874, 0.808 | failed | miss 0.066 |
| P11 | 70B hybrid decode 128x128, dom-1S / Q: 1.05 [0.98-1.12] | 1.117 | held, marginal | margin 0.003 |
| P12 | same, dom-2S / Q: 1.05 [0.97-1.15] | 1.154 | failed, marginal (class B only, tentative) | miss 0.004 |
| P13 | 70B hybrid prefill 2048, dom / Q, 1S and 2S: 0.90 [0.80-1.00] | 1.021 (1S, parity, not resolved), 0.901 (2S) | failed | miss 0.021 on 1S |
| P14 | 70B DDR decode, dom / Q: 1.03 [0.97-1.10] | 1.005, 0.990, 0.997 | held | margin 0.035; all three parity, not resolved |
| P15 | Decode energy per token about 1 / decode ratio, lower where faster | within 5% in 13 of 13 cells; direction 6 of 6 class A | held | 1.5 points to the 5% tolerance |
| P16 | Prefill energy per prompt token about 1 / prefill ratio: higher | within 5% in 13 of 13; "higher" in 3 of 6 class-A cells | failed | the sign failed where the domain prefill was faster |
| P17 | dom / sock decode 1.10 [1.03-1.20], larger than the total effect | 1.158-1.683 | failed | miss up to 0.483; "larger than the total" held in 13 of 13 |
| P18 | G3: local HBM 180-230 GB/s; cross-tile 0.85-0.95; cross-socket 0.4-0.6; all eight < 8 x local | 172-178; 0.61-0.77; HBM 0.20-0.23 (DDR 0.89); 0.79 | failed | 1 of 4 sub-claims held (all eight); all GB/s modelled |

The frozen overall expectation was "decode modestly better with domain ranks (single digits), prefill and TTFT worse
(around 10%), socket ranks on SNC4 at parity or slightly worse". The direction held for decode with domain ranks, but the
size was larger than predicted on HBM; socket ranks were far below parity; prefill on one socket did not lose; prefill on
two sockets lost about as predicted (class B), though not for the predicted reason.

## Confounds

- **Engine tree.** SNC4 ran `3391d46`, the reference `b227bf5`. A diff review of `b227bf5..f4e449c` (and `f4e449c..3391d46`,
  scripts and tests only) found the trees not performance-identical by construction, with identical knob defaults, logits
  and plans on Quadrant. On one rank only the struct layout (16-rank arrays) and one abort branch per barrier change: the
  1S cells are class A. On two ranks the exchange changed (a per-row out-of-line add in the interleaved W8A8 prefill
  reduction, the issued counters moved off a line shared by both sockets, rank loops): expected decode within noise and 2S
  W8A8 prefill within about 1% (estimated).
- **Class B for 2S, and why.** The 2S cells are class A only after an invariance A/B on a Quadrant node (`b227bf5` against
  the campaign tree, interleaved, same node and boot). The only Quadrant node left (node A) was not used for it, so every 2S
  reference is class B and no verdict rests on 2S cells alone.
- **Firmware.** The reference ran on 2-4 December, before the maintenance of 4 December; SNC4 on 9-10 December after it.
  Microcode and BIOS were never recorded before the maintenance (after it: microcode 0x2c0003e0, BIOS USE134F-7.10 of
  11/12/2024). Kernel (5.14.0-427.13.1.el9_4), maximum clock (1901 MHz), boost, governor (schedutil), THP (`always`,
  defrag `madvise`), `numa_balancing` (0) and SMT (off) match the earlier records. No Quadrant control ran after the
  maintenance.
- **Single-launch references.** Most Quadrant cells are one launch, whose range is the spread of its three measured
  requests. That is adequate for decode (the known same-node launch-to-launch spread is 0.4-0.5%, against 10-18% effects),
  not for prefill: the only same-node prefill repeat (8B hbm-1s 2048: 1.807 against 1.773 s) differs by 1.9%, and the SNC4
  prefill launches themselves have 5-12% outliers. Hence the resolved column.
- **70B hybrid 1S layers.** In the 70B hybrid-1s decode cell the domain arm held 60 weight layers in HBM and the socket arm
  61 (`placement_report.json`, `placement_plan.weights_hbm_layers`), about 0.9 GB per token more from DDR for the domain arm
  (derived). This biases the comparison against the domain arm. The Quadrant reference's count is not in its recorded
  files.
- **Best Quadrant result on file (context, not the comparison).** The comparison is stock against stock at the engine's
  defaults. Better Quadrant results exist with other settings or on node A (class B), from the same engine tree:

| Cell | Domain | Stock Quadrant | Domain / stock | Best `b227bf5` Quadrant on file | Domain / best |
| --- | --- | --- | --- | --- | --- |
| 70B hybrid-1s 128x128, decode tok/s | 5.430 | 4.863 | 1.117 | 5.344 (node A, `LLAMA_HYBRID_SPLIT=rows`, class B) | 1.016 |
| 70B hybrid-2s 128x128, decode tok/s | 11.81 | 10.23 | 1.154 | 10.26 (node A, class B) | 1.150 |
| 70B hybrid-2s prefill 8192, prefill tok/s | 206.7 | 204.1 | 1.013 | 221.0 (node A, class B) | 0.935 |
| 8B ddr-1s 128x512, decode tok/s | 29.19 | 27.68 | 1.054 | 27.89 (28 cores, class A) | 1.047 |
| 8B hbm-2s 128x512, decode tok/s | 92.79 | 84.13 | 1.103 | 87.59 (55 cores per socket, class A) | 1.059 |

  The plain answer holds at the engine's default settings; the 70B hybrid 1S margin largely closes against the Quadrant row
  split. SNC4 with the row split was planned but not run. Prefill results of engine branches that were later dropped
  (class C) are higher still on 2S and are not used.
- **2S prefill loss not attributable to SNC4.** The socket arm on two sockets has Quadrant's rank count and loses too
  (socket / Quadrant 0.847-0.962 in six of the seven 2S prefill cells), while the socket arm on one socket is at or near
  parity (0.966-0.995). The changed two-rank prefill reduction (class B) is a candidate cause at least as good as SNC4, and
  this campaign cannot separate the two.
- **Unverified counter factors.** HBM 32 B per CAS is the harness calibration, supported here only by the byte consistency
  check; UPI 64/9 B per data flit is an unverified assumption (estimated); the 350 W limit is the earlier record. Memory-side
  counters cannot attribute an HBM box to a node or a read to a core.
- **Bimodal 128-token TTFT.** TTFT at a 128-token prompt is bimodal in both modes; no conclusion is drawn from the TTFT of
  any decode-type cell. Prefill conclusions use the prefill cells.
- **Energy of 1S cells** includes the idle second socket, whose draw differs by arm ([Energy per token](snc4-quadrant.md#energy-per-token)).

## Method

- **Requests used.** Exactly the harness's measured requests (the warm-up request is excluded): three per launch in the R3
  cells (perf groups mem, compute, none), five in the R5 cells (mem, compute, mem, compute, mem). Per request: decode tok/s
  = (N - 1) / (t_done - t_first_token), TTFT = t_first_token - t_submit, prefill tok/s = P / TTFT (measured).
- **Aggregation.** Per launch, the median over its measured requests (the harness statistic, measured). Per cell and arm,
  the median of the launch medians and their [min-max] (derived). SNC4 has three launches per cell, five for the 8B
  128x512 cells, the scaling row and the 70B hybrid 128x128 cells. The Quadrant reference uses the launches with the
  same protocol as the SNC4 cell; with one launch its range is its own request min-max. Three Quadrant cells have launches
  with mixed protocols (8B hbm-1s 8192x128, 8B hbm-1s prefill 2048, 70B hybrid-2s 128x128): the protocol-matched launch is
  primary and all launches are a sensitivity column of the campaign tables; only the short-prompt TTFT of 70B hybrid-2s
  and one hardware J/token flag (8B hbm-1s prefill 2048) change with it.
- **Ratios.** Throughput arm / Quadrant; TTFT and J/token Quadrant / arm; above 1 = the first-named arm better. Central =
  ratio of the cell medians; range = the extreme ratios of the two [min-max] ranges (all four corners).
- **Beyond variability** = the two ranges do not overlap (total: domain against Quadrant; hardware: socket against
  Quadrant; software: domain against socket launch ranges, unpaired).
- **Resolved** = beyond variability and not (|ratio - 1| < 3% and (a single-launch Quadrant reference or a prefill-type
  metric: TTFT, prefill tok/s, J per prompt token)). Applied to total and hardware, to gains and losses alike. Software
  compares two arms of the same job on the same tree with three to five interleaved launch pairs and keeps the
  beyond-variability flag alone. "Parity, not resolved" in this document means resolved = no.
- **Class.** Every 1S cell A, every 2S cell B; the scaling row A against a one-rank reference.
- **Nothing excluded.** No request, launch or run was dropped or re-weighted; outliers are kept and listed in the campaign
  notes. Reporting thresholds (launch medians 2% or 5% off the cell median, requests below 0.97 of the run median,
  coefficient of variation above 0.05) only flag.

## Validation record

### Provenance

| Item | Value |
| --- | --- |
| Node, mode | node E (node B before the maintenance of 4 December 2026), Flat/SNC4: DDR nodes 0-7 with 14 cores each, HBM nodes 8-15 of 16 GiB ([cluster.md](../cluster.md#flatsnc4-nodes)); exclusive for every job |
| Engine | `3391d46` (`feat/snc4-domains`; `f4e449c` for the first capture, `4939991` for the capture re-run, `6848ca6` for G1). `6848ca6..3391d46` changes `tests/tools/test_tools.py` only |
| Compiler | timed launches: the benchmark harness's build of `3391d46`, gcc 14.2.1 20240801, `-O3`, release preset, PCRE2, no `-march=native`; profiled runs: `runq` built from the same tree with a byte-identical compiler configuration (checked by the job); gates: the bring-up job's build, gcc 11.4.1 20231218, `-O3` |
| Harness | the separate benchmark harness repository, campaign branch at `92f3562` (SNC4 engine and placement keys added; a golden test shows the Quadrant keys unchanged) |
| Models | Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct, Q8_0 gs32 (the reference's checkpoints); the gates also used 8B FP32 and Q8_0 gs64 |
| Quadrant reference | 62 harness runs, engine `b227bf5`, stock settings, the same node before the maintenance (node B), 2-4 December 2026: one-cell jobs of the explore-q8 campaign (for example 6020849, 6020861, 6020862), q8-threads job 6023882 and q8-fixes job 6024810 with their drift runs |
| Platform after the maintenance (job 6040943) | microcode 0x2c0003e0; BIOS USE134F-7.10 11/12/2024; kernel 5.14.0-427.13.1.el9_4; THP `always`, defrag `madvise`; boost on; acpi-cpufreq with schedutil; `mitigations=off`; SMT off; `numa_balancing` 0. Every launch compared kernel, microcode, BIOS, THP, boost, the cpufreq driver and governor and `numa_balancing` with this record and would have stopped on a difference; none differed |

### Gates

| Job | What | Tree | Result |
| --- | --- | --- | --- |
| 6040941 | bring-up `STAGE=capture` | `f4e449c` | live discovery against the modelled fixture: PASS (clustering, classification, all eight domains). Live against the captured tree: failed only on the `/proc` allowed-memory field, empty in a captured tree (a script artefact; fixed in `848463b`) |
| 6040943 | capture re-run | `4939991` | 4 of 4 PASS; adds microcode, BIOS, THP, turbo and governor to the job record |
| 6041871 | G1 submission | - | rejected at submission (an empty field in `MODELS`); nothing ran |
| 6041872 | **G1**: `STAGE=check`, 8B FP32 and Q8_0 gs64 | `6848ca6` | all 5 logit gates and 4 placement checks PASS: FP32 8 domain ranks and 2 socket ranks against 1 rank; W8A8 8 ranks and 2 socket ranks; W8A32 8 ranks; placement of both layouts for FP32 and Q8_0. The test tier failed in three `CampaignSummaryTests` of `tests/tools/test_tools.py` (`CLUSTERING=snc4` leaked into Quadrant-job dry runs); fixed in `7ff48e0`, merged `3391d46` |
| 6041882 | **G2**: `STAGE=check`, 8B Q8_0 gs32, with the test tiers | `3391d46` | PASS: test tiers; W8A8 8 ranks; W8A32 8 ranks; W8A8 2 socket ranks; placement of 8 domain ranks and 2 socket ranks |
| 6042495 | **G3**: `STAGE=bandwidth`, 8B Q8_0 gs64 | `3391d46` | completed: [Per-domain bandwidth](snc4-quadrant.md#per-domain-bandwidth) |
| 6042742 | harness build and smoke | `3391d46` | stopped at the preflight: the expected kernel string lacked `.x86_64` (every other platform field matched); fixed |
| 6042743 | launch 1, after 6042742 | - | cancelled (its dependency could not be met) |
| 6042772 | harness build and smoke, resubmitted | `3391d46` | build OK, driver OK, 6 of 6 smoke cells valid, rank layouts as requested |

### Launches

| Job | Launch | Date | Elapsed | Cells OK | Drift cell, start / end tok/s (measured), change (derived) | Token rows differing between arms |
| --- | --- | --- | --- | --- | --- | --- |
| 6042773 | L1, all cells | 9 Dec | 2:53 | 55 of 55 | 34.41 / 34.45, +0.11% | 11 |
| 6054715 | L2, all cells | 10 Dec | 2:30 | 55 of 55 | 34.25 / 34.45, +0.59% | 11 |
| 6054716 | L3, all cells | 10 Dec | 2:30 | 55 of 55 | 34.29 / 34.29, +0.00% | 11 |
| 6054717 | L4, headline cells | 10 Dec | 0:35 | 13 of 13 | 34.49 / 34.42, -0.21% | 5 |
| 6054718 | L5, headline cells | 10 Dec | 0:35 | 13 of 13 | 34.37 / 34.39, +0.06% | 5 |
| 6054719 | profiled runs | 10 Dec | 0:54 | 56 of 56 runs | - | - |

A full launch is 53 harness cells (one per arm and shape) plus the drift cell at its start and end; a headline launch is 11 harness cells (the four headline cells with both arms, 8B ddr-1s 128x512 with both arms, and the scaling row) plus the two drift runs.
The drift start values span 34.25-34.49 tok/s over the five launches (0.7%). No error lines and no leftover processes in
any launch. Every run's `summary.json` is `valid` with no reasons (191 runs: 181 cell runs and 10 drift runs).

### Checks

- **Rank layouts.** Every harness cell has exactly one rank layout across all its launches (42 cells x 3 launches, the 11
  cells of the headline launches x 5). Checked per run: threads requested = started (56 per socket rank, 14 per domain rank), ranks = started ranks
  = driver teams (1, 4, 2, 8, and 2 for the scaling row), the rank unit, no layout problems, bound nodes non-empty. The
  layouts: a socket rank interleaves over HBM nodes 8-11 (socket 1: 12-15) or DDR nodes 0-3 (4-7), or both tiers for
  70B hybrid; domain rank k is bound to HBM node 8 + k (or DDR node k; both for 70B hybrid).
- **Token rows (report-only).** The generated tokens of the socket and domain arms differ in the 11 decode-type cells of a
  full launch (first divergence between token 4 and token 341) and the 5 headline decode cells; the 8B hbm-1s 8192x128 and
  8B ddr-2s 32768x128 cells and the first token of every prefill cell are identical. This is expected: a domain rank adds
  four or eight Wo/W2 partials in a fixed order that differs from one socket rank's sum, so the FP32 residual differs in
  the last bits and greedy decoding can diverge ([architecture.md section 8](../architecture.md#8-threads-and-scheduling));
  correctness is the gates' business (G1, G2). The same cell gave identical tokens across launches in all 128 comparisons.
- **Re-derivation.** The per-launch medians recomputed from `requests.jsonl` equal the harness's `summary.json` in all 191
  runs; the 191 per-launch decode and TTFT values equal the jobs' validation output. The resolved engine settings (prefill
  batch, context cap, K/V type, precision, kernels, attention, prefill kernel, prewarm tokens) of every SNC4 run equal
  those of its reference runs.
- **Independent review.** A reviewer re-derived, from the raw files and before reading the analysis, every headline value
  and six other cells (8B ddr-1s decode, 70B ddr-2s decode, 8B hbm-1s 8192x128, and the 8B hbm-1s, 8B hbm-2s and 70B
  hybrid-2s prefill 2048 cells), including energy. No numerical discrepancy. One method difference changed one flag
  (a single Quadrant launch taken as a point instead of its request range: 8B hbm-1s prefill 2048 J/token, socket against
  Quadrant); the analysis keeps the more conservative range. The review's other points are applied in this document: the
  hardware and software names kept only with "What each comparison contains", the resolved column, the predictions
  recount with margins, the best-Quadrant context table, the 2S prefill attribution, the socket-deficit hypotheses, the
  idle-socket note and the 70B hybrid layer note.
- **Determinism of the analysis.** The two analysis scripts (Python 3 standard library) were re-run from a fresh copy
  against the same inputs on 12 December 2026 and reproduced every table, note and figure byte for byte.
- **Data file.** [data/snc4-quadrant.tsv](data/snc4-quadrant.tsv) is the campaign's thesis table, identical in every
  number and flag; only the note column was corrected: the depth and shape cells carried the 128-token-prompt note,
  though their prompts are 8192 or 32768 tokens, and the 70B hybrid-1s prefill rows carried a layer note that applies to
  the decode cell only.

## How to reproduce

The job scripts of this campaign (harness launches, profiled runs, validation) are not in the repository: they drive the
separate benchmark harness. The gates use `scripts/snc4-bringup.sbatch` of this repository ([cluster.md](../cluster.md#the-snc4-bring-up-job)).
The protocol:

1. **Gates.** `scripts/snc4-bringup.sbatch` with `CLUSTERING=snc4` on one exclusive Flat/SNC4 node: `STAGE=capture`
   (live discovery against the captured and the modelled trees), `STAGE=check` (test tiers, the logit gates of 8 domain
   ranks and 2 socket ranks against one rank, placement checks), `STAGE=bandwidth` (the per-domain table above). Nothing
   else runs until they pass.
2. **Engine and arms.** The harness builds the engine at `3391d46` and sets per cell `LLAMA_SOCKETS`, `LLAMA_TP_UNIT`
   (`socket` or `domain`), `LLAMA_DOMAINS_PER_SOCKET` (4; 2 for the scaling row), `LLAMA_THREADS` (56 per socket rank, 14
   per domain rank) and `LLAMA_PLACEMENT` (`hbm-only`, `ddr`, `hybrid`); every other knob stays at its default, and a job
   refuses to start if any `LLAMA_*` variable is exported.
3. **One run per cell and launch.** A 30 s prewarm of untimed compute (the harness's form of
   `LLAMA_BENCH_PREWARM_SECONDS=30`), one warm-up request (W1), then three measured requests with the perf groups mem,
   compute, none (R3), or five with mem, compute, mem, compute, mem (R5) for the 8B 128x512 cells and the scaling row: the
   protocol of the Quadrant reference cell.
4. **Interleaving.** The two arms of a shape run back to back; shapes are shuffled with the launch number as seed; the
   first arm alternates from shape to shape and flips for every shape from one launch to the next. Each campaign id gets
   its own idle baseline (about 35 s).
5. **Drift cell.** 8B hbm-1s socket ranks, 128x512, R5, at the start and the end of every launch job; not pooled into the
   cell.
6. **Repeats.** Three launch jobs of all cells, then two of the 11 harness cells of the headline launches (five launches for those), one after the
   other on the same node, with the platform record checked at the start of each (kernel, microcode, BIOS, THP, boost,
   cpufreq driver and governor, `numa_balancing`).
7. **Validation per launch.** Run status and reasons, threads, ranks, rank unit, layout and bound nodes against the plan;
   tokens of the two arms and of the same cell across launches (report-only); drift.
8. **Profiled runs.** `runq` from the same tree, `LLAMA_KERNELS=auto LLAMA_PLACEMENT_STRICT=1 LLAMA_BENCH_PREWARM_SECONDS=30`,
   `--benchmark --no-text -t 0 -s 1 --context-length <cap> --generation-length <n> --json report.json --prompt-file <prompt>`
   (the prompt text re-tokenizes to the harness's token ids): a pass with `LLAMA_PROFILE=1` and a pass with `perf stat -a
   --per-socket --no-merge` per uncore box and `turbostat`, never combined; two repeats, the arm order reversed in the
   second; the side check with `LLAMA_TP_BATCH_REDUCE` unset and `=interleaved`.

The analysis reads the harness's `summary.json`, `requests.jsonl` and `engine/driver.json` of every run, the Quadrant
reference runs and the G3 tables, and writes the data file and the figures of this document.
