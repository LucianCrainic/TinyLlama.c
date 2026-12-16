# SNC4 follow-ups: re-checks, page size, the decode reduction

Follow-ups of [snc4-quadrant.md](snc4-quadrant.md), run on node E (Flat/SNC4) on 15 and 16 December 2026. Four A/B
jobs with the engine CLI `runq`, variants interleaved in one job with the order rotated per repeat, a 30 s prewarm, the same
prompts as the profiled runs (job 6054719). Engine trees: `39289c6` (this branch: the two-level decode reduction
behind `LLAMA_TP_DECODE_REDUCE`), `c7fa0ff` (the defaults) and, for the overlapped prefill form only, a later local
commit that was not kept.
Every run's report was checked (status, generated tokens, ranks, team threads, verified affinity, and the reduction
form the report names). No run failed a check.

Numbers are measured medians with [min-max] over the repeats; ratios are derived, oriented so that above 1 means the
variant is better (decode tok/s variant / base; prefill seconds base / variant). "Beyond var." is yes when the two
ranges do not overlap. Comparisons with the Quadrant reference are cross-job and inherit its classes and confounds
([snc4-quadrant.md, Confounds](snc4-quadrant.md#confounds)).

Cells: 8B Q8_0 gs32 decode 128x512 from HBM (`d8`), 8B prefill 2048 tokens (`p8`), 70B `hybrid` decode 128x128
(`d70`). Arms: domain ranks `dom-1s` (4 x 14) and `dom-2s` (8 x 14), socket ranks `sock-1s` (1 x 56) and `sock-2s`
(2 x 56).

## Answer

- **The two-level decode reduction** (`LLAMA_TP_DECODE_REDUCE=two-level`) decodes 7.2% faster at 8 domain ranks on 8B
  and 3.6% faster on 70B `hybrid`, beyond variability; at 4 ranks (one socket, one group) it is parity. Bitwise the
  flat form.
- **Re-checks tuned on Quadrant:** `LLAMA_TEAM_FANOUT` 0, 2 or 4 against the default 8 changes nothing beyond
  variability in decode; switching the GEMV stagger off costs 1.6-3.5%. Both defaults stay.
- **Why socket ranks lose:** mostly the page size. With 4 KiB pages (`LLAMA_THP=never`) socket ranks decode 36% (one
  socket) and 30% (two sockets) faster; domain ranks do not change. Against the Quadrant reference socket ranks go from
  0.70 to 0.96 (one socket) and from 0.73 to 1.02 (two sockets, class B).
- **Best against best, 70B `hybrid` one socket:** `LLAMA_HYBRID_SPLIT=rows` gives domain ranks 3.5%; against the best
  Quadrant result on file (also the row split) SNC4 keeps 1.057 (class B).
- **Defaults since 16 December:** both of the above apply with the knobs unset. Measured against the earlier
  defaults: socket ranks decode 36% (one socket), 31% (two sockets) and 43% (70B `hybrid`, one socket) faster,
  dom-2s 7% faster; one-socket prefill 0.9% slower.
- **Prefill reduction forms:** the default `two-level` is the fastest at 4 and 8 ranks; `barrier` is parity at 4 ranks
  and 1.48 times slower at 8; `interleaved` 1.11 and 3.09 times slower. Overlapping the two-level form with the GEMM
  block by block was slower (below) and was not kept.

## The two-level decode reduction

Decode reduced the Wo and W2 partials with the flat flag form: every rank waits for and adds every other rank's partial
rows, 4 of them across the socket link at 8 ranks. At 8 ranks the exchange was 12-15% of a decode step (profiled, job
6054719). `LLAMA_TP_DECODE_REDUCE=two-level` applies the batched two-level form to the decode step inside the same
fused projection-and-reduction team job: the members of each rank sum their part of their group's partials, then add
the other groups' sums of the same part, then copy the residual parts the other ranks of the group finished. The
operand order is the flat form's, so the residual is bitwise the same
([architecture.md §8](../architecture.md#8-threads-and-scheduling)).

Job 6114016 (`39289c6`), decode tok/s:

| Cell | Arm | Base (flat) | Two-level | Ratio | Beyond var. |
|---|---|---|---|---|---|
| 8B d8 | dom-2s | 100.56 [100.15-100.75] | 107.80 [107.66-108.03] | 1.072 | yes |
| 8B d8 | dom-1s | 59.07 [58.92-59.15] | 59.15 [59.09-59.17] | 1.001 | no |
| 70B d70 | dom-2s | 12.51 [12.47-12.52] | 12.95 [12.83-12.95] | 1.036 | yes |
| 70B d70 | dom-1s | 5.449 [5.440-5.463] | 5.469 [5.457-5.480] | 1.004 | no |

5 repeats for 8B, 3 for 70B. At 4 ranks the ranks form one group, so the form adds the group's partials into the
residual directly and its saving is small. The gain at 70B is about half the 8B gain; the exchange is a smaller share of
a 70B `hybrid` step, which also streams part of its weights from DDR (not profiled in this round).

## Re-checks tuned on Quadrant

Same job. The stagger-off variant is a job-built copy of the tree with the two stagger offsets of the Q8 GEMV set to 0
(checked: two lines differ, no other file).

| Cell | Arm | Base | fanout 0 | fanout 2 | fanout 4 | stagger off |
|---|---|---|---|---|---|---|
| 8B d8 tok/s | dom-1s | 59.07 | 0.999 | 0.999 | 1.000 | 0.965 (yes) |
| 8B d8 tok/s | dom-2s | 100.56 | 1.000 | 1.003 | 0.997 | 0.970 (yes) |
| 70B d70 tok/s | dom-2s | 12.51 | 0.998 | - | - | 0.975 (yes) |
| 70B d70 tok/s | dom-1s | 5.449 | - | - | - | 0.984 (yes) |
| 8B p8 prefill s | dom-1s | 1.706 | 1.000 | - | 0.988 (yes) | - |
| 8B p8 prefill s | dom-2s | 1.007 | 0.951 | - | 0.959 | - |

Ratios against base; "(yes)" marks beyond variability. The fanout changes nothing in decode; in prefill the other
fanouts are slower or within the spread. The stagger still pays on SNC4 at every shape measured.

## The socket-rank deficit: page size

Job 6114018 (`39289c6`), 8B d8 decode tok/s, 5 repeats, base (the node's transparent huge pages, 2 MiB) against
`LLAMA_THP=never` (4 KiB pages):

| Arm | 2 MiB | 4 KiB | Ratio | Beyond var. | Against Quadrant, 2 MiB | Against Quadrant, 4 KiB |
|---|---|---|---|---|---|---|
| sock-1s | 34.88 [34.82-34.99] | 47.30 [47.21-47.35] | 1.356 | yes | 0.698 | 0.961 |
| sock-2s | 65.72 [65.60-65.91] | 85.59 [85.29-85.67] | 1.302 | yes | 0.731 | 1.017 (class B) |
| dom-1s | 58.84 [58.75-59.04] | 58.79 [58.78-58.85] | 0.999 | no | - | - |

The Quadrant columns divide by the Quadrant reference (49.22 and 84.13 tok/s) and take the 2 MiB socket ratio from
[snc4-quadrant.md](snc4-quadrant.md#answer); they are derived and cross-job. Of the three explanations of the
deficit, page-granular interleave explains most of it. The reading (an interpretation, no counters were taken): a
socket rank's 2 MiB pages put whole stretches of a weight matrix on one domain, so a thread's rows come from one
domain's HBM at a time; 4 KiB pages spread them nearly as finely as Quadrant's hardware interleave. Domain ranks read their own domain and do not change. What is left (0.96 on one
socket) is within the reference's confounds. Socket ranks remain slower than domain ranks (47.30 against 58.84 tok/s on
one socket).

## Best against best: 70B hybrid, one socket

Job 6114018, dom-1s, 3 repeats: base 5.455 [5.450-5.461], `LLAMA_HYBRID_SPLIT=rows` 5.647 [5.641-5.648] tok/s, 1.035,
beyond variability. The best Quadrant result on file is 5.344 tok/s with the row split
([snc4-quadrant.md](snc4-quadrant.md), best settings), so SNC4 domain ranks keep 1.057 at their best setting (derived,
class B, one Quadrant launch).

## Prefill reduction forms

Job 6114018, 8B p8 prefill seconds for 2048 tokens, 3 repeats:

| Arm | two-level (default) | barrier | interleaved |
|---|---|---|---|
| dom-1s | 1.709 [1.679-1.871] | 1.733 [1.702-1.735] (0.986, no) | 1.897 [1.891-1.899] (0.901, yes) |
| dom-2s | 1.077 [0.982-1.088] | 1.594 [1.574-1.628] (0.676, yes) | 3.329 [3.320-3.329] (0.324, yes) |

The two-level form runs after the GEMM. A form that ran its three steps per block of the Wo/W2 product inside the
GEMM's team job, with block flags for stored, summed and done, was bitwise the other forms but slower (job 6114300, 5
repeats): dom-1s 1.750 [1.721-1.764] against 1.704 [1.690-1.729] s (0.974), dom-2s 1.115 [1.061-1.128] against 0.996
[0.983-1.077] s (0.893; the ranges touch). It was not kept.

## Defaults (16 December)

Both results above became defaults on 16 December: with `LLAMA_TP_DECODE_REDUCE` unset, decode uses the two-level
form above two ranks with several per socket and the flat form elsewhere; with `LLAMA_THP` unset (`auto`), regions
interleaved over more than one node (socket ranks on SNC4) take 4 KiB pages and every other region keeps the system's
choice. `LLAMA_THP=off` and `LLAMA_TP_DECODE_REDUCE=flat` restore the earlier behaviour.

Job 6124467 (`c7fa0ff`), the new defaults with no knob set against `LLAMA_THP=off LLAMA_TP_DECODE_REDUCE=flat`, 48
runs, all checked; decode tok/s, prefill seconds for 2048 tokens:

| Cell | Arm | Repeats | Defaults | Earlier | Ratio | Beyond var. |
|---|---|---|---|---|---|---|
| d8 | sock-1s | 5 | 47.40 [47.19-47.46] | 34.91 [34.85-35.00] | 1.358 | yes |
| d8 | sock-2s | 5 | 85.86 [85.39-86.17] | 65.69 [65.61-65.92] | 1.307 | yes |
| d8 | dom-2s | 5 | 107.68 [107.21-107.81] | 100.73 [100.42-100.86] | 1.069 | yes |
| d70 | sock-1s | 3 | 4.716 [4.713-4.718] | 3.307 [3.302-3.311] | 1.426 | yes |
| p8 | sock-1s | 3 | 1.805 [1.792-1.929] | 1.789 [1.781-1.789] | 0.991 | yes |
| p8 | sock-2s | 3 | 0.983 [0.980-0.999] | 0.988 [0.986-0.996] | 1.005 | no |

The socket-rank rows change the page size only (one or two ranks reduce with the flat form either way); the dom-2s row
changes the decode reduction only. 4 KiB pages cost one-socket prefill 0.9%, beyond variability; two-socket prefill
does not change. The page size is fixed when the weights are placed, so it cannot differ between prefill and decode;
the decode gain was judged to outweigh the prefill cost. The gate on the same tree with no knob exported passed (job
6124468): the tests, the s8 and s2socket comparisons with one rank, and the placement smoke runs, whose reports name
`auto` and `two-level` (`flat` at two ranks).

## Not run

The invariance A/B for class B and the attribution of the two-socket prefill loss need a Quadrant node; this round ran
on node E only.
