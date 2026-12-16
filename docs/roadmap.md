# Roadmap: what is open

Every item below is restated from the document cited with it; nothing here is a new commitment. An item a later document
reports as done is left out. Numbers marked modelled or estimated are predictions of the cited document, not measurements.
Items cited at `2c91b0c` come from the status file of 22 November 2026 or the plans, which were folded into the
[timeline](history/timeline.md) and deleted; `git show 2c91b0c:<path>` prints them.

## Prefill throughput and time to first token

- **Sequence-parallel residual.** Each socket owns half the residual rows: a reduce-scatter on W2, an int8 all-gather
  after each norm. Modelled −24 ms at P 2S; a large refactor ([prefill-gap.md section 10](results/prefill-gap.md#10-two-socket-wow2-the-reduction-interleaved-with-the-projection-branch-perfwo-2s-split);
  `2c91b0c:docs/status-2026-11-22.md` section 5).
- **Hide the reduction add.** A few helper cores per socket add finished blocks while the others compute: modelled −15 ms
  on Wo and −28 ms on W2 at P 2S, at the cost of 5-12% of the GEMM cores ([prefill-gap.md section 10](results/prefill-gap.md#10-two-socket-wow2-the-reduction-interleaved-with-the-projection-branch-perfwo-2s-split)).
- **UPI bytes of the interleaved add.** UPI bytes rise from 2.8–3.0 to 3.3–5.0 GB per direction against a 2.15 GB
  payload; the cause is not yet attributed (`2c91b0c:docs/status-2026-11-22.md` sections 3.3 and 5).
- **Attention vector overhead.** Key blocks of 64 or 128 positions, to halve the online-softmax rescales and the PV adds,
  and a vector FP32→BF16 Q convert (0.023 s of 0.187 s) ([prefill-gap.md section 9](results/prefill-gap.md#9-follow-ups), item 1).
- **gs64 GEMM.** The remaining gap to per-channel is the per-group store and rescale; a format with groups of 128 halves
  the stores but changes the numerics and needs the Hugging Face gate on both paths. More chunks per piece would reuse the
  activation slice further ([gs64-gemm.md section 6](results/gs64-gemm.md#6-follow-ups)).
- **Per-channel accuracy.** The per-token input quantization is what fails the gate. Options, none tried: per-group
  activation scales over the full-K int32 path; SmoothQuant-style smoothing folded into the norms; a mixed format with W2
  at gs=64 (modelled rms 0.30, still failing on its own) ([prefill-gap.md section 9](results/prefill-gap.md#9-follow-ups),
  item 5). Expected value −0.4 s at P 1S if it can pass the gate (`2c91b0c:docs/status-2026-11-22.md` sections 2.3 and 5).
- **70B time to first token.** A kernel micro-benchmark at the 70B W1/W3 shard shape (M = 256, 512, 1024; weights in DDR
  and in HBM; CPU benchmarks now live in a separate repository) to test the cache-capacity reading; re-run the
  cross-engine 70B rows with `LLAMA_PREFILL_BATCH=1024` (harness at `develop` `6647545`)
  ([ttft-70b-diagnosis.md section 8](results/ttft-70b-diagnosis.md#8-what-to-do-next)).
- **TTFT bimodality.** Per-worker busy time in the engine under a profiling knob; per-core clock with `turbostat`; the
  node's power and temperature per run ([bimodality.md section 4](results/bimodality.md#4-what-is-left-to-try)).

## Decode and attention

- **BF16 K/V cache.** A BF16 decode kernel, to drop the FP32 cache that decode still reads: −128 KiB per token on one
  socket, plus a decode gate ([prefill-gap.md section 9](results/prefill-gap.md#9-follow-ups), item 2, and
  [section 6](results/prefill-gap.md#6-bf16-kv-copy-of-llama_attnamx-derived-from-the-code)). It is also owner question
  D-E2, "BF16 KV storage for decode, as a precision mode?" (`2c91b0c:docs/plans/E-followups/README.md` section 10).
- **Decode attention.** The chunk plan at 8192 and the 8B 8-head shape remain
  ([decode-attention.md section 7](results/decode-attention.md#7-recommendation-and-follow-ups)).
- **Batched decode.** The go/no-go D-E3 is open. The cheap first step, if a throughput mode is wanted, is two independent
  one-socket processes, which match batched two-socket tensor parallelism at N = 8
  ([batched-decode-design.md sections 5.3 and 7](research/batched-decode-design.md#7-for-the-owner-decision-d-e3-prepared-not-taken)).
- **Deferred, with their triggers** (`2c91b0c:docs/plans/E-followups/README.md` section 9;
  [tensor-parallel.md, Follow-ups](results/tensor-parallel.md#follow-ups-for-a-later-plan)):
  - exchange/compute overlap: peer wait > 10% of a token in any profiled two-socket run;
  - asymmetric FFN shards: per-socket imbalance > 5% of the token, beyond variability;
  - BF16 checkpoints: owner decision; load-time conversion cost or memory becomes the limit;
  - K/V tiering from HBM to DDR: a target context whose K/V exceeds the per-socket HBM budget.
- **Hugging Face gate of the gs32 file**, on both paths; the weights are llama.cpp's, so it measures the GGUF quantization
  ([gs32-amx.md section 5](results/gs32-amx.md#5-follow-ups), item 2).

## Hybrid HBM and DDR, and capacity

- **The campaign's open cells.** Profiles of the 16- and 8-core split cells (two runs, about 4 minutes); a grid beyond the
  two balance points at 98304 and 131072; real fills above 32768 positions; C5 (BF16 and INT8 K/V, which do not exist in
  the engine); C8 (Cache mode, no Cache-mode node on the partition)
  ([hybrid-memory.md sections 6 and 8](results/hybrid-memory.md#8-not-done)).
- **Unresolved research questions:** the best data-class split; local HBM/DDR service at the core budget that saturates
  one tier; what the DDR packs cost in prefill; layer-granular K/V; SNC4 (the engine side is in the section above)
  ([hbm-ddr-design.md section 7](research/hbm-ddr-design.md#7-unresolved-research-questions)).
- **What the limits page does not know**, and the three jobs it would run first: 70B 2S TTFT at both batches, 70B 1S
  hybrid decode at 4096 positions, the 70B 2S decode ladder on the current tree
  ([hybrid-limits.md section 7](research/hybrid-limits.md#7-uncertainties-and-what-to-measure-first)).
- **The startup pause.** The source of the node-level runnable wait and the TTFT effect of the tier remain open
  ([hbm-ddr-70b.md, Decisions](results/hbm-ddr-70b.md#decisions) and
  [Startup pause](results/hbm-ddr-70b.md#startup-pause-and-proxy-rejection)).
- **The HBM capacity study, if resumed.** Its open owner questions: which 70B checkpoint, the about 141 GB download, BF16
  K/V, the placement knobs, decimal or binary "128 GB", the node-hour cap, Cache-mode counters
  ([hbm-capacity-study.md section 7](research/hbm-capacity-study.md#7-open-questions-for-the-owner);
  `2c91b0c:docs/status-2026-11-22.md` sections 4 and 5).
- **Phase 2 acceptance.** Longer-context numerical certification; 8B Q8_0 qualification beyond the initial deviation
  budget; an authorized 3.2-3B checkpoint ([phase2-baseline.md, Pending acceptance criteria](results/phase2-baseline.md#pending-acceptance-criteria)).
- **Storage.** Whether a non-purged area larger than 100 GB exists for the 70B engine files ([cluster.md](cluster.md#storage-and-the-checkpoint-manifest)).

## SNC4 (Flat/SNC4 nodes)

The engine runs one rank per memory domain on `feat/snc4-domains`. The comparison with Quadrant is done: on node E, at the
engine's defaults, domain ranks decode 10-18% faster than the pre-maintenance Quadrant reference where the weights stream
from HBM, about parity from DDR, prefill does not win, and socket ranks on SNC4 decode 12-32% slower than Quadrant
([snc4-quadrant.md](results/snc4-quadrant.md#answer)). The follow-ups of 15 December 2026
([snc4-follow-ups.md](results/snc4-follow-ups.md)) settled the re-checks, the main cause of the socket-rank deficit,
best against best for 70B `hybrid` on one socket and the prefill reduction forms, and added a two-level decode
reduction. The capture, the gates, the bandwidth stage, the socket unit's
gates and measurements, and 70B at 8 ranks with `hybrid` ran there; the capture answered the design's questions on SLIT,
HMAT, MemTotal and SMT ([snc4-design.md](research/snc4-design.md) sections 8.1 and 9). What remains:

- **Why socket ranks lose: mostly the page size (done).** With 4 KiB pages (`LLAMA_THP=never`) socket ranks decode 36%
  and 30% faster (one and two sockets), 0.96 and 1.02 of the Quadrant reference; domain ranks do not change
  ([snc4-follow-ups.md](results/snc4-follow-ups.md#the-socket-rank-deficit-page-size)). Regions interleaved over
  several nodes (socket ranks on SNC4) get 4 KiB pages by default since 16 December (`LLAMA_THP` unset). Open: the
  residual 4% on one socket (counters, a socket rank with domain-local first-touch rows).
- **Two-socket prefill.** Prefill on two sockets is 7-15% slower than the Quadrant reference in most cells, with socket
  ranks too; the two-rank prefill reduction changed between the trees, and which of it and SNC4 causes the loss is open
  ([snc4-quadrant.md, Confounds](results/snc4-quadrant.md#confounds)).
- **An invariance A/B for class B.** `b227bf5` against the campaign tree on one Quadrant node, two-socket cells,
  interleaved on the same node and boot: it would turn the class-B two-socket references into class A
  ([snc4-quadrant.md, Confounds](results/snc4-quadrant.md#confounds)).
- **Best settings against best settings.** 70B `hybrid` one socket with the row split on both sides: SNC4 domain ranks
  1.057 of Quadrant (done, [snc4-follow-ups.md](results/snc4-follow-ups.md#best-against-best-70b-hybrid-one-socket)).
  The 70B hybrid two-socket prefill at 8192 tokens, where Quadrant's best on file reverses the result, was not rerun.
- **Re-checks tuned on Quadrant (done):** the GEMV stagger still pays on node E (off: 1.6-3.5% slower) and
  `LLAMA_TEAM_FANOUT` 0, 2 or 4 changes nothing against 8; both defaults stay
  ([snc4-follow-ups.md](results/snc4-follow-ups.md#re-checks-tuned-on-quadrant)).
- **The reduction forms (done).** Prefill: the default `two-level` is the fastest form at 4 and 8 ranks (`barrier`
  parity and 1.48 times slower, `interleaved` 1.11 and 3.09 times slower); overlapping it with the GEMM block by block
  was slower and was not kept. Decode: `LLAMA_TP_DECODE_REDUCE=two-level` gains 7.2% (8B) and 3.6% (70B `hybrid`) at 8
  ranks, parity at 4; the default above two ranks with several per socket since 16 December
  ([snc4-follow-ups.md](results/snc4-follow-ups.md)).
- **Cross-tile latency** within a socket was not measured; cross-tile bandwidth was ([cluster.md](cluster.md#flatsnc4-nodes)).
- **The split residual at more than two ranks** (`LLAMA_TP_RESIDUAL=split`) is refused; the design keeps it a two-rank
  protocol ([snc4-design.md](research/snc4-design.md) section 4.4).

## Measurement and fairness

- **vLLM logits.** Capture vLLM's own logits to replace the modelled fidelity comparison
  (`2c91b0c:docs/status-2026-11-22.md` section 5; [xengine-8b.md](results/xengine-8b.md#result-in-one-paragraph), note of
  2026-11-21). The harness is at `develop` `6647545`.
- **Cross-engine follow-ups:** llama.cpp one process per socket; report the vLLM node-binding behaviour upstream; an anchor
  cell on the Cache node with privileged counters; SNC4 and a bigger batch
  ([xengine-8b.md section 10](results/xengine-8b.md#10-follow-ups)); the harness is at `develop` `6647545`.
- **K3**, the F3 acceptance comparison of the November plan, was never run; nothing depends on it. Its trigger: any change
  to the kernels or placement campaign scripts that relies on their agreement (`2c91b0c:docs/plans/README.md` status;
  `2c91b0c:docs/plans/E-followups/README.md` section 9; `2c91b0c:docs/status-2026-11-22.md` section 5).
