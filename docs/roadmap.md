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
  and in HBM) to test the cache-capacity reading; re-run the cross-engine 70B rows with `LLAMA_PREFILL_BATCH=1024`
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
  - K/V tiering from HBM to DDR: a target context whose K/V exceeds the per-socket HBM budget (now partly covered by the
    planned placement, [hbm-ddr-placement.md](results/hbm-ddr-placement.md)).
- **Hugging Face gate of the gs32 file**, on both paths; the weights are llama.cpp's, so it measures the GGUF quantization
  ([gs32-amx.md section 5](results/gs32-amx.md#5-follow-ups), item 2).

## Hybrid HBM and DDR, and capacity

- **The campaign's open cells.** Profiles of the 16- and 8-core split cells (two runs, about 4 minutes); a grid beyond the
  two balance points at 98304 and 131072; real fills above 32768 positions; C5 (BF16 and INT8 K/V, which do not exist in
  the engine); C8 (Cache mode, no Cache-mode node on the partition)
  ([hybrid-memory.md sections 6 and 8](results/hybrid-memory.md#8-not-done)).
- **Unresolved research questions:** the best data-class split; local HBM/DDR service at the core budget that saturates
  one tier; what the DDR packs cost in prefill; layer-granular K/V; SNC4
  ([hbm-ddr-design.md section 7](research/hbm-ddr-design.md#7-unresolved-research-questions)).
- **What the limits page does not know**, and the three jobs it would run first: 70B 2S TTFT at both batches, 70B 1S
  hybrid decode at 4096 positions, the 70B 2S decode ladder on the current tree
  ([hybrid-limits.md section 7](research/hybrid-limits.md#7-uncertainties-and-what-to-measure-first)). The 70B TTFT
  question was then taken up by [ttft-70b-diagnosis.md](results/ttft-70b-diagnosis.md), and 70B on one socket was measured
  in [hybrid-memory.md section 5](results/hybrid-memory.md#5-c6-and-c6b-70b-on-one-socket-the-weights-do-not-fit).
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

## Measurement and fairness

- **vLLM logits.** Capture vLLM's own logits to replace the modelled fidelity comparison
  (`2c91b0c:docs/status-2026-11-22.md` section 5; [xengine-8b.md](results/xengine-8b.md#result-in-one-paragraph), note of
  2026-11-21).
- **Cross-engine follow-ups:** llama.cpp one process per socket; report the vLLM node-binding behaviour upstream; an anchor
  cell on the Cache node with privileged counters; SNC4 and a bigger batch
  ([xengine-8b.md section 10](results/xengine-8b.md#10-follow-ups)).
- **K3**, the F3 acceptance comparison of the November plan, was never run; nothing depends on it. Its trigger: any change
  to the kernels or placement campaign scripts that relies on their agreement (`2c91b0c:docs/plans/README.md` status;
  `2c91b0c:docs/plans/E-followups/README.md` section 9; `2c91b0c:docs/status-2026-11-22.md` section 5).
