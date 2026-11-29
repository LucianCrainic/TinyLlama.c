# Decision records

Why each default and each boundary of the engine is what it is. One record per decision: the date, the decision, the
evidence (numbers copied from the linked document), who decided, and the state in the tree today. "Owner" is the
repository owner; "measured rule" means the decision followed from a gate written before the measurement; "the plan"
means the decision is stated in a plan file, now readable at `2c91b0c`. The order follows [timeline.md](timeline.md).

## The plan of 1 November 2026

### 1. Placement kept separate from tensor parallelism

- **Date.** 1 November 2026.
- **Decision.** Placement (track A) and tensor parallelism (track B) are deliberately separate. A proves that the engine
  can own and verify memory placement with no change in computation, and its exit gate is a one-socket result; B changes
  the computation and builds on A's regions.
- **Evidence.** `2c91b0c:docs/plans/README.md` section 2.
- **Who.** The plan.
- **Now.** Separate knobs: `LLAMA_PLACEMENT` and `LLAMA_SOCKETS` ([configuration.md](../configuration.md)); two sockets
  always place and verify their own shards ([architecture.md section 2](../architecture.md#2-status-of-every-feature)).

### 2. No third-party libraries

- **Date.** 1 November 2026.
- **Decision.** No new third-party libraries: libnuma, memkind, oneDNN, BLAS and MPI are all excluded.
- **Evidence.** `2c91b0c:docs/plans/README.md` section 6.3; [numa-tensor-parallel-study.md section 1](../research/numa-tensor-parallel-study.md#1-recommendation-and-scope).
- **Who.** The plan.
- **Now.** The build links libm and, optionally, PCRE2, with `-pthread` (`CMakeLists.txt`).

### 3. The prefill precision ladder

- **Date.** 1 November 2026.
- **Decision.** AVX-512 FP32 GEMM first, then AMX-BF16, then AMX-INT8, each selectable and validated against the
  reference. BF16 is an explicit precision mode: FP32 execution never changes silently.
- **Evidence.** `2c91b0c:docs/plans/README.md` section 5.
- **Who.** Owner ("User decisions recorded for these plans").
- **Now.** AMX-BF16 runs only with `LLAMA_PRECISION=bf16` ([configuration.md](../configuration.md)).

### 4. AMX-INT8 keeps the Q8_0 group scales; W8A8 first

- **Date.** 1 November 2026.
- **Decision.** AMX-INT8 keeps the existing Q8_0 group scales and activation-quantization semantics, does W8A8 first, and
  W8A32 stays a separate path.
- **Evidence.** `2c91b0c:docs/plans/README.md` section 5.
- **Who.** Owner.
- **Now.** W8A32 never uses the batched GEMM and stays per token ([configuration.md](../configuration.md)).

### 5. Scope exclusions of the November plan

- **Date.** 1 November 2026.
- **Decision.** Out of every phase: a BF16 checkpoint format and BF16 K/V storage; K/V tiering across HBM and DDR,
  multi-request scheduling and batched decode; distributed top-k/top-p sampling; SNC or other multi-node-per-socket
  layouts; more than two sockets.
- **Evidence.** `2c91b0c:docs/plans/README.md` section 8.
- **Who.** The plan.
- **Now.** Batched decode was designed but not built (record 15). Placing K/V layers in DDR became part of the planned
  placement of 25 November ([hbm-ddr-placement.md](../results/hbm-ddr-placement.md)). The rest is unchanged; the open
  items are in the [roadmap](../roadmap.md).

## Tracks A to D, 8-17 November

### 6. W8A8 is judged by a statistical gate

- **Date.** 8 November 2026 (commit `55076e7`).
- **Decision.** W8A8 comparisons use a statistical gate (rms ≤ 0.2, argmax ≥ 0.9, max ≤ 16) because requantization moves
  the logits by a noise floor (rms 0.063) under any change of FP32 order; W8A32 stays strict (1e-3).
- **Evidence.** `2c91b0c:docs/plans/README.md` milestone M3 and section 6.4; [architecture.md section 9](../architecture.md#9-correctness-gates-and-tests).
- **Who.** Measured rule.
- **Now.** In force ([architecture.md section 9](../architecture.md#9-correctness-gates-and-tests)).

### 7. No row partition (decision L8)

- **Date.** 8 November 2026.
- **Decision.** `LLAMA_TP_PARTITION=rows` decided against, to be reopened only if B7 showed reductions plus waits above 20%.
- **Evidence.** [B7, decision L8](../results/phase-checks.md#41b-decision-l8-and-the-packed4-decode-layout-2026-11-08);
  B7 measured reductions plus waits below 0.1% of the token ([tensor-parallel.md, Decisions](../results/tensor-parallel.md#decisions));
  `2c91b0c:docs/plans/remaining-work.md` section 0.
- **Who.** Measured rule.
- **Now.** Not built.

### 8. The packed4 FP32 decode layout not adopted, then removed

- **Date.** 17 November 2026 (not adopted); removed on 20 November 2026.
- **Decision.** `LLAMA_FP32_LAYOUT=packed4` not adopted as a default: +3.2% at one of six 8B and 1B FP32 contexts, 14.0 GB
  more HBM per socket ([tensor-parallel.md, Decisions](../results/tensor-parallel.md#decisions);
  [numa-tp-prefill.md section 7](../results/numa-tp-prefill.md#7-decisions)). The audit removed it (F1).
- **Evidence.** As above; [audit-2026-11.md F1](audit-2026-11.md#f1-experimental-paths-kept-after-their-decision-done-on-this-branch).
- **Who.** Measured rule (B7, D2); removal in the audit.
- **Now.** Retired: setting `LLAMA_FP32_LAYOUT` is an error ([configuration.md, Retired](../configuration.md#retired)).

### 9. Socket leaders pinned to their own CPUs

- **Date.** 8 November 2026.
- **Decision.** Fix the two-socket decode: both socket leaders had been pinned to one CPU.
- **Evidence.** Two-socket decode was first measured slower than one socket (8B FP32 11.3 against 14.6-14.9 tok/s); after
  the fix 1.86× one socket on 8B FP32 (30.2 against 16.2 tok/s) (`2c91b0c:docs/plans/README.md` milestone M3;
  [B7 findings](../results/phase-checks.md#findings-of-the-investigation-2026-11-08)).
- **Who.** Measured (the B7 investigation).
- **Now.** `team_adopt_leader` puts the main thread back on its own CPU.

### 10. The D2 defaults

- **Date.** 17 November 2026; implemented on 20 November 2026.
- **Decision.** Two sockets the default on a dual-socket HBM node; batched prefill the default; AMX-INT8 the default for Q8
  checkpoints when AMX is present; AMX-BF16 opt-in; engine-owned placement an option.
- **Evidence.** Two sockets: decode 12 of 12 cells (1.54-1.91x), prefill 34 of 36 (1.24-2.15x). Batched prefill: 8B
  2048 tokens 121 s to 10.5 s (FP32). AMX-INT8: 3.4x on one socket (754 against 223 tok/s). AMX-BF16: 3.6x the AVX-512
  FP32 GEMM on one socket (722 against 199 tok/s) ([numa-tp-prefill.md section 7](../results/numa-tp-prefill.md#7-decisions)).
- **Who.** Measured rule (the D2 decision table); the code defaults by the owner (record 18).
- **Now.** In force ([architecture.md section 2.1](../architecture.md#21-how-the-defaults-are-resolved)), with the prefill
  batch of W8A8 on AMX-INT8 raised to 1024 (record 24).

## Track E, 18-20 November

### 11. E3 (AMX-BF16 flash attention) postponed

- **Date.** 18 November 2026.
- **Decision.** E3 postponed; tune E2 and go to E4. E3 is reconsidered after E4 if the "about 2x at 8192" target is wanted.
- **Evidence.** The E2 kernel reached 1.90x at 22% of FP32 peak, not compute-bound (FMA ports about 27% busy); the E4 TTFT
  gate was already met by `tiled` (1.66x at 8192 on 8B AMX-BF16) (`2c91b0c:docs/plans/E-followups/README.md` E2.8;
  [prefill-attention.md](../results/prefill-attention.md)).
- **Who.** Owner.
- **Now.** Not implemented as planned; an AMX-BF16 flash attention with a persistent BF16 K/V copy came later with the
  prefill-gap work (record 24).

### 12. `LLAMA_ATTN=tiled` the prefill default

- **Date.** 19 November 2026.
- **Decision.** `tiled` on every rung tested.
- **Evidence.** E4: `tiled` faster in 32 of 32 cells; 8B 8192 tokens one socket 1.55x on AMX-BF16 (16.2 against 25.1 s);
  decode ratio 0.997; 30 of 30 logit gates pass ([numa-tp-prefill.md section 7](../results/numa-tp-prefill.md#7-decisions);
  [prefill-attention.md section 2](../results/prefill-attention.md#2-e4-prefill-attention-campaign-split-against-tiled-2026-11-19)).
- **Who.** Owner.
- **Now.** Default for FP32 and BF16; W8A8 uses `amx` since record 24 ([configuration.md](../configuration.md)).

### 13. Decode attention stays `split`; `group` opt-in

- **Date.** 19 November 2026.
- **Decision.** `group` is faster beyond variability in all 16 long-context cells but misses the value gates; the default
  stays `split`.
- **Evidence.** 1B decode at 32768 on one socket 1.075x (FP32) and 1.103x (W8A8) against a target of 1.3x
  ([decode-attention.md section 7](../results/decode-attention.md#7-recommendation-and-follow-ups)).
- **Who.** Owner.
- **Now.** `split` default, `group` opt-in; the 70B study uses `group` for long-context 70B (record 28).

### 14. The head-major K/V cache the default

- **Date.** 20 November 2026.
- **Decision.** `LLAMA_KV_LAYOUT=head` the engine default; the one failing 512 cell waived.
- **Evidence.** Bitwise equal to `rows` (48 of 48 logit comparisons); with `LLAMA_ATTN_DECODE=group`, `(head, group)` reaches 1.34x FP32 and
  1.65x W8A8 of `(rows, split)` on 1B at 32768 one socket, and the 1B W8A8 two-socket gain at 32768 rises from 1.25x `(rows, split)` to 1.87x `(head, split)`;
  with the default `split`, head alone gives 1.19x and 1.36x; the 512 rule fails in 1 of 16 cells by 0.06%
  ([decode-attention.md section 9](../results/decode-attention.md#9-the-head-major-kv-cache-in-the-engine-e54)).
- **Who.** Owner (cell waived).
- **Now.** Default; `LLAMA_KV_LAYOUT=rows` restores the old layout.

### 15. Batched decode: the gate failed on latency

- **Date.** 19 November 2026.
- **Decision.** The E6 gate as written fails; the go/no-go D-E3 is prepared, not taken.
- **Evidence.** 2.05-2.94x aggregate at N = 8 on 8B W8A8 at 2048 tokens (modeled), but a per-request step of 2.7-3.9x the
  single-request token against a limit of 1.5x; two independent one-socket processes tie batched two-socket decode at
  N = 8 ([batched-decode-design.md section 7](../research/batched-decode-design.md#7-for-the-owner-decision-d-e3-prepared-not-taken)).
- **Who.** Measured rule; D-E3 is the owner's.
- **Now.** Open ([roadmap](../roadmap.md)).

## The audit, 20-21 November

### 16. Experimental paths removed after their decision; retired knobs rejected

- **Date.** 20-21 November 2026 (merged as `4432ede`).
- **Decision.** Remove the losing paths and the knobs of finished sweeps; setting a retired knob is an error, so an old
  script cannot silently measure the default path under an old label.
- **Evidence.** [audit-2026-11.md F1 and F5](audit-2026-11.md#3-findings).
- **Who.** The audit.
- **Now.** [configuration.md, Retired](../configuration.md#retired).

### 17. Worker teams the only backend

- **Date.** 20 November 2026.
- **Decision.** Teams became the default backend on one socket too, then the OpenMP backend was removed.
- **Evidence.** Decode 5-8% faster on teams (8B Q8_0 a tie), prefill within 2% except 1B FP32 (6.5% slower)
  ([audit-2026-11.md F2](audit-2026-11.md#f2-two-scheduler-backends-where-one-is-the-measured-winner-done-on-this-branch-openmp-removed)).
- **Who.** Owner (decisions of 20 November 2026).
- **Now.** `LLAMA_BACKEND=teams` is accepted, any other value is an error; configure refuses an OpenMP build
  ([building-and-testing.md](../building-and-testing.md)).

### 18. The code defaults follow D2

- **Date.** 20 November 2026.
- **Decision.** Implement the defaults D2 recommended (record 10).
- **Evidence.** [audit-2026-11.md F4](audit-2026-11.md#f4-defaults-lag-the-decisions-done-on-this-branch-owners-decision-of-20-november-2026).
- **Who.** Owner.
- **Now.** [architecture.md section 2.1](../architecture.md#21-how-the-defaults-are-resolved).

### 19. One forward pass

- **Date.** 20-21 November 2026 (merged as `4432ede`).
- **Decision.** One engine replaces the two per-precision engines (F3 step 1), and one socket runs through the shard engine
  with S = 1 (F3 step 2, `94df121`).
- **Evidence.** [audit-2026-11.md F3](audit-2026-11.md#f3-the-forward-pass-exists-six-times-done-on-this-branch).
- **Who.** The audit.
- **Now.** `src/model/engine.c` and `src/model/tp.c` ([architecture.md section 3](../architecture.md#3-source-map)).

### 20. Finished campaign scripts tagged and trimmed

- **Date.** 21 November 2026.
- **Decision.** Tag the tree `campaigns-2026-11` (at `3628b10`) and keep one generic job script at `HEAD`.
- **Evidence.** Scripts, campaign tools and `test_tools.py` went from about 7,800 lines to 2,540
  ([audit-2026-11.md F6](audit-2026-11.md#f6-campaign-infrastructure-outweighs-the-engine-done-on-this-branch)).
- **Who.** The audit.
- **Now.** [cluster.md](../cluster.md).

## Closing the gap, 21-24 November

### 21. HBM CAS counts are 32 B

- **Date.** 21 November 2026.
- **Decision.** The `hbm_cas_rd` counter counts 32 B, not 64 B; the counter-derived HBM byte and bandwidth figures of 10
  earlier documents were halved and marked.
- **Evidence.** Calibrated in job 5892172 ([xengine-8b.md, Validation record](../results/xengine-8b.md#validation-record));
  `2c91b0c:docs/status-2026-11-22.md` section 1.
- **Who.** Measured.
- **Now.** Every affected results document carries the correction banner.

### 22. Serving and SGLang out of scope

- **Date.** 21 November 2026.
- **Decision.** Multi-request serving and SGLang stay out of the comparison.
- **Evidence.** `2c91b0c:docs/status-2026-11-22.md` section 5; [xengine-8b.md, Plan](../results/xengine-8b.md#plan).
- **Who.** Owner.
- **Now.** Unchanged.

### 23. The HBM capacity study parked

- **Date.** 21 November 2026.
- **Decision.** Park the study; focus on prefill.
- **Evidence.** `2c91b0c:docs/status-2026-11-22.md` section 4; [hbm-capacity-study.md](../research/hbm-capacity-study.md).
- **Who.** Owner.
- **Now.** Parked; its open questions are in the [roadmap](../roadmap.md). The capacity side was later taken up by the
  hybrid memory campaign ([hybrid-memory.md](../results/hybrid-memory.md)).

### 24. The prefill-gap flips

- **Date.** 21 November 2026.
- **Decision.** Defaults: the pipelined AMX-INT8 Q8_0 kernel, the vector `exp` in SwiGLU, `LLAMA_ATTN=amx` for `runq`
  (FP32 and BF16 keep `tiled`), and M = 1024 for W8A8 on AMX-INT8. The per-channel format (file format 4) stays opt-in.
- **Evidence.** Per-knob A/Bs and gates in [prefill-gap.md section 8](../results/prefill-gap.md#8-flip-decisions), for
  example `LLAMA_PREFILL_BATCH` 1.822 → 1.675 s, bitwise for M 128-2048; the per-channel format fails the Hugging Face
  gate on both paths (RTN batched 0.342-0.394).
- **Who.** Measured rule (bitwise or the Hugging Face gate on the batched path).
- **Now.** In force, except the pipelined kernel, which record 27 replaced.

### 25. Hugging Face gates judge both paths

- **Date.** 21 November 2026.
- **Decision.** `compare_engines.py --both-paths` judges the per-token and the batched path against one reference, and the
  gate script uses it.
- **Evidence.** The HF gates had measured only the per-token (decode) path (`2c91b0c:docs/status-2026-11-22.md` section
  2.4; [prefill-gap.md, Validation record](../results/prefill-gap.md#validation-record)).
- **Who.** Measured (found during the prefill-gap work).
- **Now.** [building-and-testing.md](../building-and-testing.md).

### 26. The Wo column split dropped; the interleaved reduction the default

- **Date.** 22 November 2026.
- **Decision.** `LLAMA_TP_BATCH_REDUCE=interleaved` the default; a column split of Wo dropped.
- **Evidence.** The column split was modelled at only −7 ms; the interleaved reduction gave P 2S −30 ms paired median, L 2S
  −161 to −175 ms, bitwise (`2c91b0c:docs/status-2026-11-22.md` sections 3.1-3.3;
  [prefill-gap.md section 10](../results/prefill-gap.md#10-two-socket-wow2-the-reduction-interleaved-with-the-projection-branch-perfwo-2s-split)).
- **Who.** Measured.
- **Now.** `interleaved` default, `barrier` the way back; `wo` retired (record 34).

### 27. gs64 GEMM: skewed store and rows K-block order

- **Date.** 24 November 2026.
- **Decision.** `LLAMA_Q8_GEMM=skewed` and `LLAMA_Q8_KB_ORDER=rows` the defaults.
- **Evidence.** Bitwise; P 1S 1.302 → 1.285 s, then 1.285 → 1.170 s ([gs64-gemm.md section 5](../results/gs64-gemm.md#5-flip-decisions)).
- **Who.** Measured rule.
- **Now.** In force; `pipelined` and `chunks` retired (record 34), `chunk` stays the way back.

## The hybrid memory campaign, 24-28 November

### 28. Weight-first hybrid policy, AMX pack copy in DDR, group attention for long-context 70B

- **Date.** Recorded in the 70B study (older tree), ported on 25 November 2026.
- **Decision.** Use the weight-first hybrid policy for the 70B Q8_0 model at the tested 56 GiB per-socket HBM budget;
  choose DDR for the AMX pack copy when using AMX prefill; use `LLAMA_ATTN_DECODE=group` for the tested long-context 70B
  workload.
- **Evidence.** [hbm-ddr-70b.md, Decisions](../results/hbm-ddr-70b.md#decisions).
- **Who.** The study.
- **Now.** The planner's `hybrid` plan keeps the packed copy in DDR by default (`LLAMA_HYBRID_PACKED`,
  [configuration.md, Planned placement](../configuration.md#planned-placement)).

### 29. G1 marginal: P3 only as a bounded opt-in prototype

- **Date.** 25 November 2026.
- **Decision.** Marginal. P3 as a bounded prototype (decode GEMV row split, opt-in), with the spill case as the main
  motivation; first the 2 MiB GEMV stagger fix.
- **Evidence.** Raw split or shared reads never beat HBM-only (569.1 GB/s); engine Q8 GEMV row split +1.4% and +2.3% on
  node A, +3.9% on node B (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, G1;
  [concurrent-tier-bandwidth.md section 1](../results/concurrent-tier-bandwidth.md#1-answer)).
- **Who.** Gate G1 of the campaign.
- **Now.** P3 was built as an opt-in (record 31).

### 30. `LLAMA_GEMV_STAGGER=1` the default

- **Date.** 25 November 2026.
- **Decision.** The staggered Q8 decode GEMV becomes the engine default.
- **Evidence.** Bitwise unchanged; +1.2 to +12% decode on 2 MiB pages on two Flat nodes, gs64 and gs32; no effect on
  4 KiB pages (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, Decisions; [gemv-stagger.md](../results/gemv-stagger.md)).
- **Who.** Owner ("Yes, make default").
- **Now.** Always on; `LLAMA_GEMV_STAGGER=0` retired (record 34).

### 31. The concurrent row split opt-in, for weight spill only

- **Date.** 26 November 2026.
- **Decision.** `LLAMA_HYBRID_SPLIT=rows` merged opt-in; defaults and default numerics unchanged. Use only for weight spill
  (`DDR_FRACTION=auto`, 14-20 DDR cores).
- **Evidence.** No gain when the model fits on 1S or 2S; 70B one socket with spilled weights 5.370 against 4.834 tok/s serial,
  +11.1% (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, P3; [concurrent-tiers.md, Validation record](../results/concurrent-tiers.md#validation-record)).
- **Who.** Measured.
- **Now.** Opt-in ([configuration.md, Planned placement](../configuration.md#planned-placement)).

### 32. The 70B HBM baseline is hybrid 80/80 with the packed copy in DDR

- **Date.** 24-25 November 2026 (P2).
- **Decision.** The 70B HBM baseline (C1) is `hybrid` with all weight and K/V layers in HBM and `LLAMA_HYBRID_PACKED=ddr`.
- **Evidence.** `hbm-only` overflows with the packed copy (per socket at 8192 positions weights 34.4 GiB + packed 33.9 +
  rest 5.0 = 73.2 GiB against the 56 GiB budget) (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, P2 notes;
  [hybrid-memory.md section 2](../results/hybrid-memory.md#2-c1-c2-the-70b-baselines-on-two-sockets)).
- **Who.** Measured (the planner's admission).
- **Now.** Every "HBM" 70B row of the campaign is that hybrid.

### 33. Prewarmed TTFT is the reported figure

- **Date.** 28 November 2026.
- **Decision.** Report the prewarmed time to first token; report cold time to first token separately with its spread.
- **Evidence.** 70B 2S at 2048 tokens: 5.149 s prewarmed against 6.438 s cold; the harness does not move TTFT (check h1)
  (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, h1; [hybrid-memory.md section 3](../results/hybrid-memory.md#3-ttft-70b-two-sockets-c1-c2-c7-and-the-harness-check-h1)).
- **Who.** Measured (the campaign).
- **Now.** `LLAMA_BENCH_PREWARM_SECONDS` (opt-in) runs the untimed prewarm ([configuration.md](../configuration.md)).

## The cleanup, 29 November

### 34. Retired knob values

- **Date.** 29 November 2026.
- **Decision.** Retire `LLAMA_Q8_GEMM=pipelined`, `LLAMA_Q8_KB_ORDER=chunks`, `LLAMA_GEMV_STAGGER=0`,
  `LLAMA_TP_BATCH_REDUCE=wo` and `LLAMA_TOPOLOGY_ALLOW_FAR_HBM`, each for the reason its row gives.
- **Evidence.** [configuration.md, Retired](../configuration.md#retired).
- **Who.** Not stated in a document; merged as `2c91b0c`.
- **Now.** Setting any of them is an error.
