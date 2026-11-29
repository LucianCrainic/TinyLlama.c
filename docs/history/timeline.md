# Timeline

The story of TinyLlama.c from its first commit (31 October 2026) to 29 November 2026, one entry per milestone. Each
entry gives the dates, the goal, what was built, the headline numbers (copied from the linked results document), the
decision, the merge commits (current history, see [hash-map.md](hash-map.md)) and job IDs, and the plan it followed. A
plan line `2c91b0c:docs/plans/...` names a plan file that was folded into these documents and deleted; it can still be
read with `git show 2c91b0c:<path>`. The decisions are restated, with their evidence, in [decisions.md](decisions.md);
what is still open is in [../roadmap.md](../roadmap.md). The engine was called llama3.x.c until 28 November 2026.

## Before 31 October 2026: llama2.c and its Llama 3 fork

The engine descends from llama2.c and its Llama 3 fork: one file, FP32 and Q8_0, OpenMP
([audit-2026-11.md section 1](audit-2026-11.md#1-how-the-engine-got-here), period 2023-2024). The audit's table points to
"git history before `fd72198`"; that history is not in this repository. The current history starts at `e89b80a`
("chore: initialize repository", 31 October 2026), and the Phase 1 merge `fd72198` has six ancestors.

- **Plan:** no committed plan.

## October-November 2026: the single-socket engine

### 31 Oct: Phase 1 baseline

- **Goal.** A shared runtime, an instrumented benchmark mode and validated inference baselines on the existing engine.
- **Built.** Runtime infrastructure and benchmark mode, converter and tokenizer fixes, serialized fatal-error reporting,
  and the first baseline measurements (commits `a9871aa`, `aecaf07`, `192daf0`, `e77bdd5`).
- **Merge.** `fd72198` (31 October 2026). The validation record that carries the first baselines is
  [phase2-baseline.md](../results/phase2-baseline.md).
- **Plan:** no committed plan.

### 1 Nov: Phase 2, configuration-driven Llama 3.x

- **Goal.** Run Llama 3.x from its configuration: v3 checkpoints, the Llama 3 tokenizer and chat template, the JSON report,
  and tests ([audit-2026-11.md section 1](audit-2026-11.md#1-how-the-engine-got-here)).
- **Built.** The formats of [architecture.md section 11](../architecture.md#11-model-formats).
- **Numbers.** Real 3.2-1B and 3.1-8B Instruct FP32 reference and smoke tests passed. FP32 Cache Mode baseline, Llama 3.1
  8B Instruct, 32 threads, 86-token prompt: decode 2.75094 ± 0.00231 tok/s; Llama 3.2 1B Instruct, 8 threads: 5.65254 ±
  0.00304 tok/s ([phase2-baseline.md](../results/phase2-baseline.md)).
- **Decision.** Full acceptance stays pending real 3B weights and further 8B INT8 qualification (open, see
  [roadmap](../roadmap.md)).
- **Merge.** `d1a2c38` (1 November 2026).
- **Plan:** no committed plan.

### 1 Nov: AVX-512 kernels, Q8 tuning, decode profile, roofline

- **Goal.** Make decode use the memory bandwidth of a socket, and find where the remaining time goes.
- **Built.** AVX-512 GEMV, attention and norm kernels, Q8_0 tuning, a decode phase profile, and the HBM/DDR roofline
  ([hbm-roofline.md](../research/hbm-roofline.md)).
- **Numbers.** One socket, 56 threads, weights staged in HBM: 8B FP32 decode 7.52 to 14.90 tok/s (1.98×), 8B Q8_0 18.17
  to 44.49 tok/s (2.45×); 8B FP32 reads 447 GB/s, 81% of the 552 GB/s HBM ceiling
  ([simd-kernels.md](../results/simd-kernels.md)).
- **Merge and job.** `6d21a91` (1 November 2026); job 5621182.
- **Plan:** no committed plan.

## 1-17 November 2026: NUMA placement, two-socket tensor parallelism, batched prefill

The plan of 1 November 2026 (`2c91b0c:docs/plans/README.md`) split three features into phases: explicit NUMA placement
(track A), one model split across both sockets (track B) and batched prefill with AMX (track C), with shared foundations
(F) and an integration track (D). Its design rationale is [numa-tensor-parallel-study.md](../research/numa-tensor-parallel-study.md).
The motivation, measured in job 5621182: 8B FP32 decoded at 14.90 tok/s on one socket with local HBM, and at 6.42 tok/s
with 112 threads on both sockets and the weights on HBM node 2; "Simply adding the second socket's threads makes decode
slower". On 8 November the local code was finished first and the cluster stages ordered after it, with the rule "§2
starts only when §1 has no code left to write" (`2c91b0c:docs/plans/remaining-work.md`). The check results of every
phase are in [phase-checks.md](../results/phase-checks.md).

### 1-7 Nov: M1, worker teams and bound regions

- **Goal.** Teams match OpenMP on one socket; bound regions verified on all four nodes (phases F1-F3, A1-A3).
- **Built.** The tensor manifest, persistent pthread worker teams, report schema v2 and the campaign script library,
  topology discovery, bound memory regions and page verification.
- **Numbers.** Teams match OpenMP: agreement 2.5e-5, decode +4% to +11%, the Hugging Face gate under `teams` passes for 1B
  and 8B FP32 ([F2](../results/phase-checks.md#f2-persistent-worker-teams)); bound regions verified on all four nodes
  ([A3](../results/phase-checks.md#a3-placement-verification)).
- **Decision.** M1 complete (2026-11-07). The F3 acceptance comparison (K3) stayed open and was never run.
- **Merge and jobs.** `a44944f` (7 November 2026); jobs 5622314, 5622320, 5622322.
- **Plan:** `2c91b0c:docs/plans/README.md`, `2c91b0c:docs/plans/00-foundations/`, `2c91b0c:docs/plans/A-numa-placement/`.

### 1-7 Nov: M2, owned placement and batched FP32 prefill

- **Goal.** Engine-owned HBM placement matches the staged baseline; batched FP32 prefill matches per-token (phases A4-A5,
  C1-C3).
- **Built.** The owned weight loader, K/V and workspace placement, the batched forward API, the AVX-512 FP32 GEMM, and
  batched causal attention with K/V append.
- **Numbers.** Owned HBM placement bitwise identical to the staged baseline on 1B and 8B, FP32 and Q8_0. Batched FP32
  prefill bitwise on the reference path, and within 4.8e-4 max |Δlogit| and 100% argmax with the AVX-512 GEMM; 8B
  prefill at a 2048-token prompt 10.5x faster at M = 64 with unchanged decode
  ([A4](../results/phase-checks.md#a4-owned-weight-loader), [C2](../results/phase-checks.md#c2-avx-512-fp32-batched-gemm)).
- **Decision.** M2 complete (2026-11-07); the A6 campaign was outside its gate.
- **Merge and jobs.** `a44944f`; jobs 5693937, 5693938.
- **Plan:** `2c91b0c:docs/plans/A-numa-placement/`, `2c91b0c:docs/plans/C-batched-prefill/`.

### 7-9 Nov: A6, one-socket placement campaign

- **Goal.** Measure engine-owned placement (`LLAMA_PLACEMENT=ddr|hbm`, THP) against the staged-file baseline on one socket.
- **Numbers.** 8B decode, 56 threads: FP32 15.69 tok/s owned HBM against 16.07 staged; W8A8 50.76 against 50.91; owned
  DDR 8.41 and 29.69 ([numa-placement.md](../results/numa-placement.md)).
- **Decision.** Engine-owned placement became an option, not the one-socket default (D2, see
  [decisions.md](decisions.md)). The long-context point was covered by B7.
- **Merge and job.** `757eab5` (9 November 2026); job 5713411.
- **Plan:** `2c91b0c:docs/plans/A-numa-placement/A6-one-socket-placement-campaign.md`.

### 7-9 Nov: C4-C7, AMX prefill and the C7 campaign

- **Goal.** Climb the prefill precision ladder on one socket: AVX-512 FP32 GEMM, AMX-BF16, AMX-INT8 (phases C4-C7).
- **Built.** AMX enablement, the AMX-BF16 precision mode (`LLAMA_PRECISION=bf16`), AMX-INT8 for Q8_0, and the C7 campaign.
- **Numbers.** 8B at 2048 prompt tokens, one socket: per-token FP32 17.3 tok/s; AVX-512 FP32 GEMM 183 (10.6x); AMX-BF16
  640; Q8 per token 49.1, AVX-512 Q8 GEMM 218 (4.4x), AMX-INT8 647 (13.2x). At 8192 tokens attention is 74-75% of the
  forward ([batched-prefill.md](../results/batched-prefill.md)).
- **Merges and job.** Code `ffe3ed1` (7 November 2026); results `3249284` (16 November 2026); job 5713857.
- **Plan:** `2c91b0c:docs/plans/C-batched-prefill/`.

### 7-17 Nov: M3, two-socket decode

- **Goal.** One model instance as two socket-owned shards: half the heads, FFN channels and vocabulary rows per socket,
  two reductions per layer (phases B1-B7).
- **Built.** Shard descriptors and packing, partial-output kernels, socket-local K/V, the cross-socket reduction, and the
  two-socket FP32 and Q8 forward passes ([B1](../results/phase-checks.md#b1-shard-descriptors-and-packing) to
  [B6](../results/phase-checks.md#b6-two-socket-q8_0-w8a8-and-w8a32)).
- **Numbers.** Two-socket decode was first measured slower than one socket (8B FP32 11.3 against 14.6-14.9 tok/s); the
  cause was both socket leaders pinned to one CPU, fixed on 8 November
  ([B7 findings](../results/phase-checks.md#findings-of-the-investigation-2026-11-08)). The B7 campaign: 8B FP32 1.87x /
  1.92x / 1.99x and 8B W8A8 1.84x / 1.77x / 1.90x one socket at contexts 512 / 8192 / 32768, 12 of 12 cells won
  ([tensor-parallel.md](../results/tensor-parallel.md)).
- **Decision.** M3 complete (2026-11-17). The row partition was not built (decision L8) and the packed4 FP32 layout was
  not adopted.
- **Merges and jobs.** Code `ffe3ed1`; results `51fe649` (17 November 2026); jobs 5839003, 5839004.
- **Plan:** `2c91b0c:docs/plans/B-tensor-parallel/`, `2c91b0c:docs/plans/remaining-work.md`.

### 8-17 Nov: M4, two-socket batched prefill

- **Goal.** Two-socket batched prefill that agrees with the one-socket batched reference at every rung (phase D1).
- **Numbers.** 20 of 20 comparisons and 8 of 8 placement checks pass (jobs 5704689, 5713378); 8B at 2048 tokens:
  AMX-BF16 1354 tok/s, AMX-INT8 1341, 1.78-1.93x one socket after the row-parallel RMSNorm and RoPE; the Hugging Face gate
  with two sockets passes (1B 2.5e-5, 8B 7.7e-5, job 5837867)
  ([D1](../results/phase-checks.md#d1-two-socket-batched-prefill)).
- **Decision.** M4 complete (2026-11-17).
- **Merges.** `3c1a3c5` (8 November 2026), `b6d3b2f` and `6271289` (9 November), Hugging Face gates `bccbb5f`
  (17 November).
- **Plan:** `2c91b0c:docs/plans/D-integration/D1-two-socket-batched-prefill.md`.

### 17 Nov: M5, the final campaign D2 and the go/no-go per feature

- **Goal.** One controlled campaign over the whole feature set, and a decision per feature.
- **Numbers.** 8B at a 2048-token prompt: time to first token 121.3 s (FP32, per token, one socket) to 10.5 s (AVX-512
  GEMM), 2.94 s (AMX-BF16) and 1.61 s (AMX-BF16 on two sockets, 75x); Q8 41.2 s to 2.82 s (AMX-INT8) and 1.62 s on two
  sockets (25x). 288 reports, placement verified in every one
  ([numa-tp-prefill.md](../results/numa-tp-prefill.md)).
- **Decision.** Two sockets the default on a dual-socket HBM node, batched prefill the default, AMX-INT8 the default for Q8
  with AMX, AMX-BF16 opt-in, engine-owned placement an option, packed4 not adopted
  ([numa-tp-prefill.md section 7](../results/numa-tp-prefill.md#7-decisions)). The code followed on 20 November.
- **Merges and jobs.** Results `80da9aa`; jobs 5845031, 5845032.
- **Plan:** `2c91b0c:docs/plans/D-integration/D2-final-campaign-and-decision.md`.

## 18-20 November 2026: Track E, attention

The follow-up plan of 18 November 2026 (`2c91b0c:docs/plans/E-followups/README.md`) ordered phases E0-E6 by expected gain
per unit of work, each with a correctness gate, a value gate and a go/no-go decision. Faster prefill attention came first.

### 18 Nov: E0, attention profile, and E1, the harness

- **Goal.** Measure attention before changing it (E0); a validation harness, knob and determinism gate (E1).
- **Numbers.** The bench reproduces 77% of the profiled engine attention time (gate: within 20%), so the E0 value gate
  failed and the bench became a relative instrument. Prefill attention is instruction and compute bound inside the core,
  at 11-13% of the FP32 peak ([attention-profile.md](../results/attention-profile.md)). E1: defaults bitwise, FP32 gate
  8/8 identical, 13/13 mutations caught ([E1 section](../results/attention-profile.md#e1-harness-and-determinism-gate)).
- **Merges and jobs.** `8307e7a`, `75dd18b` (18 November 2026); jobs 5860637, 5863571.
- **Plan:** `2c91b0c:docs/plans/E-followups/README.md` (E0, E1).

### 18-19 Nov: M6, tiled prefill attention

- **Goal.** Faster prefill attention: a fused register-tiled FP32 kernel (E2) and the prefill campaign (E4).
- **Numbers.** E2: 8B AMX-BF16 prefill at 8192 tokens from 30.68 s to 18.52 s time to first token (1.66x); kernel 1.90x
  at 22% of FP32 peak. E4 (bench job 5864134, commit `0414151`): 8B at 8192 tokens on one socket 25.06 s (split) to
  16.18 s (AMX-BF16, 1.55x); 2048 tokens faster in 16 of 16 cells; decode unchanged (ratio 0.997); 30 of 30 logit gates
  pass ([prefill-attention.md](../results/prefill-attention.md)).
- **Decision.** E3 (AMX-BF16 flash attention) postponed by the owner on 2026-11-18; `LLAMA_ATTN=tiled` the code default by
  the owner on 2026-11-19.
- **Merges and jobs.** `c271cb8`, `1b16516`; default switch `28a0fb0` (19 November 2026); jobs 5864099, 5864123, 5864134.
- **Plan:** `2c91b0c:docs/plans/E-followups/README.md` (E2, E3, E4).

### 19-20 Nov: M7, decode attention and the head-major K/V cache

- **Goal.** Faster decode attention at long context (E5), then a head-major K/V layout (E5.4).
- **Numbers.** `LLAMA_ATTN_DECODE=group` is faster than `split` in 16 of 16 cells at 8192 and 32768 tokens but misses
  both value gates: 1B decode at 32768 on one socket 1.075x (FP32) and 1.103x (W8A8) against 1.3x
  ([decode-attention.md](../results/decode-attention.md)). The head-major layout (`LLAMA_KV_LAYOUT=head`) is bitwise equal
  to `rows`. With `LLAMA_ATTN_DECODE=group`, `(head, group)` reaches 1.34x FP32 and 1.65x W8A8 of `(rows, split)` on 1B at
  32768 one socket, and the 1B W8A8 two-socket gain at 32768 rises from 1.25x `(rows, split)` to 1.87x `(head, split)`; with the default `split`, head alone
  gives 1.19x and 1.36x
  ([decode-attention.md section 9](../results/decode-attention.md#9-the-head-major-kv-cache-in-the-engine-e54)).
- **Decision.** Decode default stays `split`. The owner waived the one failing 512 cell (0.06%) and made `head` the engine
  default on 2026-11-20.
- **Merges and jobs.** `84ce999`, `eeae639`, `1310a1a`; results `51d0e38`; default switch `7d6e230` (20 November 2026);
  jobs 5870935, 5876098 to 5876592.
- **Plan:** `2c91b0c:docs/plans/E-followups/README.md` (E5).

### 19 Nov: E6, batched decode design

- **Goal.** Decide with a model and a small experiment whether multi-request batching is worth a full plan (design only).
- **Numbers.** 8B W8A8 at 2048 tokens, N = 8: 2.05-2.94x aggregate (modeled) but a per-request step of 2.7-3.9x the
  single-request token, against a limit of 1.5x ([batched-decode-design.md](../research/batched-decode-design.md)).
- **Decision.** The gate failed on latency; the go/no-go D-E3 is the owner's and is open ([roadmap](../roadmap.md)).
- **Merge and job.** `a9520a9` (19 November 2026); job 5875687.
- **Plan:** `2c91b0c:docs/plans/E-followups/README.md` (E6).

## 20-21 November 2026: audit and simplification

- **Goal.** Remove complexity that no measured benefit, correctness role or test role justifies
  ([audit-2026-11.md](audit-2026-11.md)).
- **Built.** Experimental paths removed after their decision, with a guard that rejects retired knobs (F1); OpenMP removed,
  worker teams the only backend (F2); one forward pass (F3 steps 1 and 2); defaults that follow D2, by the owner's
  decision of 20 November 2026 (F4); knob sprawl cut (F5); the finished campaign scripts tagged `campaigns-2026-11` and
  removed from the tree (F6).
- **Merge and tag.** `4432ede` (21 November 2026); tag `campaigns-2026-11` at `3628b10`.
- **Plan:** no committed plan (the audit is its own plan).

## 21-24 November 2026: closing the gap to other engines

### 21 Nov: 8B cross-engine comparison and the 32 B HBM CAS

- **Goal.** Compare the engine with llama.cpp and vLLM (CPU) on the same model, prompt and node
  ([xengine-8b.md, Plan](../results/xengine-8b.md#plan)).
- **Numbers.** 8B W8A8 decode / time to first token at a 2048-token prompt, Flat HBM: this engine 1S 51.9 / 2.26 s, 2S
  99.1 / 1.37 s; llama.cpp 1S 40.6 / 4.56 s; vLLM (HBM patched) 1S 40.5 / 0.62 s, 2S 61.2 / 0.37 s. Decode on HBM is
  1.63–1.74x DDR for all three engines; prefill gains only 1.00–1.20x (`2c91b0c:docs/status-2026-11-22.md`,
  [xengine-8b.md](../results/xengine-8b.md)).
- **Decision.** HBM CAS counts are 32 B, not 64 B (calibrated): the counter-derived HBM figures of earlier documents were
  halved and marked. Serving and SGLang out of scope (owner, 21 November).
- **Merges and jobs.** `1c77c18`, `af731fb`, `8a992c7` (21 November 2026); jobs 5892196, 5892201, 5892202.
- **Plan:** `2c91b0c:docs/plans/xengine-comparison.md` (its question, engines, memory configurations, fairness rules and
  instrumentation are kept in [xengine-8b.md, Plan](../results/xengine-8b.md#plan)).

### 21 Nov: HBM capacity study planned, then parked

- **Goal.** A 70B model whose weights plus K/V cache approach or exceed the 128 GB of HBM
  ([hbm-capacity-study.md](../research/hbm-capacity-study.md)).
- **Numbers (planned).** Weights 34.4 GiB per socket in Q8_0; FP32 K/V 320 KiB per token per socket; the 56 GiB budget
  is crossed at about 69k tokens (`2c91b0c:docs/status-2026-11-22.md`).
- **Decision.** Parked by the owner's decision of 21 November, which put the focus on prefill.
- **Merge.** `60406b0` (21 November 2026).
- **Plan:** the study itself, [hbm-capacity-study.md](../research/hbm-capacity-study.md).

### 21-22 Nov: the prefill gap and the two-socket Wo/W2 reduction

- **Goal.** Close the W8A8 prefill gap to vLLM, then interleave the two-socket Wo/W2 reduction with the projection.
- **Numbers.** Time to first token, P (2048 tokens) 1S 2.29 to 1.31 s, P 2S 1.39 to 0.80 s, L (8192 tokens) 1S 14.8 to
  6.67 s; the per-channel format 0.91 s at P 1S but it fails the Hugging Face gate (rms 0.34–0.40). The interleaved
  reduction: P 2S −30 ms paired median, L 2S −161 to −175 ms (`2c91b0c:docs/status-2026-11-22.md`,
  [prefill-gap.md](../results/prefill-gap.md)).
- **Decision.** The flips of [prefill-gap.md section 8](../results/prefill-gap.md#8-flip-decisions); the per-channel
  format opt-in only; Hugging Face gates must judge the per-token and the batched path; the Wo column split dropped
  (modelled −7 ms). Pushed with `f1c05b3` on 22 November before the final-tree gate, by the owner's decision; that gate
  (job 5904513) passed on 23 November.
- **Merges and jobs.** `3e864a1`, `b188f7b`, `f1c05b3` (22 November 2026); jobs 5892439, 5898022 to 5898043, 5904513.
  The cluster went into a scheduled maintenance drain on 22 November.
- **Plan:** no committed plan.

### 23-24 Nov: TTFT bimodality

- **Numbers.** Each process run lands in a fast or a slow mode: 1S 1.27–1.33 s against 1.37–1.51 s, 2S 0.71–0.78 s
  against 0.80–0.86 s; slow runs do the same memory work and spin longer at the team's barriers
  ([bimodality.md](../results/bimodality.md)).
- **Decision.** Cause not found; A/Bs at P interleave configurations with at least 15 repeats.
- **Merge.** `54c54c2` (24 November 2026).
- **Plan:** no committed plan.

### 24 Nov: gs64 GEMM

- **Numbers.** Time to first token −8 to −10% at P and L on one and two sockets, bitwise: P 1S 1.302 s to 1.170 s, P 2S
  0.760 s to 0.690 s ([gs64-gemm.md](../results/gs64-gemm.md)).
- **Decision.** `LLAMA_Q8_GEMM=skewed` and `LLAMA_Q8_KB_ORDER=rows` the defaults.
- **Merge and job.** `f112c3e` (24 November 2026); job 5910223.
- **Plan:** no committed plan.

### 24 Nov: gs32 AMX-INT8 and the gs32 decode GEMV

- **Goal.** Fast paths at group size 32, the Q8_0 block of llama.cpp's GGUF files.
- **Numbers.** Time to first token at P from 60.1 s to 1.76 s on one socket (34x) and from 30.3 s to 0.99 s on two (31x);
  decode GEMV 24.6 to 48.0 tok/s 1S, 47.8 to 91.2 2S, 0.94 of gs64 (`2c91b0c:docs/status-2026-11-22.md`,
  [gs32-amx.md](../results/gs32-amx.md)).
- **Merges and jobs.** `392ecf0`, `63446d8` (24 November 2026); jobs 5913457, 5913494.
- **Plan:** no committed plan.

### 21-25 Nov: the 70B study on an older tree, ported on 25 November

- **Goal.** Hybrid HBM and DDR placement and a three-engine comparison for Llama 3.1 70B.
- **Numbers.** The 40/80-layer hybrid pilot decoded at 8.18 tok/s, between 10.91 for HBM-only and 6.25 for DDR-only
  ([hbm-ddr-70b.md](../results/hbm-ddr-70b.md), measured on an older tree). The Q8 rows re-measured on the port
  (`70eb8b8`; DDR jobs 5929406 and 5929407, HBM job 5935580) ([xengine-70b.md](../results/xengine-70b.md)).
- **Decision.** The owner approved the port in seven steps on 24 November, including the optional 70B Q8 re-run
  (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, question Q1).
- **Merges.** `70eb8b8`, `b67a8e2`, `42e3ba5` (25 November 2026).
- **Plan:** no committed plan.

## 24-28 November 2026: the hybrid HBM and DDR memory campaign

The campaign started on 24 November 2026 from `develop` at `63446d8` with phases P0-P5 and a decision gate G1. It had no
committed plan; its ledger is at `2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, and its compute limits, node facts and
checkpoint manifest are in [cluster.md](../cluster.md).

### 24 Nov: P0, reconnaissance and limits

- **Built.** The compute limits, the node facts, and a sha256 manifest of the 70B and 8B engine files; no download was
  needed ([cluster.md](../cluster.md)).
- **Jobs.** 5916176-78 (debug partition), 5916180 (manifest).
- **Plan:** no committed plan.

### 24-25 Nov: P2, planned placement merged

- **Goal.** Merge `LLAMA_PLACEMENT=hbm-only|ddr|hybrid` (plan every large allocation before any exists, admit it against
  per-socket, per-tier budgets) into a `develop` that had gained memory users the planner did not know
  ([hbm-ddr-placement.md](../results/hbm-ddr-placement.md)).
- **Numbers.** Seven hazards fixed with a test each; A/B bitwise PASS 122/122; 1S HBM decode 44.74 vs 44.77, 2S 89.55 vs
  89.72 (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`).
- **Decision.** Merged on the owner's word with the test-q8-emul TSAN run incomplete; the push waited for TSAN job 5929318,
  which reported 0 races.
- **Merge and jobs.** `748f989` (25 November 2026); jobs 5916198, 5916200, 5916430, 5916531, 5923182.
- **Plan:** no committed plan.

### 24-25 Nov: P1, concurrent read bandwidth, and the G1 gate

- **Goal.** Do concurrent HBM and DDR reads on one socket exceed HBM-only?
- **Numbers.** Splitting or sharing the cores between the tiers never exceeded HBM-only; the best timed HBM-only window is
  569.1 [554.2-571.2] GB/s per socket ([concurrent-tier-bandwidth.md](../results/concurrent-tier-bandwidth.md)). The
  engine Q8 GEMV row split gained +1.4% and +2.3% on node A, +3.9% on node B.
- **Decision.** G1 marginal (25 November): P3 only as a bounded opt-in prototype, after the 2 MiB GEMV stagger fix
  (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`).
- **Merge and jobs.** `af75fac` (25 November 2026); jobs 5916195, 5916213, 5923181, 5924010.
- **Plan:** no committed plan.

### 25 Nov: GEMV stagger, on by default by the owner's decision

- **Numbers.** On 2 MiB pages: +5.0% (8B one socket), +1.9% (8B two sockets), +6.0% (70B two sockets), bitwise identical
  output, no effect on 4 KiB pages; replicated on the second Flat node and on gs32 ([gemv-stagger.md](../results/gemv-stagger.md)).
- **Decision.** `LLAMA_GEMV_STAGGER=1` the engine default (owner, 25 November 2026).
- **Merges and jobs.** `cf26544`, `9f44895` (25 November 2026); jobs 5935721, 5935737, 5935882.
- **Plan:** no committed plan.

### 25 Nov: P4, the limits model

- **Numbers.** Decode ceiling of 70B Q8_0 gs64 on two sockets at the best raw HBM stream 15.3 tok/s; time to first token
  12 to 16 times above the AMX compute ceiling ([hybrid-limits.md](../research/hybrid-limits.md)).
- **Merge.** `3c11d1d` (25 November 2026). No cluster job.
- **Plan:** no committed plan.

### 25 Nov: P5, the 70B TTFT diagnosis

- **Numbers.** 70B hybrid 80/80, gs64, 547-token prompt: 2.106 s at M = 256 against 1.609 s at M = 1024 (−23.6%); about
  89% of the M = 256 time is the AMX GEMM, at 9.1% of peak ([ttft-70b-diagnosis.md](../results/ttft-70b-diagnosis.md)).
- **Merge and job.** `b3e2e9c` (25 November 2026); job 5935864.
- **Plan:** no committed plan.

### 25-26 Nov: P3, the concurrent row split (opt-in)

- **Goal.** Stream the decode GEMV weights from HBM and DDR at once (`LLAMA_HYBRID_SPLIT=rows`)
  ([concurrent-tiers.md](../results/concurrent-tiers.md)).
- **Numbers.** No gain when the model fits (8B 1S best −1.1%); 70B one socket, weights spilled: 5.370 tok/s against
  4.834 serial, +11.1% (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`).
- **Decision.** Opt-in; use only for weight spill.
- **Merge and jobs.** `9f9538d` (26 November 2026); jobs 5935734 to 5949471.
- **Plan:** no committed plan.

### 26-28 Nov: P4, the baseline campaign

- **Numbers.** The layer-serial hybrid follows the bytes read from each tier. The row split helps only when weights spill:
  70B one socket +10.4% at 4096 positions, +2.4% at 32768; when only the K/V cache spills no row split beats the planner's
  default layout ([hybrid-memory.md](../results/hybrid-memory.md)). A startup pause of several seconds can land in a short
  timed window; prewarmed 70B 2S time to first token at 2048 tokens 5.149 s against a cold median of 6.438 s.
- **Decision.** The 70B HBM baseline is `hybrid` with all 80 layers in HBM and the packed copy in DDR; prewarmed time to
  first token is the reported figure, cold time to first token separate.
- **Merge and jobs.** `c5ecae1` (28 November 2026); jobs 5950120 to 5968583.
- **Plan:** no committed plan.

### 28 Nov: HBM and DDR placement research design

- **Built.** The research design for HBM and DDR placement in single-stream inference, design baseline of 21 November 2026
  ([hbm-ddr-design.md](../research/hbm-ddr-design.md)).
- **Merge.** `d004175` (28 November 2026).
- **Plan:** the design itself.

## 28-29 November 2026: TinyLlama.c and the cleanup

### 28 Nov: renamed TinyLlama.c, history rewritten

- **Built.** The README and name TinyLlama.c (`6a24f70`). On 2026-11-28 the history of the repository was rewritten and
  every commit hash changed; [hash-map.md](hash-map.md) maps the old hashes that documents cited.
- **Plan:** no committed plan.

### 28 Nov: test tiers quick, full, hw and reference

- **Built.** The test tiers of [building-and-testing.md](../building-and-testing.md), a ranked tokenizer test and the
  quick-lane time limit.
- **Merges.** `3cc7b08`, `edf4c8d` (28 November 2026).
- **Plan:** no committed plan.

### 29 Nov: CMake build and ctest tiers

- **Built.** The CMake presets and the ctest tiers next to the Makefile ([building-and-testing.md](../building-and-testing.md)).
- **Merge.** `a01c2c9` (29 November 2026).
- **Plan:** no committed plan.

### 29 Nov: source layout by module, Makefile removed

- **Built.** Sources by module under `src/`, tests by kind, scripts on CMake; the Makefile removed
  ([architecture.md section 3](../architecture.md#3-source-map)).
- **Merge.** `e4cd6f7` (29 November 2026).
- **Plan:** no committed plan.

### 29 Nov: dead code, retired knob values, zero warnings

- **Built.** Test-only wrappers and finished campaign tools removed; the knob values `LLAMA_Q8_GEMM=pipelined`,
  `LLAMA_Q8_KB_ORDER=chunks`, `LLAMA_GEMV_STAGGER=0`, `LLAMA_TP_BATCH_REDUCE=wo` and `LLAMA_TOPOLOGY_ALLOW_FAR_HBM` retired
  ([configuration.md, Retired](../configuration.md#retired)); the gcc warnings silenced.
- **Merge.** `2c91b0c` (29 November 2026).
- **Plan:** no committed plan.

### 29 Nov: documentation restructured

- **Built.** This layout of `docs/` ([README.md](../README.md)): current reference documents, one results document per
  study with its validation record, research designs, this timeline, the decision records and the roadmap. The plans,
  the status file of 22 November and the campaign ledger were folded in and deleted; they stay readable at `2c91b0c`.
- **Plan:** no committed plan.
