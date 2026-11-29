# Hash map: old history to current history

On 2026-11-28 the history of this repository was rewritten, and every commit hash changed. The documents cite the current hashes. The cluster artifact names `repo-<hash>` and `build-repo-<hash>.log` keep the old hashes, because they name files on disk, and so do the cluster copies of the repository. This table maps the 170 old hashes that the documents cited to their current twins, with the subject of the current commit.

| old | current | subject |
| --- | --- | --- |
| `01dc09d` | `f112c3e` | merge: perf/gs64-gemm (skewed tile store and row-block-outer K-block order in the tiled gs64 AMX-INT8 GEMM; bitwise, TTFT -8 to -10%; gate 5910222 passed) |
| `0221a93` | `71cef31` | scripts, tools: c4g restructured: row split at the balance points with the most K/V layers the planner admits (@KVFIT@), kvmatch controls, serial anchor |
| `04e913b` | `3dd81c8` | chore: merge the work/exchange region verification into develop |
| `066a00d` | `7390e25` | merge: docs/hybrid-memory-campaign (campaign ledger and reference numbers; drop the earlier branch prefix from three docs) |
| `0679af8` | `4c6c7c3` | fix: split the OpenMP packed4 GEMV between whole four-row groups |
| `08aa16d` | `66aac5a` | merge: docs/hybrid-memory-campaign (ledger: P3 spill result, TTFT diagnosis, stagger default) |
| `08d934c` | `9abb7bd` | test(tp): two-socket AMX attention within the triangle-inequality budget with most rows sharp; per-channel per-token check on tiled+libm |
| `0acf64c` | `5530d02` | gemm: skewed tile store in the tiled gs64 AMX-INT8 kernel (LLAMA_Q8_GEMM=skewed, the default) |
| `0b26adb` | `326cde1` | merge: probe context beyond 4096 positions (fix/probe-context) |
| `0cbfe45` | `e297e01` | concurrent-tiers.sbatch: serial-kv80 control cell for 70b-2s-long; lists go through the environment, not --export |
| `0d39217` | `59b5ac5` | tools, docs: concurrent decode ceiling charges K/V after the split GEMV; P4 measured cells; C3 and C4 results draft |
| `0dd18db` | `5828949` | merge: docs/hybrid-memory-campaign (ledger: P3 fits/spill verified, P3 merged, gate 5949471) |
| `0f775a9` | `6c24146` | stream-bench research mode: observed pinning, perf off the pool leader, stripe/lockstep and skew tests; second-round stages; permutation p-values; reference rules |
| `0fb89ab` | `7b3235a` | merge: feature/hbm-ddr-placement (planned HBM/DDR placement: hbm-only, ddr and hybrid plans with per-socket arenas and budgets; textual resolution only, develop's memory users follow in the next commits) |
| `116e95c` | `a7b3ac9` | perf(prefill): embedding rows and RoPE tables of a batch on the team |
| `117cd0d` | `748f989` | merge: merge/hbm-ddr-placement (planned HBM/DDR placement: LLAMA_PLACEMENT=hbm-only\|ddr\|hybrid, startup planner, per-socket arenas and budgets, page verification; seven semantic hazards fixed with a test each, incl. the BF16 K/V copy as tiered arenas and KV indexing only through kv_layer(); a TSAN race found by 5916200 and fixed; gate 5923182 passed: make test rc 0 on ce68416, bitwise default path, A/B equal; TSAN 5916531: 0 race reports, test_tp and test-q8 clean, test-q8-emul not completed, rerun pending) |
| `119d912` | `42e3ba5` | merge: fix/xengine70-placement (PLACEMENT and HYBRID_* options for the 70B comparison script; test_xengine70 OK) |
| `15acaa1` | `f86afeb` | feat(attention): AMX-BF16 flash attention for batched prefill (LLAMA_ATTN=amx) |
| `16b7332` | `857d96f` | chore: merge the -n 0 fix into develop |
| `1bc9189` | `94e33c7` | Preserve legacy reports and honor pilot context capacity |
| `1dc674c` | `e456335` | docs: brief for a specialist agent on the post-M5 follow-ups, attention kernel first |
| `1e8ba44` | `1042c61` | stream-bench research mode: data-content and shuffle options; analysis: time-based burst alignment, per-run CAS check, core clock from interior intervals |
| `21de4c8` | `df19766` | docs: list the new synchronization knobs |
| `23cac73` | `4d52514` | style: clang-format the prefill-gap changes |
| `2959b6b` | `7953fb7` | stream-bench: concurrent-tier research mode (split teams, shared cores, page-interleaved regions, Q8 GEMV over a split 70B shard), job script and config generator |
| `29cc02e` | `f41a874` | docs: E5 follow-ups status rows (512 gate 1 cell, K/V head-major layout recommended) |
| `2a16a18` | `d1a2c38` | chore: merge phase two inference and benchmark work into develop |
| `2aad124` | `b09ecc9` | chore: merge the BF16 gate and the D1 HF batch fix into develop |
| `2c8bc12` | `a7ce5a3` | LLAMA_THP=never (MADV_NOHUGEPAGE): true 4 KiB pages on a node whose THP is always; gemv-stagger cells use it |
| `2da8e3c` | `a5e63d5` | feat(tp): LLAMA_TP_BATCH_REDUCE=wo interleaves the Wo reduction only (W2 stays barrier) |
| `2dd52c5` | `38f5b03` | fix: E5 bench stage writes the prompt files of the prefill cells; E5_SKIP_DECODE |
| `2f8d329` | `fb50e13` | stream-bench research mode: GEMV alignment offset, zero-data GEMV; stages for the fill and page-size confirmation runs |
| `301df53` | `b0838b3` | docs: record the synthetic KV fidelity check on the current tree (job 5929377) |
| `3098383` | `60406b0` | merge: docs/hbm-capacity-plan (plan for the HBM capacity study, 70B near and over 128 GB) |
| `309838346a513d1bec656ecc3e2312bc459484ab` | `60406b0` | merge: docs/hbm-capacity-plan (plan for the HBM capacity study, 70B near and over 128 GB) |
| `328760c` | `8924502` | feat: add opt-in per-phase forward profile |
| `32d93c2` | `4370b32` | fix(tp): build the legacy KV table on the main thread (ThreadSanitizer: both coordinators called memory_alloc from setup_socket and raced on the allocation counters; job 5916200) |
| `339f170` | `e7c492a` | perf: prefetch Q8_0 weights ahead of the dot kernels |
| `33a7fa4` | `fb066a6` | docs: planned placement after the merge with develop (design, per-hazard planning rules, what is verified) |
| `357d58f` | `6b45f5c` | concurrent-tiers.sbatch: accept the engine's step_limit stop (generation length counts forward passes); design doc |
| `375d677` | `4411488` | feat: cycle columns and AMX-busy share in the summariser; tools/xengine_tables.py builds the results tables from runs.csv |
| `397aa10` | `a7c9506` | merge: phase_E1 check and generation summarizer (feature/attn-e1-check) |
| `3a6db5b` | `b188f7b` | merge: perf/wo-2s-split (two-socket batched Wo/W2 reduction interleaved with the projection; bitwise, about -30 ms at P2048 2S) |
| `3c554cd` | `1e6c63d` | chore: merge the SKIP_TEST / SKIP_PRELUDE_HF fix into develop |
| `3cd89f9` | `7d6e230` | feat: head-major K/V cache is the engine default (LLAMA_KV_LAYOUT=head) |
| `3f94f34` | `58b8abc` | fix: check C1 bitwise equality on the reference batched path, not the AVX-512 GEMM |
| `40f9537` | `f13be7b` | Revert "concurrent-tiers.sbatch: comma separated lists" |
| `4385a8a` | `e192866` | feat: let the Hugging Face gate run the engine under a chosen backend environment |
| `43b5d508bdd5293ebb06db1384578318551f4e61` | `9163ba1` | test: record INT8 validation without gating kernel benchmarks |
| `446b680` | `6d21a91` | chore: merge AVX-512 kernels, flat-mode benchmarks and profiling into develop |
| `44ce282` | `8a159c9` | fix: give the split-K attention jobs their own team for the barrier |
| `4677bd5` | `7838bbd` | fix: skip unreserved regions when verifying two-socket placement; test real-size Q8 shapes and AMX-host expectations |
| `47c08fb` | `5bdaa80` | scripts, tools: hybrid-memory P4 baseline campaign script and summary tool |
| `48459ce` | `bf14024` | docs: grid job predictions from the resolved plans (library 2a683d1) |
| `48fffdc` | `0727979` | docs(prefill-gap): section 10, the two-socket Wo/W2 interleaved reduction, and its validation rows |
| `49c267c` | `ae356d4` | stream-bench research mode: populate the tail of a GEMV-shaped region, report placement failures in detail |
| `4d13eb9` | `b377c27` | gemm: AMX-INT8 for group size 32 (the Q8_0 GGUF block) with half-shape tiles |
| `51e8424` | `3c1a3c5` | chore: merge two-socket batched prefill (D1), warm-context, packed4 decode layout and the B7/D1/D2 campaign phases into develop |
| `522d940` | `7da79f8` | test(tp): the AMX-INT8 two-socket and per-channel budgets keep tiled attention and libm SwiGLU |
| `52d35c1` | `9753611` | chore: merge the A6 remote-control fix into develop |
| `52d35c1cb94833a4a15a5062dc604902350207bd` | `9753611` | chore: merge the A6 remote-control fix into develop |
| `571e182` | `b68b823` | synthetic KV: keep forwarding the primer until a minimum compute time (LLAMA_SYNTHETIC_KV_MIN_SECONDS, default 30 s) so the startup pause falls before the window; report the slowest decode step |
| `58cbbc7` | `5d96667` | tests/shards.c: no group count for FP32 shards (division by zero on x86); docs |
| `58f091a` | `b224487` | fix: keep the cached topology out of leak accounting and add the F2 model phase |
| `59f6bc6` | `cf26544` | merge: perf/gemv-stagger (opt-in LLAMA_GEMV_STAGGER: Q8 team GEMV member w starts its share at block w, bitwise unchanged; opt-in LLAMA_THP=never for 4 KiB pages; decode on 2 MiB pages 8B 1S +5.0%, 2S +1.9%, 70B 2S hybrid 80/80 +6.0%, none on 4 KiB; logits sha256 equal across tree/base, knob, THP (5934865); A/B 5934862-64 on node B; cluster make test rc 0; default unchanged pending owner) |
| `5a354ea` | `0414151` | merge: phase_E4 campaign script and summarizer (feature/attn-e4-campaign) |
| `5bc2b8c` | `117a59e` | docs: add kernel design notes and CRESCO8 flat-mode results |
| `5c0dd56` | `f1c05b3` | merge: docs/status-2026-11-22 (what was done, results, what is left) |
| `5c86d9d` | `9f9538d` | merge: feature/concurrent-tiers (LLAMA_HYBRID_SPLIT=rows opt-in: decode GEMV rows split across HBM and DDR in one team call; +11.1% on 70B 1S weight spill, no gain when the model fits; defaults unchanged) |
| `5debcf4` | `0f0cb44` | perf(attention): persistent per-layer BF16 K/V copy and fused O update for LLAMA_ATTN=amx |
| `5e14327` | `ff72515` | merge: docs/hybrid-memory-campaign (ledger: P4 C1/C2/C6/C7 verified, prewarm check 5962596 and gate 5962597) |
| `5f28871` | `80c6e31` | merge: docs/hybrid-memory-campaign (ledger: P4 C0 verified, startup pause finding, synthetic fix gate 5950966) |
| `62c487e` | `fe73f9e` | test: tail-mode equality runs unbatched (F4 batches the prefix; tiled prefill is not bitwise per-token on AVX-512) |
| `63fb770` | `67de476` | concurrent-tier: default SUMMARY_ARGS |
| `66bae9a` | `8f6fe06` | perf(tp): interleave the two-socket batched Wo/W2 reduction with the projection |
| `66d9d27` | `24afd19` | test(q8): the engine budget checks keep LLAMA_ATTN=tiled and LLAMA_SWIGLU_EXP=libm |
| `677420b` | `5eda45c` | refactor: one cluster job script, check and bench at the engine defaults (F6) |
| `6809025` | `87f99a7` | concurrent-tier: GEMV core-count scan points |
| `684489b` | `1c77c18` | merge: feature/xengine-comparison (cross-engine comparison: plan, harness, results) |
| `6a22cce` | `1310a1a` | merge: opt-in head-major K/V cache layout LLAMA_KV_LAYOUT (E5.4; feature/kv-head-layout, jobs 5876167, 5876582, 5876584, 5876592) |
| `6a2454e` | `2d4357d` | gemv-stagger.sbatch: gate under one-socket binding, probe make targets |
| `6a8586e` | `254c5b0` | feat: E6 batched-decode experiment script, step-time model and tests |
| `6bc7722` | `8359df6` | perf(prefill): parallel K/V store on the team; the team writes the KV caches once at load |
| `6cf3b0f` | `2425382` | feat: llama.cpp two-socket variant label (LLAMACPP_2S_VARIANT) |
| `6e4e376` | `8907de5` | gemv-stagger.sbatch: probe several configurations in one check job |
| `719232e` | `5396afa` | docs: validation record of the planned-placement merge (first version) |
| `73043e5` | `4cfa986` | chore: merge the OpenMP packed4 split fix into develop |
| `7384ee9` | `59e82fe` | feat: worker teams are the default backend on one socket too |
| `7534e03` | `74ace0b` | refactor: remove experimental paths retired by B7/D2 and the unused sizing model |
| `75761d4` | `8545aeb` | chore: merge the row-parallel RMSNorm/RoPE into develop |
| `75daab3` | `f30d00f` | fix(export): the W8A8 import maps int8 -128 to -127 instead of passing it through |
| `76579a8` | `8871796` | test: AMX auto-selection test accepts the host's AVX-512 under auto |
| `787a714` | `9496baf` | scripts, tools: step-scoped ONLY_MEAS, five t2048 repeats, synthetic slowest-step guard, stall detection in TTFT runs |
| `7901b44` | `90ec6b1` | fix: probe sizes the context to the positions it forwards beyond 4096 (item 2b margin probe and 8192-token compares stopped at position 4096) |
| `7faa81d` | `39235cc` | fix: classify untouched pages as missing and correct the membind expectations |
| `813d222` | `9738a71` | docs: synthetic-KV fidelity correction (startup pause) and LLAMA_SYNTHETIC_KV_MIN_SECONDS |
| `8310e50` | `6fa6f87` | chore: merge the submission guards into develop |
| `83a744b` | `54c54c2` | merge: docs/bimodality (TTFT bimodality study, final-tree gate passed) |
| `8574370` | `245bf24` | docs: P4 baseline results page (C0, C1/C2/C7, TTFT, C3/C4, grid, C6/C6b) and validation record; tool: no AMX ceiling flag on the AVX-512 TTFT cells |
| `86b151b` | `05ee021` | perf(prefill): RMSNorm fused with the tile-order quantizer; quantizer chunks of row pieces |
| `870a803` | `edad5a4` | perf(prefill): W8A8 defaults: AMX-BF16 attention, vector SwiGLU exp, M=1024 on AMX-INT8 |
| `888e676` | `0811f8f` | docs: 70B validation of the synthetic-KV minimum compute time (job 5950963): the stall is present in all runs, in the warm-up or in the prefill |
| `8f3114f` | `51fe649` | docs: B7 results and validation record (jobs 5839003, 5839004), M3 closed, A6 long-context point covered |
| `8fec0c8` | `af75fac` | merge: perf/concurrent-tier-bandwidth (concurrent HBM+DDR read bandwidth, E1-E6 on two Flat nodes: no split or shared-core read beats HBM-only (569.1 GB/s/socket; 578.3 lockstep-staggered); interleaved pages +1-3%, engine Q8 GEMV row split +1.4 to +3.9% (G1 marginal); sockets at ~350 W; 2 MiB stripe aliasing costs the GEMV 8-10%; jobs 5916195 5916429 5916213 5923181 5924010 5924011 5925935; local make test rc 0, cluster gate pending) |
| `94b87bb` | `7b63bc4` | concurrent-tier: report generation, frequency stage |
| `961af17` | `ff527e3` | docs: E5 follow-up decision rules (512 gate, 8B 8192, K/V layout), written before the runs |
| `962dc11` | `5cdcfbc` | feat: add validated tensor manifest for checkpoint layouts |
| `96a20ed` | `2a683d1` | tools, docs: planner capacity model in hybrid_limits (BF16 K/V copy, context-sized arenas, exact rows split bytes, plan_layers) |
| `9bac1ab` | `0731531` | feat(tools): compare_engines --both-paths judges the per-token and the batched prefill path against one reference |
| `9c292f6` | `e0964a5` | gemm: row block outer within each K-block of the tiled Q8 GEMM (LLAMA_Q8_KB_ORDER=rows, the default) |
| `9ca3e7e` | `d8daa2d` | feat(int8): per-channel INT8 checkpoints (format 4): one weight scale per output channel |
| `9ce517c` | `0eb35dd` | gemv: VNNI W8A8 decode at group size 32 (the Q8_0 GGUF block): one 64-byte load per pair of groups, scales spread over lanes 0-7 and 8-15 |
| `9d3f72b` | `84ce999` | merge: E5 group decode attention kernel and phase_E5 (feature/attn-e5-decode) |
| `9e810ed` | `8bfe44b` | fix: perf clock of the wrapper mode starts at the launch; summariser recomputes it from the anchors |
| `9f54e92` | `e3b57af` | perf(tp): interleaved reduction waits 4 blocks before adding one; profile its flag checks |
| `a09c63f` | `70db5ba` | concurrent-tiers.sbatch: comma separated lists |
| `a313020` | `d623f27` | Concurrent tiers: LLAMA_HYBRID_SPLIT=rows splits each large Q8 matrix's output rows over HBM and DDR |
| `a3402b6` | `4432ede` | merge: refactor/simplify (November 2026 audit: retired paths removed, D2 defaults, OpenMP removed, F3 one forward pass in tp.c, F4-F8; validation record in docs/audit-2026-11.md) |
| `a35b3b4` | `885f241` | docs: E5.4 decision rules (pre-registration) for the head-major K/V layout |
| `a6d642e` | `b834f6a` | perf/gemv-stagger: opt-in LLAMA_GEMV_STAGGER (team member w starts its Q8 GEMV share at block w and wraps; bitwise unchanged), unit test, cluster script and summary tool |
| `a8123c0` | `645311d` | test: campaign dry-run tests drop the job's campaign knobs (BASELINE_ROOT made test_e1_dry_run_matrix fail inside job 5860637) |
| `a8f3902` | `3628b10` | docs: F5 plan row validated |
| `aae7b69` | `13e751b` | tools: pause scan and engine-form concurrent ceiling in the hybrid campaign summary |
| `ae89d0e` | `afc6c5f` | scripts: prewarmed TTFT cells with cold variants, reduced perf events for TTFT, h1 harness check step |
| `af44c34` | `6dbb5f3` | docs: close the integration branch feature/numa-tp-prefill; work continues from develop |
| `af6b1b8` | `c7e4c16` | fix: llama.cpp teardown assumption 0.05 s (measured in check job 5892195) |
| `b10ff98` | `a24f14b` | test(kernels): AMX-BF16 attention is partition-invariant: one KV head per call and any team equal the all-heads serial result bitwise |
| `b111e98` | `51d0e38` | docs: E5 decode attention results and validation (jobs 5864135, 5870935) |
| `b318378` | `ab3d9f2` | merge: E4 generation output directory (fix/e4-gen-dir) |
| `b31f0c4` | `94df121` | refactor: one socket runs through the shard engine with S = 1 (F3 step 2) |
| `b9b9bbb` | `63446d8` | merge: perf/gs32-gemv (VNNI W8A8 decode GEMV at group size 32, the Q8_0 GGUF block: decode 24.6 -> 48.0 tok/s 1S, 47.8 -> 91.2 2S, 0.94 of gs64; gate 5913493 passed) |
| `ba6538a` | `e46b842` | refactor: remove the knobs of finished sweeps (F5) |
| `bb817cf` | `82f3b90` | perf(gemm): K-blocked pipelined Q8 GEMM (2048 per block, worker-held FP32 accumulators) |
| `bbb1f26` | `8357854` | feat(gemm): pipelined AMX-INT8 Q8_0 kernel on tile-ordered activations (LLAMA_Q8_GEMM=pipelined) |
| `bc7da43` | `4d4a4ee` | docs: record the M1 cluster check evidence for F2, A1, A2, A3 and F3 |
| `bd18928` | `16a2c4c` | perf: LLAMA_GEMV_STAGGER on by default (owner decision 25 Nov; bitwise unchanged; 2 MiB pages: 8B 1S +4.3/+5.0%, 8B 2S +1.2/+1.9%, 70B 2S +5.9/+6.0% gs64 and +12.0% gs32 on two Flat nodes; 4 KiB pages no effect; jobs 5934862-64 5935737); LLAMA_GEMV_STAGGER=0 restores the unstaggered order |
| `bf175de` | `665e9fa` | fix: phase_E0 decode counter run asks for 1000 repetitions (the bench caps at 1024; 2000 made it exit with usage in job 5860637) |
| `c0ca9b2` | `cb4bff7` | feat: opt-in head-major K/V cache layout (LLAMA_KV_LAYOUT=rows\|head) |
| `c426ca2` | `8038f12` | feat(export): import compressed-tensors W8A8 checkpoints as per-channel INT8 (--hf-w8a8) |
| `c494203` | `c296674` | perf: keep Q8_0 kernel accumulators in registers |
| `c571ce5` | `2470d30` | test(tp): cover the W8A8 default path (AMX-BF16 attention, vector SwiGLU exp) with a gate-derived budget |
| `c57fd23` | `fd72198` | chore: merge phase one baseline into develop |
| `c57fd23fe247b88f2af9811d344898c686094124` | `fd72198` | chore: merge phase one baseline into develop |
| `c834754` | `c26a7b9` | scripts: c6 rows at the serial cell's own K/V placement, a second serial cell as anchor, d4096 cells |
| `c9882b1` | `5cb0b8f` | stream-bench research mode: staggered HBM stripes in splits and interleaved regions; wall-clock timer column; stages e1g and e3g |
| `ca2f7f8` | `ac0b8cb` | chore: merge the C7 AMX-INT8 gate fix into develop |
| `cb28b94` | `ff30319` | merge: docs/hybrid-memory-campaign (ledger wording) |
| `cd31a67` | `30ea3ae` | chore: merge the D1 W8A32 flag fix into develop |
| `ce43988` | `ce68416` | test(tp): the plan.mode guard list follows the main-thread KV table (4370b32) |
| `d1b45bf` | `3e864a1` | merge: perf/prefill-gap (close the W8A8 prefill gap: parallel glue, pipelined AMX-INT8, AMX-BF16 attention, M=1024, per-channel format opt-in) |
| `d5cff04` | `cb96cfc` | merge: develop into refactor/simplify (Track E E5.4: head-major K/V cache default) |
| `d7697ac` | `33cfd3e` | refactor: split kernels_simd.c into gemv.c and attention.c; test hooks in include/testing.h (F8) |
| `d8948d2` | `a5601ee` | perf(tp): profile the batched Wo/W2 GEMM and its reduction apart |
| `da6ce2b` | `7200709` | merge: E4 summary gates (fix/e4-summary-gates) |
| `dbd8e14` | `b67a8e2` | merge: docs/xengine70-q8-rerun (70B C-engine Q8 rows re-measured on 70eb8b8: DDR gs32 TTFT 84.2/326.2 -> 2.69/10.22 s, decode 5.07/4.49 -> 5.93/5.76 tok/s; HBM weights+KV with packed copy in DDR 2.60/9.92 s, 10.97/10.12 tok/s; output ids equal to job 5910211; jobs 5929406 5929407 5935580) |
| `de25e40` | `3d6b058` | perf(gemm): pipelined AMX-INT8 Q8_0 kernel by default (LLAMA_Q8_GEMM=chunk is the way back) |
| `e51f02e` | `e56175d` | scripts/concurrent-tiers.sbatch and tools/concurrent_tiers_summary.py: check and bench stages for LLAMA_HYBRID_SPLIT=rows |
| `e73408d` | `d6e5779` | LLAMA_BENCH_PREWARM_SECONDS: opt-in untimed prewarm before a benchmark's timed work (startup pause); test, report fields, docs |
| `e763e08` | `146594d` | test: use a phase that does not exist for the wrong-script check (D3 is now the AMX diagnostic) |
| `e7cf313` | `84ac941` | concurrent-tier: separate E5 tables (file order, shuffled confirmation, alignment test), zero-fill labelling, random-data reference, pooled summary step |
| `ed9ac67` | `f060e93` | refactor: remove the OpenMP backend; worker teams are the only scheduler (F2) |
| `ee24659` | `70eb8b8` | merge: feature/70b-comparison (port of the 70B study onto the planner: LLAMA_PROFILE warm-up kept out of exchange timings; opt-in SYNTHETIC_KV=1 build filling caches through kv_layer() and invalidating the BF16 K/V copy; HBM/DDR research and 70B cross-engine tools, scripts and docs, C Q8 rows marked stale; local make test and make SYNTHETIC_KV=1 test rc 0; cluster 5929376: default-path tokens bitwise equal to develop at 1S/2S, warm 0/512, profile on; 5929377: synthetic decode -0.8 to -3.0% vs real fill, controller reads within 1.2%, placement and KV accounting identical) |
| `f1db56b` | `8e785ac` | refactor: one engine for FP32 and Q8 checkpoints in src/engine.c (F3 step 1) |
| `f348684` | `55076e7` | test: gate W8A8 comparisons statistically, keep W8A32 strict |
| `f5327eb` | `8a3afb9` | gemv-stagger.sbatch: plan-only check for the planned configuration only |
| `f62cad3` | `5968de4` | concurrent-tier: core frequency counters, socket-0 power |
| `f6713ca` | `6b8264c` | perf(gemm): balanced block partition of the batched Q8 GEMM |
| `fba28e6` | `c27d1e9` | feat(gemm): AVX-512 exponential in the batched Q8 SwiGLU epilogue (LLAMA_SWIGLU_EXP=vector) |
| `fc83661` | `14b3424` | docs: concurrent-tiers validation record (jobs, medians, bitwise checks, spill and fits results) |
| `fec5f44` | `a44944f` | chore: merge NUMA topology and bound regions, worker teams, campaign tooling and batched prefill into develop |

## Twins that are not a plain match

Four old commits have a twin with the same tree that was found by commit date, because the subject cites hashes that the rewrite changed; the subject shown above is the current one.

- `117cd0d` was matched to `748f989` by commit date.
- `48459ce` was matched to `bf14024` by commit date.
- `ce43988` was matched to `ce68416` by commit date.
- `dbd8e14` was matched to `b67a8e2` by commit date.

Four old commits have a twin that carries the same change on a different base tree, so the two trees differ:

- `47c08fb` and `5bdaa80` are the same change on a different base tree.
- `787a714` and `9496baf` are the same change on a different base tree.
- `aae7b69` and `13e751b` are the same change on a different base tree.
- `c834754` and `c26a7b9` are the same change on a different base tree.
