# Cluster workflow (CRESCO8)

How the measurements in [results/](results/) are taken on the CRESCO8 Flat-mode nodes (2 x Xeon Max 9480, 56 cores and
64 GB HBM2e per socket, NUMA nodes 0/1 = DDR, 2/3 = HBM). Nodes are named by label (node A to D) as in the results
documents. Host names, gateways, accounts, credentials and paths on the cluster file system are not part of the
repository.

## The job script

`scripts/cresco8.sbatch` (with `scripts/lib/cresco8-common.sh`) is the one Slurm job for a Flat node, at the engine
defaults unless engine knobs are exported job-wide:

- `STAGE=check`: build, `ctest --preset hw`, and per model the logit gates of `tools/compare_engines.py` (one socket against two
  per token; the defaults and the BF16 prefill against the one-socket per-token reference; W8A8 under its statistical
  gate, W8A32 strict), the Hugging Face gate (`tools/validate.py`) and profiled smoke runs whose placement is checked.
- `STAGE=bench`: model x checkpoint x sockets x prompt (time to first token) x retained context (decode), `REPEATS`
  interleaved repeats plus one profiled run per cell; `tools/summarize_campaign.py` with `tools/campaign_tables.py` writes
  the tables (decode by context and the two-socket gain, prefill by prompt, per-socket phases, modeled against measured).

`DRY_RUN=1` prints the matrix without running anything; the header of the script lists its knobs.
`tools/compare_generation.py` (greedy-text determinism), `tools/check_placement.py` and `tools/make_prompts.py` serve
ad-hoc studies. The phase scripts and one-campaign summarizers of the finished tracks (A-E) are at tag `campaigns-2026-11`;
each results document cites the commit, job IDs and node it was produced on, so an old campaign is reproduced from that
commit.
The P1 concurrent read-bandwidth study (`scripts/concurrent-tier.sbatch`, `tools/concurrent_tier.py`) is reproducible from merge
`af75fac`; its successor, `scripts/concurrent-tiers.sbatch`, stays.
The 70B time-to-first-token diagnosis (`scripts/ttft-diagnosis.sbatch`, `tools/ttft_diagnosis_summary.py`, `tools/xengine70/native_profile.c`
and its `xengine70-profile-q8` target) is reproducible from merge `b3e2e9c`.
The gemv-stagger campaign (`scripts/gemv-stagger.sbatch`, `tools/gemv_stagger_summary.py`) is finished; it is reproducible from `9f44895`.
The B7 Wo/W2 reduction benchmark (`bench/reduce_bench.c`, `reduce-bench`) was removed with the test-only kernel entries; it is at `develop` `e4cd6f7`.
