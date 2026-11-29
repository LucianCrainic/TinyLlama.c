# Cluster workflow (CRESCO8)

How the measurements in [results/](results/) are taken on the CRESCO8 Flat-mode nodes (2 x Xeon Max 9480, 56 cores and
64 GB HBM2e per socket, NUMA nodes 0/1 = DDR, 2/3 = HBM). Nodes are named by label (node A to D) as in the results
documents. Host names, gateways, accounts, credentials and paths on the cluster file system are not part of the
repository. The facts below come from the ledger of the hybrid memory campaign
(`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`), the plans (`2c91b0c:docs/plans/README.md` section 6.5,
`2c91b0c:docs/plans/E-followups/README.md` section 5.2) and the job scripts; the ledger and the plans were folded into
these documents and deleted.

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

Required environment: `ROOT` (the tree under test), `OUT` (a new directory) and `PYTHON`. `MODELS="NAME:ARTIFACT_DIR:HF_SNAPSHOT ..."`
names the models (the artifact directory holds `fp32-v3.bin`, `int8-v3.bin` and `tokenizer-v2.bin`; without it only the
build and the test tiers run); `PRECISIONS` (`"fp32 int8"`), `REPEATS` (3), `BENCH_SOCKETS` (`"1 2"`), `BENCH_PROMPTS`
(`"512 2048 8192"`), `BENCH_CONTEXTS` (`"512 8192 32768"`) and `BENCH_PROFILE` (1) shape the matrix. The job pins nothing
job-wide: each team pins itself and each region binds itself, with the explicit map `explicit:0/2/0,1/3/1` (socket 0 =
cores 0-55, DDR 0, HBM 2; socket 1 = cores 56-111, DDR 1, HBM 3). The exit status is non-zero if any gate failed
(`scripts/cresco8.sbatch`).

The other job scripts at `HEAD` serve the studies that are still open, each named in its header:
`scripts/concurrent-tiers.sbatch` ([concurrent-tiers.md](results/concurrent-tiers.md)), `scripts/hybrid-campaign.sbatch`
([hybrid-memory.md](results/hybrid-memory.md)), `scripts/hbm-ddr.sbatch` and `scripts/hbm-ddr-research.sbatch`
([hbm-ddr-70b.md](results/hbm-ddr-70b.md)).
The cross-engine comparison scripts (`scripts/xengine.sbatch`, `scripts/lib/xengine-common.sh` and `scripts/xengine70.sbatch`; results in
[xengine-8b.md](results/xengine-8b.md) and [xengine-70b.md](results/xengine-70b.md)) were removed; they are at `develop` `6647545`.

## Node and mode rules

- **Node and mode.** Placement, tensor-parallel and prefill runs use a Flat-mode node; the job checks Flat mode
  (`check_flat_mode` in `scripts/lib/cresco8-common.sh`). Each run is `--exclusive --mem=0 --cpus-per-task=112`, and the
  partition and node list are passed at submission (`2c91b0c:docs/plans/README.md` section 6.5).
- **One job per node.** Nodes are exclusive, so jobs run one at a time on a node; benchmark A/Bs stay on one node
  (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, Decisions of 24 November).
- **Builds inside the job.** Builds and tests run inside the job, never on the login node.
- **Labels.** Nodes A and B are Flat nodes; node C is a Cache-mode node; node D, on the debug partition, shows 2 NUMA
  nodes only: Cache mode (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, P0 findings and the synthetic K/V section).

## Slurm limits

Measured on 24 November 2026 (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, Compute limits):

| Item | Value |
| --- | --- |
| Per-job wall time, HBM partition | 24 h |
| Per-user node limit, HBM partition | 5 nodes; the partition has 14 nodes |
| Debug partition | 1 h, 2 nodes |
| Account allocation | no Slurm cap; fair share 0.053 (low priority, not a limit) |
| Conclusion | The "24 hours" is the per-job wall time, not an allocation. Plan every job under 24 h |
| Node-hours used before the hybrid campaign | 124.2 (1-24 Nov, all partitions) |

Long ThreadSanitizer runs went to a CPU partition (job 5929318, 12 h).

## Node facts

From the reconnaissance of 24 November 2026 (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, P0 findings and
Decisions) and the studies that measured them:

| Item | Finding |
| --- | --- |
| CPU | Max 9480, 56 cores/socket, 1 thread/core, AMX-INT8/BF16, VNNI, AVX512-FP16; THP `always` |
| Kernel | 5.14 (RHEL 9.4) on the Flat nodes: no `weighted_interleave` sysfs, so per-chunk `mbind` is used |
| Power | Package power about 350 W per socket in the bandwidth runs ([concurrent-tier-bandwidth.md](results/concurrent-tier-bandwidth.md#1-answer)); `sudo` allows `perf stat`, `ipmitool` and `turbostat` |
| Internet | Compute nodes: none, no proxy. The login node reaches the model hub and package mirrors; no transfer partition |
| HBM CAS counter | 32 B per count, DDR 64 B ([xengine-8b.md, Validation record](results/xengine-8b.md#validation-record)) |

## Storage and the checkpoint manifest

Engine checkpoints stay in scratch; protection against a purge is the manifest plus the recipe (HF rev d50656ee, whose 30
shard hashes match the hub's; conversion jobs 5892714 gs64, 5910127/5910128/5910181 FP32/GGUF/gs32). The store area quota
is 100 GB hard with ~47 GB free; the two 70B Q8 files are 154 GB. No download was needed for the 70B work: the HF snapshot
(community mirror, rev d50656ee) and the gs64 (22 Nov) and gs32 (24 Nov) engine files already existed; the manifest was
made in job 5916180 (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, Decisions and Manifest).

| File | Bytes | sha256 (first 16) | Source |
| --- | ---: | --- | --- |
| 70B int8-v3 gs64 | 74967187712 | 39016780130c2e4f | export job 5892714 from HF rev d50656ee; exporter commit not recorded |
| 70B tokenizer-v2 | 1864864 | ae7eab7f00edbd82 | same |
| 70B q8-gguf-v3 gs32 | 79376711936 | 7d59133b707e4209 | Q8_0 GGUF (job 5910128) repacked by job 5910181 |
| 70B q8_0.gguf | 74975050112 | 18b23ebb06099766 | job 5910128 |
| 70B fp32-v3 | 282214826240 | a4b504bc585e1af9 | job 5910127 |
| 8B int8-v3 gs64 | 8532934912 | 8d23a3b55c2dc46b | phase-2 export (matches earlier record) |
| 8B fp32-v3 | 32121045248 | 5ed04fb1046b7023 | same |
| 8B int8-pc-v4 | 8037591296 | 64cd68ffa9bbbb4a | 21 Nov |
| 8B tokenizer-v2 | 1864927 | 9b7aaa19a7abe3a5 | phase-2 export |
| 8B q8-gguf gs32 | 9034809600 | 68a6ac940702f205 | gs32 work, 24 Nov |

Full hashes are in the cluster manifest next to the models. The gated upstream repository hides its LFS hashes; the
mirror's file list and sizes match it.

Open question (Q2 of the ledger): is there a non-purged area larger than 100 GB for the 70B engine files, and what is the
scratch purge policy? Not blocking.

## Campaign rules

- **Gates first.** Correctness gates run first, and a failure stops the benchmark (except the recorded-only Q8 against
  Hugging Face comparison) (`2c91b0c:docs/plans/README.md` section 6.5).
- **Repeats.** Three independent launches per headline configuration, reported as medians and full ranges; a gain counts
  only if the ranges do not overlap ("beyond variability") (`2c91b0c:docs/plans/E-followups/README.md` section 5.2).
- **Interleaving.** A/Bs at P interleave configurations and read paired differences and per-mode medians, with at least 15
  repeats; five repeats cannot resolve 15–30 ms ([bimodality.md section 5](results/bimodality.md#5-consequences-for-measurements)).
- **Prewarm and pause scan.** Time to first token is reported prewarmed (`LLAMA_BENCH_PREWARM_SECONDS`), cold time to first
  token separately; decode and prefill windows are scanned for idle spans ([hybrid-memory.md section 7](results/hybrid-memory.md#7-pauses-synthetic-fill-and-the-stop-rule)).
- **Gates on the final tree.** The hardware gate runs on the tree that is merged, and only what passed every gate is
  pushed (`2c91b0c:docs/campaign/hybrid-memory/LEDGER.md`, Decisions of 25 November).
- **Records.** Each campaign produces a results document whose validation record gives date, node, compiler, job ID,
  commit and campaign directory (`2c91b0c:docs/plans/README.md` section 6.6).
- **Repository hygiene.** Hosts, gateways, credentials and absolute cluster paths never go into the repository; model paths
  come only from `MODELS` at submission.
- **Submission.** The plan of 1 November required the owner's go-ahead for every submission or cancellation; since the
  owner's standing instruction of 16 November 2026, cluster jobs for this project are submitted and analysed without a
  per-job go-ahead (`2c91b0c:docs/plans/remaining-work.md` section 1).

## Reproducing a finished campaign

1. Find the commit, job IDs and node in the results document's validation record. Hashes there are current-history
   hashes; the directory names `repo-<hash>` and `build-repo-<hash>.log` on the cluster keep the old ones
   ([hash-map.md](history/hash-map.md)).
2. Check out that commit. The scripts of the finished tracks (phases A1-A6, B1-B7, C1-C7, D1-D3, E0-E6) and their
   one-campaign summarizers are at tag `campaigns-2026-11` (`3628b10`); the studies after it are reproducible from the merges
   named in [The job script](#the-job-script).
3. Run it with the environment the validation record names. Runs made before the defaults of 20 November 2026 need the
   knobs of [architecture.md section 2.1](architecture.md#21-how-the-defaults-are-resolved) set job-wide.
4. Commands quoted as `make ...` predate the CMake build; [building-and-testing.md](building-and-testing.md#commands-quoted-in-older-documents)
   gives the equivalents at `HEAD`.
