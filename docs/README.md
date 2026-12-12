# TinyLlama.c documentation

The engine as it is, how it is built, tested and measured, and how it got here. The repository front page is
[../README.md](../README.md).

## Reading order

1. [../README.md](../README.md): what the engine is, how to build and run it.
2. [architecture.md](architecture.md), then [configuration.md](configuration.md): the engine and its knobs as they are.
3. [building-and-testing.md](building-and-testing.md): presets, test tiers, sanitizers, model conversion.
4. [cluster.md](cluster.md): how measurements are taken on CRESCO8 (and the first job for an SNC4 node).
5. [history/timeline.md](history/timeline.md): the story from day one; every entry links its results document.
6. [results/](results/) in timeline order (the timeline is the index), each read with its Validation record.
7. [history/decisions.md](history/decisions.md): why each default is what it is.
8. [research/](research/): the design rationale ([numa-tensor-parallel-study.md](research/numa-tensor-parallel-study.md),
   [hbm-roofline.md](research/hbm-roofline.md), [snc4-design.md](research/snc4-design.md)) and the open studies.
9. [roadmap.md](roadmap.md): what is open.

## Index

### Reference (current tree)

| Document | Content |
| --- | --- |
| [architecture.md](architecture.md) | Features and defaults, source map, execution paths, memory, HBM techniques, batched prefill and AMX, threads, correctness gates, kernels, model formats |
| [configuration.md](configuration.md) | Command line, every environment knob, retired knobs, planned placement, the `--json` report |
| [building-and-testing.md](building-and-testing.md) | Requirements, CMake presets and options, binaries, test tiers, sanitizers, conversion, reference comparisons, commands quoted in older documents |
| [cluster.md](cluster.md) | The job script, the `CLUSTERING` variable, the Flat/SNC4 node (node E) and the SNC4 bring-up job, node and mode rules, Slurm limits, node facts, storage and the checkpoint manifest, campaign rules, reproducing a finished campaign |
| [roadmap.md](roadmap.md) | Open items, each with its source |

### History

| Document | Content |
| --- | --- |
| [history/timeline.md](history/timeline.md) | One entry per milestone, 31 October to 29 November 2026 |
| [history/decisions.md](history/decisions.md) | 34 decision records with their evidence |
| [history/audit-2026-11.md](history/audit-2026-11.md) | The code-quality audit of November 2026 (findings F1-F9) and its test record |
| [history/hash-map.md](history/hash-map.md) | Old commit hashes cited before the history rewrite of 28 November 2026, and their current twins |

### Results, in timeline order

Each results document ends with its Validation record (jobs, commits, nodes, gates); the campaign documents also carry
their generated summary tables.

| Document | Study |
| --- | --- |
| [results/phase2-baseline.md](results/phase2-baseline.md) | Phase 1-2 validation and the first FP32 Cache Mode baselines (31 Oct - 1 Nov) |
| [results/simd-kernels.md](results/simd-kernels.md) | AVX-512 kernels, Q8 tuning, decode profile, accuracy against Hugging Face |
| [results/phase-checks.md](results/phase-checks.md) | Check results of phases F2 to D1 |
| [results/numa-placement.md](results/numa-placement.md) | A6: one-socket placement campaign |
| [results/batched-prefill.md](results/batched-prefill.md) | C7: one-socket batched prefill |
| [results/tensor-parallel.md](results/tensor-parallel.md) | B7: two-socket decode |
| [results/numa-tp-prefill.md](results/numa-tp-prefill.md) | D2: the final campaign of the November plan and its decisions (M5) |
| [results/attention-profile.md](results/attention-profile.md) | E0: attention profile; E1: harness and determinism gate |
| [results/prefill-attention.md](results/prefill-attention.md) | E2-E4: tiled prefill attention (M6) |
| [results/decode-attention.md](results/decode-attention.md) | E5: decode attention and the head-major K/V cache (M7) |
| [results/xengine-8b.md](results/xengine-8b.md) | 8B cross-engine comparison and its plan |
| [results/prefill-gap.md](results/prefill-gap.md) | The prefill gap to vLLM and the two-socket Wo/W2 reduction |
| [results/bimodality.md](results/bimodality.md) | TTFT bimodality |
| [results/gs64-gemm.md](results/gs64-gemm.md) | gs64 GEMM efficiency |
| [results/gs32-amx.md](results/gs32-amx.md) | gs32 AMX-INT8 and the gs32 decode GEMV |
| [results/hbm-ddr-70b.md](results/hbm-ddr-70b.md) | 70B hybrid HBM and DDR study (older tree) |
| [results/xengine-70b.md](results/xengine-70b.md) | 70B cross-engine comparison |
| [results/hbm-ddr-placement.md](results/hbm-ddr-placement.md) | P2: planned HBM/DDR placement |
| [results/concurrent-tier-bandwidth.md](results/concurrent-tier-bandwidth.md) | P1: concurrent HBM and DDR read bandwidth |
| [results/gemv-stagger.md](results/gemv-stagger.md) | Staggered Q8 decode GEMV |
| [results/ttft-70b-diagnosis.md](results/ttft-70b-diagnosis.md) | P5: 70B TTFT diagnosis |
| [results/concurrent-tiers.md](results/concurrent-tiers.md) | P3: the concurrent row split (`LLAMA_HYBRID_SPLIT=rows`) |
| [results/hybrid-memory.md](results/hybrid-memory.md) | P4: the hybrid HBM/DDR baseline campaign |
| [results/snc4-quadrant.md](results/snc4-quadrant.md) | SNC4 domain and socket ranks against Quadrant on node E (9-10 December), with its data table [results/data/snc4-quadrant.tsv](results/data/snc4-quadrant.tsv) |

### Research

| Document | Content |
| --- | --- |
| [research/numa-tensor-parallel-study.md](research/numa-tensor-parallel-study.md) | Design rationale of NUMA placement and two-socket tensor parallelism (1 November 2026) |
| [research/hbm-roofline.md](research/hbm-roofline.md) | HBM/DDR roofline and optimization priorities |
| [research/snc4-design.md](research/snc4-design.md) | Quadrant and SNC4: the memory-domain engine (ranks, reduction, budgets), its status, the deviations of the implementation, the day-one plan for a Flat/SNC4 node and what node E found |
| [research/batched-decode-design.md](research/batched-decode-design.md) | E6: batched decode design, model and gate (decision D-E3 open) |
| [research/hbm-capacity-study.md](research/hbm-capacity-study.md) | 70B at and beyond 128 GB of HBM (plan, parked) |
| [research/hbm-ddr-design.md](research/hbm-ddr-design.md) | HBM and DDR placement research design |
| [research/hybrid-limits.md](research/hybrid-limits.md) | Hybrid limits model, with the appendix of values reported twice |

The figures used by the results documents are in [figures/](figures/).

## Conventions

- **Labels of numbers.** Every number is **measured** (from a cluster record), **modeled** or modelled (arithmetic or a model
  from shapes and measured ceilings), **derived** (arithmetic on measured values) or **estimated** (a rough or planning
  figure) ([hbm-roofline.md](research/hbm-roofline.md); `2c91b0c:docs/plans/README.md` section 7; the derived label as
  in [hybrid-limits.md](research/hybrid-limits.md)).
- **Workloads.** 1S and 2S are one and two sockets. P is a 2048-token prompt and L an 8192-token prompt, each with one
  generated token; D is decode (an 86-token prompt, 128 generated tokens); TTFT is the time to first token
  (`2c91b0c:docs/status-2026-11-22.md`; [prefill-gap.md](results/prefill-gap.md)).
- **Units.** GB is 1e9 bytes, GiB is 2^30; GB/s is 1e9 bytes per second ([hybrid-limits.md](research/hybrid-limits.md);
  [concurrent-tier-bandwidth.md](results/concurrent-tier-bandwidth.md)).
- **HBM CAS counts are 32 B.** Counter-derived HBM byte figures written before 21 November 2026 used 64 B per count; the
  affected documents carry a correction banner and mark the halved figures
  ([xengine-8b.md, Validation record](results/xengine-8b.md#validation-record)).
- **Nodes.** Nodes are named by label, node A to node D; host names are not recorded ([cluster.md](cluster.md)).
- **Commit hashes** are those of the current history. The history was rewritten on 28 November 2026; the cluster names
  `repo-<hash>` and `build-repo-<hash>.log` keep the old hashes ([history/hash-map.md](history/hash-map.md)).
- **The former name.** llama3.x.c is the former name of TinyLlama.c; tables keep the name as it was recorded
  ([xengine-8b.md](results/xengine-8b.md)).
- **Commands as run.** Results and history documents quote commands as they were run at their commit; the equivalents at
  `HEAD` are in [building-and-testing.md](building-and-testing.md#commands-quoted-in-older-documents).
- **Deleted plan files.** A citation `2c91b0c:<path>` names a plan, status or ledger file that was folded into these
  documents and deleted; `git show 2c91b0c:<path>` prints it.
