# HBM/DDR planned placement (merged with develop, 24 November 2026)

`LLAMA_PLACEMENT=hbm-only|ddr|hybrid` plans every large allocation of a run before any of it exists, admits the plan
against per-socket, per-tier budgets, reserves one bound arena per (socket, role, tier), and verifies the pages of each
arena afterwards. The branch `feature/hbm-ddr-placement` added it at 60406b0; this document describes the merge into
`develop` 63446d8, which had meanwhile added memory users the planner did not know. Results and job ids are in
the [Validation record](#validation-record). The knobs are in `docs/configuration.md` (Planned placement). Numbers here are
labelled measured, derived or modelled.

## 1. What the planner owns

Per socket (`tp.c`, `placement_layout`), each an arena with a role, a tier (HBM or DDR node of the socket), a requested size
and the size rounded to its page size (4 KiB, or 2 MiB with `LLAMA_THP=on`):

| arena | role | tier |
|---|---|---|
| weight shards of the first `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS` layers / the rest | `weights` | HBM / DDR |
| K and V caches of the first `LLAMA_HYBRID_KV_HBM_LAYERS` layers / the rest | `kv.k`, `kv.v` | HBM / DDR |
| persistent BF16 copy of K and V (`LLAMA_ATTN=amx`), the same layer split | `kv.bf16` | HBM / DDR |
| activations, attention workspace, BF16 panel | `work` | hot tier |
| two-socket exchange partials and flags | `exchange` | hot tier |
| logits (and all-position logits with `LLAMA_PREFILL_LOGITS=all`) | `logits` | hot tier |
| packed prefill copies, packed classifier | `packed` | `LLAMA_HYBRID_PACKED` |
| untied embedding | `embedding` | cold tier |
| loader scratch (released after the load) | `scratch` | cold tier |

The charge of a node is the sum of the rounded arenas on it (derived; `tests/test_tp.py` checks the identity). The
over-budget fatal error is unchanged and remains the default for `hbm-only`; spilling happens only under an explicit
`hybrid`. Engine defaults of the default placement are untouched.

## 2. The develop additions and how each is planned

1. **Persistent BF16 K/V copy** (`k_attention_set_kv_bf16`, 0f0cb44). On the default placement it is carved from the
   work region, as on develop. Under a plan it has its own arenas, one copy per layer of
   `k_attention_kv_bf16_bytes(kv heads per socket, head_dim, seq_len, 1)` bytes, in the tier of the layer's caches, so a
   hybrid split keeps a layer's copy beside its K and V. `k_attention_set_kv_bf16_layers` binds each layer's copy and key
   cache pointer up front (a layer's slot no longer depends on the order the layers first run in). The copy is charged to
   both budgets, zeroed by the socket's team at setup (first touch on its node, like the caches), verified over its
   active prefix (`region_verify_prefixes`, one span per K/V head, `ceil(position / 32)` key blocks), and reported as
   `placement_plan.kv_bf16_layer_bytes`, the `kv.bf16` arenas and regions, and `kv.bf16_copy` (reserved, active,
   resident bytes). `tools/check_placement.py --planned` requires the report and the verified regions.
2. **Per-channel INT8 (format 4, gs 0).** The work size divided by the group size; a per-channel file has one scale per row
   and input, so the planner now counts two scales per padded row. Shard sizes were already right (`group_size == cols`).
3. **gs32 and gs64 AMX-INT8, VNNI GEMV.** Packed sizes come from the same `pack_bytes_of` as the legacy path (tiles, then
   with the tiled kernel the transposed scales per `tp_group`), so `LLAMA_HYBRID_PACKED=hbm|ddr` sizes and places gs32,
   gs64 and per-channel copies alike.
4. **Fused RMSNorm + tile-order quantizer.** The merge keeps `norm_quantize_batch` in the batched prefill loop and the
   branch's `kv_layer()` accessor.
5. **KV indexing.** Every access goes through `kv_layer(sk, l)`. The two per-socket pointers `key_cache`/`value_cache` are
   gone: the legacy placement builds the same per-layer table the plan builds, and the prefault of the KV pages iterates
   the arenas of a plan (both tiers and the BF16 copy) or the two legacy regions. The only layer-to-offset arithmetic is
   the table's construction (checked by `test_no_raw_kv_indexing_outside_the_kv_table`).
6. **Interleaved Wo/W2 reduction, exchange, team prefault.** The exchange arena is sized by `exchange_region_bytes` (3 x
   rows x dim floats, partials and flags); a planned two-socket run now applies the same block-flag capacity check as
   `tp_create`. The team prefault of the KV pages is done under a plan too (it used the legacy pointers and would have
   written through NULL). The `tp->plan.mode` guards of `tp.c` are enumerated in `test_planned_split_kv_prefault_and_exchange`;
   each is either a legacy-only step whose plan equivalent exists (work memset: `CMD_SETUP`; KV table; BF16 carve; free) or an
   admission check.
7. **`scripts/hbm-ddr.sbatch`.** It no longer forces `LLAMA_KERNELS=avx512`, `LLAMA_PREFILL_BATCH=64`, tiled attention,
   split decode, the head layout or `LLAMA_THP=off`: engine defaults apply unless `KERNELS`, `PREFILL_BATCH`,
   `PREFILL_LOGITS`, `KV_LAYOUT`, `ATTN`, `ATTN_DECODE`, `THP` are set; `LEGACY=1` restores the old values;
   `DRY_RUN=1` prints the environment.

## 3. Merge resolutions

- `src/attention.c`: `k_attention_bytes_rows_for` (branch: the worker count of the planned team) now carries develop's
  AMX BF16 workspace; `k_attention_bytes_rows` calls it with `max_threads()`.
- `src/tp.c`: the prefill loop takes develop's `norm_quantize_batch` and the branch's `kv_layer()`; the work size keeps
  develop's per-channel rule and its BF16 term (legacy only, see above); the two-socket cache assignment is gone
  (item 5).
- `tests/test_tp.py`: both sides' tests are kept.

## 4. What is verified

Local (`make test`, virtual topologies, software AMX tile model): `tests/test_tp.py` new tests, one per hazard; see the
validation document. On hardware: `make test`, the ThreadSanitizer tp and Q8 tests, the bitwise comparison with develop
on the default path, planned modes with `check_placement.py --planned` on every report. Not verified: the page checks of
the BF16 copy on a virtual topology (simulated plans skip page queries); that is covered by the hardware runs only.

## Validation record

Companion of `docs/results/hbm-ddr-placement.md`. Merge of `feature/hbm-ddr-placement` 94e33c7 into `develop` 63446d8 on
`merge/hbm-ddr-placement`; final tree ce68416 (section 1 lists the three trees tested and why the ThreadSanitizer results of
the middle one carry over). Numbers are measured unless labelled. Hardware: CRESCO8 Flat node (dual Xeon Max 9480, gcc 11.4, `-O3`), 8B checkpoints (int8 gs 64 `int8-v3`,
FP32 `fp32-v3`, gs 32 `q8-gguf-8b-v3`, per-channel `int8-pc-v4`).

### 1. Jobs

Trees: A = sources of fb066a6; B = 5396afa (A plus 4370b32, the main-thread KV table); C = ce68416 (B plus a test and a
document change only):

```
$ git diff --stat 5396afa ce68416
 docs/hbm-ddr-placement-validation.md | 2 +-
 tests/test_tp.py                     | 3 +--
```

No `src/`, `include/` or `Makefile` change, so the ThreadSanitizer results of tree B carry over to C.

| job | node | what | tree | outcome |
|---|---|---|---|---|
| 5916198 | node B | `p2-merge-ab`: bitwise logits and token traces develop against merged, 5-repeat benchmark, planned modes with `check_placement.py --planned`, gs 32 and per-channel files, 70B plan-only | 63446d8, A | 122 PASS, 2 FAIL, both a defect of the job script (plan-only of `hbm-only` and `ddr` was given `LLAMA_HYBRID_KV_HBM_LAYERS`, refused outside `hybrid`) |
| 5916200 | node B | `p2-merge-gate`: `make test`, ThreadSanitizer (gcc-toolset-14) | A | `make test` rc 0 (3339 s). **ThreadSanitizer found a data race**: 100 reports, all `memory_alloc` called from `setup_socket` by both socket coordinators (the legacy KV table), racing on the allocation counters. Job cancelled; fixed in 4370b32 (the table is built on the main thread) |
| 5916430 | node B | `p2-merge-ab` again | 63446d8, B | 122 PASS, 0 FAIL (plan-only included) |
| 5916531 | node B | `p2-merge-gate`: `make test` on socket 0, ThreadSanitizer of `test_tp.py`, `test-q8`, `test-q8-emul`, plan-only of the three placements | B | `make test` rc 2: the one failure is `test_planned_split_kv_prefault_and_exchange`, whose guard list was stale after 4370b32 (fixed in ce68416; every other suite OK). TSAN: `test_tp.py` 47 tests, 1 failure (the same stale list), 0 ThreadSanitizer warnings; `test-q8` rc 0 (14678 s); `test-q8-emul` rc 124, **timed out at the 16200 s cap, not a pass**; files with race reports: 0; plan-only hbm-only, ddr, hybrid rc 0 |
| 5923182 | node B | `p2-merge-final`: `make test` on socket 0, then the interleaved 5-repeat A/B with 1S on HBM and 2S at the defaults | 63446d8, C | `make test` rc 0 (3344 s); A/B 0 fails (section 4b) |
| q8-emul TSAN, alone | - | `test-q8-emul` under ThreadSanitizer with a 20 h limit on `cresco8_cpu` | C | **not run**: the submission was refused by the permission system (it exceeds the 6 h and node B limits of the task) and needs the owner's decision |

Local (macOS arm64, software AVX-512 and AMX models, virtual topologies): `make test` rc 0 on ce68416
(`test_runtime` 40 OK, `test_numa` 28 OK (4 skipped), `test_tp` 47 OK, `test_tools` 49 OK (1 skipped), `test_xengine` 28 OK; C tests 0
failures). The merge commit alone (7b3235a, textual resolution only) fails the new tests: a per-channel plan wrote through a NULL KV
pointer, the work region was 31 KB short of the BF16 copy.

Open: `test-q8-emul` under ThreadSanitizer has not completed on any tree (timeout at 16200 s in 5916531). Zero races on `test_tp.py` and
`test-q8`, and none reported by the partial `test-q8-emul` run, is not the same as a finished run.

### 2. Hazards and the tests that cover them

| # | hazard | fix | test (all in `tests/test_tp.py` unless named) | fails on 7b3235a |
|---|---|---|---|---|
| 1 | persistent BF16 K/V copy allocated outside the planner | `kv.bf16` arenas per tier, `k_attention_set_kv_bf16_layers`, prefix verification, `kv.bf16_copy` in `--json` | `test_planned_bf16_kv_copy_has_arenas_in_both_budgets` (arena per tier and socket, size per layer, node charge = rounded arenas, HBM and DDR budgets refuse a plan that omits the copy, none without `LLAMA_ATTN=amx`); `test_planned_bf16_kv_copy_follows_its_layer_across_tiers` (split 0/1/2 layers, 1S and 2S, head and rows layouts, bitwise against the unplanned run; report carries the copy); `tests/test_tools.py::test_planned_report_requires_the_bf16_kv_copy_to_be_reported` | yes (work region short) |
| 2 | per-channel format 4 (gs 0) | work size counts one scale per row and input | `test_per_channel_checkpoint_is_planned_and_run` (three placements admitted on scalar and tile model, work arena differs from gs 64 by exactly the scale term, planned logits bitwise the unplanned ones, 1S and 2S); `tests/sizing.c` | yes (SIGSEGV on 1S) |
| 3 | gs 32 and gs 64 packed layouts | none needed (shared `pack_bytes_of`); tested | `test_hybrid_packed_tier_with_every_group_size` (gs 64, gs 32, per-channel; `LLAMA_HYBRID_PACKED=hbm` and `ddr`: arena on the requested tier, equal size in both, logits bitwise the unplanned run) | yes (1S) |
| 4 | fused RMSNorm + quantizer with `kv_layer()` | merge keeps both | `test_fused_norm_quantizer_runs_with_a_split_kv_region` (pipelined = chunk = unplanned, split KV, three file types, 1S and 2S; source asserts the two fused calls and the accessor) | yes |
| 5 | raw `key_cache`/`value_cache` | table for every placement | `test_no_raw_kv_indexing_outside_the_kv_table` (section 3) | n/a |
| 6 | interleaved reduction, exchange, prefault, `plan.mode` guards | planned prefault, exchange flag check | `test_planned_split_kv_prefault_and_exchange` (barrier = wo = interleaved bitwise under a split plan and against `hbm-only`; exchange arena size; the 13 guards enumerated) | yes (NULL prefault) |
| 7 | `hbm-ddr.sbatch` forces `LLAMA_KERNELS=avx512`, M = 64 | options, `LEGACY=1` | `test_hbm_ddr_script_follows_engine_defaults` | n/a |

Virtual topologies are `simulated`: their page queries are skipped, so the page-level checks of the BF16 copy are covered by
the hardware reports of job 5916198 (section 5) and by `test_planned_report_requires_the_bf16_kv_copy_to_be_reported`
on a synthetic report.

### 3. Raw KV indexing

```
$ grep -nE '\b(key|value)_cache\b' src/tp.c        # no output
$ grep -n 'kv_layers\[' src/tp.c
  setup_socket:   legacy table (one `l * layer_floats` offset per layer), BF16 slot binding, prefault base
  tp_create_planned: planned table (tier arena + (l or l - cut) * layer bytes), K, V and BF16
  forward_fp32, forward_q8, forward_batch: kv_layer(sk, l) only
```

(`kv_layer(sk, l)` is the only accessor of the forward functions.) `attention.c` receives the layer's pointers and indexes
inside them; it never sees a layer number.

### 4. Bitwise comparison of the default path (job 5916198)

Default environment, 8B, develop 63446d8 against the merged tree, SHA-256 of the raw logits of the 86-token chat prompt
(probe, last row, all rows batched, per token) and token traces of 64 greedy tokens (`--seed 42 -t 0`):

| config | int8 batch last / all / per token | fp32 batch last / all / per token | token trace int8 / fp32 |
|---|---|---|---|
| 1S | identical / identical / identical | identical / identical / identical | identical / identical |
| 2S | identical / identical / identical | identical / identical / identical | identical / identical |

Raw hashes: `p2-20261124-merge-ab/bitwise/*.sha256`. int8 AMX attention (the BF16 copy) is in the default path.

Benchmark (P2048 + 128 generated, int8, `runq`, 5 interleaved repeats, order alternating; medians [min, max]):

| | TTFT develop | TTFT merged | decode develop | decode merged |
|---|---|---|---|---|
| 1S (bound to socket 0, default placement) | 1.505 s [1.369, 1.522] | 1.386 s [1.358, 1.508] | 13.98 tok/s [13.97, 13.99] | 13.99 tok/s [13.96, 14.00] |
| 2S | 0.753 s [0.742, 0.814] | 0.743 s [0.737, 0.754] | 89.56 tok/s [89.19, 90.23] | 90.13 tok/s [89.56, 90.37] |

The TTFT spreads are the known bimodality of the prefill (`docs/results/bimodality.md`: 1S 1.36-1.38 against 1.50-1.52 s in both
trees); the merged tree falls in both modes. Decode differs by less than the spread. No default changed.
Raw: `bench/p2048-int8-s{1,2}-{dev,new}-{1..5}.json`, `bench/summary.txt`.

#### 4b. A/B with one socket on HBM (job 5923182, tree C against 63446d8)

1S: `LLAMA_BACKEND=teams LLAMA_THREADS=56 LLAMA_TOPOLOGY=explicit:0/2/0,1/3/1 LLAMA_PLACEMENT=hbm LLAMA_SOCKETS=1` under
`numactl --cpunodebind=0` (the prefill-gap settings); 2S at the defaults; P2048 + 128 generated, int8, 5 interleaved repeats:

| | TTFT develop | TTFT merged | decode develop | decode merged |
|---|---|---|---|---|
| 1S HBM | 1.246 s [1.242, 1.334] | 1.243 s [1.232, 1.366] | 44.74 tok/s [44.53, 45.32] | 44.77 tok/s [44.63, 44.84] |
| 2S | 0.795 s [0.743, 0.799] | 0.780 s [0.747, 0.812] | 89.55 tok/s [89.18, 89.84] | 89.72 tok/s [89.10, 89.88] |

Equal within the spread. The 1S decode is lower than the 51 tok/s of the D workload because this run decodes after a
2048-token prompt (context 2176 to 2304), against the short prompt of D. Raw: `p2-20261125-merge-final/ab/bench/`.

### 5. Planned modes on 8B (job 5916198)

`run` of `runq` int8, 64 greedy tokens, 1S and 2S, reference: the merged tree at default placement. Every row below has an
identical token trace and a passing `check_placement.py --planned` (region inventory equals the plan, every region verified
`full` on its node, BF16 copy reported, worker affinity verified):

`hbm-only`; `ddr`; hybrid with weights HBM layers 32, 24, 16, 8, 0 (KV 16); hybrid with KV HBM layers 32, 24, 8, 1, 0
(weights 16); hybrid packed `hbm`/`ddr` x classifier `hbm`/`ddr` (weights 8, KV 8); hybrid `auto`; hybrid with
`LLAMA_ATTN=tiled` (own reference); FP32 `hbm-only` and `hybrid`; BF16 prefill hybrid with packed `ddr` (2S); the gs 32 and
per-channel files with `hbm-only` and hybrid packed `hbm`/`ddr` (1S and 2S), whose probe logits are also bitwise the develop
logits. 51 traces and 51 placement checks. Raw: `planned/*.json`, `*.placement`, `*.tokens.json`; `results.txt`.

Plan-only admission of the 70B files (derived from the plan JSON in `plan70/`, 2S): gs 64 and gs 32 at context 98304 under
`hybrid` are admitted (HBM 55 of 56 GiB per socket, the BF16 copy included; auto KV layers in HBM 37 and 33, weights 80);
`hbm-only` is refused at context 8192 and 98304 (HBM need 73.4 GiB against 56: the packed copies double the weights, not
the BF16 copy).

### 6. Deviations and what is not verified

1. The two plan-only failures of job 5916198 are in the job script (see section 1), not in the engine.
2. History is not rewritten; the gate job id belongs in the message of the merge into develop.
3. Not tested on hardware: the 70B run (plan-only only, by instruction), `LLAMA_THP=on` with the BF16 copy, 256 or more layers.
4. The BF16 copy is zeroed whole at setup (also under a plan), so every page of every arena exists before the first prompt:
   a 70B hybrid plan therefore faults the DDR tier's full copy; this matches the legacy two-socket prefault and is not a
   change of the default path.
5. `LLAMA_PLACEMENT=hbm-only` does not accept `LLAMA_HYBRID_PACKED` (`engine.c`: "requires LLAMA_PLACEMENT=hybrid"); the AMX packed copy
   in DDR with everything else in HBM is `hybrid` with all weight and KV layers in HBM. 70B `hbm-only` at ctx 8192, per socket
   (derived from a plan-only run on a metadata-only 70B gs64 file, AMX tile model, 200 GiB budget): weights 34.4 GiB, packed
   copy 33.9, embedding 1.0, K, V and BF16 K/V copy 1.25 each, work 0.09: 73.2 GiB against the 56 GiB budget. The packed copy is
   the arena that overflows (without it, about 39 GiB, derived).
