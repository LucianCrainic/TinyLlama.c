# Building and testing

How to build TinyLlama.c, run its test tiers, convert a model and compare the engine with a reference. The build is
defined in [CMakeLists.txt](../CMakeLists.txt) and [CMakePresets.json](../CMakePresets.json), the tests in
[cmake/TinyLlamaTests.cmake](../cmake/TinyLlamaTests.cmake). The engine itself is described in
[architecture.md](architecture.md) and its knobs in [configuration.md](configuration.md); cluster jobs are in
[cluster.md](cluster.md).

## Requirements

- CMake 3.25 or later with a single-configuration generator (Unix Makefiles, the presets' choice, or Ninja), a C11
  compiler, `pkg-config` and the PCRE2-8 development library (`libpcre2-8`). Configuring fails with pkg-config's own
  message when PCRE2 is missing; `-DTINYLLAMA_PCRE2=OFF` builds without it (no regex pre-tokenizer: versioned tokenizers
  are rejected, [architecture.md](architecture.md#114-tokenizer-and-chat)).
- Python 3 for the tests (no third-party package: the suites run on synthetic checkpoints).
- The packages of [tools/requirements.txt](../tools/requirements.txt) (NumPy, PyTorch, Transformers 4.57.1, tiktoken)
  only for model conversion and the reference tier.
- The AMX code is compiled only on x86-64 with a compiler that has the AMX intrinsics (GCC 11 or later); elsewhere the
  build runs the same code on a software tile model in the tests.

An in-source build is refused: build directories are `build/<preset>/`.

## Presets

```sh
cmake --preset release && cmake --build --preset release -j8
```

| Preset | `CMAKE_BUILD_TYPE` | C flags | Directory |
| --- | --- | --- | --- |
| `release` | `Release` | `-O3` (asserts stay on) | `build/release` |
| `debug` | `Debug` | `-O0 -g3` | `build/debug` |
| `profile` | `Profile` | `-O2 -g -fno-omit-frame-pointer` | `build/profile` |
| `sanitize` | `Sanitize` | `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined` | `build/sanitize` |
| `tsan` | `Tsan` | `-O1 -g -fno-omit-frame-pointer -fsanitize=thread` | `build/tsan` |

Every build adds `-std=c11 -Wall -Wextra -Wpedantic -pthread`. `CFLAGS` and `LDFLAGS` from the environment are read at
the first configure and added to the preset's flags; `CC` selects the compiler at that configure. The flags of a build
are recorded in `build/<preset>/config` and in every `--json` report (`build.mode`, `build.flags`).

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `TINYLLAMA_NATIVE` | `OFF` | compile with `-march=native` (not needed for AVX-512 or AMX: those kernels are dispatched at run time) |
| `TINYLLAMA_PCRE2` | `ON` | link PCRE2 for the regex pre-tokenizer |
| `TINYLLAMA_SYNTHETIC_KV` | `OFF` | define `LLAMA_ENABLE_SYNTHETIC_KV` everywhere, which enables the `LLAMA_SYNTHETIC_KV*` knobs ([configuration.md](configuration.md#diagnostics-and-tuning)) |
| `TINYLLAMA_BUILD_TESTS` | `ON` | build the test binaries (and `build/<preset>/synthetic-kv/`) and register the tests |
| `TINYLLAMA_QUICK_LIMIT` | empty | wall-time limit in seconds of each quick-tier command; empty means 1800, or 14400 under `sanitize` and `tsan`; `QUICK_LIMIT` in the environment at test time overrides it |

`OPENMP` (as `-DOPENMP=...` or in the environment) is refused with an error at configure time: the OpenMP backend was
removed ([audit-2026-11.md](history/audit-2026-11.md) F2).

## Binaries

| Binary | What |
| --- | --- |
| `run`, `runq` | the FP32 and the Q8_0 (INT8) engine ([architecture.md](architecture.md#1-what-the-engine-is)) |
| `test-*`, `numa_probe` | unit and integration test programs (`tests/unit/`, `tests/integration/`, `tests/support/`) |
| `probe-fp32`, `probe-int8` | raw-logits probes (`tests/support/probe.c`) for `tools/compare_engines.py` and the reference tests |
| `*-emul` | the same programs on the emulated AVX-512 or AMX (software tile model), so those paths run on any host |
| `synthetic-kv/runq`, `synthetic-kv/probe-int8-amx-emul` | the synthetic K/V build of `runq` and its probe, for the tests |

## Test tiers

`ctest` does not build: run `cmake --build --preset <preset>` first. A tier is selected with a test preset (all of them
use the `release` build) or with `-L`; a plain `ctest` runs every tier, `hw` and `reference` included.

| Tier | Command | Runs | Use |
| --- | --- | --- | --- |
| quick | `ctest --preset quick` | label `quick`: nine lanes run in parallel (`-j4`), the commands of one lane one at a time, each wrapped by `tests/support/time_limit.py`; `test_tp.py` with `LLAMA_TEST_QUICK=1` (lighter methods), the kernel and Q8 tests with `LLAMA_TEST_TEAMS=3` | about a minute on a laptop, while editing |
| full | `ctest --preset full` | label `full`, serially: every unit test (native and emulated), `test_runtime.py`, `test_numa.py`, `test_tp.py` (all methods) and its synthetic K/V methods on `build/<preset>/synthetic-kv`, `test_tools.py`, and the tool suites (`test_hbm_ddr`, `test_hybrid_limits`, `test_hybrid_campaign`) | before a merge |
| hw | `ctest --preset hw` | labels `full` and `hw`: the full tier, then `test-q8` on the real 8B W1 shape (`LLAMA_TEST_LARGE=1`) | hosts with AVX-512 and AMX (the cluster's check stage) |
| reference | `ctest --preset reference` | label `reference`: `tests/reference/test_reference.py` with `${PYTHON:-python3}` | needs the conversion packages |

The quick lanes, each also a label: `quick-q8-emul`, `quick-tp`, `quick-runtime`, `quick-tools`, `quick-kernels`,
`quick-numa`, `quick-workers`, `quick-units`, `quick-suites`. For another build type, use the build directory directly,
for example `ctest --test-dir build/tsan -L '^quick$' -j4`.

The Python suites run the real executables on synthetic checkpoints (`tests/support/fixtures.py`) with virtual
topologies (`LLAMA_TOPOLOGY=virtual:2xT`) and fake sysfs trees (`tests/support/sysfs_fixtures.py`), so the two-socket and
placement logic is exercised on any machine. Two suites read documents by path: `tests/tools/test_tools.py` checks the
results documents of A6, B7, C7 and D2 and their validation records, and `tests/tools/test_hybrid_limits.py` checks that
the generated blocks of [research/hybrid-limits.md](research/hybrid-limits.md) match `tools/hybrid_limits.py`.

The reference tier compares small random Transformers Llama models (GQA, head sizes 64/128, tied/untied projections,
custom epsilon, default and factors 8/32 RoPE) with the engine: all vocabulary logits at several prefix lengths, greedy
continuations, RoPE frequencies, malformed v3 files, tiktoken multilingual and random prompts and basic chat templates,
plus bitwise batch agreement. These are not substitutes for validation with released model weights.

### Sanitizers

`sanitize` (AddressSanitizer and UndefinedBehaviorSanitizer) and `tsan` (ThreadSanitizer) build the same targets:

```sh
cmake --preset tsan && cmake --build --preset tsan -j8
ctest --test-dir build/tsan -L '^quick$' -j4
```

The quick-tier time limit is 14400 s per command under both.

## Model conversion

Conversion needs a local, authorized Hugging Face snapshot (config.json, weights and tokenizer files). No model
downloads, credentials or weights belong in the repository.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt
snapshot=/path/to/model/snapshot
.venv/bin/python tools/tokenizer.py --hf "$snapshot" -o checkpoints/tokenizer.bin
.venv/bin/python tools/export.py checkpoints/model-fp32.bin --hf "$snapshot" --version 3
.venv/bin/python tools/export.py checkpoints/model-int8.bin --hf "$snapshot" --version 3 --int8
```

Parent directories must exist. Conversion widens source weights to FP32, checks all tensor shapes and finite values,
preserves norm, attention and RoPE metadata, and supports shared or independent outputs. Hugging Face models are
shape-instantiated on the meta device to avoid a second initialized copy. v3 is the default output; `--int8` writes Q8_0
groups of 64, `--int8 --per-channel` writes the per-channel v4 file, and `--hf-w8a8` imports a compressed-tensors W8A8
snapshot as per-channel INT8 ([architecture.md](architecture.md#113-checkpoint-v3-little-endian)). The input can also be a
Meta consolidated checkpoint (`--meta-llama`), which keeps the tensor-derived FFN size; an ambiguous `use_scaled_rope`
without an explicit scaling dictionary fails, so Llama 3.1/3.2 come from the Hugging Face snapshot. Export to the legacy
formats rejects scaled RoPE or non-legacy normalization/theta metadata rather than dropping it.

`tools/tokenizer.py --chat-date` sets the date rendered into the instruct system prefix (default `26 Jul 2024`); pass the
same date to `tools/validate.py`.

## Comparing with a reference

### Hugging Face gate

`tools/validate.py` compares a converted checkpoint with the Hugging Face model it came from (no network access is
needed, so it runs on a compute node):

```sh
.venv/bin/python tools/validate.py --hf "$snapshot" \
  --checkpoint checkpoints/model-fp32.bin --tokenizer checkpoints/tokenizer.bin \
  --output results/correctness.json
```

It compares FP32 logits (default `--max-abs` and `--rtol` 1e-3), tokenizer IDs, the actual instruct templates, and greedy
continuation in raw and instruct modes. Q8_0 needs an explicitly chosen tolerance (`--precision int8 --max-abs ...
--rtol ...`); the absolute bound is the allclose component, combined pointwise with `rtol * abs(reference)`. It reports
max absolute and RMS errors, top-1 agreement and token sequence divergence separately; a failing result exits nonzero.
`--batch M` sends the probe through the batched prefill path, and `--record-only` writes the comparison but exits 0.

### Engine against engine

`tools/compare_engines.py` runs a probe (`build/release/probe-fp32` or `probe-int8`) under two environments on the same
checkpoint and token IDs, and judges every position:

```sh
python3 tools/compare_engines.py --probe build/release/probe-fp32 --checkpoint checkpoints/model-fp32.bin \
  --tokens 128000,9906,11,1917 --batch-b 32 --output comparison.json
```

Config A is the reference (per token unless `--batch-a`); `--batch-b M` runs config B through the batched prefill path.
The default gate is `--max-abs 1e-3` with the argmax at every position; `--bitwise` requires identical logits; W8A8
comparisons use the statistical gate (`--rms-max 0.2 --argmax-min 0.9 --max-abs 16`, [architecture.md](architecture.md#9-correctness-gates-and-tests)).
`--logits-a FILE` replaces config A by precomputed logits, for example the Hugging Face FP32 logits written by
`tools/hf_logits.py`, and `--both-paths M` then judges config B on both the per-token and the batched path, passing only
when both pass. Token IDs must match the checkpoint.

`tools/compare_generation.py` compares the greedy generated text of two configurations and records, where they diverge,
the reference's top-2 logit margin; it is recorded, not gated.

## Commands quoted in older documents

Results and history documents quote the commands as they were run at their commit. The `Makefile` was removed in
e4cd6f7; OpenMP builds were removed earlier ([audit-2026-11.md](history/audit-2026-11.md) F2). The equivalents today:

| Quoted | Today |
| --- | --- |
| `make`, `make CC=gcc` | `cmake --preset release && cmake --build --preset release` (`CC=gcc` before the first configure) |
| `make MODE=debug` (`profile`, `sanitize`, `tsan`) | `cmake --preset debug && cmake --build --preset debug` (same names) |
| `make test` | `ctest --preset full` |
| `make test-quick` | `ctest --preset quick` |
| `make test-hw` | `ctest --preset hw` |
| `make test-reference PYTHON=...` | `PYTHON=... ctest --preset reference` |
| `make test MODE=sanitize` | `ctest --test-dir build/sanitize -L '^full$'` after building the `sanitize` preset |
| `make build/release/probe-fp32` | `cmake --build --preset release --target probe-fp32` |
| `NATIVE=1`, `PCRE2=0`, `SYNTHETIC_KV=1` | `-DTINYLLAMA_NATIVE=ON`, `-DTINYLLAMA_PCRE2=OFF`, `-DTINYLLAMA_SYNTHETIC_KV=ON` at configure |
| `OPENMP=1`, `LLAMA_BACKEND=omp` | no equivalent: runs made on OpenMP now run on worker teams of the same size ([architecture.md](architecture.md#21-how-the-defaults-are-resolved)) |
| `scripts/cresco8-*.sbatch PHASE=...` and other phase scripts | at tag `campaigns-2026-11` ([cluster.md](cluster.md)) |
| `amx-bench`, `gemm-bench`, `attention-bench`, `stream-bench` | CPU and hardware benchmarks moved to a separate repository; the benchmark programs of `bench/` are at `develop` `0549cc5` (`git show 0549cc5:bench/stream_bench.c`) |
| the cross-engine comparison (vLLM, llama.cpp): `scripts/xengine.sbatch`, `scripts/xengine70.sbatch`, `scripts/lib/xengine-common.sh`, `scripts/vllm/numa-hbm.patch`, `tools/xengine*.py`, `tools/xengine70/`, `test_xengine`, `test_xengine70` | removed; its scripts and tools are at `develop` `6647545` (e.g. `git show 6647545:scripts/xengine.sbatch`) |

## Branches, commits and records

As stated in the plan of November 2026 (`2c91b0c:docs/plans/README.md` section 6.6) and the attention track
(`2c91b0c:docs/plans/E-followups/README.md` section 1):

- One branch per phase off `develop`, named `feature/<track>-<id>-<slug>` (for example `feature/numa-a2-bound-regions`,
  `feature/attn-eN-<slug>`); each phase merges back into `develop` when its gates pass.
- Conventional commits (`feat:`, `test:`, `docs:`, `fix:`, `chore:`).
- Each campaign produces a results document that cites date, node, compiler, job ID, commit and campaign directory, with
  its validation record (since this restructure, the last section of the results document, "Validation record").
