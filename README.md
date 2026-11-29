<h1 align="center">
  <img src="assets/banner.svg" alt="TinyLlama.c. CPU inference for Llama 3 with HBM &amp; DDR." width="960">
</h1>

<p align="center">
  <img alt="Engine language: C11" src="https://img.shields.io/badge/engine-C11-5b63b7?style=flat-square&amp;logo=c">
  <img alt="Model conversion: Python" src="https://img.shields.io/badge/conversion-Python-3776ab?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="Version: Unreleased" src="https://img.shields.io/badge/version-unreleased-64748b?style=flat-square">
  <img alt="Status: In development" src="https://img.shields.io/badge/status-in%20development-9a651d?style=flat-square">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f795b?style=flat-square"></a>
</p>

TinyLlama.c is a CPU inference engine for Llama 3 text models, written in C11 and tuned for Intel Xeon Max.

The documentation (architecture, configuration, measurements and history) starts at [docs/README.md](docs/README.md).

## Build

From the repository root, build with CMake (3.25 or later), a C11 compiler, `pkg-config`, and the PCRE2-8 development
library installed.

```sh
cmake --preset release && cmake --build --preset release -j8
```

The build produces `build/release/run` for FP32 and `build/release/runq` for INT8.

Run the tests with `ctest --preset quick` (about a minute), `ctest --preset full` (every suite) or `ctest --preset hw`
(adds the real 8B Q8 shape, for hosts with AVX-512 and AMX). The benchmark programs of `bench/` are built with the rest
(`-DTINYLLAMA_BUILD_BENCH=OFF` skips them).

```sh
ctest --preset quick      # or full, hw, reference
```

The presets are `release`, `debug`, `profile`, `sanitize` and `tsan`, and each builds in `build/<preset>/`. `ctest` does
not build, so build first, and select a tier with a preset or `-L`: a plain `ctest` runs every tier, `hw` and
`reference` included. The options are `-DTINYLLAMA_NATIVE=ON` (compile with `-march=native`), `-DTINYLLAMA_PCRE2=OFF`
(no regex pre-tokenizer), `-DTINYLLAMA_SYNTHETIC_KV=ON` (the synthetic K/V fill, see
[docs/configuration.md](docs/configuration.md)) and `-DTINYLLAMA_BUILD_TESTS=OFF` (no test binaries). `CFLAGS` and
`LDFLAGS` from the environment are read only at the first configure and added to the flags of the preset. `QUICK_LIMIT`
in the environment overrides the wall-time cap of each quick-tier command. Presets, tiers, sanitizers and model conversion
are described in [docs/building-and-testing.md](docs/building-and-testing.md).

## Supported models

| Model | Checkpoints |
| --- | --- |
| [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | FP32, Q8_0 |
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | FP32, Q8_0 |
| [Llama 3.1 70B Instruct](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct) | FP32, Q8_0 |

The 70B checkpoint alone takes about 70 GiB in Q8_0 or 263 GiB in FP32.

## Run a model

Request access on the model page and download the original weights and tokenizer files. Set `snapshot` to that local directory.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt

snapshot=/path/to/model/snapshot
mkdir -p checkpoints
python tools/tokenizer.py --hf "$snapshot" -o checkpoints/tokenizer.bin
python tools/export.py checkpoints/model-q8.bin --hf "$snapshot" --version 3 --int8

build/release/runq checkpoints/model-q8.bin -z checkpoints/tokenizer.bin \
  --chat-template -i 'Explain what a CPU does.' --generation-length 128
```

For FP32, export without `--int8` and use `run`.

```sh
python tools/export.py checkpoints/model-fp32.bin --hf "$snapshot" --version 3
build/release/run checkpoints/model-fp32.bin -z checkpoints/tokenizer.bin \
  --chat-template -i 'Explain what a CPU does.' --generation-length 128
```
