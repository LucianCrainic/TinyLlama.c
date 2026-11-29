# Prefill gap to vLLM: fixes and results

**Status: run (2026-11-21).** This is phase 2 of the prefill-gap work. Phase 1 was the diagnosis, which made no engine change. Phase 2 implements its ranked fixes on branch `perf/prefill-gap`.
- Commits run from `8359df6` to `f30d00f`, on top of `develop` `1c77c18`.
- Hardware: node B for the A/Bs, node A for gates, tests, exports and the attribution.
- Provenance of every job, the gates and the deviations: [the validation record](prefill-gap.md#validation-record).

The workload is Llama 3.1 8B Instruct, W8A8 (`runq`, int8 weights and per-row int8 activations), weights on HBM, 56 threads per socket.
- P is a 2048-token prompt with one generated token.
- L is an 8192-token prompt with one generated token.
- D is an 86-token prompt with 128 generated tokens.

Each number is tagged as one of:
- **measured**: this campaign, with job id and commit;
- **derived**: arithmetic on measured numbers;
- **modelled**: the estimates of the diagnosis.

The headline table (section 1) comes from one job with 5 interleaved repeats. The per-fix A/Bs of section 2 used 3 repeats and are supporting data.

## Result in one paragraph

Fixes 1-8 keep the Q8_0 gs=64 checkpoint and the W8A8 statistical accuracy (measured, job 5892439, medians of 5):
- P TTFT falls to 0.572x of develop on one socket (2.294 s to 1.312 s) and 0.576x on two (1.385 s to 0.798 s).
- L TTFT falls to 0.450x and 0.485x (14.82 s to 6.67 s; 8.16 s to 3.96 s).
- Decode is unchanged (51.2 / 97.7 tok/s to 51.1 / 96.6).

Fixes 1, 2, 3, 5, 6 and 8 are bitwise. Fixes 4 and 7 change rounding:
- They pass the W8A8 gate against the per-token reference (job 5892385).
- They pass the Hugging Face FP32 gate on the batched prefill path, where they act, at 2048 and 8192 tokens on one and two sockets: rms 0.116-0.138 against 0.110-0.133 for develop, argmax 1.0 (jobs 5892459, 5892460). The per-token (decode) path, which they do not touch, also passes (0.111-0.129, job 5892418).
- They are the new W8A8 defaults.

vLLM is still 2.1x faster at P (0.618 s and 0.369 s) and 2.4x / 2.9x at L. The gap was 3.7x at P. Its GEMMs explain most of what is left:
- In situ, vLLM's GEMMs run 47-72 TOP/s; ours run 21-27 TOP/s on one socket.
- The Q8_0 group format forces one FP32 rescale per 64-wide K step.

Fix 9, the per-channel format, removes that rescale:
- The GEMMs reach 37-60 TOP/s.
- P TTFT is 0.908 s (1S) and 0.586 s (2S): 1.47x and 1.59x of vLLM.
- Decode is 12% faster. The file is 6% smaller; the rest is attributed to less dequantization work per row.
- It fails the Hugging Face gate: rms 0.34-0.39 for RTN per-channel on both paths. Importing the RedHatAI GPTQ checkpoint that vLLM serves does not fix it (batched 0.33-0.40).
- The per-token int8 inputs set the error. The vLLM-equivalent model, with that checkpoint's weights, per-token inputs and BF16 LM head, measures rms 0.395 on the Hugging Face side, so vLLM's W8A8 serving would fail the same gate (modelled, job 5892436). At that accuracy the per-channel file is 1.47x off vLLM at P on one socket; at the gate, the gs64 default keeps about 3x lower rms and is 2.12x off.
- It stays opt-in through the model file.

## 1. Before and after (measured, job 5892439)

One job on node B ran the three configurations interleaved within each of 5 repeats. Cells give the median, with min-max in brackets.
- **develop**: tree 1c77c18 with `int8-v3.bin`.
- **final gs64**: tree 4d52514 with `int8-v3.bin` and the new defaults. Its engine sources equal the merged head.
- **final per-channel**: the same tree with `int8-pc-v4.bin`.

The vLLM column is from job 5892201 ([xengine-results.md](xengine-8b.md), section 1); its TTFT is client-side over HTTP.

| Workload | S | TTFT s develop | TTFT s final gs64 | TTFT s final per-channel | vLLM TTFT s |
| --- | ---: | --- | --- | --- | ---: |
| P (2048) | 1 | 2.294 [2.281-2.529] | 1.312 [1.278-1.454] | 0.908 [0.904-0.911] | 0.618 |
| P (2048) | 2 | 1.385 [1.347-1.420] | 0.798 [0.775-1.068] | 0.586 [0.583-0.601] | 0.369 |
| L (8192) | 1 | 14.821 [14.784-14.874] | 6.668 [6.636-7.289] | 5.065 [5.058-5.069] | 2.73 |
| L (8192) | 2 | 8.157 [8.131-8.182] | 3.960 [3.875-4.140] | 3.145 [3.140-3.157] | 1.38 |
| D (86 + 128) | 1 | 0.143 [0.141-0.144] | 0.110 [0.110-0.111] | 0.096 [0.094-0.097] | - |
| D (86 + 128) | 2 | 0.103 [0.103-0.108] | 0.088 [0.086-0.113] | 0.081 [0.079-0.083] | - |

| Workload | S | Prefill tok/s develop | Prefill tok/s final gs64 | Prefill tok/s final per-channel | Decode tok/s develop | Decode tok/s final gs64 | Decode tok/s final per-channel |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| P | 1 | 917 [830-923] | 1635 [1471-1681] | 2417 [2407-2428] | - | - | - |
| P | 2 | 1542 [1501-1588] | 2767 [2024-2850] | 3865 [3759-3889] | - | - | - |
| L | 1 | 559 [557-561] | 1261 [1154-1268] | 1673 [1672-1676] | - | - | - |
| L | 2 | 1025 [1022-1029] | 2160 [2062-2207] | 2751 [2740-2761] | - | - | - |
| D | 1 | 949 | 1466 | 1975 | 51.18 [50.98-51.24] | 51.12 [50.93-51.17] | 57.42 [57.37-57.54] |
| D | 2 | 1563 | 2170 | 2668 | 97.71 [97.27-97.90] | 96.58 [96.45-97.09] | 108.38 [108.27-108.69] |

Derived ratios against develop:

| | P 1S | P 2S | L 1S | L 2S |
| --- | ---: | ---: | ---: | ---: |
| final gs64 | 0.572 | 0.576 | 0.450 | 0.485 |
| final per-channel | 0.396 | 0.423 | 0.342 | 0.386 |

Derived ratios against vLLM (remaining gap):

| | P 1S | P 2S | L 1S | L 2S |
| --- | ---: | ---: | ---: | ---: |
| develop | 3.71x | 3.75x | 5.43x | 5.91x |
| final gs64 | 2.12x | 2.16x | 2.44x | 2.87x |
| final per-channel | 1.47x | 1.59x | 1.86x | 2.28x |

Accuracy against the Hugging Face FP32 logits (rms ≤ 0.2, argmax ≥ 0.9, max ≤ 16; all positions; cells give rms / max, argmax 1.0 unless noted). A probe run takes one path:
- **batched** prefill (`compare_engines.py --batch-b M`), where the GEMM, the prefill attention and the SwiGLU epilogue act, so fixes 1-8 act here;
- **per token**, the decode path (GEMV, decode attention), which fixes 4 and 7 do not touch.

| Configuration | Path | 1S-2048 | 1S-8192 | 2S-2048 | 2S-8192 | Gate | Job |
| --- | --- | --- | --- | --- | --- | --- | --- |
| develop (1c77c18, M=256) | batched | 0.131 / 9.44 | 0.117 / 10.06 | 0.133 / 8.30 | 0.110 / 8.30 | pass | 5892460 |
| final gs64 (9abb7bd, M=1024, AMX attention, vector exp) | batched | 0.137 / 9.01 | 0.119 / 9.01 | 0.138 / 7.28 | 0.116 / 8.91 | pass | 5892459 |
| develop numerics (d8daa2d defaults) | per token | 0.131 / 9.44 | 0.117 / 10.06 | 0.133 / 8.30 | 0.110 / 8.30 | pass | 5892395 |
| final gs64 (4d52514) | per token | 0.128 / 8.90 | 0.111 / 8.90 | 0.129 / 9.23 | 0.113 / 9.23 | pass | 5892418 |
| final per-channel RTN | batched | 0.394 / 14.24 | 0.361 / 14.24 | 0.356 / 14.34 | 0.342 / 14.34 | fail | 5892459 |
| final per-channel RTN | per token | 0.385 / 14.40 | 0.361 / 14.40 | 0.352 / 14.16 | 0.336 / 14.16 | fail | 5892418 |

The accuracy cost of AMX attention and the vector exponential is +0.002 to +0.006 rms per cell on the batched path (0.131 → 0.137, 0.117 → 0.119, 0.133 → 0.138, 0.110 → 0.116), with the maximum lower in three cells of four. On the per-token path develop's numbers are the same as batched: its batched prefill is built to match the per-token path.

**Accuracy against vLLM.** vLLM's prefill lead is measured at lower logit fidelity. Its scheme (the RedHatAI GPTQ weights, per-token int8 inputs, BF16 norms, embedding and LM head), modelled on the Hugging Face side, is at rms 0.395 on prompt-2048 and fails the gate (modelled, job 5892436; section 7). The cause is the per-token input quantization: the same weights with FP32 inputs give 0.146. The remaining gap therefore has two readings:
- **At vLLM's accuracy**, the per-channel file (batched rms 0.394, the same scheme family) is 1.47x off vLLM at P on one socket and 1.59x on two.
- **At the gate**, the gs64 default keeps about 3x lower rms (0.137 measured against 0.395 modelled for vLLM) and is 2.12x off at P on one socket, 2.16x on two.

Notes on these numbers:
- **The gs64 TTFT is bimodal.** Most repeats run P on one socket in about 1.28-1.31 s; a few take 1.40-1.45 s. The earlier 3-repeat job 5892420 had two slow repeats and a 1.474 s median; job 5892421 had none (1.299 s). The per-channel file showed no such repeat. The cause is not isolated.
- **Per-channel decode is 12% faster** on both socket counts, which size alone does not explain. The file is only 6% smaller: 8.04 GB against 8.53 GB, with one scale per row instead of one per 64 values. The rest is attributed to less work per row in the decode GEMV: one int32 sum and one rescale per row instead of a rescale per 64-value group. This is derived, not measured: no HBM bytes per token were counted for D.
- **Two-socket decode of the final gs64** is 1.2% below develop (96.6 against 97.7). Its decode path changed only by bitwise scheduling fixes, so this is not attributed to a fix (validation record, deviation 5).

## 2. Each fix: measured gain against the model

Each row comes from its own A/B on the tree that introduced the fix (1S P TTFT, medians, measured). The modelled gain is the diagnosis's estimate against a 2.19 s prefill.

| # | Fix | Commit(s) | Bitwise | Modelled (s) | Measured 1S P TTFT (s) | Δ measured | Job | Decision |
| ---: | --- | --- | --- | ---: | --- | ---: | --- | --- |
| 2, 3, 6 | balanced Q8 GEMM partition; parallel K/V store with K/V caches written once at load; embedding rows and RoPE tables on the team | 6b8264c, 8359df6, a7b3ac9 | yes | -0.31 | 2.294 → 1.971 | -0.32 | 5892371 | default |
| 1 | pipelined AMX-INT8 Q8_0 kernel on tile-ordered activations, transposed weight scales | 8357854, 3d6b058 | yes | -0.55 to -0.6 | 1.966 → 1.778 | -0.19 | 5892377 | default (`LLAMA_Q8_GEMM=chunk` is the way back) |
| 5 | RMSNorm fused with the tile-order quantizer | 05ee021 | yes | -0.08 to -0.1 | 1.846 → 1.772 | -0.07 | 5892393 | default |
| 4 | AVX-512 exponential in the SwiGLU epilogue | c27d1e9, edad5a4 | no (gate) | -0.08 to -0.12 | 1.957 → 1.891 | -0.07 | 5892386 | default (`LLAMA_SWIGLU_EXP=libm` is the way back) |
| 7 | AMX-BF16 flash attention, persistent BF16 K/V copy, fused O update | f86afeb, 0f0cb44, edad5a4 | no (gate) | -0.33 to -0.37 | 1.697 → 1.366 | -0.33 | 5892399 (first version 5892387: -0.17) | default for W8A8 (`LLAMA_ATTN=tiled` is the way back) |
| 8 | K-blocked Q8 GEMM (2048 per block, worker-held FP32 accumulators); M = 1024 on AMX-INT8 | 82f3b90, edad5a4 | yes (every M) | -0.05 | 1.688 → 1.659 (K block); 1.822 → 1.675 (M 256 → 1024) | -0.03; -0.15 | 5892400; 5892402 | default (`LLAMA_PREFILL_BATCH` overrides M) |
| 9 | per-channel INT8 (format 4): one weight scale per output channel, per-token activations | d8daa2d, 8038f12, f30d00f | no (new format) | -0.3 after 1-5 | 1.299 → 0.905 (same tree, `int8-v3.bin` → `int8-pc-v4.bin`) | -0.39 | 5892421 | opt-in through the model file: fails the HF gate |
| 1-8 | all | 8359df6-4d52514 (engine sources) | - | 2.19 → ~0.77 prefill | 2.294 → 1.312 (prefill 2.233 → 1.253, derived from tok/s) | -0.98 | 5892439 (5 repeats; 5892420: 2.292 → 1.474) | - |

Where the model was wrong:

**Fix 1** gave a third of its model. The prototype's 54 TOP/s assumed L2-resident operands with one chunk per thread. In the engine, a 2048-row prompt at M=256 streamed every weight matrix from HBM 8 times per prefill: 65.7 GB of HBM reads on one socket (section 5). Fix 8 then took back part of that: K blocks kept the accumulators in L1/L2, and M=1024 cut the passes to 2. Even after it, in-situ W13 is 27-33 TOP/s, not 46 (section 3).

**Fix 8** was modelled at -0.05 s from the M sweep of the old kernel. With the new kernel the weight re-streaming dominated, and M=1024 alone gave -0.15 s. Every M from 128 to 2048 gives bitwise the same logits (job 5892402).

**Fix 7's** first version reached half its model:
- Every batch re-packed the whole K/V prefix to BF16.
- The O update was a separate pass.
- Tasks were split by head only.

Keeping a persistent BF16 copy packed once per position, fusing the O update and splitting tasks by head × query block reached the model (P 1S attention 0.449 s → 0.187 s). The result is bitwise to the first version.

## 3. In-situ GEMM rates (derived from the profiled runs)

TOP/s = 2 × tokens × 32 layers × N × K / phase seconds. Each phase includes its fused epilogue (residual add, SwiGLU) and, on two sockets, the Wo/W2 reduction. Every cell comes from one profiled P run, so a cell can land on a slow repeat. The gs64 1S profile of 5892439 did: its forward took 1.41 s against the 1.31 s median.

| Configuration | Job | S | Wqkv | Wo | W13 | W2 | Attention s | Forward s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| develop 1c77c18 (chunk kernel, M=256, tiled attention) | 5892439 | 1 | 14.6 | 18.4 | 20.3 | 17.7 | 0.465 | 2.342 |
| develop 1c77c18 | 5892439 | 2 | 19.7 | 18.9 | 44.1 | 31.3 | 0.240 | 1.321 |
| final gs64 (pipelined + K blocks, M=1024, AMX attention) | 5892439 | 1 | 21.4 | 21.7 | 26.6 | 22.5 | 0.150 | 1.409 |
| final gs64 | 5892439 | 2 | 43.9 | 22.6 | 67.1 | 44.8 | 0.083 | 0.733 |
| final per-channel RTN (`int8-pc-v4.bin`) | 5892439 | 1 | 37.0 | 39.6 | 59.8 | 45.2 | 0.151 | 0.847 |
| final per-channel RTN | 5892439 | 2 | 76.5 | 23.2 | 117.8 | 74.1 | 0.075 | 0.533 |
| vLLM SGL kernel (M=2048, includes its activation quantization) | 5892209 (diagnosis) | 1 | 47.1 | 50.5 | 72.3 | 54.0 | 0.058 | 0.597 |

Supporting profiles (one run each, 3-repeat jobs):

| Configuration | Job | S | Wqkv | Wo | W13 | W2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pipelined, M=256 (wip tree, before K blocks) | 5892400 base | 1 | 22.9 | 27.7 | 25.3 | 26.9 |
| pipelined + K blocks 2048, M=256 | 5892400 kb2048 | 1 | 23.8 | 26.4 | 31.3 | 29.5 |
| final gs64 | 5892420 test | 1 / 2 | 24.1 / 45.9 | 25.4 / 25.1 | 32.7 / 67.5 | 26.1 / 45.0 |
| final gs64 | 5892421 gs64 | 1 / 2 | 23.9 / 46.0 | 25.1 / 31.8 | 32.7 / 67.5 | 26.1 / 37.3 |
| final per-channel RTN | 5892421 rtn | 1 / 2 | 37.4 / 71.8 | 40.0 / 25.7 | 59.8 / 114.1 | 45.2 / 71.3 |
| final per-channel RedHatAI import (`int8-rh-v4.bin`) | 5892421 rh | 1 / 2 | 37.0 / 69.3 | 39.3 / 31.0 | 59.1 / 114.0 | 45.8 / 55.9 |

Wo on two sockets stays at about 23 TOP/s in all three configurations of job 5892439 (develop 18.9, gs64 22.6, per-channel 23.2; 25-32 in the supporting runs), while every other matrix about doubles from one socket to two. The phase includes the exchange and sum of the row-parallel partial outputs, so the reduction, not the kernel, sets that rate. W2 has the same reduction but four times the work per exchanged byte, so the exchange costs it less. Section 10 splits that phase: the kernel scales (48 TOP/s), and the add and the wait for the other socket make up the rest; the interleaved reduction raises Wo to 38.5 TOP/s in situ.

## 4. Attention seconds per phase (measured, job 5892399, instrumented tree `repo-f8a7wip`)

The instrumented build counts TSC cycles per phase in each worker (`LLAMA_ATTN_PROF=1`). The instrumentation is not committed; the instrumented copy of `attention.c` is in the job's scratch tree. The columns are:
- **wall**: the attention wall time of the profiled run;
- **phase columns**: worker-seconds / 56 (derived, mean per worker);
- **sync/idle**: wall minus the mean task time.

`amx0` is commit f86afeb's kernel and `amx3` the committed one (0f0cb44). They give bitwise the same logits.

| Kernel | Prompt, S | Wall s | Pack K/V | Q convert | QK tiles | Mask | Softmax | PV tiles | PV add (O update) | Out | Sync/idle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiled (FP32 AVX-512, the develop default) | P, 1 | 0.449 | - | - | - | - | - | - | - | - | - |
| amx0 (first version) | P, 1 | 0.331 | 0.065 | 0.021 | 0.022 | 0.002 | 0.045 | 0.056 | 0.084 | 0.003 | 0.095 |
| amx3 (committed) | P, 1 | 0.187 | 0.005 | 0.023 | 0.022 | 0.003 | 0.048 | 0.034 | 0.027 | 0.003 | 0.024 |
| tiled | L, 1 | 7.435 | - | - | - | - | - | - | - | - | - |
| amx0 | L, 1 | 4.562 | 1.016 | 0.051 | 0.312 | 0.038 | 0.678 | 0.871 | 1.256 | 0.006 | 1.345 |
| amx3 | L, 1 | 2.334 | 0.018 | 0.058 | 0.335 | 0.043 | 0.718 | 0.505 | 0.423 | 0.006 | 0.238 |

The tiled kernel has no phase counters. Its split is in the diagnosis: the FP32 tiles at 2.5 TFLOP/s.

At P on one socket the committed kernel spends:
- a quarter of its time in the online softmax (vector exp);
- a third in the two tile products;
- 0.023 s converting Q to BF16, which is scalar.

vLLM's attention is 0.058 s per prompt (diagnosis). The follow-ups are bigger key blocks (64 or 128 positions, fewer softmax rescales) and a vector Q convert.

## 5. HBM traffic per prefill (measured, job 5892408)

The counters are uncore `hbm_cas_rd` (32 B per count) and `ddr_cas_rd` (64 B), counted over P and over S, where S is a 86-token prompt with the same model. "P − S" is the prefill of the 1962 extra tokens. Wip tree `repo-f8a7wip` with the K-blocked kernel, median of 3.

| S | M | HBM GB, P | HBM GB, S | HBM GB, P − S | DDR GB, P − S | TTFT s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 85.55 | 19.90 | 65.66 | 0.40 | 1.889 |
| 1 | 1024 (default now) | 48.51 | 19.91 | 28.59 | 0.35 | 1.706 |
| 2 | 256 | 88.58 | 19.65 | 68.92 | -1.53 | 1.046 |
| 2 | 1024 | 53.28 | 19.69 | 33.59 | 1.84 | 0.999 |

The int8 linears and their gs=64 scales are 7.42 GB (derived: 6.98 GB of int8 + 1/16). Going from 8 to 2 passes per 2048 prompt saves 6 × 7.42 = 44.5 GB (modelled); the measured saving is 37.1 GB on one socket and 35.3 GB on two. That settles the re-streaming question: at M=256 the prefill reads almost every weight from HBM once per pass.

## 6. BF16 K/V copy of `LLAMA_ATTN=amx` (derived from the code)

Bytes per token are 2 (K and V) × local KV heads × head_dim × 2 B × layers. For 8B:

| | One socket | Two sockets |
| --- | --- | --- |
| BF16 copy | 2 × 8 × 128 × 2 × 32 = 131,072 B = **128 KiB per token** | 2 × 4 × 128 × 2 × 32 = **64 KiB per token per socket** |
| FP32 cache | 256 KiB per token | 128 KiB per token per socket |

The copy is half the FP32 cache, so the K/V memory grows by 50%. It is sized for the context rounded up to 32 positions, at 1,082,130,432 B (1.01 GiB) at context 8256 on one socket.

It sits in the socket's work region:
- It is allocated only for W8A8 with `LLAMA_ATTN=amx` and active AMX.
- It is keyed by each layer's cache pointer and packed incrementally.
- Any non-AMX writer invalidates it: the per-token decode path, or the tiled fallback.

The FP32 cache cannot be dropped when the knob is on. Decode (split attention, `k_attention_kv`) reads the FP32 cache, and so do the tiled fallback and the per-token path. Dropping it needs:
- a BF16 decode attention kernel;
- BF16 K/V writes in the K/V store;
- a new decode gate, since decode logits would change.

vLLM keeps a BF16 cache only. This was not implemented.

## 7. Fix 9: per-channel INT8 (format 4)

Version 4 checkpoints store one FP32 weight scale per output channel (header group size 0). The engine then quantizes activations per token: one scale per row over the whole K. The AMX-INT8 kernel keeps int32 in the tiles over all of K and rescales once per output block, which is the SGL structure. The file decides the format, so `int8-v3.bin` runs exactly as before and nothing changes silently.

| Artifact | How it was made | Bytes | sha256 | HF gate (rms ≤ 0.2, argmax ≥ 0.9, max ≤ 16) |
| --- | --- | ---: | --- | --- |
| `int8-v3.bin` (Q8_0, gs=64) | `export.py --hf … --version 3 --int8` | 8,532,934,912 | (phase 2 artifact) | pass: batched rms 0.116-0.138 (job 5892459), per token 0.111-0.129 (job 5892418) |
| `int8-pc-v4.bin` (RTN per-channel) | `export.py --hf … --version 3 --int8 --per-channel` (commit d8daa2d) | 8,037,591,296 | `64cd68ff…b39abffbc` | **fail**: batched rms 0.342-0.394 (job 5892459), per token 0.336-0.385 (job 5892418), argmax ≥ 0.998, max 14.4 |
| `int8-rh-v4.bin` (RedHatAI GPTQ W8A8 imported, -128 passed through) | `export.py --hf-w8a8 … --version 3 --int8 --per-channel` (commit 8038f12) | 8,037,591,296 | `c213b9d1…94205cf67a7` | **fail**: batched rms 0.339-0.394 (job 5892459); per token 0.76-0.84 (job 5892418), the -128 values on the VNNI decode GEMV; superseded |
| `int8-rh-v4b.bin` (the same, -128 → -127) | the same command (commit f30d00f) | 8,037,591,296 | `e1c50e78…cb721061c36` | **fail**: batched rms 0.333-0.404 (job 5892459), per token 0.345-0.390 (job 5892438), argmax ≥ 0.998, max 14.5 |

Export commands (the snapshot paths are local):

```bash
# RTN per-channel from the Hugging Face BF16 snapshot
python tools/export.py int8-pc-v4.bin --hf <Llama-3.1-8B-Instruct snapshot> --version 3 --int8 --per-channel
# import of a compressed-tensors W8A8 checkpoint (llm-compressor int-quantized: int8 per-channel weights,
# dynamic per-token int8 activations), e.g. RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8 revision 024e24cb
python tools/export.py int8-rh-v4.bin --hf-w8a8 <w8a8 snapshot> --version 3 --int8 --per-channel
```

How the import maps the checkpoint:
- **Kept exactly.** The int8 values and the per-row scales of every quantized linear. The BF16 scales are widened to FP32. Q and K rows are un-permuted together with their scales, so the export error is 0.
- **Quantized per channel by the export.** The tensors the checkpoint leaves in BF16: the embedding, the norms and the `lm_head`. Version 4 has one group size for every tensor and no BF16 classifier, so the import cannot keep vLLM's BF16 LM head. The LM head and embedding are our per-channel RTN.
- **Rejected.** Every other scheme: group or float quantization, static or asymmetric activations, KV-cache or output quantization, other ignored modules.

On two sockets, Wo and W2 are split by input columns, and each socket quantizes its own input slice per token: the activation scale is the maximum over that socket's half of the row, not the whole row. This is a deliberate choice:
- It is what a vLLM tensor-parallel rank does: a row-parallel linear quantizes its local input slice per token.
- A global scale needs one cross-socket exchange of the per-token maxima before every Wo and W2, 64 per forward pass on the critical path. Two sockets would still not be bitwise one socket, because the partial sums are added across sockets.
- It does not cost accuracy. The Hugging Face rms of the RTN per-channel file on the batched path is 0.356 / 0.342 on two sockets against 0.394 / 0.361 on one, at 2048 / 8192 tokens (measured, job 5892459).

### The RedHatAI checkpoint (measured, jobs 5892427 and 5892445)

What the checkpoint holds, compared with the Hugging Face original:
- **Config and recipe.** compressed-tensors `int-quantized`: int8 symmetric per-channel static weights, int8 symmetric dynamic per-token inputs, `ignore: [lm_head]`. The recipe is a GPTQModifier alone (dampening 0.01), with no SmoothQuant.
- **The tensors left in BF16 equal the original.** The embedding, the LM head and all 65 RMSNorm weights are identical. No smoothing factor is folded into the norms, and no zero-point or input-scale tensor exists.
- **Weights.** Every int8 matrix is [out, in] with a BF16 [out, 1] scale, about 0.997x of the RTN scale (median). The weights use the full range -128..127.
- **Weight error is not the measure.** GPTQ minimizes the layer output error, not the weight error. Its weights are farther from the original than RTN's: 0.0206 against 0.0163 relative error for `q_proj` of layer 0, 0.0127 against 0.0118 for `down_proj`. The fake-quant rows below decide.

**The -128 values.** The engine's VNNI kernels (decode GEMV in `src/gemv.c`, the AVX-512 Q8 GEMM in `src/gemm.c`) negate the weight where the activation is negative (`vpdpbusd` multiplies unsigned |x| by signed bytes). Negating -128 wraps to -128, so those kernels assume no weight is -128. The RTN export never writes one. The AMX `tdpbssd` path of the batched prefill is exact for -128: the file with the -128 values passes through gives batched rms 0.339-0.394, against 0.333-0.404 for the mapped file (job 5892459). The per-token path is not: its VNNI GEMV gave 0.76-0.84 on the same file (job 5892418). A model file runs on every path, decode included, so commit f30d00f maps the checkpoint's -128 values to -127, and the import is no longer exact for them.

| Tensor type | Values of -128 | Share of the values | Rows holding one | Share of the rows |
| --- | ---: | ---: | ---: | ---: |
| q_proj | 21,521 | 4.0e-5 | 21,073 | 16.1% |
| k_proj | 5,610 | 4.2e-5 | 5,515 | 16.8% |
| v_proj | 5,369 | 4.0e-5 | 5,258 | 16.0% |
| o_proj | 28,549 | 5.3e-5 | 27,710 | 21.1% |
| gate_proj | 79,577 | 4.2e-5 | 77,502 | 16.9% |
| up_proj | 134,140 | 7.1e-5 | 128,478 | 28.0% |
| down_proj | 25,465 | 1.4e-5 | 24,231 | 18.5% |
| all 224 matrices | 300,231 | 4.3e-5 | 289,767 | 21.1% |

Each mapped value moves by one quantization step, at most 1/128 of its row's largest weight.

### Attribution on the Hugging Face side (modelled, job 5892436)

`hf_fakequant.py` runs the Hugging Face FP32 model on prompt-2048 with fake-quantized weights and linear inputs, and compares it with the FP32 reference under the gate (rms ≤ 0.2, argmax ≥ 0.9, max ≤ 16). These rows model the schemes, not the engine. The RedHatAI rows keep the Hugging Face BF16 embedding and LM head, as vLLM does.

| Variant | Weights | Linear inputs | rms | max | argmax | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `all:g64` | RTN, groups of 64 | groups of 64 | 0.123 | 7.46 | 1.000 | pass |
| `all:pc` | RTN per channel | per token | 0.397 | 14.25 | 0.9985 | fail |
| `all:rh` (with the HF norms, `norms:rh` is identical) | RedHatAI GPTQ | per token | **0.395** | 14.31 | 0.9976 | **fail** |
| `all:rhc` | RedHatAI GPTQ, -128 → -127 | per token | 0.410 | 14.32 | 0.9976 | fail |
| `all:rhw` | RedHatAI GPTQ | FP32 | 0.146 | 8.99 | 1.000 | pass |
| `norms:rh,all:rh,lm:pc,emb:pc` | RedHatAI GPTQ, our per-channel LM head and embedding | per token | 0.400 | 14.27 | 0.9995 | fail |

**The `all:rh` row is the vLLM-equivalent accuracy.** It holds vLLM's weights, its per-token int8 inputs and its BF16 norms, embedding and LM head. At rms 0.395 it fails our rms ≤ 0.2 limit as clearly as our RTN per-channel file does (0.397). vLLM's W8A8 serving of this checkpoint would not pass the gate this campaign holds the engine to; the cross-engine comparison compares speeds at that lower accuracy.

What sets the error:
- **The per-token inputs.** The same GPTQ weights with FP32 inputs pass at 0.146 (`all:rhw`).
- **Not GPTQ against RTN.** RTN and GPTQ per-channel fail by the same amount (0.397 and 0.395).
- **Not the LM head or the embedding.** Our per-channel LM head alone costs rms 0.055 (`lm:pc`), the embedding 0.066 (`emb:pc`); swapping both into the RedHatAI weights moves it from 0.395 to 0.400.
- **The clamp.** Mapping -128 to -127 costs 0.015 (0.395 → 0.410).

One matrix type at a time back to groups of 64, the rest per channel (`all:pc,<type>:g64`):

| Type at gs=64 | none | Wqkv | Wo | W13 | W2 | LM head | embedding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rms | 0.397 | 0.344 | 0.394 | 0.369 | 0.301 | 0.394 | 0.405 |

W2 is the largest single contributor; with GPTQ weights, `all:rh,w2:g64` gives 0.307. No single type brings the per-channel file under 0.2. A mixed file (W2 at gs=64, the rest per channel) is not possible in format 4, which has one group size for every tensor. Its modelled rms of 0.30-0.31 would fail anyway, so it was not built.

### The imported file in the engine (measured, jobs 5892418, 5892438 and 5892459)

| File | Importer | Path | 1S-2048 | 1S-8192 | 2S-2048 | 2S-8192 | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `int8-pc-v4.bin` (RTN) | - | batched | 0.394 / 14.24 / 0.9985 | 0.361 / 14.24 / 0.9996 | 0.356 / 14.34 / 0.9990 | 0.342 / 14.34 / 0.9998 | fail |
| `int8-pc-v4.bin` (RTN) | - | per token | 0.385 / 14.40 / 0.9980 | 0.361 / 14.40 / 0.9995 | 0.352 / 14.16 / 0.9985 | 0.336 / 14.16 / 0.9996 | fail |
| `int8-rh-v4.bin` | 8038f12 (-128 passed through) | batched | 0.394 / 14.39 / 0.9971 | 0.369 / 14.39 / 0.9993 | 0.365 / 14.25 / 0.9995 | 0.339 / 14.25 / 0.9999 | fail |
| `int8-rh-v4.bin` | 8038f12 (-128 passed through) | per token | 0.798 / 13.88 / 0.9980 | 0.837 / 13.88 / 0.9995 | 0.760 / 11.39 / 0.9980 | 0.795 / 12.13 / 0.9995 | fail |
| `int8-rh-v4b.bin` | f30d00f (-128 → -127) | batched | 0.404 / 14.45 / 0.9985 | 0.363 / 14.45 / 0.9996 | 0.355 / 14.27 / 0.9985 | 0.333 / 14.27 / 0.9996 | fail |
| `int8-rh-v4b.bin` | f30d00f (-128 → -127) | per token | 0.390 / 14.50 / 0.9995 | 0.360 / 14.50 / 0.9999 | 0.368 / 14.30 / 0.9995 | 0.345 / 14.30 / 0.9999 | fail |

Batched rows: job 5892459 (tree 9abb7bd, M=1024). Per-token rows: jobs 5892418 and 5892438. Cells give rms / max / argmax against the Hugging Face FP32 logits.

Notes on the import:
- **The first import was wrong for decode.** Its check for values outside -127..127 took `abs()` of an int8 tensor, which wraps -128 to -128, so the -128 values reached the engine unchanged. On the per-token path the VNNI GEMV negates them wrongly: rms 0.76-0.84, twice the Hugging Face model of the same scheme (0.395), which exposed it. On the batched path the AMX tiles are exact and the same file gives 0.339-0.394. Mapping -128 to -127 (f30d00f) brings the per-token path to 0.345-0.390.
- **The engine matches the model.** The exact import on the batched path (0.394 at 1S-2048) lands where the Hugging Face model of the same weights and inputs predicts (0.395), and where our RTN file lands. The importer is correct; the scheme fails the gate.
- **Decision.** Format 4 stays opt-in: a version 3 file runs as before, and a version 4 file must be asked for by name. It does not become a default, because no per-channel file passes the Hugging Face gate. Its speed (P TTFT 0.908 s against 1.312 s for gs=64 on one socket, job 5892439) is the measured price of the gs=64 accuracy.

## 8. Flip decisions

| Knob | Before | Now | Way back | Gate | A/B (1S P TTFT) | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `LLAMA_Q8_GEMM` | `chunk` | `pipelined` (+ K blocks of 2048 when K > 2048) | `chunk` | bitwise (5892377, 5892400) | 1.966 → 1.778 s; K blocks 1.688 → 1.659 s | default |
| `LLAMA_SWIGLU_EXP` | `libm` | `vector` | `libm` | W8A8 gate 5892385, rms 0.112 / 0.114 (1S / 2S); with the other defaults, HF gate on the batched path 5892459 passes all 4 cells: rms 0.137 / 0.119 / 0.138 / 0.116 at 1S-2048 / 1S-8192 / 2S-2048 / 2S-8192 (develop 0.131 / 0.117 / 0.133 / 0.110, job 5892460) | 1.957 → 1.891 s | default |
| `LLAMA_ATTN` (W8A8) | `tiled` | `amx` | `tiled` | W8A8 gate 5892385, rms 0.136 / 0.147, combined 0.130 / 0.137; HF gate on the batched path 5892459 passes all 4 cells: rms 0.137 / 0.119 / 0.138 / 0.116 at 1S-2048 / 1S-8192 / 2S-2048 / 2S-8192 (develop 0.131 / 0.117 / 0.133 / 0.110, job 5892460) | 1.697 → 1.366 s | default for `runq`; FP32 and BF16 keep `tiled` |
| `LLAMA_PREFILL_BATCH` (W8A8, AMX-INT8) | 256 | 1024 (capped at the context) | `LLAMA_PREFILL_BATCH=256` | bitwise for M 128-2048 (5892402) | 1.822 → 1.675 s | default |
| Fixes 2, 3, 5, 6 (no knob) | - | always | - | bitwise (5892371, 5892393) | -0.32, -0.07 s | default |
| Per-channel format (fix 9) | - | file format 4 | use a version 3 file | HF gate fails on both paths: RTN batched 0.342-0.394 (5892459), per token 0.336-0.385 (5892418); RedHatAI import batched 0.333-0.404 (5892459) | 1.312 → 0.908 s (5892439) | opt-in through the model file, not a default |
| `LLAMA_TP_BATCH_REDUCE` (2S W8A8 prefill) | barrier | `interleaved` (Wo and W2) | `barrier`; `wo` interleaves Wo only | bitwise to develop, 1S and 2S, 2048-all and 8192-last (5898022, 5898042) | 2S P paired -30 ms median (30 pairs), L -161 to -175 ms (5898029, 5898041) | default (section 10) |
| K/V prefetch in the pipelined kernel (`LLAMA_Q8_PF`, wip) | - | dropped | - | bitwise | slower: 1.688 → 1.801 / 1.882 s (5892400) | not committed |

## 9. Follow-ups

1. **Attention**: key blocks of 64 or 128 positions, to halve the online-softmax rescales and the PV adds, and a vector FP32→BF16 Q convert (0.023 s of 0.187 s).
2. **BF16 K/V cache** with a BF16 decode kernel, to drop the FP32 cache (section 6): -128 KiB per token on one socket, plus a decode gate.
3. **Wo on two sockets** (section 3): done on `perf/wo-2s-split`, section 10. Wo reached 38.5 TOP/s in situ. The remaining lever there is the sequence-parallel residual, modelled at -24 ms at P 2S.
4. **GEMM, gs=64**: the kernel is at 21-33 TOP/s in situ against 54 on the L2-resident prototype. Update of 24
   November: [gs64-gemm.md](gs64-gemm.md) found the activation slice re-read from LLC per channel chunk at M = 1024 and
   fixed it (row block outer, plus a skewed tile store): 27-38 TOP/s at 1S, TTFT -8 to -10%, bitwise. The earlier
   ideas were:
   - B-panel reuse across the M blocks of a pass (vLLM's L2 grouping);
   - one dispatch per layer for QKV.
5. **Fix 9 accuracy.** The per-token input quantization is what fails the gate (section 7). Options, none tried:
   - per-group activation scales over the full-K int32 path, e.g. groups of 512, which keep most of the speed;
   - SmoothQuant-style smoothing folded into the norms, then a re-quantization;
   - a mixed format with W2 at gs=64 (modelled rms 0.30, still failing on its own).

## 10. Two-socket Wo/W2: the reduction interleaved with the projection (branch `perf/wo-2s-split`)

Commits a5601ee (profiling), 8f6fe06, e3b57af and a5e63d5, on `develop` 3e864a1. The validation rows are in [the validation record](prefill-gap.md#validation-record), jobs 5892710-5898043.

### Diagnosis (measured, job 5892710, a5601ee)

The Wo/W2 phase of P2048 at 2S, split into its parts. Values are ms per prefill (64 calls of M=1024), medians of the 6 socket-runs of 3 profiled runs:

| Matrix | Kernel | Add | Closing barrier | Dispatch | Wait for the other socket |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wo | 46 | 21 | 1.2 | 0.4 | 11 (0.4-66) |
| W2 | 140 | 21 | 16 | 0.4 | 10 (0-51) |

- **The kernel scales.** Wo's kernel runs 48 TOP/s across both sockets, 2.1x the one-socket Wo (98 ms). The in-situ 23 TOP/s of section 3 is the kernel, plus an add about half the kernel's time, plus waiting for the other socket.
- **Where the wait comes from.** It is skew from the phases before the synchronisation point. Socket 1 waits for socket 0 at Wo, and socket 0 waits for socket 1 at W2. This tracks per-socket differences in QKV, quantize, rope and W13.
- **UPI traffic.** Counted P minus S over the whole run: 2.85 / 4.07 GB per direction. The flit size, 6.93 B, is calibrated in job 5892713. The exchanged payload is 2.06 GB per direction (derived), and the add moves it at about 51 GB/s.

### Options (modelled)

The P 2S TTFT was 0.801 s. One socket is unaffected.

| Option | Cross-socket bytes per call | Syncs per Wo | Saving |
| --- | --- | --- | --- |
| Column split (Wo by output rows) | 10.2 vs 16 MiB | 2 vs 1 | -7 ms; needs a second Wo copy. Dropped |
| Reduce-scatter with the residual, then FP32 all-gather | 16 MiB | 2 | 0 |
| Sequence-parallel residual (int8 all-gather after the norm) | -56% per layer | 6 per layer | -24 ms; large refactor. Follow-up |
| Overlap with W13's start | - | - | blocked: the RMSNorm before W13 needs whole reduced rows |
| Interleave the add into the Wo/W2 GEMM per block | 16 MiB | 0 extra | -30 to -59 ms (hides add + closing barrier). Chosen |

### What changed

`LLAMA_TP_BATCH_REDUCE` has three values: `interleaved` (the default), `wo` (Wo only) and `barrier` (the way back). It acts on the two-socket batched W8A8 path only. Decode and one socket are untouched.

How the interleaved mode works:
- The Q8 GEMM gets hooks (`GemmQ8Hooks`, one-pass and K-blocked). Every worker flags each 32-row block of the partial it stores.
- Between its compute units, the worker adds up to 2 of its own blocks whose peer block is flagged too. A block becomes a candidate 4 blocks after the worker stored it, and the next one is prefetched.
- After its range, the worker waits for and adds the rest.
- The add is the barrier form's `residual += p0 + p1`, so the logits are bitwise.

### Results

**Bitwise (measured, jobs 5898022 and 5898042, e3b57af / a5e63d5).** The logits sha256 of develop, `interleaved`, `wo` and `barrier` are identical: 1S and 2S, all 2048 positions of prompt-2048 and the last of prompt-8192. The Hugging Face gate is therefore not needed.

**Where the time went (measured, job 5898024, e3b57af).** P2048 2S, ms per prefill, medians of the 20 socket-runs of 10 profiled runs. In the interleaved mode the kernel is the phase minus the leader's checks, waits, adds and close (derived).

| Matrix | Mode | Phase | Kernel | Flag checks | Wait for peer | Add | Close |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wo | barrier | 82.9 | 45.1 | - | 8.6 | 22.4 | 3.9 |
| Wo | interleaved | 68.6 | about 40 | 1.2 | 5.0 | 15.9 | 6.5 |
| W2 | barrier | 195.6 | 145.4 | - | 13.7 | 26.8 | 7.5 |
| W2 | interleaved | 187.4 | about 139 | 0.2 | 8.9 | 20.0 | 18.9 |

In-situ rates on socket 0's counters (job 5898023):
- Wo: 22.2 (develop) → 38.5 TOP/s.
- W2: 49.7 → 46.7 TOP/s.
- Other matrices: unchanged.

**The add is not hidden.** Each block's add costs about 3.5 µs on the worker that computed it, against about 10 µs of compute per block. The lag and prefetch sweep (job 5897997) left it at 16-20 ms per matrix. The interleaving removes the UPI-saturating add phase after the GEMM, the second dispatch and the barriers, but not the add work. On W2 the team's closing wait grows (7.5 → 18.9 ms) and takes back most of its add saving.

**TTFT (measured, 15 interleaved repeats, P and L at 2S).** Two-socket runs are bimodal, so the numbers are paired diffs within a repeat against develop, plus medians within each mode:

| Job | Config | P paired median / mean | P faster | P fast mode: n, median | P slow mode: n, median | L median (paired median) |
| --- | --- | --- | --- | --- | --- | --- |
| 5898029 | develop | - | - | 10, 0.782 | 5, 0.840 | 3.929 |
| 5898029 | barrier | +0.8 / -2.3 ms | 6/15 | 10, 0.779 | 5, 0.840 | 3.924 (+3.8 ms) |
| 5898029 | interleaved | -32.0 / -42.6 ms | 12/15 | 12, 0.746 | 3, 0.802 | 3.758 (-175 ms) |
| 5898041 | develop | - | - | 11, 0.781 | 4, 0.843 | 4.038 |
| 5898041 | wo | -19.3 / -2.6 ms | 8/15 | 7, 0.758 | 8, 0.826 | 3.793 (-202 ms) |
| 5898041 | interleaved | +4.6 / -12.4 ms | 7/15 | 7, 0.747 | 8, 0.821 | 3.785 (-161 ms) |

The mode split is per configuration: develop at 0.81 s, the interleaved modes at 0.785 s.

- **Both jobs together, interleaved against develop:** paired median -30.0 ms, mean -27.5 ms, faster in 19 of 30.
  - The modelled saving was -30 to -59 ms. The low end of the measurement reaches the model's low end and is above the 15 ms flag threshold.
  - Each mode's median is lower than develop's: fast -35 ms in both jobs, slow -38 and -22 ms.
  - The fraction of runs in the slow mode moved for it in 5898029 (3 vs 5 of 15) and against it in 5898041 (8 vs 4). Pooled it is 11/30 vs 9/30, within the run-to-run spread.
- **L:** -161 to -175 ms (4.3%); 12-13 of 15 pairs faster.
- **`wo` against `interleaved`:** at P, `wo` is the worse of the two in both modes (fast 0.758 vs 0.747); at L they tie (3.793 vs 3.785). `interleaved` stays the default.
- **5 repeats were not enough** (job 5898023): P 2S was 0.778 / 0.792 / 0.781 for develop / barrier / interleaved, and L read +2.7%. Both are inside the bimodal spread.

**Decode** (job 5898023, 5 repeats) is flat. It takes no new code. 2S: develop 98.5, barrier 97.2, interleaved 97.9 tok/s. 1S: 51.28, 51.21, 51.13.

**UPI bytes rise** (measured over the prefill window, perf stat -I 20, 5 repeats each, a5e63d5, job 5898043). GB per direction, socket 0 to 1 / socket 1 to 0:

| Mode | Socket 0 → 1 | Socket 1 → 0 |
| --- | ---: | ---: |
| barrier | 2.77 | 2.97 |
| wo | 3.46 | 3.64 |
| interleaved | 3.55 | 4.95 |

The payload is 2.15 GB per direction. The traffic is now spread over the GEMMs, so the links are not the bound. The extra bytes are not attributed. The hypothesis is that reading a block soon after the peer stored it pulls lines out of the peer's caches, and that the hardware prefetchers fetch neighbouring lines the peer will still rewrite.

### Skew and the bimodality (not fixed here)

The 0.4-66 ms waits for the other socket come from per-socket speed differences between synchronisation points, mostly W13 and quantize/rope on one socket.

The bimodality, an ~60-80 ms switch per process run, was captured in job 5898042: 16 profiled `barrier` runs with per-socket cycles/ref-cycles over the prefill window, numastat and AnonHugePages samples. The instrumentation slowed every run (0.92-1.05 s), and only one run fell in the slow mode, so this is a lead, not a finding. In that run:
- W13 is +41 ms on both sockets.
- Quantize is +41 ms on socket 1; rope +10-12 ms on both; QKV +8 ms on socket 0.
- The core clock is not lower (cycles/ref-cycles +0.02).
- Every sampled run held 16.7 GB of huge pages and 7.9 GB on each HBM node.

Hypothesis at the time: a per-run memory-side state (uncore/mesh clock or HBM) slows both sockets' bandwidth-heavy phases together. It is not core frequency, THP or a one-socket placement.

**Update (23–24 November, [bimodality.md](bimodality.md)):** the memory-side hypothesis is ruled out. Slow runs have the same uncore clock, miss latency and HBM/UPI bytes. They retire +18–28% instructions at the same L1/L2 traffic, so they spin longer at barriers while one worker or more is late. Preemption, daemons, interrupts and 4 KiB pages are ruled out too. One socket shows the same split (1.30 against 1.45 s).

### Follow-ups

- **Sequence-parallel residual:** each socket owns half the residual rows; reduce-scatter of W2, int8 all-gather after each norm. Modelled -24 ms at P 2S, 6 synchronisation points per layer.
- **Hiding the add for real:** a few helper cores per socket would add blocks while the others compute. Modelled -15 ms on Wo and -28 ms on W2 at the cost of 5-12% of the GEMM cores.
- **The 2S bimodality** above.

## Validation record

**Status: run (2026-11-21).** This record covers the provenance, gates and deviations of the fixes in [prefill-gap.md](prefill-gap.md). The raw data stays outside the repository:
- It lives in one directory per job under the campaign's `prefill-gap` results directory, named `<kind>-<job id>` (`stage-`, `var-`, `gate-`, `test-`, `pc-`, `w8a8-`, `cas-`, `msweep-`).
- Each directory holds small files: JSON reports, logs, logits hashes.
- The job scripts are in the `scripts/` directory next to them; they are not in the repository.

### Provenance

| Item | Value |
| --- | --- |
| Date | 2026-11-21 and 22. Jobs started between 16:22 (21st) and 01:05 (22nd) CET |
| Nodes | node B runs the A/Bs, profiles, M sweep, CAS counts and the fix 9 A/B. Node A runs the gates, tests, the per-channel export and the W8A8 import. Both are Flat mode (DDR nodes 0 and 1, HBM nodes 2 and 3), exclusive, and only one job runs per node at a time |
| Hardware | 2 × Intel Xeon Max 9480 (56 cores each), as in [xengine-results-validation.md](xengine-8b.md#validation-record) |
| Compiler | gcc 11.4.1 20231218 (Red Hat 11.4.1-3), `make CC=gcc MODE=release` (`-O3`, no `-march`), built inside each job |
| Trees | `git ls-files` copies of each commit, with the commit in a `COMMIT` file. `repo-684489b` (develop), `repo-f6713ca`, `repo-bbb1f26`, `repo-15acaa1`, `repo-86b151b`, `repo-9ca3e7e`, `repo-23cac73` (final engine sources), `repo-66d9d27`, `repo-c571ce5`, `repo-75daab3` and `repo-08d934c` (test and tool commits on the same engine sources; 9abb7bd is the rerun merge gate) and `repo-9bac1ab` (the merged head). `repo-f8a7wip` is 3d6b058 plus the uncommitted fix 7/8 variants (`LLAMA_ATTN_AMX_OPT`, `LLAMA_Q8_KBLOCK`, `LLAMA_Q8_PF`, `LLAMA_ATTN_PROF`); the variants that won were committed as 0f0cb44 and 82f3b90, bitwise to their wip runs |
| Model files | `int8-v3.bin`: Q8_0 gs=64, 8,532,934,912 B, phase-2 artifact. `int8-pc-v4.bin`: RTN per-channel, 8,037,591,296 B, sha256 `64cd68ffa9bbbb4a115b97e9e64c92684db081ad572b51161c88076b39abffbc`, exported by job 5892395 with commit d8daa2d. `int8-rh-v4.bin`: RedHatAI W8A8 import, 8,037,591,296 B, sha256 `c213b9d118859dae72e37742d80f8bf1ca4992e848b41bcea838894205cf67a7`, exported by job 5892418 with commit 4d52514 (importer 8038f12). `int8-rh-v4b.bin`: the same import with -128 mapped to -127, 8,037,591,296 B, sha256 `e1c50e7879034ba18f3c7bddb5446042d6fe42cba5ab1420c69cdcb721061c36`, exported by job 5892438 with commit f30d00f |
| Sources | Hugging Face `meta-llama/Llama-3.1-8B-Instruct` revision `0e9e39f`. `RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8` revision `024e24cb`; both safetensors shards pass `sha256sum -c` in job 5892418 |
| Prompts | `prompt-2048` and `prompt-8192` (id files used verbatim) and `short-86`, from the cross-engine campaign |
| Engine settings | One socket: `LLAMA_BACKEND=teams LLAMA_THREADS=56 LLAMA_TOPOLOGY=explicit:0/2/0,1/3/1 LLAMA_PLACEMENT=hbm LLAMA_SOCKETS=1`, under `numactl --cpunodebind=0`. Two sockets: `LLAMA_BACKEND=teams LLAMA_PLACEMENT=hbm LLAMA_SOCKETS=2`. `runq --benchmark -t 0 --seed 42 -n 0` with context 2112 (P), 8256 (L) or 278 (D) |
| A/B method | 3 interleaved repeats per cell (base, test, base, ...); medians, with min-max in the job log. One extra run with `LLAMA_PROFILE=1` per tree and socket count for the phase times |
| HF reference | `tools/hf_logits.py`: FP32 eager attention, every position, saved once per prompt and reused by later jobs |

### Jobs

| Job | Node | Script | Tree(s) | What | Outcome |
| --- | --- | --- | --- | --- | --- |
| 5892208, 5892209, 5892210 | node A, node B, node A | `c-profile`, `v-profile`, `c-proto` | 1c77c18 | phase 1 diagnosis: engine and vLLM profiles, AMX prototype | baseline phase times, prototype rates |
| 5892371 | node B | `pg-stage` | 1c77c18 → 6b8264c | fixes 2, 3, 6 | bitwise identical in all 4 cells; P 1S 0.859 |
| 5892377 | node B | `pg-stage` | 6b8264c → 8357854 (`LLAMA_Q8_GEMM=pipelined`) | fix 1 | bitwise; P 1S 0.905 |
| 5892384 | node A | `pg-test` | 6b8264c | hardware `make test` | rc 0 (then cancelled after 1 h 14 min, in its ThreadSanitizer part, to free the node; the final test 5892424 repeats it) |
| 5892385 | node A | `pg-gate` | f86afeb | W8A8 gate of fixes 1, 4, 7 against the per-token W8A8 reference, prompt-2048 | 8 of 8 pass |
| 5892386 | node B | `pg-stage` | f86afeb, `LLAMA_SWIGLU_EXP=vector` | fix 4 | not bitwise (expected); P 1S 0.966 |
| 5892387 | node B | `pg-stage` | f86afeb, `LLAMA_ATTN=amx` | fix 7, first version | not bitwise (expected); P 1S 0.915, L 1S 0.767 |
| 5892393 | node B | `pg-stage` | f86afeb → 05ee021 (both pipelined) | fix 5 | bitwise; P 1S 0.960 |
| 5892395 | node A | `pg-pc` | d8daa2d | per-channel RTN export, shard check, HF gate of gs=64 and of per-channel | gs=64 pass, per-channel fail |
| 5892399 | node B | `pg-variants` | f8a7wip | fix 7 kernel variants, attention phase counters | amx3 bitwise to amx0; P 1S 0.910, L 1S 0.790 against amx0 |
| 5892400 | node B | `pg-variants` | f8a7wip | fix 8: prefetch and K-block variants | all bitwise; kb2048 0.983 (1S), 0.975 (2S) |
| 5892402 | node B | `pg-msweep` | f8a7wip | M 128-2048, P and L, 1S and 2S | all bitwise; 1024 fastest or tied |
| 5892408 | node B | `pg-cas` | f8a7wip | HBM and DDR CAS counts, M 256 and 1024 | section 5 of the results |
| 5892418 | node A | `pg-w8a8` | 4d52514 | RedHatAI import, sha256, shard check, HF gates of the final defaults (gs=64), per-channel RTN and the import | final defaults pass in all 4 cells; RTN per-channel and the import fail (rms); the unit test errored (deviation 7) |
| 5892419 | node A | `pg-test` | 4d52514 | merge gate | cancelled before it started: the local suite found the q8 engine test failure fixed in 24afd19 (see Deviations) |
| 5892420 | node B | `pg-stage` (`SKIP_TESTS=1`) | 1c77c18 → 4d52514 | final before/after, P/L/D × 1S/2S | section 1 of the results |
| 5892421 | node B | `pg-variants` (`WORKLOADS="P L"`) | 4d52514 | fix 9 A/B: gs=64, RTN per-channel, RedHatAI import | P 1S 1.299 / 0.905 / 0.911 s; supporting data for section 7 |
| 5892424, 5892426 | node A | `pg-test` (`TSAN_TREE` set) | 24afd19, 7da79f8 | merge gate | cancelled before they started, each superseded by a test fix (deviation 2) |
| 5892427 | node A | `pg-fq` (`UNIT_TREE` set) | 4d52514 | importer unit test on socket 0, RedHatAI checkpoint against the original, HF fake-quant attribution | unit test OK; checkpoint check in section 7; the attribution stopped at a malformed variant word (deviation 8) |
| 5892433 | node A | `pg-test` (`TSAN_TREE` set) | 2470d30 | merge gate: hardware `make test` bound to socket 0, then ThreadSanitizer kernel and Q8 tests on the emulated tiles | **fail**: C tests 0 failures, `test_runtime` 40 OK, `test_numa` 28 OK, `test_tp` 6 subtest failures in 2 tests; the ThreadSanitizer build did not link (deviation 9). Not merged |
| 5892436 | node A | `pg-fq` | - | RedHatAI checkpoint check, -128 counts per matrix type, HF fake-quant attribution (18 variants) | `all:g64` and `all:rhw` pass; every per-channel variant with per-token inputs fails (section 7 of the results) |
| 5892438 | node A | `pg-w8a8` (`RH_OUT=int8-rh-v4b.bin`, `CKPTS=int8-rh`) | f30d00f | importer unit test with a planted -128 (socket 0), re-export of the import with the -128 mapping, HF gate | unit test OK; 300,231 values mapped; `int8-rh-v4b.bin` sha256 `e1c50e7879034ba18f3c7bddb5446042d6fe42cba5ab1420c69cdcb721061c36`, shard check OK; HF gate fails (rms 0.345-0.390) |
| 5892439 | node B | `pg-final` (`REPEATS=5`) | 1c77c18, 4d52514 | consolidated before/after: develop, final gs=64, final per-channel RTN; P/L/D × 1S/2S interleaved within each repeat, then one profiled P each | section 1 and section 3 of the results |
| 5892451 | node B | `pg-tpdiag` | 2470d30 | the failing `test_tp` tests under the default knobs, `LLAMA_SWIGLU_EXP=libm`, `LLAMA_ATTN=tiled` and both | the exponential changes nothing; tiled attention clears the per-channel failures (deviation 9) |
| 5892453 | node B | `pg-tpdiag2` (`tpdiag.py`) | 2470d30 | one knob at a time on the test fixtures: socket count, thread count, attention, GEMM kernel, kernel level | deviation 9 |
| 5892455 | node B | `pg-tpdiag2` (`tpdiag3.py`) | 2470d30 | AMX against tiled attention per row, 1S and 2S | 1S against 2S differs on row 1 only (deviation 9) |
| 5892456 | node B | `pg-wiptest` | f30d00f + the uncommitted test changes | the new kernel invariance checks on the hardware and emulated tiles, the changed `test_tp` tests, a gcc-toolset-14 ThreadSanitizer build | kernel tests 0 failures on both (149,180,649 checks each); the 3 `test_tp` tests OK; the gcc-toolset-14 ThreadSanitizer build links |
| 5892458 | node A | `pg-test` (`TSAN_TREE` set, ThreadSanitizer built with gcc-toolset-14) | 9abb7bd | merge gate, rerun | `make test` rc 0: C tests 0 failures, `test_runtime` 40 OK, `test_numa` 28 OK, `test_tp` 31 OK, `test_tools` 47 OK, `test_xengine` 28 OK. ThreadSanitizer (gcc 14.2.1): kernel test 0 races, 0 failures; the Q8 test was cut by the 4 h job limit after 2 h 10 min (deviation 11) |
| 5892707 | node A | `pg-tsanq8` (12 h limit) | 9abb7bd | the ThreadSanitizer Q8 test alone, after the same test without the sanitizer for its time | TBD-5892707 |
| 5892459 | node B | `pg-hfbatch` | 9abb7bd | HF gate on the batched prefill path (`--batch-b 1024`): final gs64, RTN per-channel, both RedHatAI imports | gs64 passes all 4 cells; every per-channel file fails (deviation 10) |
| 5892460 | node B | `pg-hfbatch` (develop's probe, 9abb7bd's `compare_engines.py`) | 1c77c18 | HF gate of develop on the batched path (`--batch-b 256`) | pass, the same numbers as its per-token path |
| 5892461 | node A | `pg-tools` | 0731531 | `tests/test_tools.py` on hardware, socket 0 (0731531 changes only `tools/compare_engines.py` and its test) | 48 OK (4 skipped), including the new `--both-paths` test |
| 5892445 | node B | `pg-clamp` | - | -128 values per tensor type in the RedHatAI checkpoint | 300,231 values in 289,767 of 1,376,256 rows; every one of the 224 quantized tensors holds some (section 7 of the results) |
| 5892710 | node B | `wo-diag` | a5601ee | Wo/W2 stage A: profiled P2048 2S x3, D 2S, P 1S; UPI and HBM counters, P/S/D 2S x3 | section 10 diagnosis; TTFT P 1S 1.285, 2S 0.801 |
| 5892713 | node B | `upi-cal` | - | UPI flit calibration: a socket-1 CPU reads 8.53 GB held on node 0 | 1.23e9 data flits: 6.93 B per flit |
| 5897940 | node B | `wo-b` | 3e864a1, 8f6fe06 | bitwise sha256, 1S/2S, 2048-all and 8192-last; barrier/interleaved breakdown and whole-run UPI | identical in all 12 cells |
| 5897941 | node B | `pg-final` (5 repeats) | 3e864a1, 8f6fe06 | first A/B | superseded by 5898023 |
| 5897997 | node B | `wo-tune` (4 repeats, wip tree `repo-wobwip`: 8f6fe06 plus `WIP_LAG` and `WIP_PF`) | 8f6fe06+wip | add lag 0-16, with and without the flag-line prefetch | lag 4 without the flag prefetch adds least (16.0 ms on Wo); committed as e3b57af |
| 5898022 | node B | `wo-b` | 3e864a1, e3b57af | bitwise sha256 as 5897940; profiled breakdown and whole-run UPI | identical in all 12 cells |
| 5898023 | node B | `pg-final` (5 repeats) | 3e864a1, e3b57af | A/B P/L/D x 1S/2S: develop, barrier, interleaved; profiled P per config | decode flat; P/L inside the bimodal spread (section 10) |
| 5898024 | node B | `wo-tune` (10 repeats) | e3b57af | barrier against interleaved: profiled breakdown, unprofiled P TTFT | section 10 breakdown table |
| 5898025 | node B | `wo-test` | e3b57af | hardware `make test` (socket 0); the interleaved tp tests on ThreadSanitizer builds (gcc-toolset-14) | rc 0; 0 race reports |
| 5898028 | node B | `upi-window` | e3b57af | UPI over the prefill window, barrier and interleaved, 5 repeats | 2.97 / 2.79 → 3.30 / 4.52 GB |
| 5898029 | node B | `ab2s` (15 repeats) | 3e864a1, e3b57af | P and L at 2S: develop, barrier, interleaved | section 10 TTFT table |
| 5898041 | node B | `ab2s` (15 repeats) | 3e864a1, a5e63d5 | P and L at 2S: develop, wo, interleaved; paired and per-mode statistics | section 10 TTFT table |
| 5898042 | node B | `bimodal` (16 runs) | a5e63d5 (`barrier`) | sha256 of `wo`; the bimodality capture | `wo` identical to develop; section 10 |
| 5898043 | node B | `upi-window` | a5e63d5 | UPI over the prefill window: barrier, wo, interleaved, 5 repeats | section 10 UPI table |
| 5898104 | node B | `wo-test` | 0727979 | final-tree merge gate: hardware `make test`, ThreadSanitizer tp tests | not run: cancelled by the maintenance drain of 2026-11-22 (deviation 16) |
| 5904513 | node B | `wo-test` | f1c05b3 (pushed develop) | replacement of 5898104 | rc 0, every suite OK; TSAN tp 0 race reports (2026-11-23) |

### Gates

| Gate | Criterion | Observed | Result |
| --- | --- | --- | --- |
| Bitwise fixes 1, 2, 3, 5, 6, 8 | sha256 of the logits at all 2048 positions of prompt-2048 and the last position of prompt-8192, 1S and 2S, identical to the base tree (`probe-int8 batch`) | identical in jobs 5892371, 5892377, 5892393, 5892400 (every K block and prefetch variant), 5892402 (every M from 128 to 2048) | pass |
| W8A8 statistical gate, fixes 1, 4, 7 | `compare_engines.py` against the per-token W8A8 forward (one socket), all 2048 positions: rms ≤ 0.2, argmax ≥ 0.9, max \|Δ\| ≤ 16; configs at M=256 | job 5892385 (f86afeb). Default (develop numerics): 1S rms 0.110 max 8.28, 2S 0.117 / 9.22. Vector exp: 0.112 / 5.99, 0.114 / 9.38. AMX attention: 0.136 / 9.10, 0.147 / 8.60. Pipelined + vector + AMX: 0.130 / 7.97, 0.137 / 7.52. Argmax 1.0 everywhere | pass |
| Hugging Face FP32 gate, develop numerics | `compare_engines.py --logits-a` HF, all positions, rms ≤ 0.2, argmax ≥ 0.9, max ≤ 16 | Per-token path, job 5892395 (d8daa2d defaults, bitwise develop); batched path at M=256, job 5892460 (1c77c18): the same numbers. 1S-2048: rms 0.131, max 9.44. 1S-8192: 0.117, 10.06. 2S-2048: 0.133, 8.30. 2S-8192: 0.110, 8.30. Argmax 1.0 | pass |
| Hugging Face FP32 gate, final defaults (amx attention, vector exp, pipelined + K blocks, M=1024), batched path | as above | job 5892459 (9abb7bd, `--batch-b 1024`). 1S-2048: rms 0.137, max 9.01. 1S-8192: 0.119, 9.01. 2S-2048: 0.138, 7.28. 2S-8192: 0.116, 8.91. Argmax 1.0. Develop, cell by cell (5892460): 0.131 / 9.44, 0.117 / 10.06, 0.133 / 8.30, 0.110 / 8.30 | pass |
| Hugging Face FP32 gate, final tree, per-token (decode) path | as above | job 5892418 (4d52514). 1S-2048: rms 0.128, max 8.90. 1S-8192: 0.111, 8.90. 2S-2048: 0.129, 9.23. 2S-8192: 0.113, 9.23. Argmax 1.0. Fixes 4 and 7 do not act on this path | pass |
| HF gate, per-channel RTN (`int8-pc-v4.bin`) | as above | Batched path, job 5892459: 0.394 / 14.24 / 0.9985, 0.361 / 14.24 / 0.9996, 0.356 / 14.34 / 0.9990, 0.342 / 14.34 / 0.9998. Per-token path, job 5892395. 1S-2048: rms 0.394, max 14.40, argmax 0.9985. 1S-8192: 0.373, 14.40, 0.9996. 2S-2048: 0.353, 14.16, 0.9990. 2S-8192: 0.339, 14.16, 0.9998. Job 5892418 on the final tree: 0.385 / 14.40 / 0.9980, 0.361 / 14.40 / 0.9995, 0.352 / 14.16 / 0.9985, 0.336 / 14.16 / 0.9996 | fail (rms) |
| HF gate, RedHatAI import (`int8-rh-v4.bin`, importer 8038f12) | as above | Batched path, job 5892459: 0.394 / 14.39 / 0.9971, 0.369 / 14.39 / 0.9993, 0.365 / 14.25 / 0.9995, 0.339 / 14.25 / 0.9999 (the AMX tiles are exact for -128). Per-token path, job 5892418: 1S-2048: rms 0.798, max 13.88, argmax 0.9980. 1S-8192: 0.837, 13.88, 0.9995. 2S-2048: 0.760, 11.39, 0.9980. 2S-8192: 0.795, 12.13, 0.9995. The per-token VNNI GEMV assumes no weight is -128 | fail (rms) |
| HF gate, RedHatAI import with the -128 mapping (`int8-rh-v4b.bin`, importer f30d00f) | as above | Batched path, job 5892459: 0.404 / 14.45 / 0.9985, 0.363 / 14.45 / 0.9996, 0.355 / 14.27 / 0.9985, 0.333 / 14.27 / 0.9996. Per-token path, job 5892438. 1S-2048: rms 0.390, max 14.50, argmax 0.9995. 1S-8192: 0.360, 14.50, 0.9999. 2S-2048: 0.368, 14.30, 0.9995. 2S-8192: 0.345, 14.30, 0.9999 | fail (rms) |
| Importer unit test | `tests/test_reference.py ReferenceTests.test_w8a8_import`: stored int8 and scales equal the checkpoint's; logits against the dequantized HF model within argmax ≥ 0.9, rms < 0.05; a `float-quantized` checkpoint is rejected | job 5892418: errored before its checks (deviation 7). Job 5892427 (8038f12 version, socket 0): OK. Job 5892438 (f30d00f version, with a planted -128 that must arrive as -127): OK. Locally, the test needs torch, which the local Python lacks | pass |
| Local suites (macOS, no AVX-512 or AMX hardware: scalar, AVX-512 and AMX emulation) | `make test` | 2470d30: C tests 0 failures. Python: `test_runtime` 40 OK, `test_numa` 28 OK (4 skipped), `test_tp` 30 OK at 7da79f8 and the new default-path test OK at 2470d30, `test_tools` 47 OK, `test_xengine` pass | pass |
| Merge gate: hardware `make test` on node A, socket 0, engine knobs unset, plus ThreadSanitizer | rc 0, no test failure | job 5892433 (2470d30): fail, deviation 9. Job 5892458 (9abb7bd): `make test` rc 0, every suite OK; ThreadSanitizer kernel test 0 races. 0731531 (tools only): `test_tools` 48 OK on hardware, job 5892461 | pass (`make test`); ThreadSanitizer Q8 test pending, job 5892707 |
| Bitwise `LLAMA_TP_BATCH_REDUCE` (section 10) | sha256 of the logits as for the bitwise fixes, develop 3e864a1 against `interleaved`, `wo` and `barrier`, 1S and 2S | identical: jobs 5897940 (8f6fe06), 5898022 (e3b57af), 5898042 (a5e63d5, `wo`) | pass; the HF gate is not needed |
| Interleaved reduction, local | `tests/q8.c` hooks check (every block stored and handed once, product bitwise); `test_tp` interleaved and `wo` bitwise to barrier on the portable and emulated AMX kernels | `test-q8` 17,817,798 checks and `test-q8-emul` 57,004,704 checks, 0 failures; `test_tp` test OK, and it fails when one block's add is perturbed | pass |
| Merge gate, `perf/wo-2s-split` | hardware `make test`, socket 0, engine knobs unset; ThreadSanitizer two-socket tp tests | job 5898025 (e3b57af): rc 0, every suite OK; 0 race reports. Final tree 0727979: job 5898104 not run, still queued on node B, because CRESCO8 is down for scheduled maintenance from 2026-11-22 (about 3 days). Local `make test` on 0727979 (portable and emulated kernels): rc 0, every suite OK | last passing hardware gate e3b57af (5898025); final-tree gate passed on f1c05b3 (5904513, 2026-11-23; deviation 16) |

### Deviations

1. **`make test` inside the stage A/B jobs** (5892371 and 5892377) exited 2. They ran on a two-HBM-node host without socket binding, so the runtime tests that need one socket failed: "LLAMA_SOCKETS unset: both sockets have an HBM node". This is an environment effect, not a regression. The same suite passed with the campaign's socket-0 binding in job 5892384 (6b8264c) and is repeated in 5892424 on the final tree. Later stage jobs set `SKIP_TESTS=1`.
2. **Test fixes after the promotion.** edad5a4 made AMX-BF16 attention and the vector SwiGLU exponential the W8A8 defaults. The local suite then failed tests that bound the GEMM or the tensor-parallel split against exact paths: the attention and the exponential changed the rounding, not the GEMM.
   - **Pinned to the ways back** (`LLAMA_ATTN=tiled`, `LLAMA_SWIGLU_EXP=libm`):
     - `tests/q8_engine.c` (24afd19);
     - `test_tp`'s `test_amx_int8_two_socket_batched_prefill_agrees_with_one_socket` and `test_per_channel_int8_checkpoint` (7da79f8);
     - the scalar bitwise block of `tests/q8.c` (edad5a4). Its "vector exp" run keeps covering the vector exponential at the GEMM level on emulated AVX-512.
   - **Fixed.** `test_amx_bf16_attention_on_one_and_two_sockets` had compared `amx` against the default, which is now `amx`. It compares against `tiled` (2470d30).
   - **New coverage of the default path** (2470d30): `test_w8a8_defaults_take_amx_attention_and_vector_exp`.
     - It runs with no knob, on one and two sockets, at M = 5 and 32.
     - The default must equal `LLAMA_ATTN=amx` bitwise and the report must name `amx` and `vector`.
     - The budget against the ways back is the fixture's measured AMX-attention noise scaled by the W8A8 gate's headroom over the 8B defaults: rms ≤ 0.05 × 0.2 / 0.147 = 0.068 and max ≤ 0.25 × 16 / 9.4 = 0.43. Measured on the emulated tiles: rms 0.049, max 0.250.
     - Argmax agreement ≥ 0.9 counts near-ties within the max budget, the `assert_agree` convention. On this random 128k-vocabulary fixture the plain argmax agreement is 0.727.
   - The merge gate moved with each fix: 5892419 (4d52514) and 5892424 (24afd19) were cancelled before they started, and so was 5892426 (7da79f8). Job 5892433 on 2470d30 failed on hardware (deviation 9); the rerun is 5892458 on 9abb7bd.
3. **The fix 7 attention phase counters** come from the wip tree (f8a7wip) with an uncommitted `LLAMA_ATTN_PROF` instrumentation. The committed kernel (0f0cb44) is bitwise to the measured `amx3` variant (job 5892399, all 4 logits cells).
4. **The 5892385 gate predates 0f0cb44 and 82f3b90** and ran at M=256. Both commits are bitwise to the gated kernels (5892399, 5892400), and M is bitwise (5892402). The final defaults are gated again against Hugging Face on the batched path in job 5892459 (deviation 10).
5. **Two-socket decode** is 0.984 of develop in job 5892420. The decode path changed only by bitwise scheduling fixes, and same-tree runs differing only in a prefill knob show 0.988-0.994 (jobs 5892386, 5892387). This is read as run-to-run variation, not isolated.
6. **The P 1S test cell of 5892420** has a 1.250-1.418 s prefill range: one of the 3 repeats was 0.15 s faster. The median is reported.
7. **The importer unit test in job 5892418** errored before its checks. The job ran it without socket binding on a two-HBM-node host, and the test's tiny model (one KV head) cannot split over two sockets. Jobs 5892427 (8038f12 version) and 5892438 (f30d00f version) run it under `LLAMA_SOCKETS=1` on socket 0; both pass.
8. **The attribution of job 5892427** stopped at its first variant: the words `rh` and `rhw` lacked the `type:` prefix that `hf_fakequant.py` requires. Its checkpoint check (section 7 of the results) completed. Job 5892436 repeats the attribution with `all:rh` and `all:rhw`.
9. **The merge gate failed on hardware** (job 5892433, 2470d30). The local suite runs `test_tp` without AVX-512 or AMX, so two tests never met the AMX-BF16 attention default there; the hardware run did. Jobs 5892451, 5892453 and 5892455 attribute the failures:
   - **`test_amx_bf16_attention_on_one_and_two_sockets`** held AMX attention on two sockets to one socket at the fixture tolerance (2e-6 + 2e-5 |a|). Measured: max 2.7e-3, on row 1 only; every other row within 7.2e-7.
     - The attention is partition-invariant. On hardware, 1 and 3 threads give bitwise the same logits on 1S and 2S. The new `tests/kernels.c` checks (a24f14b) hold one KV head per call, and any team, bitwise to the all-heads serial call.
     - Two sockets add the row-parallel Wo/W2 partial sums, which moves FP32 values by an ulp: tiled attention differs by 4.8e-7 between 1S and 2S. Such an ulp can flip one BF16 rounding of a Q or P element in the next layer.
     - The fix (9abb7bd) bounds 1S against 2S by the triangle inequality: |amx 1S − amx 2S| ≤ |amx 1S − tiled 1S| + |tiled 1S − tiled 2S| + |tiled 2S − amx 2S|. That is the test's existing AMX-against-tiled budget (max 0.5, rms 0.1). The median over rows of each row's worst difference must stay within the fixture tolerance, so a partitioning bug cannot hide in the envelope.
   - **`test_per_channel_int8_checkpoint`** compared the per-token path with the batched default. The AMX-BF16 prefill attention moved it by up to 0.31 on 1S and 0.32 on 2S; the SwiGLU exponential changed nothing. On tiled attention and libm the two paths agree within 1.4e-6 (1S) and 9.5e-7 (2S). The check compares an exact path, so 9abb7bd pins it to `LLAMA_ATTN=tiled` and `LLAMA_SWIGLU_EXP=libm`.
   - **The 0.05 + 0.02 |a| budget** of that test's chunk-against-batched check was set from local emulated runs (d8daa2d), where the batched path runs the scalar kernels. On hardware, the scalar per-token path differs from the AVX-512 one by 1.05e-2 on this fixture (job 5892453). The budget is kept.
   - **ThreadSanitizer.** The system gcc 11 links `/usr/lib64/libtsan.so.0.0.0`, which these nodes lack. The rerun builds it with gcc-toolset-14, whose `libtsan.so` points to the installed `libtsan.so.2`.
10. **The Hugging Face gates of jobs 5892395, 5892418 and 5892438 judged the per-token path only.** Their harness called `compare_engines.py` without `--batch-b`, so the probe ran every position per token: the decode GEMV and the decode attention. AMX-BF16 attention and the vector exponential act only in the batched prefill, so those gates did not see fixes 4 and 7, and their numbers are decode-path accuracy. The batched rerun (jobs 5892459 and 5892460) is what the default flip rests on, and it passes. The same split explains the first RedHatAI import: its -128 values broke the per-token VNNI GEMV (rms 0.76-0.84), while the batched AMX path is exact for them (0.339-0.394). `compare_engines.py --both-paths M` (0731531) now judges both paths against one reference and passes only when both pass; the gate harness uses it.
11. **The ThreadSanitizer Q8 test of the rerun gate** (5892458) produced no output for 2 h 10 min before the job's 4 h limit stopped it; `make test` and the sanitized kernel test had finished. The test prints only at its end, so a slow run and a hang look the same here. Job 5892707 runs it alone with a 12 h limit, timing the unsanitized test first.
12. **Merge condition.** The branch was merged into `develop` locally on the passing `make test` of job 5892458 (coordinator decision). The ThreadSanitizer Q8 test (job 5892707) blocks any push of that merge: if it reports a race, or does not finish within its 12 h limit, the result is reported and the fix goes on a new branch.
13. **Wo/W2 interleaved reduction: the 5-repeat A/B could not resolve the gain** (job 5898023). Two-socket TTFT is bimodal by about 60-80 ms per process run, and the mode fractions change between jobs. The decision rests on two 15-repeat jobs (5898029, 5898041), read as paired diffs within each repeat and as medians within each mode (section 10).
14. **Whole-run UPI counts** (jobs 5892710, 5897940, 5898022) include the model load, in which socket 1 reads its shards from the node-0 copy in `/dev/shm`. Subtracting the 86-token run leaves noise of about ±2 GB: one barrier run read 0.63 GB, below the 2.06 GB payload. The prefill-window counts (jobs 5898028, 5898043) replace them.
15. **The bimodality capture** (job 5898042) slowed every run by its sampling (0.92-1.05 s), and only one of 16 runs fell in the slow mode. Its phase diff is a lead for the next task, not a result.
16. **The final-tree hardware gate of `perf/wo-2s-split` did not run.** Job 5898104 (0727979: hardware `make test`, ThreadSanitizer tp tests) was queued on node B when CRESCO8 was drained for scheduled maintenance on 2026-11-22. It stays queued and will run afterwards as late evidence. The last passing hardware gate is e3b57af (job 5898025). Since then the code has gained only the `wo` mode (a5e63d5), which the bitwise job 5898042 and the local `test_tp` cover. The local `make test` on 0727979 passes. The merge rests on these (coordinator decision). **Resolved 2026-11-23:** the maintenance cancelled 5898104; job 5904513 ran the same gate on the pushed tree f1c05b3 (same code as 0727979 plus documentation): `make test` rc 0, ThreadSanitizer 0 races.
