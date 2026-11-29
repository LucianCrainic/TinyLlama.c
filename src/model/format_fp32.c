/* The FP32 executable (run): src/model/engine.c on FP32 checkpoints, with the optional BF16 prefill
 * (LLAMA_PRECISION=bf16). */
#include "core/runtime.h"

const int engine_q8 = 0;
