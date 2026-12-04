/* Region sizes of the multi-rank batched prefill (D1 §4.2): tp_work_bytes, tp_work_bytes_ranks and tp_exchange_bytes
 * on the 8B shape. No files, no threads. */
#include "model/tp.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static Config llama8b(void) {
  return (Config){.dim = 4096, .hidden_dim = 14336, .n_layers = 32, .n_heads = 32, .n_kv_heads = 8,
                  .vocab_size = 128256, .seq_len = 4096, .head_dim = 128};
}

/* The exchange region holds two partials and the per-element flags of one socket: three lines-aligned vectors. */
static void exchange_region(void) {
  Config c = llama8b();
  assert(tp_exchange_bytes(&c, 256) == 3u * 4096 * 256 * sizeof(float));
}

/* The work region is the activations of M rows plus a constant (attention scratch, workspace), so it grows by exactly the
 * per-row activation bytes, and the quantized layout adds the padded int8 rows. */
static void work_region(void) {
  Config c = llama8b();
  size_t per_row = (size_t)(2 * 4096 + 14336 / 2 + 4096 / 2 + 2 * 128) * sizeof(float);
  size_t w1 = tp_work_bytes(&c, 0, 0, 1), w64 = tp_work_bytes(&c, 0, 0, 64), w256 = tp_work_bytes(&c, 0, 0, 256);
  assert(w1 < w64 && w64 < w256);
  /* Activations are the only part that depends on M while the attention workspace is within its 32 MiB budget. */
  assert(w256 - w64 >= 192 * per_row);
  assert(w256 - w64 <= 192 * per_row + (64u << 20));
  size_t q = tp_work_bytes(&c, 1, 128, 64);
  size_t padded_row = 4096 + 4096 / 128 * sizeof(float) + 7168 + 7168 / 128 * sizeof(float);
  assert(q - w64 == 64 * padded_row); /* 64 rows are already whole 32-row blocks */
  assert(tp_work_bytes(&c, 1, 128, 33) - tp_work_bytes(&c, 0, 0, 33) == 64 * padded_row); /* 33 rows pad to 64 */
  /* Per-channel INT8 (gs 0): one scale per row for each of the two quantized inputs, and no division by the group size. */
  size_t channel_row = 4096 + 7168 + 2 * sizeof(float);
  assert(tp_work_bytes(&c, 1, 0, 64) - w64 == 64 * channel_row);
  assert(tp_work_bytes(&c, 1, 0, 33) - tp_work_bytes(&c, 0, 0, 33) == 64 * channel_row);
}

/* Per rank: the work region of S ranks holds the full residual rows and each rank's 1/S of the hidden, attention and
 * KV-head slices, so between two batch sizes it grows by exactly those per-row activation bytes (2 x dim + hidden/S +
 * dim/S + 2 x head_dim floats) plus, quantized, the padded int8 rows of dim and of the larger slice. tp_work_bytes is the
 * two-rank case. Between 1, 2, 4 and 8 ranks the per-row share shrinks with S while the residual part stays. */
static void work_region_per_rank(void) {
  Config c = llama8b();
  assert(tp_work_bytes_ranks(&c, 2, 0, 0, 64) == tp_work_bytes(&c, 0, 0, 64));
  assert(tp_work_bytes_ranks(&c, 2, 1, 64, 33) == tp_work_bytes(&c, 1, 64, 33));
  size_t previous = 0;
  for (int ranks = 8; ranks >= 1; ranks /= 2) {
    size_t per_row = (size_t)(2 * 4096 + 14336 / ranks + 4096 / ranks + 2 * 128) * sizeof(float);
    size_t w64 = tp_work_bytes_ranks(&c, ranks, 0, 0, 64), w256 = tp_work_bytes_ranks(&c, ranks, 0, 0, 256);
    assert(w256 - w64 >= 192 * per_row);
    assert(w256 - w64 <= 192 * per_row + (64u << 20));
    size_t slice = (size_t)14336 / (size_t)ranks; /* the FFN hidden slice is the larger one at every S */
    size_t padded_row = 4096 + 4096 / 64 * sizeof(float) + slice + slice / 64 * sizeof(float);
    assert(tp_work_bytes_ranks(&c, ranks, 1, 64, 64) - w64 == 64 * padded_row);
    assert(tp_work_bytes_ranks(&c, ranks, 1, 64, 33) - tp_work_bytes_ranks(&c, ranks, 0, 0, 33) == 64 * padded_row);
    assert(w64 > previous); /* fewer ranks hold more of every slice */
    previous = w64;
  }
}

int main(void) {
  exchange_region();
  work_region();
  work_region_per_rank();
  puts("sizing: ok");
  return 0;
}
