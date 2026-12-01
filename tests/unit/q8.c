/* Batched Q8_0 GEMM (C6). Built twice, like test-gemm and test-amx:
 *   test-q8        the portable backend everywhere; AVX-512 and AMX-INT8 on CPUs that have them.
 *   test-q8-emul   with GEMM_EMULATE_AVX512 and GEMM_EMULATE_AMX: the VNNI tile kernel and the AMX chunk kernel run on
 *                  scalar models of their instructions, so their exact loops are checked on any host.
 * Checks: the batched quantizer is bitwise the per-token one; the portable backend equals the per-row GEMV bitwise on
 * the scalar instruction set; every backend is within the Q8 budget (2e-5 sum|w x| + 1e-6) of a double reference built
 * from the dequantized operands; the AMX int32 group dots are exactly the scalar int32 dots, for gs % 64 == 0 and for
 * gs = 32 (half-shape tiles) with k % 64 == 0; other group sizes fall back.
 */
#include "kernels/gemm.h"
#include "kernels/kernels.h"
#include "kernels/testing.h"
#include "system/workers.h"
#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long rng = 88172645463325252ull;
static int failures, checks;

static unsigned long long next(void) {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}
static float uniform(void) {
  return (float)((double)(next() >> 40) / (double)(1ull << 24)) * 2.0f - 1.0f;
}
static void *zeroed(size_t count, size_t size) {
  void *p = calloc(count ? count : 1, size);
  assert(p);
  return p;
}
static void bad(const char *what, const char *detail) {
  if (failures++ < 20)
    fprintf(stderr, "%s: %s\n", what, detail);
}
static double silu(double v) {
  return v / (1.0 + exp(-v));
}
static size_t up(size_t v, size_t to) {
  return (v + to - 1) / to * to;
}

typedef struct {
  int m, n, k, gs;
  float *x;   /* m x k FP32 activations */
  int8_t *xq; /* quantized, rows padded to a multiple of 32 with garbage */
  float *xs;
  int8_t *wq, *wq3; /* n x k */
  float *ws, *ws3;  /* n x (k / gs) */
  int8_t *packed, *packed3;
  double *ref; /* per output (i, j): r, |r| sum, g, |g| sum from reference(); filled on first use */
} Case;

static void make_case(Case *c, int m, int n, int k, int gs) {
  *c = (Case){.m = m, .n = n, .k = k, .gs = gs};
  int groups = k / gs;
  c->x = zeroed((size_t)m * k, 4);
  for (size_t i = 0; i < (size_t)m * k; i++)
    c->x[i] = uniform() * (1.0f + (float)(i / k % 3));
  size_t rows = up((size_t)m, 32);
  c->xq = zeroed(rows * k, 1);
  for (size_t i = 0; i < rows * k; i++)
    c->xq[i] = (int8_t)((int)(next() % 255) - 127); /* garbage in the padding rows */
  c->xs = zeroed(rows * groups, 4);
  k_quantize_rows(c->xq, c->xs, c->x, (size_t)k, m, k, gs);
  c->wq = zeroed((size_t)n * k, 1), c->wq3 = zeroed((size_t)n * k, 1);
  c->ws = zeroed((size_t)n * groups, 4), c->ws3 = zeroed((size_t)n * groups, 4);
  for (size_t i = 0; i < (size_t)n * k; i++)
    c->wq[i] = (int8_t)((int)(next() % 255) - 127), c->wq3[i] = (int8_t)((int)(next() % 255) - 127);
  for (size_t i = 0; i < (size_t)n * groups; i++)
    c->ws[i] = (i % 7 == 3 ? 0.0f : fabsf(uniform()) * 0.02f), c->ws3[i] = fabsf(uniform()) * 0.02f;
  c->packed = zeroed(s8_vnni_bytes(n, k), 1), c->packed3 = zeroed(s8_vnni_bytes(n, k), 1);
  pack_s8_vnni(c->packed, c->wq, n, k, (size_t)k);
  pack_s8_vnni(c->packed3, c->wq3, n, k, (size_t)k);
}

static void free_case(Case *c) {
  free(c->x), free(c->xq), free(c->xs), free(c->wq), free(c->wq3), free(c->ws), free(c->ws3), free(c->packed),
      free(c->packed3), free(c->ref);
}

/* sum and magnitude of one output from the dequantized operands, in double. */
static void reference(const Case *c, int i, int j, int use3, double *sum, double *mag) {
  const int groups = c->k / c->gs;
  const int8_t *w = (use3 ? c->wq3 : c->wq) + (size_t)j * c->k;
  const float *ws = (use3 ? c->ws3 : c->ws) + (size_t)j * groups;
  *sum = *mag = 0;
  for (int l = 0; l < c->k; l++) {
    double p =
        ((double)c->xq[(size_t)i * c->k + l] * c->xs[(size_t)i * groups + l / c->gs]) * ((double)w[l] * ws[l / c->gs]);
    *sum += p, *mag += fabs(p);
  }
}

/* The double reference of every output, computed once per case: it depends only on the case's operands, so every
 * backend and kind reads the values reference() returns for them. */
static const double *case_reference(Case *c) {
  if (!c->ref) {
    c->ref = zeroed((size_t)c->m * c->n * 4, sizeof(double));
    for (int i = 0; i < c->m; i++)
      for (int j = 0; j < c->n; j++) {
        double *e = c->ref + ((size_t)i * c->n + j) * 4;
        reference(c, i, j, 0, &e[0], &e[1]);
        reference(c, i, j, 1, &e[2], &e[3]);
      }
  }
  return c->ref;
}

static const char *backend_name(Q8GemmBackend b) {
  return b == Q8_GEMM_AMX ? "amx" : b == Q8_GEMM_AVX512 ? "avx512" : "portable";
}

/* Runs one backend on all four kinds and checks against the double reference. Returns the outputs (STORE) for
 * comparisons between backends, or NULL when the backend is not compiled in. */
static float *check_backend(Case *c, Q8GemmBackend backend, int via_pick) {
  const int m = c->m, n = c->n, ldc = n + 5;
  const double *ref = case_reference(c);
  float *base = zeroed((size_t)m * ldc, 4), *out = zeroed((size_t)m * ldc, 4), *store = NULL;
  for (size_t i = 0; i < (size_t)m * ldc; i++)
    base[i] = uniform() * 3;
  const GemmKind kinds[] = {GEMM_STORE, GEMM_ADD, GEMM_SWIGLU, GEMM_PARTIAL};
  for (int t = 0; t < 4; t++) {
    memcpy(out, base, (size_t)m * ldc * 4);
    GemmQ8Segment seg = {.c = out, .ldc = ldc, .w = {c->wq, c->ws}, .w3 = {c->wq3, c->ws3}, .n = n, .kind = kinds[t]};
    if (backend == Q8_GEMM_AMX)
      seg.pw = c->packed, seg.pw3 = c->packed3;
    if (via_pick)
      k_gemm_q8(c->xq, c->xs, m, c->k, c->gs, &seg, 1);
    else if (!k_gemm_q8_backend_test(backend, c->xq, c->xs, m, c->k, c->gs, &seg, 1)) {
      free(base), free(out);
      return NULL;
    }
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < n; j++) {
        const double *e = ref + ((size_t)i * n + j) * 4;
        const double r = e[0], rm = e[1], g = e[2], gm = e[3];
        double got = out[(size_t)i * ldc + j], old = base[(size_t)i * ldc + j], want, tol;
        if (kinds[t] == GEMM_ADD)
          want = old + r, tol = 2e-5 * (rm + fabs(old)) + 1e-6;
        else if (kinds[t] == GEMM_SWIGLU)
          want = silu(r) * g, tol = 2e-5 * (rm * (fabs(g) + 1) + gm * (fabs(r) + 1)) + 1e-6;
        else
          want = r, tol = 2e-5 * rm + 1e-6;
        checks++;
        if (!(fabs(got - want) <= tol)) {
          char detail[200];
          snprintf(detail, sizeof(detail), "[%s] m=%d n=%d k=%d gs=%d kind=%d (%d,%d): got %.9g expected %.9g",
                   backend_name(backend), m, n, c->k, c->gs, kinds[t], i, j, got, want);
          bad("k_gemm_q8", detail);
        }
      }
      for (int j = n; j < ldc; j++) {
        checks++;
        if (out[(size_t)i * ldc + j] != base[(size_t)i * ldc + j])
          bad("k_gemm_q8", "wrote into the row padding");
      }
    }
    if (t == 0) {
      store = zeroed((size_t)m * ldc, 4);
      memcpy(store, out, (size_t)m * ldc * 4);
    }
  }
  free(base), free(out);
  return store;
}

/* With the scalar instruction set the portable backend is the per-row GEMV, bit for bit, for every kind. */
static void check_bitwise_with_gemv(const Case *c) {
  const int m = c->m, n = c->n, groups = c->k / c->gs;
  float *base = zeroed((size_t)m * n, 4), *got = zeroed((size_t)m * n, 4), *want = zeroed((size_t)m * n, 4);
  for (size_t i = 0; i < (size_t)m * n; i++)
    base[i] = uniform() * 3;
  const GemmKind kinds[] = {GEMM_STORE, GEMM_ADD, GEMM_SWIGLU};
  for (int t = 0; t < 3; t++) {
    memcpy(got, base, (size_t)m * n * 4), memcpy(want, base, (size_t)m * n * 4);
    GemmQ8Segment seg = {.c = got, .ldc = n, .w = {c->wq, c->ws}, .w3 = {c->wq3, c->ws3}, .n = n, .kind = kinds[t]};
    k_gemm_q8(c->xq, c->xs, m, c->k, c->gs, &seg, 1);
    for (int i = 0; i < m; i++) {
      K8Input in = {c->xq + (size_t)i * c->k, c->xs + (size_t)i * groups, NULL};
      K8Weight w = {c->wq, c->ws};
      K8Rows w1 = {.lo = w, .split = n}, w3 = {.lo = {c->wq3, c->ws3}, .split = n}; /* every row in one place */
      if (t == 0)
        k_matmul_q8(want + (size_t)i * n, &in, w, c->k, n, c->gs);
      else if (t == 1)
        k_matmul_q8_add_rows(want + (size_t)i * n, &in, w1, c->k, n, c->gs);
      else
        k_matmul_q8_swiglu_rows(want + (size_t)i * n, &in, w1, w3, c->k, n, c->gs);
    }
    checks++;
    if (memcmp(got, want, (size_t)m * n * 4))
      bad("k_gemm_q8 vs GEMV", "portable backend is not bitwise equal on the scalar instruction set");
  }
  free(base), free(got), free(want);
}

static void check_quantize(const Case *c) {
  const int groups = c->k / c->gs;
  int8_t *q = zeroed((size_t)c->m * c->k, 1);
  float *s = zeroed((size_t)c->m * groups, 4);
  for (int i = 0; i < c->m; i++)
    k_quantize(q + (size_t)i * c->k, s + (size_t)i * groups, c->x + (size_t)i * c->k, c->k, c->gs);
  checks++;
  if (memcmp(q, c->xq, (size_t)c->m * c->k) || memcmp(s, c->xs, (size_t)c->m * groups * 4))
    bad("k_quantize_rows", "not bitwise equal to the per-token quantizer");
  free(q), free(s);
}

/* The AMX int32 dots equal the scalar int32 dots exactly. */
static void check_amx_dots(const Case *c) {
  const int groups = c->k / c->gs;
  int32_t *dots = zeroed((size_t)groups * c->m * c->n, 4);
  if (!k_gemm_q8_amx_dots_test(dots, c->xq, c->m, c->k, c->gs, c->packed, c->n)) {
    free(dots);
    return;
  }
  int wrong = 0;
  for (int g = 0; g < groups; g++)
    for (int i = 0; i < c->m; i++)
      for (int j = 0; j < c->n; j++) {
        int32_t ref = 0;
        for (int l = g * c->gs; l < (g + 1) * c->gs; l++)
          ref += (int32_t)c->xq[(size_t)i * c->k + l] * (int32_t)c->wq[(size_t)j * c->k + l];
        wrong += dots[((size_t)g * c->m + i) * c->n + j] != ref;
      }
  checks++;
  if (wrong)
    bad("amx group dots", "int32 group dots are not exact");
  free(dots);
}

static int amx_usable(void) {
  return gemm_amx_unavailable() == NULL;
}

/* GemmQ8Hooks (the two-socket interleaved reduction): every block is stored exactly once, handed to turn only after it
 * was stored, each exactly once, all by the end of the product; the product stays bitwise k_gemm_q8(_tiled)'s. */
typedef struct {
  int blocks;
  _Atomic int *stored, *used;
  _Atomic int bad;
  GemmQ8Hooks hooks;
} HookLog;

static void hook_stored(void *ctx, int t0, int t1) {
  HookLog *log = ctx;
  for (int t = t0; t < t1; t++)
    if (t < 0 || t >= log->blocks || atomic_fetch_add(&log->stored[t], 1))
      log->bad = 1;
}

static int hook_turn(void *ctx, int first, int next, int done, int final) {
  HookLog *log = ctx;
  (void) final;
  if (next < first || done < next)
    log->bad = 1;
  for (int t = next; t < done; t++)
    if (t < 0 || t >= log->blocks || !atomic_load(&log->stored[t]) || atomic_fetch_add(&log->used[t], 1))
      log->bad = 1;
  return done;
}

static void check_interleaved(const Case *c, const int8_t *xq, const float *xs, const float *st, int tiled) {
  const int m = c->m, n = c->n, ldc = n + 3;
  float *want = zeroed((size_t)m * ldc, 4), *got = zeroed((size_t)m * ldc, 4);
  GemmQ8Segment seg = {
      .c = want, .ldc = ldc, .w = {c->wq, c->ws}, .pw = c->packed, .pws = st, .n = n, .kind = GEMM_PARTIAL};
  if (tiled)
    k_gemm_q8_tiled(xq, xs, m, c->k, c->gs, &seg, 1);
  else
    k_gemm_q8(xq, xs, m, c->k, c->gs, &seg, 1);
  int blocks = (n + 15) / 16 * ((m + 31) / 32); /* an upper bound for either chunk width */
  HookLog log = {.blocks = blocks,
                 .stored = zeroed((size_t)blocks, sizeof(_Atomic int)),
                 .used = zeroed((size_t)blocks, sizeof(_Atomic int))};
  log.hooks = (GemmQ8Hooks){.stored = hook_stored, .turn = hook_turn, .ctx = &log};
  seg.c = got;
  k_gemm_q8_interleaved(xq, xs, m, c->k, c->gs, &seg, tiled, &log.hooks);
  int total = (n + log.hooks.chunk_n - 1) / log.hooks.chunk_n * log.hooks.mblocks;
  for (int t = 0; t < blocks; t++)
    if (atomic_load(&log.stored[t]) != (t < total) || atomic_load(&log.used[t]) != (t < total))
      log.bad = 1;
  checks += 2;
  char detail[160];
  snprintf(detail, sizeof(detail), "m=%d n=%d k=%d gs=%d tiled=%d", m, n, c->k, c->gs, tiled);
  if (log.hooks.mblocks != (m + 31) / 32 || log.bad)
    bad("k_gemm_q8_interleaved: blocks not stored and handed exactly once", detail);
  if (memcmp(want, got, (size_t)m * ldc * 4))
    bad("k_gemm_q8_interleaved: product differs", detail);
  free(want), free(got), free((void *)log.stored), free((void *)log.used);
}

/* The tiled kernel: the tile-order quantizer writes the same int8 values and scales as k_quantize_rows, the
 * transposed scales are the scales, and the tiled kernel (LLAMA_Q8_GEMM=skewed, LLAMA_Q8_KB_ORDER=rows) equals the AMX
 * chunk kernel bit for bit, for every kind. */
static void check_tiled(const Case *c) {
  const int m = c->m, n = c->n, k = c->k, gs = c->gs, groups = k / gs, ldc = n + 3;
  const size_t rows = up((size_t)m, 32);
  int8_t *tq = zeroed(rows * k, 1);
  float *ts = zeroed(rows * groups, 4);
  for (size_t i = 0; i < rows * k; i++)
    tq[i] = (int8_t)((int)(next() % 255) - 127); /* garbage in the padding rows */
  k_quantize_rows_tiled(tq, ts, c->x, (size_t)k, m, k, gs);
  for (int r = 0; r < m; r++) {
    checks++;
    if (memcmp(ts + (size_t)r * groups, c->xs + (size_t)r * groups, (size_t)groups * 4))
      bad("k_quantize_rows_tiled", "scales differ from k_quantize_rows");
    for (int t = 0; t < k / 64; t++) {
      size_t at = ((size_t)r / 32 * 2 + (size_t)r % 32 / 16) * (size_t)(k / 64) * 1024 + (size_t)t * 1024 +
                  (size_t)(r % 16) * 64;
      checks++;
      if (memcmp(tq + at, c->xq + (size_t)r * k + (size_t)t * 64, 64))
        bad("k_quantize_rows_tiled", "int8 values are not k_quantize_rows' values in tile order");
    }
  }
  /* The fused RMSNorm + tile-order quantizer: xb equals k_rmsnorm_rows and q/s equal the tiled quantizer of xb. */
  float *norm = zeroed((size_t)k, 4), *xb = zeroed((size_t)m * k, 4), *xb_want = zeroed((size_t)m * k, 4);
  int8_t *fq = zeroed(rows * k, 1), *fq_want = zeroed(rows * k, 1);
  float *fs = zeroed(rows * groups, 4), *fs_want = zeroed(rows * groups, 4);
  for (int i = 0; i < k; i++)
    norm[i] = 0.5f + uniform();
  k_rmsnorm_rows(xb_want, c->x, norm, m, k, 1e-5f);
  k_quantize_rows_tiled(fq_want, fs_want, xb_want, (size_t)k, m, k, gs);
  k_rmsnorm_quantize_rows_tiled(fq, fs, xb, c->x, norm, m, k, 1e-5f, gs);
  checks += 3;
  if (memcmp(xb, xb_want, (size_t)m * k * 4))
    bad("k_rmsnorm_quantize_rows_tiled", "normalised rows differ from k_rmsnorm_rows");
  if (memcmp(fq, fq_want, rows * k) || memcmp(fs, fs_want, (size_t)m * groups * 4))
    bad("k_rmsnorm_quantize_rows_tiled", "int8 values or scales differ from k_quantize_rows_tiled of the norm");
  free(norm), free(xb), free(xb_want), free(fq), free(fq_want), free(fs), free(fs_want);
  float *st = zeroed(s8_scales_t_bytes(n, k, gs), 1), *st3 = zeroed(s8_scales_t_bytes(n, k, gs), 1);
  for (size_t i = 0; i < s8_scales_t_bytes(n, k, gs) / 4; i++)
    st[i] = st3[i] = NAN; /* every entry must be written, padding included */
  int tiles = (n + 15) / 16;
  pack_s8_scales_t(st, c->ws, n, groups, 0, tiles / 2); /* in two ranges, as a team splits it */
  pack_s8_scales_t(st, c->ws, n, groups, tiles / 2, tiles);
  pack_s8_scales_t(st3, c->ws3, n, groups, 0, tiles);
  for (int j = 0; j < (int)up((size_t)n, 32); j++)
    for (int g = 0; g < groups; g++) {
      float want = j < n ? c->ws[(size_t)j * groups + g] : 0.0f,
            got = st[((size_t)(j / 32) * groups + g) * 32 + j % 32];
      checks++;
      if (memcmp(&got, &want, 4))
        bad("pack_s8_scales_t", "transposed scale differs");
    }
  float *base = zeroed((size_t)m * ldc, 4), *want = zeroed((size_t)m * ldc, 4), *got = zeroed((size_t)m * ldc, 4);
  for (size_t i = 0; i < (size_t)m * ldc; i++)
    base[i] = uniform() * 3;
  const GemmKind kinds[] = {GEMM_STORE, GEMM_ADD, GEMM_SWIGLU, GEMM_PARTIAL};
  gemm_amx_enable(1);
  setenv("LLAMA_Q8_GEMM", "skewed", 1); /* the defaults, set by name */
  setenv("LLAMA_Q8_KB_ORDER", "rows", 1);
  gemm_q8_init_env();
  for (int t = 0; t < 4; t++) {
    GemmQ8Segment seg = {.ldc = ldc,
                         .w = {c->wq, c->ws},
                         .w3 = {c->wq3, c->ws3},
                         .pw = c->packed,
                         .pw3 = c->packed3,
                         .pws = st,
                         .pws3 = st3,
                         .n = n,
                         .kind = kinds[t]};
    memcpy(want, base, (size_t)m * ldc * 4);
    memcpy(got, base, (size_t)m * ldc * 4);
    seg.c = want;
    k_gemm_q8_backend_test(Q8_GEMM_AMX, c->xq, c->xs, m, k, gs, &seg, 1);
    seg.c = got;
    k_gemm_q8_tiled(tq, ts, m, k, gs, &seg, 1);
    checks++;
    if (memcmp(want, got, (size_t)m * ldc * 4)) {
      char detail[160];
      snprintf(detail, sizeof(detail), "m=%d n=%d k=%d gs=%d kind=%d: skewed/rows differs from the chunk kernel", m, n,
               k, gs, kinds[t]);
      bad("k_gemm_q8_tiled", detail);
    }
  }
  unsetenv("LLAMA_Q8_GEMM");
  unsetenv("LLAMA_Q8_KB_ORDER");
  gemm_q8_init_env();
  check_interleaved(c, tq, ts, st, 1);
  check_interleaved(c, c->xq, c->xs, NULL, 0);
  gemm_amx_enable(0);
  free(tq), free(ts), free(st), free(st3), free(base), free(want), free(got);
}

static void run_matrix(const char *label) {
  const int ms[] = {1, 2, 3, 17, 33, 40}, ns[] = {1, 5, 16, 17, 33};
  const int gss[] = {2, 4, 32, 64, 128};
  int before = failures;
  int avx_ran = 0, amx_ran = 0;
  for (size_t gi = 0; gi < sizeof(gss) / sizeof(*gss); gi++)
    for (int mult = 0; mult < 2; mult++) {
      int gs = gss[gi], k = gs * (mult ? 5 : 2);
      for (size_t i = 0; i < sizeof(ms) / sizeof(*ms); i++)
        for (size_t j = 0; j < sizeof(ns) / sizeof(*ns); j++) {
          Case c;
          make_case(&c, ms[i], ns[j], k, gs);
          check_quantize(&c);
          check_interleaved(&c, c.xq, c.xs, NULL, 0);
          float *portable = check_backend(&c, Q8_GEMM_PORTABLE, 0);
          float *avx = check_backend(&c, Q8_GEMM_AVX512, 0);
          avx_ran += avx != NULL;
          free(portable), free(avx);
          if (amx_usable()) {
            float *amx = check_backend(&c, Q8_GEMM_AMX, 0);
            amx_ran += amx != NULL;
            free(amx);
            if (gs % 64 == 0 || (gs == 32 && k % 64 == 0)) {
              check_amx_dots(&c);
              check_tiled(&c);
            }
            /* The pick: AMX when active and gs % 64 == 0 or gs = 32 (an odd number of gs = 32 groups then runs the
             * portable GEMM), the fallback otherwise, the result within budget either way. */
            gemm_amx_enable(1);
            GemmQ8Segment probe = {.n = ns[j], .pw = c.packed, .kind = GEMM_STORE};
            Q8GemmBackend picked = k_gemm_q8_pick(gs, &probe, 1);
            checks++;
            if ((gs % 64 == 0 || gs == 32) != (picked == Q8_GEMM_AMX))
              bad("k_gemm_q8_pick", "amx chosen for an unsupported group size or not chosen for a supported one");
            free(check_backend(&c, Q8_GEMM_PORTABLE, 1));
            gemm_amx_enable(0);
          }
          free_case(&c);
        }
    }
  printf("q8: %s: portable%s%s ran, %s\n", label, avx_ran ? ", avx512 tile kernel" : "", amx_ran ? ", amx-int8" : "",
         failures == before ? "all within budget" : "FAILED");
}

/* Real layers are far larger than the matrix above (K up to 14336, N up to 14336, M = 64 microbatches): sizes that cross
 * several M blocks, N chunks and many K groups, with edges that are not multiples of the tile or chunk sizes. */
static void run_large(const char *label) {
  /* m, n, k, gs, and the n that LLAMA_TEST_LARGE=1 runs instead (0: the same n). The 8B W1 shape 64 x 14336 x 4096
   * runs at n = 2080 by default: 2 row blocks by 130 channel chunks of 16 (65 of 32 on AMX), more blocks than one
   * K-blocked piece holds, two K-blocks, and a half 64-column tile at the end. */
  const int shapes[][5] = {{64, 130, 2048, 64},
                           {64, 33, 8192, 64},
                           {37, 520, 1024, 64},
                           {128, 70, 2048, 128},
                           {64, 600, 4096, 64},
                           {96, 257, 3072, 64},
                           /* K sweep up to the largest layer input of the 8B model, then M and N edges */
                           {16, 48, 128, 64},
                           {16, 48, 512, 64},
                           {16, 48, 1024, 64},
                           {16, 48, 2048, 64},
                           {16, 48, 4096, 64},
                           {16, 48, 8192, 64},
                           {16, 48, 14336, 64},
                           {64, 4096, 2048, 64},
                           {64, 2080, 4096, 64, 14336},
                           {53, 1024, 2048, 64},
                           /* gs = 32, the Q8_0 GGUF block (half-shape tiles): K-blocks of 64 groups, M and N edges */
                           {64, 130, 2048, 32},
                           {64, 33, 8192, 32},
                           {37, 520, 1024, 32},
                           {16, 48, 14336, 32},
                           /* per-channel INT8: one group over all of K (gs = K, wider than the quantizer's piece) */
                           {64, 130, 4096, 4096},
                           {40, 48, 14336, 14336},
                           {33, 70, 2048, 2048},
                           {17, 33, 128, 128},
                           {16, 48, 4096, 4096},
                           {40, 17, 3072, 3072}};
  const char *large = getenv("LLAMA_TEST_LARGE");
  const int use_large = large && !strcmp(large, "1");
  int before = failures;
  for (size_t i = 0; i < sizeof(shapes) / sizeof(*shapes); i++) {
    Case c;
    make_case(&c, shapes[i][0], use_large && shapes[i][4] ? shapes[i][4] : shapes[i][1], shapes[i][2], shapes[i][3]);
    check_quantize(&c);
    check_interleaved(&c, c.xq, c.xs, NULL, 0);
    free(check_backend(&c, Q8_GEMM_PORTABLE, 0));
    free(check_backend(&c, Q8_GEMM_AVX512, 0));
    if (amx_usable()) {
      free(check_backend(&c, Q8_GEMM_AMX, 0));
      check_amx_dots(&c);
      check_tiled(&c);
    }
    free_case(&c);
  }
  printf("q8: %s: real-size shapes: %s\n", label, failures == before ? "all within budget" : "FAILED");
}

/* ---- LLAMA_Q8_ACC and LLAMA_Q8_PIECE: data movement only ------------------------------------------------------------
 * fresh drops the accumulator memset (group 0 adds to a +0 register) and keeps one accumulator per block unless the job
 * has a SwiGLU segment; fit cuts each worker range into pieces sized to an L2 budget. Neither may change a bit. */

/* The knobs from the environment: valid values are taken and reported, unset means the defaults. */
static void check_blocking_env(void) {
  setenv("LLAMA_Q8_ACC", "fresh", 1);
  setenv("LLAMA_Q8_PIECE", "fit", 1);
  setenv("LLAMA_Q8_L2_KIB", "768", 1);
  gemm_q8_init_env();
  checks++;
  if (strcmp(k_gemm_q8_acc_name(), "fresh") || strcmp(k_gemm_q8_piece_name(), "fit") || k_gemm_q8_l2_kib() != 768)
    bad("gemm_q8_init_env", "LLAMA_Q8_ACC=fresh LLAMA_Q8_PIECE=fit LLAMA_Q8_L2_KIB=768 not taken");
  setenv("LLAMA_Q8_ACC", "zeroed", 1);
  setenv("LLAMA_Q8_PIECE", "64", 1);
  unsetenv("LLAMA_Q8_L2_KIB");
  gemm_q8_init_env();
  checks++;
  if (strcmp(k_gemm_q8_acc_name(), "zeroed") || strcmp(k_gemm_q8_piece_name(), "64") || k_gemm_q8_l2_kib() != 1280)
    bad("gemm_q8_init_env", "the defaults zeroed, 64 and 1280 not restored");
  unsetenv("LLAMA_Q8_ACC");
  unsetenv("LLAMA_Q8_PIECE");
  gemm_q8_init_env();
}

/* The pieces of the K-blocked driver: a partition of every worker range into ascending pieces of at most cap blocks;
 * the 64 cut (and any job with interleaved work) is today's; fit takes the fewest pieces that fit the cap, and on the
 * 8B shapes of the design (m = 1024, K-blocks of 2048 bytes, 56 workers) gives the modelled caps and cuts. */
static void check_pieces(void) {
  static int ends[65536];
  int cap;
  const int ms[] = {1, 33, 256, 1024, 1100, 4096}, chunks[] = {1, 3, 7, 192, 448}, workers[] = {1, 3, 7, 56};
  const int kibs[] = {64, 448, 1280, 4096, 65536};
  int before = failures;
  for (int fresh = 0; fresh < 2; fresh++)
    for (int fit = 0; fit < 2; fit++)
      for (size_t b = 0; b < sizeof(kibs) / sizeof(*kibs); b++) {
        k_gemm_q8_blocking_test(fresh, fit, kibs[b]);
        for (size_t mi = 0; mi < sizeof(ms) / sizeof(*ms); mi++)
          for (size_t ci = 0; ci < sizeof(chunks) / sizeof(*chunks); ci++)
            for (size_t wi = 0; wi < sizeof(workers) / sizeof(*workers); wi++)
              for (int swiglu = 0; swiglu < 2; swiglu++)
                for (int hooks = 0; hooks < 2; hooks++) {
                  const int mblocks = (ms[mi] + 31) / 32, total = chunks[ci] * mblocks;
                  for (int w = 0; w < workers[wi]; w++) {
                    const int first = (int)((long long)total * w / workers[wi]);
                    const int last = (int)((long long)total * (w + 1) / workers[wi]);
                    if (last <= first)
                      continue;
                    const int count =
                        k_gemm_q8_pieces_test(ends, 65536, &cap, ms[mi], 2048, swiglu, hooks, first, last);
                    char detail[200];
                    snprintf(
                        detail, sizeof(detail),
                        "fresh=%d fit=%d kib=%d m=%d chunks=%d swiglu=%d hooks=%d range [%d, %d): %d pieces, cap %d",
                        fresh, fit, kibs[b], ms[mi], chunks[ci], swiglu, hooks, first, last, count, cap);
                    checks++;
                    if (count < 1 || ends[count - 1] != last || cap < 1 || cap > 512) {
                      bad("K-blocked pieces: not a partition of the range", detail);
                      continue;
                    }
                    int ok = 1;
                    for (int i = 0, p0 = first; i < count; p0 = ends[i++])
                      ok &= ends[i] > p0 && ends[i] - p0 <= cap;
                    if (!fit || hooks) {
                      ok &= cap == 64 && count == (last - first + 63) / 64;
                      for (int i = 0; i < count; i++)
                        ok &= ends[i] == (last - first > 64 * (i + 1) ? first + 64 * (i + 1) : last);
                    } else
                      ok &= count <= (last - first + cap - 1) / cap;
                    checks++;
                    if (!ok)
                      bad("K-blocked pieces: wrong cut", detail);
                  }
                }
      }
  /* The design's 8B numbers at the default budget. */
  const struct {
    int fresh, m, swiglu, cap;
  } caps[] = {{1, 1024, 0, 181}, {1, 1024, 1, 80}, {0, 1024, 0, 108},
              {0, 1024, 1, 80},  {1, 256, 0, 90},  {1, 256, 1, 40}};
  for (size_t i = 0; i < sizeof(caps) / sizeof(*caps); i++) {
    k_gemm_q8_blocking_test(caps[i].fresh, 1, 1280);
    k_gemm_q8_pieces_test(ends, 65536, &cap, caps[i].m, 2048, caps[i].swiglu, 0, 0, 1);
    checks++;
    if (cap != caps[i].cap)
      bad("K-blocked pieces", "the fit cap differs from the design's live-set model");
  }
  /* 1S, 56 workers, m = 1024 (32 row blocks): W1W3 (448 chunks) keeps 4 chunk-aligned pieces of 64, QKV (192 chunks),
   * Wo and W2 (128 chunks) run one piece per worker. */
  k_gemm_q8_blocking_test(1, 1, 1280);
  for (int w = 0; w < 56; w++) {
    int count = k_gemm_q8_pieces_test(ends, 65536, &cap, 1024, 2048, 1, 0, 256 * w, 256 * w + 256);
    checks++;
    if (count != 4 || ends[0] != 256 * w + 64 || ends[1] != 256 * w + 128 || ends[2] != 256 * w + 192)
      bad("K-blocked pieces", "8B W1W3: not four chunk-aligned pieces of 64 blocks per worker");
    for (int shape = 0; shape < 2; shape++) {
      const int total = shape ? 6144 : 4096, first = total * w / 56, last = total * (w + 1) / 56;
      checks++;
      if (k_gemm_q8_pieces_test(ends, 65536, &cap, 1024, 2048, 0, 0, first, last) != 1)
        bad("K-blocked pieces", "8B QKV/Wo/W2: not one piece per worker");
    }
  }
  /* A range of 10 chunks of 8 row blocks under a cap of 26 blocks (m = 256, 512 KiB): 4 pieces, every cut on a chunk
   * boundary. */
  k_gemm_q8_blocking_test(1, 1, 512);
  int count = k_gemm_q8_pieces_test(ends, 65536, &cap, 256, 2048, 0, 0, 0, 80);
  checks++;
  if (cap != 26 || count != 4 || ends[0] % 8 || ends[1] % 8 || ends[2] % 8)
    bad("K-blocked pieces", "fit cuts are not on chunk boundaries where the cap allows it");
  k_gemm_q8_blocking_test(0, 0, 1280);
  printf("q8: K-blocked piece cuts (64 and fit, every budget and range): %s\n", failures == before ? "ok" : "FAILED");
}

static const struct {
  int fresh, fit, kib;
  const char *what;
} blocking_modes[] = {
    {0, 0, 1280, "zeroed/64, the defaults: the reference of the others"},
    {1, 0, 1280, "fresh/64"},
    {0, 1, 1280, "zeroed/fit 1280 KiB"},
    {1, 1, 1280, "fresh/fit 1280 KiB"},
    {1, 1, 64, "fresh/fit 64 KiB: one-block pieces"},
    {0, 1, 448, "zeroed/fit 448 KiB: pieces of up to 3 chunks at m <= 32, within one chunk at m = 1100"},
};

/* The jobs of the blocking check: one segment of 48 channels (a 32-wide and a 16-wide chunk) of every kind, and a
 * QKV-like job of three segments (80, 24 and 40 channels: STORE, ADD, SWIGLU) whose pieces cross segment bases. All
 * segments use the leading channels of the case's weights. */
static int blocking_job(const Case *c, int job, const float *st, const float *st3, float *out, int ldc,
                        GemmQ8Segment *segs) {
  const GemmKind kinds[] = {GEMM_STORE, GEMM_ADD, GEMM_PARTIAL, GEMM_SWIGLU};
  const GemmQ8Segment proto = {.ldc = ldc,
                               .w = {c->wq, c->ws},
                               .w3 = {c->wq3, c->ws3},
                               .pw = c->packed,
                               .pw3 = c->packed3,
                               .pws = st,
                               .pws3 = st3};
  if (job < 4) {
    segs[0] = proto, segs[0].c = out, segs[0].n = 48, segs[0].kind = kinds[job];
    return 1;
  }
  const int widths[3] = {80, 24, 40};
  const GemmKind mixed[3] = {GEMM_STORE, GEMM_ADD, GEMM_SWIGLU};
  for (int s = 0, at = 0; s < 3; at += widths[s++])
    segs[s] = proto, segs[s].c = out + at, segs[s].n = widths[s], segs[s].kind = mixed[s];
  return 3;
}

/* One shape: every mode of blocking_modes gives bitwise the defaults' output for every job, the STORE job equals the
 * AMX chunk kernel (the oracle of check_tiled), and the interleaved product keeps its hooks' contract. Every fifth row
 * is all-zero activations with negative or -0 scales, and some weight scales are negative or -0, so many products are
 * signed zeros: the fresh first group must still give +0 where the memset form does (fma(-0, w, +0) = +0, while a
 * plain multiply would leave -0, which survives to the output in channels 0-7, where every product of a zero row is -0
 * because their weight scales are all positive). */
static void check_blocking_shape(int m, int k, int gs, int interleaved) {
  const int n = 80, groups = k / gs, ldc = 80 + 24 + 40 + 3;
  Case c;
  make_case(&c, m, n, k, gs);
  for (int r = 0; r < m; r += 5) {
    memset(c.xq + (size_t)r * k, 0, (size_t)k);
    for (int g = 0; g < groups; g++)
      c.xs[(size_t)r * groups + g] = g % 2 ? -0.0f : -1.5f;
  }
  for (size_t i = 8 * (size_t)groups; i < (size_t)n * groups; i++) { /* channels 0-7 keep positive scales */
    if (i % 3 == 1)
      c.ws[i] = -c.ws[i], c.ws3[i] = -c.ws3[i];
    if (i % 11 == 5)
      c.ws[i] = c.ws3[i] = -0.0f;
  }
  for (size_t i = 0; i < 8 * (size_t)groups; i++)
    c.ws[i] = 0.0078125f + c.ws[i]; /* every product of a zero row there is -0: a multiply would keep -0 to the end */
  const size_t rows = up((size_t)m, 32);
  int8_t *tq = zeroed(rows * k, 1);
  for (size_t r = 0; r < rows; r++) /* tile order, padding rows included */
    for (int t = 0; t < k / 64; t++)
      memcpy(tq + ((r / 32 * 2 + r % 32 / 16) * (size_t)(k / 64) + (size_t)t) * 1024 + r % 16 * 64,
             c.xq + r * (size_t)k + (size_t)t * 64, 64);
  float *st = zeroed(s8_scales_t_bytes(n, k, gs), 1), *st3 = zeroed(s8_scales_t_bytes(n, k, gs), 1);
  pack_s8_scales_t(st, c.ws, n, groups, 0, (n + 15) / 16);
  pack_s8_scales_t(st3, c.ws3, n, groups, 0, (n + 15) / 16);
  float *base = zeroed((size_t)m * ldc, 4), *want = zeroed((size_t)m * ldc, 4), *got = zeroed((size_t)m * ldc, 4);
  for (size_t i = 0; i < (size_t)m * ldc; i++)
    base[i] = uniform() * 3;
  GemmQ8Segment segs[3];
  for (int job = 0; job < 5; job++) {
    for (size_t mode = 0; mode < sizeof(blocking_modes) / sizeof(*blocking_modes); mode++) {
      k_gemm_q8_blocking_test(blocking_modes[mode].fresh, blocking_modes[mode].fit, blocking_modes[mode].kib);
      float *out = mode ? got : want;
      memcpy(out, base, (size_t)m * ldc * 4);
      int count = blocking_job(&c, job, st, st3, out, ldc, segs);
      k_gemm_q8_tiled(tq, c.xs, m, k, gs, segs, count);
      char detail[200];
      snprintf(detail, sizeof(detail), "m=%d k=%d gs=%d job=%d, %s", m, k, gs, job, blocking_modes[mode].what);
      checks++;
      if (mode && memcmp(want, got, (size_t)m * ldc * 4))
        bad("k_gemm_q8_tiled: LLAMA_Q8_ACC/LLAMA_Q8_PIECE changed the output", detail);
      if (job == 0 || job == 2) /* STORE and PARTIAL: the zero rows sum to +0, as in the chunk kernel */
        for (int r = 0; r < m; r += 5)
          for (int j = 0; j < 48; j++) {
            checks++;
            if (signbit(out[(size_t)r * ldc + j]) || out[(size_t)r * ldc + j] != 0.0f)
              bad("k_gemm_q8_tiled: a zero row's output is not +0", detail);
          }
      if (interleaved && job == 2) {
        Case narrow = c;
        narrow.n = 48;
        check_interleaved(&narrow, tq, c.xs, st, 1);
      }
    }
    if (job == 0) { /* the oracle: the AMX chunk kernel on row-major activations */
      k_gemm_q8_blocking_test(0, 0, 1280);
      memcpy(got, base, (size_t)m * ldc * 4);
      blocking_job(&c, job, st, st3, got, ldc, segs);
      k_gemm_q8_backend_test(Q8_GEMM_AMX, c.xq, c.xs, m, k, gs, segs, 1);
      checks++;
      if (memcmp(want, got, (size_t)m * ldc * 4))
        bad("k_gemm_q8_tiled: differs from the AMX chunk kernel", "signed-zero case");
    }
  }
  k_gemm_q8_blocking_test(0, 0, 1280);
  free(tq), free(st), free(st3), free(base), free(want), free(got);
  free_case(&c);
}

/* Every m and K on a team; one thread (a single range over the whole product) takes the m that end mid-block. */
static void run_blocking(const char *label, int team) {
  const int ms[] = {1, 31, 32, 33, 256, 1024, 1100}, ks[] = {2048, 4096, 14336};
  int before = failures;
  gemm_amx_enable(1);
  for (size_t i = 0; i < sizeof(ms) / sizeof(*ms); i++)
    for (size_t j = 0; j < sizeof(ks) / sizeof(*ks) && (team || ms[i] % 32); j++)
      check_blocking_shape(ms[i], ks[j], 64, ms[i] == 33 || ms[i] == 256);
  /* The other group sizes: gs = 32 (twice the groups per K-block) and per-channel (gs = k: one group, one pass, the
   * one-group path), at a few shapes around the row block and K-block edges. */
  const int ms2[] = {1, 15, 16, 17, 33, 100}, ks2[] = {64, 128, 2048, 2112, 4096};
  for (size_t i = 0; i < sizeof(ms2) / sizeof(*ms2); i++)
    for (size_t j = 0; j < sizeof(ks2) / sizeof(*ks2); j++) {
      if (!team && ms2[i] % 32 == 0)
        continue;
      check_blocking_shape(ms2[i], ks2[j], 32, 0);
      check_blocking_shape(ms2[i], ks2[j], ks2[j], 0);
    }
  gemm_amx_enable(0);
  printf("q8: %s: LLAMA_Q8_ACC=zeroed|fresh x LLAMA_Q8_PIECE=64|fit, gs 32/64/k: %s\n", label,
         failures == before ? "bitwise equal" : "FAILED");
}

int main(void) {
  /* LLAMA_SWIGLU_EXP=libm (the way back from the vector default) keeps the epilogue bitwise the GEMV's silu_gate. */
  setenv("LLAMA_SWIGLU_EXP", "libm", 1);
  gemm_swiglu_init_env();
  /* Scalar instruction set: portable batched Q8 == per-row GEMV, bit for bit. */
  kernels_select(KERNELS_SCALAR);
  {
    const int shapes[][4] = {{5, 7, 16, 4}, {33, 20, 128, 64}, {1, 9, 32, 2}, {40, 33, 192, 64}};
    for (size_t i = 0; i < sizeof(shapes) / sizeof(*shapes); i++) {
      Case c;
      make_case(&c, shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3]);
      check_bitwise_with_gemv(&c);
      free_case(&c);
    }
    printf("q8: portable batched GEMM equals the per-row GEMV bitwise on the scalar instruction set: %s\n",
           failures ? "FAILED" : "ok");
  }
  run_matrix("single thread");
  run_large("single thread");
  check_blocking_env();
  check_pieces();
  if (amx_usable())
    run_blocking("single thread", 0);
  /* The default LLAMA_SWIGLU_EXP=vector: the AVX-512 exponential in the SwiGLU epilogue, within the same budget. */
  unsetenv("LLAMA_SWIGLU_EXP");
  gemm_swiglu_init_env();
  run_matrix("vector exp");
  int team_sizes[8] = {3, 7};
  size_t team_count = 2;
  const char *override = getenv("LLAMA_TEST_TEAMS"); /* e.g. "28,56" for full-socket teams on the cluster */
  if (override && *override) {
    team_count = 0;
    for (const char *q = override; *q && team_count < 8;) {
      team_sizes[team_count++] = atoi(q);
      while (*q && *q != ',')
        q++;
      q += *q == ',';
    }
  }
  for (size_t t = 0; t < team_count; t++) {
    PoolConfig config = {.teams = 1, .threads = {team_sizes[t], 0}, .cpus = {NULL, NULL}};
    pool_start(&config);
    kernels_set_team(pool_team(0));
    char label[32];
    snprintf(label, sizeof(label), "teams:%d", team_sizes[t]);
    run_matrix(label);
    run_large(label);
    if (amx_usable())
      run_blocking(label, 1);
    kernels_set_team(NULL);
    pool_stop();
  }
  if (!amx_usable())
    printf("amx unavailable: %s; the AMX-INT8 kernel was not run\n", gemm_amx_unavailable());
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
  gemm_amx_thread_release();
  printf("q8: %d checks, %d failures\n", checks, failures);
  return failures != 0;
}
