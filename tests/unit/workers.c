/* Worker-team tests.
 *   test-workers                       lifecycle, coverage and barrier tests (barrier rounds from argv[1])
 *   test-workers barrier ROUNDS [N]    barrier stress with random delays on a team of N (default 5)
 *   test-workers fail-worker           a worker calls fail(): the process must exit, not hang
 *   test-workers fail-leader           the leader calls fail() with idle workers
 *   test-workers affinity [N]          pin N workers to allowed CPUs (Linux) and print the read-back as JSON
 *   test-workers bench-barrier [ROUNDS] per-barrier cost for team sizes 2..N (measurement, not a test)
 *   test-workers exchange GENS [T0 T1 E]   cross-socket reduction stress, bitwise against a serial reference
 *   test-workers exchange GENS T0,T1,... [E [GROUP]]   the same on one rank per listed team (a comma selects this form;
 *                                      "3," is one team) in groups of GROUP ranks, in all four forms (the three flat
 *                                      ones and two-level), mixed magnitudes
 *   test-workers bench-exchange [GENS] [T] one reduction's latency (median, p99) for decode and prefill sizes
 *   test-workers exchange-fail-worker      a socket-1 worker calls fail() mid-generation: exit, not hang
 *   test-workers exchange-fail-leader      the socket-0 coordinator calls fail() while socket 1 waits for it
 *   test-workers exchange-fail-two-level   a rank-1 worker fails mid two-level reduction, 4 ranks in groups of 2 */
#include "system/workers.h"
#include "core/runtime.h"
#include "system/numa.h"
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
  atomic_int visits[64];
  int workers_seen;
} VisitJob;

static void visit(const void *p, int worker, int workers) {
  VisitJob *job = (VisitJob *)p;
  assert(worker >= 0 && worker < workers && workers <= 64);
  atomic_fetch_add(&job->visits[worker], 1);
  if (worker == 0)
    job->workers_seen = workers;
}

static void unit_lifecycle(void) {
  assert(!pool_team(0));
  PoolConfig config = {.teams = 1, .threads = {4, 0}, .cpus = {NULL, NULL}};
  pool_start(&config);
  Team *team = pool_team(0);
  assert(team && team_size(team) == 4 && team_index(team) == 0 && !pool_team(1) && !pool_team(-1));
  assert(!team_affinity_verified(team));
  static VisitJob job;
  for (int run = 0; run < 2000; run++)
    team_run(team, visit, &job);
  for (int w = 0; w < 4; w++)
    assert(atomic_load(&job.visits[w]) == 2000); /* every member ran every job exactly once */
  assert(job.workers_seen == 4);
  pool_stop();
  pool_stop(); /* idempotent */
  assert(!pool_team(0));
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);

  /* Two teams are independent, and a team of one runs inline. */
  PoolConfig two = {.teams = 2, .threads = {3, 1}, .cpus = {NULL, NULL}};
  pool_start(&two);
  memset(&job, 0, sizeof(job));
  team_run(pool_team(1), visit, &job);
  assert(atomic_load(&job.visits[0]) == 1 && job.workers_seen == 1);
  team_run(pool_team(0), visit, &job);
  assert(job.workers_seen == 3 && team_index(pool_team(1)) == 1);
  team_barrier(pool_team(1)); /* single member: a no-op */
  pool_stop();
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);

  /* As many teams as a pool holds, each with its own size and summary. */
  PoolConfig many = {.teams = POOL_TEAMS_MAX};
  for (int t = 0; t < POOL_TEAMS_MAX; t++)
    many.threads[t] = 1 + t % 3;
  pool_start(&many);
  assert(pool_summary_count() == POOL_TEAMS_MAX && !pool_team(POOL_TEAMS_MAX));
  for (int t = 0; t < POOL_TEAMS_MAX; t++) {
    Team *team = pool_team(t);
    assert(team && team_index(team) == t && team_size(team) == 1 + t % 3);
    assert(pool_summary(t)->index == t && pool_summary(t)->threads == 1 + t % 3 && !pool_summary(t)->pinned);
    memset(&job, 0, sizeof(job));
    team_run(team, visit, &job);
    assert(job.workers_seen == team_size(team));
    for (int w = 0; w < team_size(team); w++)
      assert(atomic_load(&job.visits[w]) == 1);
  }
  pool_stop();
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
}

static unsigned char coverage[1000003];
static void mark(const void *job, int r0, int r1) {
  (void)job;
  assert(r0 >= 0 && r1 > r0);
  for (int r = r0; r < r1; r++)
    coverage[r]++;
}

static void unit_rows(void) {
  const int rows[] = {0, 1, 2, 5, 100, 1000003};
  for (int threads = 1; threads <= 7; threads += threads < 3 ? 1 : 2) {
    PoolConfig config = {.teams = 1, .threads = {threads, 0}, .cpus = {NULL, NULL}};
    pool_start(&config);
    for (size_t i = 0; i < sizeof(rows) / sizeof(*rows); i++) {
      memset(coverage, 0, sizeof(coverage));
      team_parallel_rows(pool_team(0), rows[i], mark, NULL);
      for (int r = 0; r < rows[i]; r++)
        assert(coverage[r] == 1); /* contiguous ranges that tile [0, rows) exactly */
      for (int r = rows[i]; r < rows[i] + 8 && r < 1000003; r++)
        assert(coverage[r] == 0);
    }
    pool_stop();
  }
}

typedef struct {
  int rounds;
  unsigned seed;
  _Atomic int slot[64];
  atomic_int errors;
  Team *team;
} BarrierJob;

static void delay(unsigned *state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  unsigned spins = *state % 97;
  if (spins < 3)
    sched_yield();
  else if (spins < 20)
    for (volatile unsigned i = 0; i < spins * 8; i++) {
    }
}

static void barrier_fn(const void *p, int worker, int workers) {
  BarrierJob *job = (BarrierJob *)p;
  unsigned state = job->seed + 2654435761u * (unsigned)(worker + 1);
  for (int round = 1; round <= job->rounds; round++) {
    delay(&state);
    atomic_store_explicit(&job->slot[worker], round, memory_order_relaxed);
    team_barrier(job->team);
    for (int w = 0; w < workers; w++)
      if (atomic_load_explicit(&job->slot[w], memory_order_relaxed) != round)
        atomic_fetch_add(&job->errors, 1);
    team_barrier(job->team); /* nobody writes round + 1 before everybody has read round */
  }
}

static void barrier_stress(int rounds, int threads) {
  PoolConfig config = {.teams = 1, .threads = {threads, 0}, .cpus = {NULL, NULL}};
  pool_start(&config);
  static BarrierJob job;
  job = (BarrierJob){.rounds = rounds, .seed = 12345, .team = pool_team(0)};
  team_run(pool_team(0), barrier_fn, &job);
  assert(atomic_load(&job.errors) == 0);
  pool_stop();
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
}

static void fail_fn(const void *job, int worker, int workers) {
  (void)job;
  (void)workers;
  if (worker == 1)
    fail("injected failure in worker %d", worker);
  for (;;)
    sched_yield(); /* the others never finish: only the failing thread can end the process */
}

static void affinity(int threads) {
  int cpus[1024];
  int allowed = numa_affinity_cpus(cpus, 1024);
  if (allowed < 1) {
    printf("{\"supported\": false}\n");
    return;
  }
  if (threads > allowed)
    threads = allowed;
  PoolConfig config = {.teams = 1, .threads = {threads, 0}, .cpus = {cpus, NULL}};
  pool_start(&config);
  Team *team = pool_team(0);
  printf("{\"supported\": true, \"verified\": %d, \"workers\": [", team_affinity_verified(team));
  for (int w = 0; w < threads; w++)
    printf("%s{\"assigned\": %d, \"observed\": %d}", w ? ", " : "", cpus[w], team_worker_cpu(team, w));
  printf("]}\n");
  pool_stop();
}

typedef struct {
  int rounds;
  Team *team;
} BenchJob;
static void bench_fn(const void *p, int worker, int workers) {
  (void)worker;
  (void)workers;
  const BenchJob *job = p;
  for (int i = 0; i < job->rounds; i++)
    team_barrier(job->team);
}

static void bench_barrier(int rounds, int max_threads) {
  for (int threads = 2;; threads *= 2) {
    if (threads > max_threads)
      threads = max_threads;
    PoolConfig config = {.teams = 1, .threads = {threads, 0}, .cpus = {NULL, NULL}};
    pool_start(&config);
    BenchJob job = {rounds, pool_team(0)};
    team_run(pool_team(0), bench_fn, &job); /* warm up */
    double start = monotonic_seconds();
    team_run(pool_team(0), bench_fn, &job);
    double seconds = monotonic_seconds() - start;
    printf("{\"threads\": %d, \"rounds\": %d, \"ns_per_barrier\": %.1f}\n", threads, rounds, seconds / rounds * 1e9);
    pool_stop();
    if (threads == max_threads)
      break;
  }
}

/* ---- Reduction across ranks (B4) --------------------------------------------------------------------------------
 * One coordinator thread per rank (the main thread for rank 0, a pthread for each other rank) drives its team through
 * G generations. Every generation's partials are a function of (seed, g, rank, i), so a buffer overwritten before every
 * other rank consumed it, or read before it was ready, changes some residual bit. The fail() messages say "socket":
 * with two ranks a rank is a socket, and test_numa.py matches those words. */
static unsigned hash32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
static float partial_value(unsigned seed, unsigned g, int socket, int i) {
  unsigned h = hash32(seed ^ hash32(g * 0x9E3779B1U + (unsigned)socket * 0x85EBCA6BU + (unsigned)i * 0xC2B2AE35U));
  return (float)(int)h * (1.0f / 2147483648.0f);
}
/* With `mixed`, each value is scaled by 1e8, 1 or 1e-3, so a sum of several partials depends on the operand order. */
static float rank_value(unsigned seed, int mixed, unsigned g, int rank, int i) {
  static const float scale[3] = {1e8f, 1.0f, 1e-3f};
  float v = partial_value(seed, g, rank, i);
  return mixed ? v * scale[hash32(seed + g * 0x27D4EB2FU + (unsigned)rank * 0x165667B1U + (unsigned)i) % 3] : v;
}

/* The order the exchange promises (workers.h): left to right within each group of `group` consecutive ranks, then left
 * to right over the group sums. */
static float fixed_order_total(const float *v, int ranks, int group) {
  float total = 0.0f;
  for (int k = 0; k < ranks; k += group) {
    float s = v[k];
    for (int r = k + 1; r < k + group; r++)
      s += v[r];
    total = k ? total + s : s;
  }
  return total;
}

enum { FORM_BARRIER, FORM_FLAGS, FORM_BLOCKS, FORM_TWO_LEVEL, FORM_TWO_LEVEL_FLAGS };

typedef struct {
  Exchange *exchange;
  int socket, elements, generations; /* socket: the rank */
  unsigned seed;
  unsigned delay_permille, delay_us; /* chance per protocol step and longest sleep */
  int fail_at, fail_worker;          /* generation at which to call fail(); fail_worker -1 = the coordinator */
  /* FORM_FLAGS: rows produced in interleaved chunks, no team barrier. FORM_BLOCKS: blocks stored in interleaved order,
   * each member adding its own stored blocks once every other rank stored them (exchange_add_span). FORM_TWO_LEVEL:
   * the barrier form's partial, reduced by exchange_reduce_two_level. FORM_TWO_LEVEL_FLAGS: FORM_FLAGS's rows, reduced
   * by exchange_reduce_two_level_flags and closed by exchange_reduce_two_level_finish. */
  int form;
  int mixed; /* see rank_value */
  /* D1: a schedule of reductions on one exchange. Generation g (from 1) reduces schedule[(g - 1) % schedule_len]
   * elements, in the form forms[...]: decode-sized flag reductions between batch-sized barrier ones. */
  const int *schedule;
  const char *forms;
  int schedule_len;
  float *residual;
} Side;

static int gen_elements(const Side *side, unsigned g) {
  return side->schedule ? side->schedule[(g - 1) % (unsigned)side->schedule_len] : side->elements;
}

static int gen_form(const Side *side, unsigned g) {
  return side->schedule ? side->forms[(g - 1) % (unsigned)side->schedule_len] : side->form;
}

typedef struct {
  Side *side;
  unsigned generation;
  float *partial;
} GenJob;

static void inject(unsigned *state, const Side *side) {
  *state = hash32(*state + 0x6D2B79F5U);
  if (*state % 1000 < side->delay_permille)
    usleep(*state / 1000 % (side->delay_us + 1));
  else if (*state % 11 == 0)
    sched_yield();
}

/* Writes elements [i0, i1) of the rank's partial g. The unmixed loop stays apart so it vectorizes as it did before the
 * mixed values existed: bench-exchange times it with the reduction. */
static void fill_partial(const Side *side, unsigned g, float *partial, int i0, int i1) {
  if (!side->mixed)
    for (int i = i0; i < i1; i++)
      partial[i] = partial_value(side->seed, g, side->socket, i);
  else
    for (int i = i0; i < i1; i++)
      partial[i] = rank_value(side->seed, 1, g, side->socket, i);
}

enum { BLOCK = 7 };

/* The first block from b on that `worker` stores in generation g (blocks are dealt differently per rank and
 * generation), or `blocks`. */
static int own_block(int b, int blocks, unsigned g, int rank, int worker, int workers) {
  while (b < blocks && (b + (int)g + rank) % workers != worker)
    b++;
  return b;
}

/* Block b of the block form: every rank's values must be visible (the flags' acquire), then the add, split in two spans
 * at a point that moves with b and g. */
static void add_block(const Side *side, unsigned g, const float *const *p, int b, int elements) {
  int ranks = exchange_ranks(side->exchange), at = b * BLOCK, n = elements - at < BLOCK ? elements - at : BLOCK;
  for (int r = 0; r < ranks; r++)
    for (int i = at; i < at + n; i++) {
      float want = rank_value(side->seed, side->mixed, g, r, i);
      if (memcmp(&p[r][i], &want, sizeof(float))) {
        fprintf(stderr, "rank %d reads element %d of rank %d's partial %u before it is stored\n", side->socket, i, r,
                g);
        abort();
      }
    }
  int cut = (b * 3 + (int)g) % (n + 1);
  exchange_add_span(side->exchange, side->socket, side->residual, (size_t)at, cut);
  exchange_add_span(side->exchange, side->socket, side->residual, (size_t)(at + cut), n - cut);
}

static void blocks_fn(const GenJob *job, int worker, int workers, unsigned *state) {
  Side *side = job->side;
  const unsigned g = job->generation;
  const int elements = gen_elements(side, g), blocks = (elements + BLOCK - 1) / BLOCK, rank = side->socket;
  const float *p[POOL_TEAMS_MAX];
  exchange_buffers_all(side->exchange, rank, p);
  assert(p[rank] == job->partial);
  if (exchange_ranks(side->exchange) == 2) {
    const float *p0, *p1;
    exchange_buffers(side->exchange, rank, &p0, &p1);
    assert(p0 == p[0] && p1 == p[1]);
  }
  int next = own_block(0, blocks, g, rank, worker, workers);
  for (int b = next; b < blocks; b = own_block(b + 1, blocks, g, rank, worker, workers)) {
    int at = b * BLOCK, end = at + BLOCK < elements ? at + BLOCK : elements;
    fill_partial(side, g, job->partial, at, end);
    inject(state, side);
    exchange_blocks_done(side->exchange, rank, b, b + 1);
    /* Between stores, up to two of this member's stored blocks that every other rank has stored too. */
    for (int k = 0; k < 2 && next <= b && exchange_block_ready(side->exchange, rank, next); k++) {
      add_block(side, g, p, next, elements);
      next = own_block(next + 1, blocks, g, rank, worker, workers);
    }
  }
  for (; next < blocks; next = own_block(next + 1, blocks, g, rank, worker, workers)) {
    if (!exchange_block_wait(side->exchange, rank, next))
      return; /* aborted */
    add_block(side, g, p, next, elements);
  }
}

static void generation_fn(const void *p, int worker, int workers) {
  const GenJob *job = p;
  Side *side = job->side;
  unsigned state = side->seed + 0x9E3779B9U * (unsigned)(worker + 1) + job->generation * 7919U;
  const int elements = gen_elements(side, job->generation), form = gen_form(side, job->generation);
  int i0 = (int)((long long)elements * worker / workers), i1 = (int)((long long)elements * (worker + 1) / workers);
  inject(&state, side);
  if ((int)job->generation == side->fail_at && worker == side->fail_worker)
    fail("injected failure in exchange worker %d of socket %d", worker, side->socket);
  if (form == FORM_BLOCKS) {
    blocks_fn(job, worker, workers, &state);
    inject(&state, side);
    return;
  }
  if (form == FORM_FLAGS || form == FORM_TWO_LEVEL_FLAGS) {
    /* Rows in chunks of 5, dealt to the members differently on each rank and generation, as claiming would. */
    const int chunk = 5, chunks = (elements + chunk - 1) / chunk;
    for (int c = 0; c < chunks; c++) {
      if ((c + (int)job->generation + side->socket) % workers != worker)
        continue;
      int r0 = c * chunk, r1 = r0 + chunk < elements ? r0 + chunk : elements;
      fill_partial(side, job->generation, job->partial, r0, r1);
      inject(&state, side);
      exchange_rows_done(side->exchange, side->socket, r0, r1);
    }
    if (form == FORM_TWO_LEVEL_FLAGS)
      exchange_reduce_two_level_flags(side->exchange, side->socket, worker, workers, side->residual, elements);
    else
      exchange_reduce_add_flags(side->exchange, side->socket, worker, workers, side->residual, elements);
    inject(&state, side);
    return;
  }
  fill_partial(side, job->generation, job->partial, i0, i1);
  inject(&state, side); /* a late ready */
  if (form == FORM_TWO_LEVEL)
    exchange_reduce_two_level(side->exchange, side->socket, worker, workers, side->residual, elements);
  else
    exchange_reduce_add(side->exchange, side->socket, worker, workers, side->residual, elements);
  inject(&state, side); /* a late next projection */
}

static void run_side(Side *side) {
  Team *team = pool_team(side->socket);
  unsigned state = side->seed ^ 0xA5A5A5A5U ^ hash32((unsigned)side->socket);
  for (int g = 1; g <= side->generations; g++) {
    inject(&state, side);
    if (g == side->fail_at && side->fail_worker < 0)
      fail("injected failure in the coordinator of socket %d", side->socket);
    float *partial = exchange_partial(side->exchange, side->socket);
    if (!partial)
      return; /* aborted */
    GenJob job = {side, (unsigned)g, partial};
    team_run(team, generation_fn, &job);
    const int form = gen_form(side, (unsigned)g);
    if (form == FORM_FLAGS || form == FORM_BLOCKS)
      exchange_reduce_finish(side->exchange, side->socket);
    if (form == FORM_TWO_LEVEL_FLAGS && !exchange_reduce_two_level_finish(side->exchange, side->socket))
      return; /* aborted */
    if (form == FORM_TWO_LEVEL || form == FORM_TWO_LEVEL_FLAGS) {
      /* After an abort the leader's closing wait may have let the job join while a group peer still copies this rank's
       * slice; tp.c then stops (its reductions return !workers_aborted()) and so does this caller. */
      if (workers_aborted())
        return;
      /* Once the job has joined the caller may write its residual (tp.c's classifier normalizes it in place): a group
       * peer still copying this rank's slice would see the negated values. Negation is exact, so the second pass
       * restores every bit. */
      const int elements = gen_elements(side, (unsigned)g);
      for (int i = 0; i < elements; i++)
        side->residual[i] = -side->residual[i];
      inject(&state, side);
      for (int i = 0; i < elements; i++)
        side->residual[i] = -side->residual[i];
    }
  }
}

static void *side_main(void *p) {
  run_side(p);
  return NULL;
}

typedef struct {
  int teams, group; /* ranks (0: 2) and ranks per group (0: 1) */
  int threads[POOL_TEAMS_MAX], elements, generations;
  unsigned delay_permille[POOL_TEAMS_MAX], delay_us[POOL_TEAMS_MAX];
  int use_regions, fail_at, fail_worker, form, mixed;
  const int *schedule; /* see Side */
  const char *forms;
  int schedule_len;
  float *out; /* when set, receives rank 0's final residual (elements values) */
} ExchangeCase;

static void exchange_case(const ExchangeCase *c) {
  const int ranks = c->teams ? c->teams : 2, group = c->group ? c->group : 1;
  PoolConfig config = {.teams = ranks};
  for (int r = 0; r < ranks; r++)
    config.threads[r] = c->threads[r];
  pool_start(&config);
  NumaRegion regions[POOL_TEAMS_MAX];
  NumaRegion *use[POOL_TEAMS_MAX] = {NULL};
  memset(regions, 0, sizeof(regions));
  if (c->use_regions)
    for (int r = 0; r < ranks; r++) {
      region_reserve(&regions[r], exchange_region_bytes(c->elements), r, -1, ROLE_WORK, 0);
      use[r] = &regions[r];
    }
  Exchange *e = exchange_create(c->elements, use, group);
  assert(exchange_ranks(e) == ranks && exchange_group(e) == group);
  float *initial = memory_alloc((size_t)c->elements, sizeof(float), MEM_ACTIVATION);
  float *reference = memory_alloc((size_t)c->elements, sizeof(float), MEM_ACTIVATION);
  float *old = memory_alloc((size_t)c->elements, sizeof(float), MEM_ACTIVATION);
  Side side[POOL_TEAMS_MAX];
  for (int i = 0; i < c->elements; i++)
    initial[i] = rank_value(99, c->mixed, 0, 2, i);
  memcpy(reference, initial, (size_t)c->elements * sizeof(float));
  memcpy(old, initial, (size_t)c->elements * sizeof(float));
  for (int s = 0; s < ranks; s++) {
    side[s] = (Side){.exchange = e,
                     .socket = s,
                     .elements = c->elements,
                     .generations = c->generations,
                     .seed = 1234,
                     .delay_permille = c->delay_permille[s],
                     .delay_us = c->delay_us[s],
                     .fail_at = c->fail_at,
                     .fail_worker = c->fail_worker,
                     .form = c->form,
                     .mixed = c->mixed,
                     .schedule = c->schedule,
                     .forms = c->forms,
                     .schedule_len = c->schedule_len,
                     .residual = memory_alloc((size_t)c->elements, sizeof(float), MEM_ACTIVATION)};
    side[s].fail_at = c->fail_at && ((s == 1) == (c->fail_worker >= 0)) ? c->fail_at : 0; /* one socket fails */
    memcpy(side[s].residual, initial, (size_t)c->elements * sizeof(float));
  }
  pthread_t thread[POOL_TEAMS_MAX];
  for (int s = 1; s < ranks; s++) {
    assert(!pthread_create(&thread[s], NULL, side_main, &side[s]));
    if (c->fail_at)
      pthread_detach(thread[s]); /* fail() ends the process; nothing joins the other coordinators */
  }
  run_side(&side[0]);
  if (c->fail_at) {
    /* Socket 1 failed: its fail() released socket 0's waits (workers_abort), so socket 0 may come back with garbage
     * before exit(1) has finished. The process must end from there; if it does not, that is the failure. */
    for (int i = 0; i < 20; i++)
      sleep(1);
    fprintf(stderr, "fail() on socket 1 did not end the process\n");
    exit(4);
  }
  for (int s = 1; s < ranks; s++)
    pthread_join(thread[s], NULL);
  for (int g = 1; g <= c->generations; g++)
    for (int i = 0; i < gen_elements(&side[0], (unsigned)g); i++) {
      float v[POOL_TEAMS_MAX];
      for (int r = 0; r < ranks; r++)
        v[r] = rank_value(1234, c->mixed, (unsigned)g, r, i);
      reference[i] += fixed_order_total(v, ranks, group);
      if (ranks == 2)
        old[i] += v[0] + v[1]; /* the two-socket formula, whatever the group */
    }
  for (int s = 0; s < ranks; s++) {
    for (int i = 0; i < c->elements; i++) {
      if (memcmp(&side[s].residual[i], &reference[i], sizeof(float))) {
        fprintf(stderr, "rank %d of %d (groups of %d) element %d differs from the serial reference\n", s, ranks, group,
                i);
        abort();
      }
      if (memcmp(&side[s].residual[i], &side[0].residual[i], sizeof(float)) ||
          (ranks == 2 && memcmp(&side[s].residual[i], &old[i], sizeof(float)))) {
        fprintf(stderr, "rank %d element %d differs from rank 0 or from p0 + p1\n", s, i);
        abort();
      }
    }
  }
  if (c->out)
    memcpy(c->out, side[0].residual, (size_t)c->elements * sizeof(float));
  for (int s = 0; s < ranks; s++)
    memory_free(side[s].residual);
  memory_free(old);
  memory_free(reference);
  memory_free(initial);
  exchange_destroy(e);
  for (int r = 0; r < ranks; r++)
    region_release(&regions[r]);
  pool_stop();
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
}

static void unit_exchange(int scale) {
  const int teams[] = {1, 3, 7};
  const int sizes[] = {1, 7, 4096, 4096 * 64};
  for (int flags = 0; flags < 2; flags++)
    for (size_t t = 0; t < sizeof(teams) / sizeof(*teams); t++)
      for (size_t k = 0; k < sizeof(sizes) / sizeof(*sizes); k++) {
        ExchangeCase c = {.threads = {teams[t], teams[t]},
                          .elements = sizes[k],
                          .generations = 1000 * scale / 100,
                          .fail_worker = -1,
                          .form = flags};
        if (sizes[k] > 4096)
          c.generations /= 5;
        c.use_regions = (int)((t + k) & 1);
        exchange_case(&c);
      }
  for (int flags = 0; flags < 2; flags++) {
    ExchangeCase skewed = {.threads = {3, 1}, .elements = 4096, .generations = 300 * scale / 100, .fail_worker = -1,
                           .form = flags};
    exchange_case(&skewed);
    for (int slow = 0; slow < 2; slow++) {
      ExchangeCase c = {.threads = {3, 3}, .elements = 257, .generations = 400 * scale / 100, .fail_worker = -1,
                        .form = flags};
      c.delay_permille[slow] = 300;
      c.delay_us[slow] = 300;
      exchange_case(&c);
    }
    ExchangeCase mixed = {.threads = {2, 5}, .elements = 1000, .generations = 400 * scale / 100, .fail_worker = -1,
                          .form = flags, .delay_permille = {150, 150}, .delay_us = {100, 400}};
    exchange_case(&mixed);
  }
}

typedef struct {
  Exchange *exchange;
  atomic_int done;
} AbortSide;

static void *abort_later(void *p) {
  (void)p;
  usleep(50000);
  workers_abort(); /* process-wide: every wait loop of the exchange and of the team barriers returns */
  return NULL;
}

static void unit_exchange_abort(void) {
  PoolConfig config = {.teams = 2, .threads = {3, 3}, .cpus = {NULL, NULL}};
  pool_start(&config);
  Exchange *e = exchange_create(64, NULL, 1);
  float residual[64] = {0};
  Side side = {
      .exchange = e, .socket = 0, .elements = 64, .generations = 1, .seed = 5, .fail_worker = -1, .residual = residual};
  AbortSide abort_side = {.exchange = e};
  pthread_t thread;
  /* Socket 1 never publishes: socket 0's workers wait for ready_1 until the abort releases them. */
  assert(!pthread_create(&thread, NULL, abort_later, &abort_side));
  run_side(&side);
  pthread_join(thread, NULL);
  assert(workers_aborted());
  /* A coordinator blocked on the reuse rule is released too, and gets no buffer. */
  workers_abort_clear();
  assert(exchange_partial(e, 1) && exchange_partial(e, 1)); /* generations 1 and 2 do not wait */
  assert(!pthread_create(&thread, NULL, abort_later, &abort_side));
  assert(exchange_partial(e, 1) == NULL); /* generation 3 waits for consumed_0 >= 1 */
  pthread_join(thread, NULL);
  exchange_destroy(e); /* returns despite the unacknowledged generations */
  /* The flag form: socket 0's members wait for the peer's row flags, which never come, until the abort releases them. */
  workers_abort_clear();
  Exchange *e2 = exchange_create(64, NULL, 1);
  Side flagged = {.exchange = e2, .socket = 0, .elements = 64, .generations = 1, .seed = 5, .fail_worker = -1,
                  .form = FORM_FLAGS, .residual = residual};
  AbortSide abort_flagged = {.exchange = e2};
  assert(!pthread_create(&thread, NULL, abort_later, &abort_flagged));
  run_side(&flagged);
  pthread_join(thread, NULL);
  assert(workers_aborted());
  exchange_destroy(e2);
  pool_stop();
  workers_abort_clear();
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
}

/* N ranks in groups (design 4.4), in all three forms: every rank's residual is bitwise every other rank's and bitwise
 * the serial reference in the fixed order (with two ranks also bitwise r += p0 + p1, for one group and for two), on
 * partials of mixed magnitudes whose sum depends on the order. Teams of 1-3 members; one rank of each case is slow, so
 * a fast rank would lap it if the reuse rule were wrong. Three ranks catch power-of-two assumptions. */
static const int rank_configs[][2] = {{1, 1}, {2, 1}, {2, 2}, {3, 1}, {3, 3}, {4, 1}, {4, 2}, {4, 4}, {8, 4}, {8, 8}};

static ExchangeCase ranks_case(int ranks, int group, unsigned seed) {
  ExchangeCase c = {.teams = ranks, .group = group, .fail_worker = -1, .mixed = 1};
  int slow = (int)(hash32(seed) % (unsigned)ranks);
  for (int r = 0; r < ranks; r++) {
    c.threads[r] = 1 + (int)(hash32(seed * 977U + (unsigned)r) % 3);
    c.delay_permille[r] = r == slow ? 200 : 20;
    c.delay_us[r] = r == slow ? 400 : 50;
  }
  return c;
}

static void unit_exchange_ranks(int scale) {
  const int sizes[] = {1, 65, 1000};
  const int configs = (int)(sizeof(rank_configs) / sizeof(*rank_configs));
  for (int k = 0; k < configs; k++)
    for (int form = FORM_BARRIER; form <= FORM_BLOCKS; form++)
      for (int z = 0; z < (int)(sizeof(sizes) / sizeof(*sizes)); z++) {
        ExchangeCase c = ranks_case(rank_configs[k][0], rank_configs[k][1], (unsigned)(k * 31 + form * 7 + z));
        c.elements = sizes[z];
        c.generations = 30 * scale / 100;
        c.form = form;
        c.use_regions = (k + z) & 1;
        exchange_case(&c);
      }
  /* One exchange carrying all three forms in turn, with reductions of different lengths in the same buffers. */
  const int schedule[] = {1000, 65, 1, 1000, 7, 300};
  const char forms[] = {FORM_BARRIER, FORM_FLAGS, FORM_BLOCKS, FORM_BLOCKS, FORM_FLAGS, FORM_BARRIER};
  for (int k = 0; k < configs; k++) {
    ExchangeCase c = ranks_case(rank_configs[k][0], rank_configs[k][1], (unsigned)(k + 1000));
    c.elements = 1000;
    c.generations = 3 * (int)(sizeof(schedule) / sizeof(*schedule)) * scale / 100;
    c.schedule = schedule;
    c.forms = forms;
    c.schedule_len = (int)(sizeof(schedule) / sizeof(*schedule));
    exchange_case(&c);
  }
}

/* The two-level form (design 4.4 step 2) on the layouts it serves: sockets x domains = 2x2, 2x4, 1x2, 1x4, 2x1 (one
 * rank per group: the cross step on the partials themselves), 2x8 at the pool's 16 teams, and odd ones (3x1, 1x3,
 * 1x1). Each case runs the flat barrier form and the two-level form on the same partials of mixed magnitudes: both
 * residuals must be bitwise the serial reference (exchange_case) and each other, every rank's equal to rank 0's. The
 * sizes include ones below a cache line per slice, ones that do not divide by the group, and empty slices; the
 * generations reuse both partial buffers many times, so a rank that overwrote a slice sum before its readers
 * consumed it, or copied a residual slice before it was updated, changes some bit. Then one exchange carries the
 * two-level form between the flat ones, with reductions of different lengths in the same buffers. */
static void unit_exchange_two_level(int scale) {
  static const int layouts[][2] = {{4, 2}, {8, 4}, {2, 2}, {4, 4}, {2, 1}, {16, 8}, {3, 1}, {3, 3}, {1, 1}};
  const int sizes[] = {1, 15, 16, 65, 1000, 4099};
  const int count = (int)(sizeof(layouts) / sizeof(*layouts));
  for (int k = 0; k < count; k++)
    for (int z = 0; z < (int)(sizeof(sizes) / sizeof(*sizes)); z++) {
      float *flat = malloc((size_t)sizes[z] * sizeof(float)), *two = malloc((size_t)sizes[z] * sizeof(float));
      float *two_flags = malloc((size_t)sizes[z] * sizeof(float));
      /* outside the engine's accounting, which exchange_case checks returns to zero */
      assert(flat && two && two_flags);
      static const int forms[] = {FORM_BARRIER, FORM_TWO_LEVEL, FORM_TWO_LEVEL_FLAGS};
      float *outs[] = {flat, two, two_flags};
      for (int f = 0; f < 3; f++) {
        int form = forms[f];
        ExchangeCase c = ranks_case(layouts[k][0], layouts[k][1], (unsigned)(k * 53 + z * 11 + form));
        c.elements = sizes[z];
        c.generations = (sizes[z] > 1000 ? 12 : 40) * scale / 100;
        c.form = form;
        c.use_regions = (k + z) & 1;
        c.out = outs[f];
        exchange_case(&c);
      }
      for (int f = 1; f < 3; f++)
        if (memcmp(flat, outs[f], (size_t)sizes[z] * sizeof(float))) {
          fprintf(stderr,
                  "two-level%s on %d ranks in groups of %d, %d elements: the residual differs from the flat form\n",
                  f == 2 ? " (flags)" : "", layouts[k][0], layouts[k][1], sizes[z]);
          abort();
        }
      free(two_flags);
      free(two);
      free(flat);
    }
  /* A one-thread rank copies its peers' large slices while a four-thread peer is already done: a leader that returned
   * before its group had copied its slice lets run_side negate it under the copy. */
  for (int group = 2; group <= 8; group += 2) {
    ExchangeCase c = {.teams = 4,
                      .group = group > 4 ? group - 4 : group,
                      .threads = {1, 4, 1, 4},
                      .elements = 200000,
                      .fail_worker = -1,
                      .form = group > 4 ? FORM_TWO_LEVEL_FLAGS : FORM_TWO_LEVEL,
                      .mixed = 1,
                      .delay_permille = {20, 20, 20, 20},
                      .delay_us = {50, 50, 50, 50}};
    c.generations = 20 * scale / 100;
    exchange_case(&c);
  }
  const int schedule[] = {1000, 65, 1, 1000, 7, 300, 999, 16, 1000, 33, 64};
  const char forms[] = {FORM_TWO_LEVEL,       FORM_FLAGS,   FORM_TWO_LEVEL,      FORM_BLOCKS,
                        FORM_TWO_LEVEL,       FORM_BARRIER, FORM_TWO_LEVEL,      FORM_TWO_LEVEL,
                        FORM_TWO_LEVEL_FLAGS, FORM_FLAGS,   FORM_TWO_LEVEL_FLAGS};
  for (int k = 0; k < count; k++) {
    ExchangeCase c = ranks_case(layouts[k][0], layouts[k][1], (unsigned)(k + 2000));
    c.elements = 1000;
    c.generations = 3 * (int)(sizeof(schedule) / sizeof(*schedule)) * scale / 100;
    c.schedule = schedule;
    c.forms = forms;
    c.schedule_len = (int)(sizeof(schedule) / sizeof(*schedule));
    c.use_regions = k & 1;
    exchange_case(&c);
  }
}

static void *abort_soon(void *p) {
  (void)p;
  usleep(50000);
  workers_abort();
  return NULL;
}

/* Four ranks in two groups; rank 3 never arrives. In every form (two-level: rank 2 waits for its group peer, ranks 0
 * and 1 for the slice sums of group 1), the other three ranks' coordinators and workers wait
 * for it until workers_abort() releases them all; then a coordinator blocked on the reuse rule is released too. */
static void unit_exchange_abort_ranks(void) {
  for (int form = FORM_BARRIER; form <= FORM_TWO_LEVEL_FLAGS; form++) {
    PoolConfig config = {.teams = 4, .threads = {2, 3, 1, 2}};
    pool_start(&config);
    Exchange *e = exchange_create(64, NULL, 2);
    static float residual[3][64];
    Side side[3];
    pthread_t thread[3], aborter;
    for (int r = 0; r < 3; r++) {
      side[r] = (Side){.exchange = e,
                       .socket = r,
                       .elements = 64,
                       .generations = 1,
                       .seed = 5,
                       .fail_worker = -1,
                       .form = form,
                       .residual = residual[r]};
      assert(!pthread_create(&thread[r], NULL, side_main, &side[r]));
    }
    assert(!pthread_create(&aborter, NULL, abort_soon, NULL));
    for (int r = 0; r < 3; r++)
      pthread_join(thread[r], NULL); /* each returns only once its team job has: every worker was released */
    pthread_join(aborter, NULL);
    assert(workers_aborted());
    workers_abort_clear();
    assert(exchange_partial(e, 0)); /* generation 2 does not wait */
    assert(!pthread_create(&aborter, NULL, abort_soon, NULL));
    assert(exchange_partial(e, 0) == NULL); /* generation 3 waits for rank 3's consumed >= 1 */
    pthread_join(aborter, NULL);
    exchange_destroy(e); /* returns despite the unacknowledged generations */
    pool_stop();
    workers_abort_clear();
  }
  for (int i = 0; i < MEM_COUNT; i++)
    assert(memory_current[i] == 0);
}

/* Configurations that must fail, each in a child process: fail() ends the process, with status 1 and a message. Run
 * before the process starts any thread. */
static void start_ranks(int ranks) {
  PoolConfig config = {.teams = ranks};
  for (int r = 0; r < ranks; r++)
    config.threads[r] = 1;
  pool_start(&config);
}
static void fail_group_not_dividing(void) {
  start_ranks(4);
  exchange_create(64, NULL, 3);
}
static void fail_group_of_three_ranks(void) {
  start_ranks(3);
  exchange_create(64, NULL, 2);
}
static void fail_group_zero(void) {
  start_ranks(2);
  exchange_create(64, NULL, 0);
}
static void fail_rank_past_end(void) {
  start_ranks(4);
  exchange_partial(exchange_create(64, NULL, 2), 4);
}
static void fail_rank_negative(void) {
  start_ranks(3);
  exchange_block_ready(exchange_create(64, NULL, 3), -1, 0);
}
static void fail_two_buffers_of_four(void) {
  start_ranks(4);
  const float *p0, *p1;
  exchange_buffers(exchange_create(64, NULL, 4), 0, &p0, &p1);
}
static void fail_too_many_teams(void) {
  PoolConfig config = {.teams = POOL_TEAMS_MAX + 1};
  pool_start(&config);
}

static void expect_failure(void (*fn)(void), const char *text) {
  int fds[2];
  assert(!pipe(fds));
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  assert(pid >= 0);
  if (!pid) {
    close(fds[0]);
    dup2(fds[1], 2);
    fn();
    _exit(0);
  }
  close(fds[1]);
  char out[4096];
  size_t used = 0;
  ssize_t got;
  while (used < sizeof(out) - 1 && (got = read(fds[0], out + used, sizeof(out) - 1 - used)) > 0)
    used += (size_t)got;
  out[used] = 0;
  close(fds[0]);
  int status;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 1 || !strstr(out, text)) {
    fprintf(stderr, "expected a failure with \"%s\", got status %d: %s\n", text, status, out);
    abort();
  }
}

static void unit_exchange_invalid(void) {
  expect_failure(fail_group_not_dividing, "invalid exchange group 3: the ranks (4)");
  expect_failure(fail_group_of_three_ranks, "invalid exchange group 2: the ranks (3)");
  expect_failure(fail_group_zero, "invalid exchange group 0: the ranks (2)");
  expect_failure(fail_rank_past_end, "invalid exchange or rank 4 (4 ranks)");
  expect_failure(fail_rank_negative, "invalid exchange or rank -1 (3 ranks)");
  expect_failure(fail_two_buffers_of_four, "the exchange has 4 ranks (use exchange_buffers_all)");
  expect_failure(fail_too_many_teams, "invalid team count 17: expected 1 to 16");
}

static int compare_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Latency of one reduction as seen by socket 0's coordinator: partial write, both barriers, the peer wait and the add.
 * Workers are pinned to the sockets' CPUs when the topology has two real sockets with enough of them. */
static void bench_exchange(int generations, int threads) {
  const Topology *topology = numa_topology();
  const int *cpus[2] = {NULL, NULL};
  if (topology->nsockets == 2 && topology->socket[0].cpus && topology->socket[1].cpus &&
      topology->socket[0].ncpus >= threads && topology->socket[1].ncpus >= threads) {
    cpus[0] = topology->socket[0].cpus;
    cpus[1] = topology->socket[1].cpus;
  }
  const int sizes[] = {4096, 4096 * 16, 4096 * 64, 4096 * 256};
  for (size_t k = 0; k < sizeof(sizes) / sizeof(*sizes); k++) {
    PoolConfig config = {.teams = 2, .threads = {threads, threads}, .cpus = {cpus[0], cpus[1]}};
    pool_start(&config);
    NumaRegion regions[2] = {{0}, {0}};
    NumaRegion *use[2] = {&regions[0], &regions[1]};
    for (int s = 0; s < 2; s++) {
      int node = topology->nsockets == 2 && cpus[0] ? topology->socket[s].hbm_node : -1;
      region_reserve(&regions[s], exchange_region_bytes(sizes[k]), s, node, ROLE_WORK, 0);
    }
    Exchange *e = exchange_create(sizes[k], use, 1);
    Side side[2];
    for (int s = 0; s < 2; s++)
      side[s] = (Side){.exchange = e,
                       .socket = s,
                       .elements = sizes[k],
                       .generations = generations,
                       .seed = 7,
                       .fail_worker = -1,
                       .residual = memory_alloc((size_t)sizes[k], sizeof(float), MEM_ACTIVATION)};
    double *samples = memory_alloc((size_t)generations, sizeof(double), MEM_ACTIVATION);
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, side_main, &side[1]));
    Team *team = pool_team(0);
    for (int g = 1; g <= generations; g++) {
      double start = monotonic_seconds();
      float *partial = exchange_partial(e, 0);
      GenJob job = {&side[0], (unsigned)g, partial};
      team_run(team, generation_fn, &job);
      samples[g - 1] = monotonic_seconds() - start;
    }
    pthread_join(thread, NULL);
    qsort(samples, (size_t)generations, sizeof(double), compare_double);
    printf("{\"threads\": %d, \"elements\": %d, \"pinned\": %d, \"generations\": %d, \"median_us\": %.2f, "
           "\"p99_us\": %.2f}\n",
           threads, sizes[k], cpus[0] != NULL, generations, samples[generations / 2] * 1e6,
           samples[(size_t)generations * 99 / 100] * 1e6);
    memory_free(samples);
    for (int s = 0; s < 2; s++)
      memory_free(side[s].residual);
    exchange_destroy(e);
    for (int s = 0; s < 2; s++)
      region_release(&regions[s]);
    pool_stop();
  }
}

#ifdef __linux__
/* Two pinned one-thread teams on two allowed CPUs: pool_start must leave its caller on team 0's CPU, and a thread that
 * adopts team 1 must run on team 1's CPU (it would otherwise share the single CPU it inherited from its creator). */
static void *adopt_main(void *p) {
  int *cpu = p;
  *cpu = team_adopt_leader(pool_team(1));
  sched_yield();
  cpu[1] = cpu_current();
  return NULL;
}

static void unit_leaders(void) {
  int allowed[1024];
  int n = numa_affinity_cpus(allowed, 1024);
  if (n < 2) {
    printf("leaders: skipped, fewer than two allowed CPUs\n");
    return;
  }
  int c0[1] = {allowed[0]}, c1[1] = {allowed[n - 1]};
  PoolConfig config = {.teams = 2, .threads = {1, 1}, .cpus = {c0, c1}};
  pool_start(&config);
  assert(cpu_current() == c0[0]);
  assert(team_worker_cpu(pool_team(0), 0) == c0[0]);
  int seen[2] = {-2, -2};
  pthread_t thread;
  assert(!pthread_create(&thread, NULL, adopt_main, seen));
  pthread_join(thread, NULL);
  assert(seen[0] == c1[0] && seen[1] == c1[0]);
  assert(cpu_current() == c0[0]);
  pool_stop();
}
#endif

/* D1: the exchange is created for M_max x dim elements and carries both kinds of reduction in turn: batch-sized ones in
 * the two-barrier form (the GEMM has no row callback) and decode-sized ones in the flag form, with partial sums of
 * different lengths in the same buffers, under random delays on either socket. M_max = 256 rows of dim 4096 is a
 * million elements per reduction. */
static void unit_exchange_batched(int scale) {
  enum { DIM = 4096 };
  const int schedule[] = {DIM * 256, DIM, DIM * 3, DIM, DIM * 64, 1, DIM * 256, DIM * 17, DIM, DIM * 256};
  const char forms[] = {0, 1, 0, 1, 0, 1, 0, 0, 1, 0};
  const int teams[][2] = {{3, 3}, {2, 5}, {1, 7}};
  for (size_t t = 0; t < sizeof(teams) / sizeof(*teams); t++)
    for (int regions = 0; regions < 2; regions++) {
      ExchangeCase c = {.threads = {teams[t][0], teams[t][1]},
                        .elements = DIM * 256,
                        .generations = 3 * (int)(sizeof(schedule) / sizeof(*schedule)) * scale / 100,
                        .fail_worker = -1,
                        .use_regions = regions,
                        .schedule = schedule,
                        .forms = forms,
                        .schedule_len = (int)(sizeof(schedule) / sizeof(*schedule)),
                        .delay_permille = {200, 50},
                        .delay_us = {300, 600}};
      exchange_case(&c);
    }
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "bench-exchange")) {
    bench_exchange(argc > 2 ? atoi(argv[2]) : 20000, argc > 3 ? atoi(argv[3]) : 4);
    return 0;
  }
  if (argc >= 4 && !strcmp(argv[1], "exchange") && strchr(argv[3], ',')) {
    ExchangeCase c = {.group = argc > 5 ? atoi(argv[5]) : 1,
                      .elements = argc > 4 ? atoi(argv[4]) : 4096,
                      .generations = atoi(argv[2]),
                      .fail_worker = -1,
                      .mixed = 1};
    for (const char *at = argv[3]; *at && c.teams < POOL_TEAMS_MAX; at = strchr(at, ',') ? strchr(at, ',') + 1 : "") {
      c.threads[c.teams] = atoi(at);
      c.delay_permille[c.teams] = 50;
      c.delay_us[c.teams++] = 200;
    }
    if (c.teams < 1 || c.group < 1 || c.elements < 1 || c.generations < 1)
      return 2;
    for (c.form = FORM_BARRIER; c.form <= FORM_TWO_LEVEL; c.form++)
      exchange_case(&c);
    return 0;
  }
  if (argc >= 2 && !strcmp(argv[1], "exchange")) {
    ExchangeCase c = {.threads = {argc > 3 ? atoi(argv[3]) : 3, argc > 4 ? atoi(argv[4]) : 3},
                      .elements = argc > 5 ? atoi(argv[5]) : 4096,
                      .generations = argc > 2 ? atoi(argv[2]) : 1000,
                      .fail_worker = -1,
                      .delay_permille = {50, 50},
                      .delay_us = {200, 200}};
    exchange_case(&c);
    return 0;
  }
  if (argc == 2 && (!strcmp(argv[1], "exchange-fail-worker") || !strcmp(argv[1], "exchange-fail-leader"))) {
    ExchangeCase c = {.threads = {3, 3}, .elements = 4096, .generations = 100, .fail_at = 17};
    c.fail_worker = !strcmp(argv[1], "exchange-fail-worker") ? 1 : -1;
    c.delay_permille[0] = c.delay_permille[1] = 50;
    c.delay_us[0] = c.delay_us[1] = 100;
    exchange_case(&c);
    return 3; /* unreachable: fail() exits */
  }
  if (argc == 2 && !strcmp(argv[1], "exchange-fail-two-level")) {
    ExchangeCase c = {.teams = 4,
                      .group = 2,
                      .threads = {3, 3, 3, 3},
                      .elements = 4096,
                      .generations = 100,
                      .fail_at = 17,
                      .fail_worker = 1,
                      .form = FORM_TWO_LEVEL};
    for (int r = 0; r < 4; r++) {
      c.delay_permille[r] = 50;
      c.delay_us[r] = 100;
    }
    exchange_case(&c);
    return 3; /* unreachable: fail() exits */
  }
  if (argc == 1 || (argc == 2 && atoi(argv[1]) > 0)) {
    unit_exchange_invalid();
    unit_exchange(100);
    unit_exchange_batched(100);
    unit_exchange_abort();
    unit_exchange_ranks(100);
    unit_exchange_two_level(100);
    unit_exchange_abort_ranks();
    unit_lifecycle();
    unit_rows();
#ifdef __linux__
    unit_leaders();
#endif
    barrier_stress(argc == 2 ? atoi(argv[1]) : 20000, 5);
    barrier_stress(20000, 2);
    barrier_stress(20000, 7);
    return 0;
  }
  if (argc >= 3 && !strcmp(argv[1], "barrier")) {
    barrier_stress(atoi(argv[2]), argc > 3 ? atoi(argv[3]) : 5);
    return 0;
  }
  if (argc == 2 && !strcmp(argv[1], "fail-worker")) {
    PoolConfig config = {.teams = 1, .threads = {3, 0}, .cpus = {NULL, NULL}};
    pool_start(&config);
    team_run(pool_team(0), fail_fn, NULL);
    return 3;
  }
  if (argc == 2 && !strcmp(argv[1], "fail-leader")) {
    PoolConfig config = {.teams = 1, .threads = {3, 0}, .cpus = {NULL, NULL}};
    pool_start(&config);
    fail("injected failure in the leader");
  }
  if (argc >= 2 && !strcmp(argv[1], "affinity")) {
    affinity(argc > 2 ? atoi(argv[2]) : 4);
    return 0;
  }
  if (argc >= 2 && !strcmp(argv[1], "bench-barrier")) {
    bench_barrier(argc > 2 ? atoi(argv[2]) : 200000, argc > 3 ? atoi(argv[3]) : 8);
    return 0;
  }
  return 2;
}
