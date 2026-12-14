#include "system/workers.h"

#include "core/runtime.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* Spins before a waiter starts yielding. Futex parking is deferred until measurements justify it. */
enum { SPIN_LIMIT = 2048 };

/* Hot counters sit 64 bytes apart so waiters on one do not slow writers of another. */
typedef struct {
  atomic_uint value;
  char pad[60];
} Counter;

typedef struct {
  Team *team;
  int worker;
} WorkerArg;

struct Team {
  int index, size;
  pthread_t *threads; /* size - 1 workers; the leader is worker 0 */
  WorkerArg *args;
  const int *cpus;
  int *assigned, *observed; /* per worker; observed is written by that worker before it reports ready */
  TeamFn fn;
  const void *job;
  Counter generation; /* leader publishes a job by bumping it */
  int fanout;
  void *group_memory;
  Counter *group_gen; /* per group of `fanout` workers: the generation its head relayed (group 0 unused) */
  void *done_flag_memory;
  Counter *done_flag; /* per worker: the generation it finished (index 0 unused) */
  Counter ready;      /* workers that finished starting up */
  Counter stop;
  Counter barrier_count, barrier_generation;
  unsigned published; /* leader's copy of generation */
};

/* team_run learns that every member finished from one flag line per member, which the leader scans. (A shared counter
 * that all members increment was measured 4 us slower per job with 55 members: the increments of one line queue up.) */
/* How a job reaches the members: with fanout 0 all of them spin on the leader's generation line, which the owner of the
 * line serves one at a time (the last member starts 3-5 us late with 55 of them). With a fanout F > 0, workers
 * F, 2F, ... are group heads that watch the leader's line and relay the generation on a line of their own to the F - 1
 * members of their group; workers 1..F-1 watch the leader's line directly. LLAMA_TEAM_FANOUT=0|N (default 8). */
static int dispatch_fanout = 8;

static Team *teams[POOL_TEAMS_MAX];
static int team_count;
static TeamSummary summaries[POOL_TEAMS_MAX];
static int summary_count;
static _Thread_local int in_pool_thread;
static atomic_int abort_flag;

void workers_abort(void) {
  atomic_store_explicit(&abort_flag, 1, memory_order_release);
}
int workers_aborted(void) {
  return atomic_load_explicit(&abort_flag, memory_order_acquire);
}
void workers_abort_clear(void) {
  atomic_store_explicit(&abort_flag, 0, memory_order_release);
}

static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

/* Waits until *counter != seen and returns the new value. */
static unsigned wait_change(Counter *counter, unsigned seen) {
  for (unsigned spins = 0;; spins++) {
    unsigned now = atomic_load_explicit(&counter->value, memory_order_acquire);
    if (now != seen)
      return now;
    if (spins < SPIN_LIMIT)
      relax();
    else
      sched_yield();
  }
}

static void wait_reach(Counter *counter, unsigned target) {
  for (unsigned spins = 0; atomic_load_explicit(&counter->value, memory_order_acquire) != target; spins++) {
    if (spins < SPIN_LIMIT)
      relax();
    else
      sched_yield();
  }
}

/* Pins the calling thread to `cpu` and returns the CPU it reads back as, or -1. */
static int pin_self(int cpu) {
#ifdef __linux__
  if (cpu < 0 || cpu >= CPU_SETSIZE)
    return -1;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set))
    return -1;
  CPU_ZERO(&set);
  if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set))
    return -1;
  int found = -1, bits = 0;
  for (int i = 0; i < CPU_SETSIZE; i++)
    if (CPU_ISSET(i, &set)) {
      found = i;
      bits++;
    }
  return bits == 1 ? found : -1;
#else
  (void)cpu;
  return -1;
#endif
}

int team_adopt_leader(Team *team) {
  if (!team->cpus)
    return -1;
  int cpu = pin_self(team->cpus[0]);
  team->observed[0] = cpu;
  return cpu;
}

int cpu_current(void) {
#ifdef __linux__
  return sched_getcpu();
#else
  return -1;
#endif
}

static void *worker_main(void *p) {
  Team *team = ((WorkerArg *)p)->team;
  int worker = ((WorkerArg *)p)->worker;
  in_pool_thread = 1;
  if (team->cpus)
    team->observed[worker] = pin_self(team->cpus[worker]);
  atomic_fetch_add_explicit(&team->ready.value, 1, memory_order_release);
  unsigned seen = 0;
  for (;;) {
    int fanout = team->fanout;
    int member = fanout && worker >= fanout && worker % fanout != 0; /* watches its group head's line */
    seen = wait_change(member ? &team->group_gen[worker / fanout] : &team->generation, seen);
    if (fanout && worker >= fanout && !member) /* a group head relays before anything else, stop included */
      atomic_store_explicit(&team->group_gen[worker / fanout].value, seen, memory_order_release);
    if (atomic_load_explicit(&team->stop.value, memory_order_acquire))
      return NULL;
    team->fn(team->job, worker, team->size);
    atomic_store_explicit(&team->done_flag[worker].value, seen, memory_order_release);
  }
}

static Team *team_create(int index, int threads, const int *cpus) {
  Team *team = memory_alloc(1, sizeof(*team), MEM_METADATA);
  team->index = index;
  team->size = threads;
  team->cpus = cpus;
  team->assigned = memory_alloc((size_t)threads, sizeof(int), MEM_METADATA);
  team->observed = memory_alloc((size_t)threads, sizeof(int), MEM_METADATA);
  for (int w = 0; w < threads; w++) {
    team->assigned[w] = cpus ? cpus[w] : -1;
    team->observed[w] = -1;
  }
  team->fanout = dispatch_fanout > 0 && threads > dispatch_fanout + 1 ? dispatch_fanout : 0;
  team->group_memory = memory_alloc((size_t)threads / (size_t)(team->fanout ? team->fanout : 1) + 2, sizeof(Counter), MEM_METADATA);
  team->group_gen = (Counter *)(((uintptr_t)team->group_memory + 63) & ~(uintptr_t)63);
  team->done_flag_memory = memory_alloc((size_t)threads + 1, sizeof(Counter), MEM_METADATA);
  team->done_flag = (Counter *)(((uintptr_t)team->done_flag_memory + 63) & ~(uintptr_t)63);
  team->threads = memory_alloc((size_t)threads, sizeof(pthread_t), MEM_METADATA);
  team->args = memory_alloc((size_t)threads, sizeof(*team->args), MEM_METADATA);
  if (cpus)
    team->observed[0] = pin_self(cpus[0]);
  for (int w = 1; w < threads; w++) {
    team->args[w].team = team;
    team->args[w].worker = w;
    int status = pthread_create(&team->threads[w], NULL, worker_main, &team->args[w]);
    if (status)
      fail("cannot create worker thread %d of team %d: %s", w, index, strerror(status));
  }
  wait_reach(&team->ready, (unsigned)(threads - 1));
  return team;
}

void pool_start(const PoolConfig *config) {
  if (team_count)
    fail("worker pool already started");
  const char *fanout = getenv("LLAMA_TEAM_FANOUT");
  dispatch_fanout = 8;
  if (fanout && *fanout) {
    char *end;
    long value = strtol(fanout, &end, 10);
    if (*end || value < 0 || value > 64)
      fail("LLAMA_TEAM_FANOUT must be 0 (flat) or a group size up to 64");
    dispatch_fanout = (int)value;
  }
  if (config->teams < 1 || config->teams > POOL_TEAMS_MAX)
    fail("invalid team count %d: expected 1 to %d", config->teams, POOL_TEAMS_MAX);
  for (int t = 0; t < config->teams; t++)
    if (config->threads[t] < 1 || config->threads[t] > TEAM_SUMMARY_THREADS)
      fail("invalid thread count %d for team %d", config->threads[t], t);
  for (int t = 0; t < config->teams; t++)
    teams[t] = team_create(t, config->threads[t], config->cpus[t]);
  team_count = summary_count = config->teams;
  /* team_create pinned this thread to the first CPU of each team in turn, so it now sits on the last team's CPU. It is
   * the leader of team 0: put it back. */
  if (config->teams > 1 && config->cpus[0])
    team_adopt_leader(teams[0]);
  for (int t = 0; t < team_count; t++) {
    TeamSummary *summary = &summaries[t];
    *summary = (TeamSummary){.index = t,
                             .threads = teams[t]->size,
                             .pinned = config->cpus[t] != NULL,
                             .verified = team_affinity_verified(teams[t])};
    memcpy(summary->assigned, teams[t]->assigned, (size_t)teams[t]->size * sizeof(int));
    memcpy(summary->observed, teams[t]->observed, (size_t)teams[t]->size * sizeof(int));
  }
}

void pool_stop(void) {
  if (in_pool_thread) /* a worker cannot join itself or its peers, e.g. from an exit handler after fail() */
    return;
  for (int t = 0; t < team_count; t++) {
    Team *team = teams[t];
    atomic_store_explicit(&team->stop.value, 1, memory_order_release);
    atomic_store_explicit(&team->generation.value, ++team->published, memory_order_release);
    for (int w = 1; w < team->size; w++)
      pthread_join(team->threads[w], NULL);
    memory_free(team->args);
    memory_free(team->done_flag_memory);
    memory_free(team->group_memory);
    memory_free(team->threads);
    memory_free(team->observed);
    memory_free(team->assigned);
    memory_free(team);
    teams[t] = NULL;
  }
  team_count = 0;
}

Team *pool_team(int index) {
  return index >= 0 && index < team_count ? teams[index] : NULL;
}
int team_size(const Team *team) {
  return team->size;
}
int team_index(const Team *team) {
  return team->index;
}

void team_run(Team *team, TeamFn fn, const void *job) {
  if (team->size == 1) {
    fn(job, 0, 1);
    return;
  }
  team->fn = fn;
  team->job = job;
  atomic_store_explicit(&team->generation.value, ++team->published, memory_order_release);
  fn(job, 0, team->size);
  for (int w = 1; w < team->size; w++)
    wait_reach(&team->done_flag[w], team->published);
}

typedef struct {
  int rows;
  RowFn fn;
  const void *job;
} RowsJob;

static void rows_fn(const void *p, int worker, int workers) {
  const RowsJob *job = p;
  int r0 = (int)((long long)job->rows * worker / workers), r1 = (int)((long long)job->rows * (worker + 1) / workers);
  if (r1 > r0)
    job->fn(job->job, r0, r1);
}

void team_parallel_rows(Team *team, int rows, RowFn fn, const void *job) {
  RowsJob rows_job = {rows, fn, job};
  team_run(team, rows_fn, &rows_job);
}

int team_barrier(Team *team) {
  if (team->size == 1)
    return 1;
  unsigned generation = atomic_load_explicit(&team->barrier_generation.value, memory_order_acquire);
  if (atomic_fetch_add_explicit(&team->barrier_count.value, 1, memory_order_acq_rel) + 1 == (unsigned)team->size) {
    atomic_store_explicit(&team->barrier_count.value, 0, memory_order_relaxed);
    atomic_store_explicit(&team->barrier_generation.value, generation + 1, memory_order_release);
  } else {
    for (unsigned spins = 0; atomic_load_explicit(&team->barrier_generation.value, memory_order_acquire) == generation;
         spins++) {
      if (workers_aborted())
        return 0; /* the others may not have arrived: nothing they wrote before the barrier is ours to read yet */
      if (spins < SPIN_LIMIT)
        relax();
      else
        sched_yield();
    }
  }
  return 1;
}

int team_worker_cpu(const Team *team, int worker) {
  return worker >= 0 && worker < team->size ? team->observed[worker] : -1;
}

int team_affinity_verified(const Team *team) {
  if (!team->cpus)
    return 0;
  for (int w = 0; w < team->size; w++)
    if (team->observed[w] != team->assigned[w])
      return 0;
  return 1;
}

int pool_summary_count(void) {
  return summary_count;
}
const TeamSummary *pool_summary(int index) {
  return index >= 0 && index < summary_count ? &summaries[index] : NULL;
}

/* ---- Reduction across ranks (B4) -------------------------------------------------------------------------------- */

/* Per rank: the counters the other ranks wait on, each on a line of its own, then the rank's own state. */
typedef struct {
  Counter ready;    /* ready = g: the rank finished writing partial g */
  Counter consumed; /* consumed = g: the rank finished reading every rank's partial g (two-level: and residual) */
  Counter summed;   /* two-level: summed = g: the rank's slice of its partial g holds its group's sum */
  Counter updated;  /* two-level: updated = g: the rank's slice of its residual holds the reduction g */
  union {
    struct {
      unsigned issued; /* generation handed out by exchange_partial; written by the coordinator, read by its workers */
      /* Leader only: wait for the team's last partial write (barrier 1), wait for the other ranks' partials, the add,
       * the closing barrier, and the wait for a free partial buffer in exchange_partial. */
      double phase_seconds[5];
      float *residual; /* two-level: the residual its group peers copy slices from (step 1 sets it) */
    };
    char line[64];
  };
} RankState;
_Static_assert(sizeof(RankState) == 5 * 64, "every RankState line is a cache line of its own");

/* Two-level flag form, per member of a rank: summed = g when the member's part of the rank's slice of its partial holds
 * the group's sum; updated = g when its part of the rank's slice of the residual holds the reduction, with the residual
 * the group peers copy it from. Two cache lines, each written by its member only. */
typedef struct {
  Counter summed;
  union {
    struct {
      atomic_uint updated;
      float *residual;
    };
    char line[64];
  };
} MemberState;
_Static_assert(sizeof(MemberState) == 2 * 64, "every MemberState line is a cache line of its own");

struct Exchange {
  int elements_max, ranks, group;
  size_t stride; /* floats between the two buffers of a rank, a multiple of a cache line */
  Team *team[POOL_TEAMS_MAX];
  float *buffer[2][POOL_TEAMS_MAX];   /* [generation & 1][rank] */
  void *heap[POOL_TEAMS_MAX];         /* NULL when the rank's buffers sit in a caller-owned region */
  atomic_uint *flags[POOL_TEAMS_MAX]; /* [rank][row] = g: the row of the rank's partial g is stored */
  void *state_memory;
  RankState *rank; /* one per rank, cache-line aligned */
  void *member_memory;                 /* two-level flag form; only with several ranks per group */
  MemberState *member[POOL_TEAMS_MAX]; /* [rank][worker] */
  atomic_int timing;
};

size_t exchange_region_bytes(size_t elements_max) {
  size_t line = 64 / sizeof(float);
  size_t stride = checked_mul(checked_add(elements_max, line - 1) / line, line);
  return checked_mul(3 * sizeof(float), stride); /* two partial buffers, then one generation flag per row */
}

Exchange *exchange_create(int elements_max, NumaRegion *const rank_regions[], int group) {
  if (elements_max < 1)
    fail("invalid exchange size %d", elements_max);
  if (team_count < 1)
    fail("the exchange needs a started worker pool");
  if (group < 1 || team_count % group)
    fail("invalid exchange group %d: the ranks (%d) must split into groups of that size", group, team_count);
  Exchange *e = memory_alloc(1, sizeof(*e), MEM_METADATA);
  e->elements_max = elements_max;
  e->ranks = team_count;
  e->group = group;
  e->state_memory = memory_alloc((size_t)e->ranks * sizeof(RankState) + 64, 1, MEM_METADATA);
  e->rank = (RankState *)(((uintptr_t)e->state_memory + 63) & ~(uintptr_t)63);
  size_t bytes = exchange_region_bytes(elements_max);
  e->stride = bytes / (3 * sizeof(float));
  const char *unit = e->ranks == 2 && group == 1 ? "socket" : "rank"; /* two groups of one: the ranks are sockets */
  for (int r = 0; r < e->ranks; r++) {
    e->team[r] = teams[r];
    char *base;
    NumaRegion *region = rank_regions ? rank_regions[r] : NULL;
    if (region) {
      if (!region->data || region->data_bytes < bytes)
        fail("exchange region of %s %d holds %zu bytes, %zu needed", unit, r, region->data ? region->data_bytes : 0,
             bytes);
      base = region->data;
    } else {
      e->heap[r] = memory_alloc(bytes + 64, 1, MEM_ACTIVATION);
      base = (char *)(((uintptr_t)e->heap[r] + 63) & ~(uintptr_t)63);
    }
    if ((uintptr_t)base % 64)
      fail("exchange buffers of %s %d are not cache-line aligned", unit, r);
    e->buffer[0][r] = (float *)base;
    e->buffer[1][r] = e->buffer[0][r] + e->stride;
    e->flags[r] = (atomic_uint *)(e->buffer[0][r] + 2 * e->stride);
    memset((void *)e->flags[r], 0, e->stride * sizeof(float));
  }
  /* The member states of the two-level flag form, only where it can run (several ranks per group): a Quadrant or
   * two-socket exchange allocates exactly what it did before. */
  if (group > 1) {
    size_t members = 0;
    for (int r = 0; r < e->ranks; r++)
      members += (size_t)team_size(e->team[r]);
    e->member_memory = memory_alloc(members * sizeof(MemberState) + 64, 1, MEM_METADATA);
    MemberState *m = (MemberState *)(((uintptr_t)e->member_memory + 63) & ~(uintptr_t)63);
    memset(m, 0, members * sizeof(MemberState));
    for (int r = 0; r < e->ranks; r++) {
      e->member[r] = m;
      m += team_size(e->team[r]);
    }
  }
  return e;
}

int exchange_ranks(const Exchange *e) {
  return e->ranks;
}
int exchange_group(const Exchange *e) {
  return e->group;
}

/* Spins until *counter >= target (modular), or the abort flag; returns 0 on abort. */
static int wait_at_least(const Counter *counter, unsigned target) {
  for (unsigned spins = 0;; spins++) {
    if ((int)(atomic_load_explicit(&counter->value, memory_order_acquire) - target) >= 0)
      return 1;
    if (workers_aborted())
      return 0;
    if (spins < SPIN_LIMIT)
      relax();
    else
      sched_yield();
  }
}

void exchange_destroy(Exchange *e) {
  if (!e)
    return;
  for (int r = 0; r < e->ranks; r++)
    wait_at_least(&e->rank[r].consumed, e->rank[r].issued); /* other ranks may still be reading our last partial */
  for (int r = 0; r < e->ranks; r++)
    memory_free(e->heap[r]);
  memory_free(e->member_memory);
  memory_free(e->state_memory);
  memory_free(e);
}

static void exchange_check_rank(const Exchange *e, int rank) {
  if (!e || rank < 0 || rank >= e->ranks) {
    if (!e || (e->ranks == 2 && e->group == 1)) /* the ranks are sockets: the message of the two-socket exchange */
      fail("invalid exchange or socket %d", rank);
    fail("invalid exchange or rank %d (%d ranks)", rank, e->ranks);
  }
}

/* residual[i] += the sum of element i of every rank's partial p[0..ranks), for i in [i0, i1), in the fixed order of the
 * header: left to right within each group, then left to right over the group sums. Any rank count but two, which the
 * callers add inline. The order is per element, so a chunk is summed group by group, rank by rank, in vectorizable
 * passes over local buffers, then added to the residual. */
static void add_partials(const Exchange *e, float *const *p, float *residual, size_t i0, size_t i1) {
  if (e->ranks == 1) {
    const float *p0 = p[0];
    for (size_t i = i0; i < i1; i++)
      residual[i] += p0[i];
    return;
  }
  enum { CHUNK = 64 };
  float total[CHUNK], sum[CHUNK];
  for (size_t c0 = i0; c0 < i1; c0 += CHUNK) {
    size_t n = i1 - c0 < CHUNK ? i1 - c0 : CHUNK;
    for (int k = 0; k < e->ranks; k += e->group) {
      float *s = k ? sum : total; /* the first group's sum is the running total */
      const float *q = p[k] + c0;
      for (size_t j = 0; j < n; j++)
        s[j] = q[j];
      for (int r = k + 1; r < k + e->group; r++) {
        q = p[r] + c0;
        for (size_t j = 0; j < n; j++)
          s[j] += q[j];
      }
      if (k)
        for (size_t j = 0; j < n; j++)
          total[j] += sum[j];
    }
    float *x = residual + c0;
    for (size_t j = 0; j < n; j++)
      x[j] += total[j];
  }
}

float *exchange_partial(Exchange *e, int rank) {
  exchange_check_rank(e, rank);
  RankState *own = &e->rank[rank];
  double start = atomic_load_explicit(&e->timing, memory_order_relaxed) ? monotonic_seconds() : 0.0;
  unsigned g = ++own->issued;
  /* The buffer's previous occupant is generation g - 2; every other rank must have consumed it. */
  if (g > 2)
    for (int q = 0; q < e->ranks; q++)
      if (q != rank && !wait_at_least(&e->rank[q].consumed, g - 2))
        return NULL;
  if (start)
    own->phase_seconds[4] += monotonic_seconds() - start;
  return e->buffer[g & 1][rank];
}

static void check_reduction(const Exchange *e, int rank, int worker, int workers, int elements) {
  exchange_check_rank(e, rank);
  if (workers != team_size(e->team[rank]) || worker < 0 || worker >= workers || elements < 0 ||
      elements > e->elements_max)
    fail("invalid exchange reduction: worker %d of %d, %d elements (maximum %d)", worker, workers, elements,
         e->elements_max);
}

void exchange_reduce_add(Exchange *e, int rank, int worker, int workers, float *residual, int elements) {
  check_reduction(e, rank, worker, workers, elements);
  if (workers_aborted())
    return;
  RankState *own = &e->rank[rank];
  unsigned g = own->issued;
  int timed = worker == 0 && atomic_load_explicit(&e->timing, memory_order_relaxed);
  double t0 = timed ? monotonic_seconds() : 0.0;
  /* 1. every worker finished writing the local partial. A barrier left early on abort proves nothing: another worker
   * may still be writing, so the leader must not publish ready (another rank would read it) and nobody adds. */
  if (!team_barrier(e->team[rank]))
    return;
  double tb = timed ? monotonic_seconds() : 0.0;
  if (worker == 0)
    atomic_store_explicit(&own->ready.value, g, memory_order_release); /* 2 */
  for (int q = 0; q < e->ranks; q++)                                   /* 3 */
    if (q != rank && !wait_at_least(&e->rank[q].ready, g))
      return;
  double t1 = timed ? monotonic_seconds() : 0.0;
  float *const *p = e->buffer[g & 1];
  int i0 = (int)((long long)elements * worker / workers), i1 = (int)((long long)elements * (worker + 1) / workers);
  if (e->ranks == 2) {
    const float *p0 = p[0], *p1 = p[1];
    for (int i = i0; i < i1; i++)
      residual[i] += p0[i] + p1[i];
  } else {
    add_partials(e, p, residual, (size_t)i0, (size_t)i1);
  }
  double t2 = timed ? monotonic_seconds() : 0.0;
  /* 4. every worker of this rank finished reading every partial. Left early on abort, another worker may still be
   * reading a peer's partial, so the leader must not publish consumed (the peer would reuse the buffer). */
  if (!team_barrier(e->team[rank]))
    return;
  if (worker == 0)
    atomic_store_explicit(&own->consumed.value, g, memory_order_release);
  if (timed) {
    double *phase = own->phase_seconds;
    phase[0] += tb - t0;
    phase[1] += t1 - tb;
    phase[2] += t2 - t1;
    phase[3] += monotonic_seconds() - t2;
  }
}

/* Element range [*i0, *i1) of slice j of `elements` split `slices` ways: boundaries on cache lines (16 floats) of the
 * cache-line aligned buffers, the last slice to the end; a slice may be empty. */
static void slice_bounds(int elements, int slices, int j, size_t *i0, size_t *i1) {
  size_t line = 64 / sizeof(float);
  size_t a = (size_t)((long long)elements * j / slices) / line * line;
  size_t b = j + 1 == slices ? (size_t)elements : (size_t)((long long)elements * (j + 1) / slices) / line * line;
  *i0 = a;
  *i1 = b;
}

/* s[0..n) = the sum of the partials p[first .. first + group) at [c0, c0 + n), left to right: s_k of the fixed order */
static void group_sum(const float *const *p, int first, int group, float *s, size_t c0, size_t n) {
  const float *q = p[first] + c0;
  for (size_t j = 0; j < n; j++)
    s[j] = q[j];
  for (int r = first + 1; r < first + group; r++) {
    q = p[r] + c0;
    for (size_t j = 0; j < n; j++)
      s[j] += q[j];
  }
}

/* Waits for counter `which` (an offset into RankState) of the ranks first, first + step, ... (count of them) other than
 * `rank` to reach g; 0 on abort. */
static int wait_ranks(const Exchange *e, size_t which, int rank, int first, int step, int count, unsigned g) {
  for (int i = 0; i < count; i++) {
    int q = first + i * step;
    if (q != rank && !wait_at_least((const Counter *)((const char *)&e->rank[q] + which), g))
      return 0;
  }
  return 1;
}

/* LLAMA_PROFILE: adds the time since *t to *sum and restarts the lap; leader only. */
static void lap(int timed, double *t, double *sum) {
  if (timed) {
    double now = monotonic_seconds();
    *sum += now - *t;
    *t = now;
  }
}

void exchange_reduce_two_level(Exchange *e, int rank, int worker, int workers, float *residual, int elements) {
  check_reduction(e, rank, worker, workers, elements);
  if (workers_aborted())
    return;
  RankState *own = &e->rank[rank];
  Team *team = e->team[rank];
  const unsigned g = own->issued;
  const int group = e->group, groups = e->ranks / group, k = rank / group, j = rank % group;
  float *const *p = e->buffer[g & 1];
  int timed = worker == 0 && atomic_load_explicit(&e->timing, memory_order_relaxed);
  double t = timed ? monotonic_seconds() : 0.0, straggler = 0.0, wait = 0.0, work = 0.0, close = 0.0;
  /* every worker finished writing the local partial; left early on abort, ready is not published (as above) */
  if (!team_barrier(team))
    return;
  lap(timed, &t, &straggler);
  if (worker == 0)
    atomic_store_explicit(&own->ready.value, g, memory_order_release);
  size_t lo, hi;
  slice_bounds(elements, group, j, &lo, &hi);
  size_t w0 = lo + (hi - lo) * (size_t)worker / (size_t)workers;
  size_t w1 = lo + (hi - lo) * (size_t)(worker + 1) / (size_t)workers;
  enum { CHUNK = 64 };
  float sum[CHUNK];
  /* 1. Reduce-scatter in the group: s_k over this rank's slice, from the partials of its group only. With one group s_k
   * goes straight into the residual; with one rank per group s_k is the rank's own partial. The residual pointer the
   * group peers copy from is published with `updated`; no peer reads it between reductions (the closing wait below). */
  if (!wait_ranks(e, offsetof(RankState, ready), rank, k * group, 1, group, g))
    return;
  if (worker == 0 && own->residual != residual)
    own->residual = residual;
  lap(timed, &t, &wait);
  if (groups == 1 || group > 1)
    for (size_t c0 = w0; c0 < w1; c0 += CHUNK) {
      size_t n = w1 - c0 < CHUNK ? w1 - c0 : CHUNK;
      group_sum((const float *const *)p, k * group, group, sum, c0, n);
      if (groups == 1) {
        float *x = residual + c0;
        for (size_t i = 0; i < n; i++)
          x[i] += sum[i];
      } else {
        memcpy(p[rank] + c0, sum, n * sizeof(float)); /* in place: no other rank of the group reads this slice */
      }
    }
  lap(timed, &t, &work);
  /* 2. Across the groups: the sums s_0, s_1, ... of this slice, left to right, into the residual: one remote read per
   * element from each other group. */
  if (groups > 1) {
    size_t which = offsetof(RankState, ready);
    if (group > 1) {
      if (!team_barrier(team)) /* left early on abort: a member may still be writing its slice sum */
        return;
      if (worker == 0)
        atomic_store_explicit(&own->summed.value, g, memory_order_release);
      which = offsetof(RankState, summed);
      lap(timed, &t, &close);
    }
    if (!wait_ranks(e, which, rank, j, group, groups, g))
      return;
    lap(timed, &t, &wait);
    float total[CHUNK];
    for (size_t c0 = w0; c0 < w1; c0 += CHUNK) {
      size_t n = w1 - c0 < CHUNK ? w1 - c0 : CHUNK;
      const float *q = p[j] + c0;
      for (size_t i = 0; i < n; i++)
        total[i] = q[i];
      for (int m = 1; m < groups; m++) {
        q = p[m * group + j] + c0;
        for (size_t i = 0; i < n; i++)
          total[i] += q[i];
      }
      float *x = residual + c0;
      for (size_t i = 0; i < n; i++)
        x[i] += total[i];
    }
    lap(timed, &t, &work);
  }
  /* 3. All-gather in the group: the other slices of the residual, copied from the ranks that computed them. */
  if (group > 1) {
    if (!team_barrier(team)) /* left early on abort: a member may still be adding into its residual slice */
      return;
    if (worker == 0)
      atomic_store_explicit(&own->updated.value, g, memory_order_release);
    lap(timed, &t, &close);
    for (int m = 0; m < group; m++) {
      const RankState *peer = &e->rank[k * group + m];
      if (m == j || !wait_at_least(&peer->updated, g))
        continue;
      lap(timed, &t, &wait);
      size_t a, b;
      slice_bounds(elements, group, m, &a, &b);
      size_t c0 = a + (b - a) * (size_t)worker / (size_t)workers;
      size_t c1 = a + (b - a) * (size_t)(worker + 1) / (size_t)workers;
      if (c1 > c0)
        memcpy(residual + c0, peer->residual + c0, (c1 - c0) * sizeof(float));
      lap(timed, &t, &work);
    }
    if (workers_aborted())
      return;
  }
  /* every worker of this rank finished reading the peers' partials and residuals; left early on abort, consumed is not
   * published, because a member may still be reading */
  if (!team_barrier(team))
    return;
  if (worker == 0)
    atomic_store_explicit(&own->consumed.value, g, memory_order_release);
  lap(timed, &t, &close);
  /* The leader returns (and with it the team job) only once every group peer has copied this rank's residual slice:
   * from then on the caller may write its residual (the classifier normalizes it in place). */
  if (worker == 0 && group > 1 && !wait_ranks(e, offsetof(RankState, consumed), rank, k * group, 1, group, g))
    return;
  lap(timed, &t, &wait);
  if (timed) {
    double *phase = own->phase_seconds;
    phase[0] += straggler;
    phase[1] += wait;
    phase[2] += work;
    phase[3] += close;
  }
}

void exchange_rows_done(Exchange *e, int rank, int r0, int r1) {
  unsigned g = e->rank[rank].issued;
  atomic_uint *flags = e->flags[rank];
  for (int i = r0; i < r1; i++)
    atomic_store_explicit(&flags[i], g, memory_order_release);
}

/* Waits for the generation flags of rows [i0, i1) to reach g; 0 on abort. */
static int wait_rows(const atomic_uint *flags, int i0, int i1, unsigned g) {
  for (int i = i0; i < i1; i++)
    for (unsigned spins = 0; (int)(atomic_load_explicit(&flags[i], memory_order_acquire) - g) < 0; spins++) {
      if (workers_aborted())
        return 0;
      if (spins < SPIN_LIMIT)
        relax();
      else
        sched_yield();
    }
  return 1;
}

void exchange_reduce_add_flags(Exchange *e, int rank, int worker, int workers, float *residual, int elements) {
  check_reduction(e, rank, worker, workers, elements);
  if (workers_aborted())
    return;
  unsigned g = e->rank[rank].issued;
  int i0 = (int)((long long)elements * worker / workers), i1 = (int)((long long)elements * (worker + 1) / workers);
  if (!wait_rows(e->flags[rank], i0, i1, g))
    return;
  for (int q = 0; q < e->ranks; q++)
    if (q != rank && !wait_rows(e->flags[q], i0, i1, g))
      return;
  float *const *p = e->buffer[g & 1];
  if (e->ranks == 2) {
    const float *p0 = p[0], *p1 = p[1];
    for (int i = i0; i < i1; i++)
      residual[i] += p0[i] + p1[i];
  } else {
    add_partials(e, p, residual, (size_t)i0, (size_t)i1);
  }
}

void exchange_reduce_finish(Exchange *e, int rank) {
  exchange_check_rank(e, rank);
  RankState *own = &e->rank[rank];
  atomic_store_explicit(&own->consumed.value, own->issued, memory_order_release);
}

/* Member `worker`'s part [*c0, *c1) of the element range [lo, hi), lo on a cache line: inner boundaries rounded down to
 * a cache line (16 floats), so members of one rank never share a line of what they write; a part may be empty. */
static void member_bounds(size_t lo, size_t hi, int worker, int workers, size_t *c0, size_t *c1) {
  size_t line = 64 / sizeof(float), n = hi - lo;
  *c0 = worker ? (lo + n * (size_t)worker / (size_t)workers) / line * line : lo;
  *c1 = worker + 1 == workers ? hi : (lo + n * (size_t)(worker + 1) / (size_t)workers) / line * line;
}

/* Waits until every member of rank q whose part of [lo, hi) meets [c0, c1) has published `which` (an offset into
 * MemberState) = g; returns one such member's state (NULL when the range is empty), or NULL on abort with *ok = 0. */
static const MemberState *wait_members(const Exchange *e, size_t which, int q, size_t lo, size_t hi, size_t c0,
                                       size_t c1, unsigned g, int *ok) {
  const MemberState *any = NULL;
  int workers = team_size(e->team[q]);
  for (int w = 0; w < workers && c1 > c0; w++) {
    size_t a, b;
    member_bounds(lo, hi, w, workers, &a, &b);
    if (b <= c0 || a >= c1 || b <= a)
      continue;
    const MemberState *m = &e->member[q][w];
    if (!wait_at_least((const Counter *)((const char *)m + which), g)) {
      *ok = 0;
      return NULL;
    }
    any = m;
  }
  return any;
}

void exchange_reduce_two_level_flags(Exchange *e, int rank, int worker, int workers, float *residual, int elements) {
  check_reduction(e, rank, worker, workers, elements);
  if (workers_aborted())
    return;
  const unsigned g = e->rank[rank].issued;
  const int group = e->group, groups = e->ranks / group, k = rank / group, j = rank % group;
  float *const *p = e->buffer[g & 1];
  size_t lo, hi, c0, c1;
  slice_bounds(elements, group, j, &lo, &hi);
  member_bounds(lo, hi, worker, workers, &c0, &c1);
  MemberState *own = group > 1 ? &e->member[rank][worker] : NULL;
  enum { CHUNK = 64 };
  float sum[CHUNK];
  /* 1. Reduce-scatter in the group: s_k over this member's part of the rank's slice, as soon as the producers of those
   * rows, on every rank of the group, have flagged them. With one group s_k goes into the residual; with one rank per
   * group s_k is the rank's partial itself, flagged by its rows. */
  for (int m = 0; m < group; m++)
    if (!wait_rows(e->flags[k * group + m], (int)c0, (int)c1, g))
      return;
  if (groups == 1 || group > 1)
    for (size_t a = c0; a < c1; a += CHUNK) {
      size_t n = c1 - a < CHUNK ? c1 - a : CHUNK;
      group_sum((const float *const *)p, k * group, group, sum, a, n);
      if (groups == 1) {
        float *x = residual + a;
        for (size_t i = 0; i < n; i++)
          x[i] += sum[i];
      } else {
        memcpy(p[rank] + a, sum, n * sizeof(float)); /* in place: no other rank of the group reads this slice */
      }
    }
  /* 2. Across the groups: the slice sums s_0, s_1, ... of this part, left to right, into the residual: one remote read
   * per element from each other group, as soon as the members that summed it there have published it. */
  if (groups > 1) {
    if (own)
      atomic_store_explicit(&own->summed.value, g, memory_order_release);
    for (int m = 0; m < groups; m++) {
      int q = m * group + j, ok = 1;
      if (q == rank)
        continue;
      if (group > 1)
        wait_members(e, offsetof(MemberState, summed), q, lo, hi, c0, c1, g, &ok);
      else
        ok = wait_rows(e->flags[q], (int)c0, (int)c1, g);
      if (!ok)
        return;
    }
    float total[CHUNK];
    for (size_t a = c0; a < c1; a += CHUNK) {
      size_t n = c1 - a < CHUNK ? c1 - a : CHUNK;
      const float *q = p[j] + a;
      for (size_t i = 0; i < n; i++)
        total[i] = q[i];
      for (int m = 1; m < groups; m++) {
        q = p[m * group + j] + a;
        for (size_t i = 0; i < n; i++)
          total[i] += q[i];
      }
      float *x = residual + a;
      for (size_t i = 0; i < n; i++)
        x[i] += total[i];
    }
  }
  if (group == 1)
    return;
  /* 3. All-gather in the group: this member's part of every other slice of the residual, copied from the rank that
   * computed it once its members there have published it. */
  if (own->residual != residual) /* written before the release below; no peer reads it between reductions */
    own->residual = residual;
  atomic_store_explicit(&own->updated, g, memory_order_release);
  for (int m = 0; m < group; m++) {
    int q = k * group + m, ok = 1;
    if (m == j)
      continue;
    size_t a, b, d0, d1;
    slice_bounds(elements, group, m, &a, &b);
    member_bounds(a, b, worker, workers, &d0, &d1);
    const MemberState *peer = wait_members(e, offsetof(MemberState, updated), q, a, b, d0, d1, g, &ok);
    if (!ok)
      return;
    if (peer)
      memcpy(residual + d0, peer->residual + d0, (d1 - d0) * sizeof(float));
  }
}

int exchange_reduce_two_level_finish(Exchange *e, int rank) {
  exchange_reduce_finish(e, rank);
  const unsigned g = e->rank[rank].issued;
  const int group = e->group, k = rank / group;
  return group == 1 || wait_ranks(e, offsetof(RankState, consumed), rank, k * group, 1, group, g);
}

int exchange_block_capacity(const Exchange *e) {
  return e->elements_max;
}

void exchange_blocks_done(Exchange *e, int rank, int b0, int b1) {
  exchange_rows_done(e, rank, b0, b1);
}

int exchange_block_ready(const Exchange *e, int rank, int b) {
  exchange_check_rank(e, rank);
  unsigned g = e->rank[rank].issued;
  for (int q = 0; q < e->ranks; q++)
    if (q != rank && (int)(atomic_load_explicit(&e->flags[q][b], memory_order_acquire) - g) < 0)
      return 0;
  return 1;
}

int exchange_block_wait(const Exchange *e, int rank, int b) {
  exchange_check_rank(e, rank);
  unsigned g = e->rank[rank].issued;
  for (int q = 0; q < e->ranks; q++)
    if (q != rank && !wait_rows(e->flags[q], b, b + 1, g))
      return 0;
  return 1;
}

void exchange_buffers(const Exchange *e, int rank, const float **p0, const float **p1) {
  exchange_check_rank(e, rank);
  if (e->ranks != 2)
    fail("exchange_buffers gives two partials, the exchange has %d ranks (use exchange_buffers_all)", e->ranks);
  unsigned g = e->rank[rank].issued;
  *p0 = e->buffer[g & 1][0];
  *p1 = e->buffer[g & 1][1];
}

void exchange_buffers_all(const Exchange *e, int rank, const float **p) {
  exchange_check_rank(e, rank);
  unsigned g = e->rank[rank].issued;
  for (int r = 0; r < e->ranks; r++)
    p[r] = e->buffer[g & 1][r];
}

void exchange_add_span(const Exchange *e, int rank, float *residual, size_t at, int count) {
  exchange_check_rank(e, rank);
  float *const *p = e->buffer[e->rank[rank].issued & 1];
  if (e->ranks == 2) {
    float *x = residual + at;
    const float *a = p[0] + at, *b = p[1] + at;
    for (int c = 0; c < count; c++)
      x[c] += a[c] + b[c];
    return;
  }
  if (count > 0)
    add_partials(e, p, residual, at, at + (size_t)count);
}

void exchange_set_timing(Exchange *e, int on) {
  atomic_store_explicit(&e->timing, on, memory_order_relaxed);
}

void exchange_timing_detail(const Exchange *e, int rank, double seconds[5]) {
  exchange_check_rank(e, rank);
  memcpy(seconds, e->rank[rank].phase_seconds, sizeof(e->rank[rank].phase_seconds));
}
