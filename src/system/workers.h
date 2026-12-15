#ifndef LLAMA_WORKERS_H
#define LLAMA_WORKERS_H

#include "system/numa.h"

/* Persistent worker teams: the only scheduler. Threads are created once (pool_start) and wait for jobs; the caller
 * of team_run is worker 0 of its team and does its share instead of sleeping. Workers synchronize with a
 * generation-counted barrier built on C11 atomics: they spin for a bounded time, then sched_yield. Workers must not
 * touch the engine's global accounting (memory_alloc, metrics); only the coordinator thread does. */
typedef struct Team Team;
typedef void (*RowFn)(const void *job, int r0, int r1);
typedef void (*TeamFn)(const void *job, int worker, int workers);

enum { POOL_TEAMS_MAX = 16 };
typedef struct {
  int teams;                       /* 1..POOL_TEAMS_MAX */
  int threads[POOL_TEAMS_MAX];     /* per team, leader included */
  const int *cpus[POOL_TEAMS_MAX]; /* one CPU id per thread, in worker order; NULL = unpinned */
} PoolConfig;

void kernels_pool_config(PoolConfig *config);
void pool_start(const PoolConfig *config); /* once, at load; fails on a bad configuration */
void pool_stop(void);                      /* joins every worker; a no-op when called from a pool thread */
Team *pool_team(int index);                /* NULL when not started */
int team_size(const Team *team);
int team_index(const Team *team); /* team id: the rank of the tensor-parallel engine */

/* Runs fn(job, worker, workers) on every member and returns after all have finished. Not reentrant. */
void team_run(Team *team, TeamFn fn, const void *job);
/* Splits [0, rows) into one contiguous, balanced range per member. */
void team_parallel_rows(Team *team, int rows, RowFn fn, const void *job);
/* Barrier among all members; only valid inside a TeamFn. Returns 1 once every member has arrived, or 0 when it left
 * early because of workers_abort: then members may not have arrived, and nothing they write before the barrier may be
 * read or published. */
int team_barrier(Team *team);

/* Pinning evidence. team_worker_cpu is the CPU the worker's affinity mask was read back as (-1 when it is not a
 * single CPU, or unpinned); team_affinity_verified is 1 when every worker was pinned and read back as assigned. */
int team_worker_cpu(const Team *team, int worker);
/* Pins the calling thread to the CPU of worker 0 of `team` (a no-op for an unpinned team) and returns the CPU it reads
 * back as, or -1. The leader of a team is whichever thread calls team_run, so each such thread must adopt its team:
 * pool_start pins its caller to every team in turn and leaves it on team 0, and a thread created later inherits that
 * single-CPU mask. The CPU the calling thread is running on (-1 when unknown) is cpu_current(). */
int team_adopt_leader(Team *team);
int cpu_current(void);

/* What the report records about each team. It is filled at pool_start and survives pool_stop. */
enum { TEAM_SUMMARY_THREADS = 1024 };
typedef struct {
  int index, threads, pinned, verified;
  int assigned[TEAM_SUMMARY_THREADS], observed[TEAM_SUMMARY_THREADS]; /* CPU ids; -1 unpinned or unknown */
} TeamSummary;
int pool_summary_count(void);
const TeamSummary *pool_summary(int index);
int team_affinity_verified(const Team *team);

/* ---- Reduction across ranks (B4) -------------------------------------------------------------------------------
 * N ranks, one per team of the pool (rank = team index, N = the pool's team count when the exchange is created), each
 * write a partial output; every rank adds the sum of all N partials to its own residual once. Consecutive ranks form
 * groups of `group` ranks, the ranks of one socket. Every rank and every form adds in one fixed operand order:
 *   s_k = ((p_{k,0}[i] + p_{k,1}[i]) + p_{k,2}[i]) + ...      left to right over the ranks of group k
 *   residual_r[i] += ((s_0 + s_1) + s_2) + ...                left to right over the groups
 * so the residual copies of all ranks stay bitwise identical. For two ranks this is residual[i] += p_0[i] + p_1[i],
 * whether they form one group or two; one rank adds its own partial. The barrier, flag and block forms are flat: each
 * rank reads every rank's whole partial. The two-level form (below) reads a slice of the group's partials and one
 * slice sum per other group.
 * Per reduction (generation g, counted per exchange from 1), barrier form:
 *   1. the coordinator of rank r calls exchange_partial: it waits until every other rank has consumed the buffer's
 *      previous occupant (generation g - 2), then returns partial_r[g & 1] for the local projection to write;
 *   2. the team meets a local barrier, the leader publishes ready_r = g (release);
 *   3. every worker waits for ready_q >= g of every other rank q (acquire), then adds its disjoint element range of all
 *      N partials;
 *   4. after a second local barrier the leader publishes consumed_r = g (release).
 * A barrier left early on abort (team_barrier returns 0) ends the reduction there: the leader publishes neither ready_r
 * nor consumed_r, because a member may still be writing the partial or reading another rank's.
 * Each rank writes only its own residual. Every rank's ready and consumed sit on 64-byte lines of their own. The ranks'
 * coordinators run concurrently (each is worker 0 of its own team, so every team but the caller's needs a thread of its
 * own to call team_run). */
typedef struct Exchange Exchange;

/* Bytes a rank's partial buffers and flags occupy; a region passed to exchange_create must hold at least this. */
size_t exchange_region_bytes(size_t elements_max);
/* Needs a started pool; its team count is the number of ranks N (1..POOL_TEAMS_MAX). rank_regions (NULL, or N entries,
 * NULL entries = heap) holds each rank's buffers and is owned by the caller, who releases it only after
 * exchange_destroy. `group` is the number of ranks per socket; N must be a multiple of it. */
Exchange *exchange_create(int elements_max, NumaRegion *const rank_regions[], int group);
int exchange_ranks(const Exchange *exchange);
int exchange_group(const Exchange *exchange);
/* Waits for the last consumed acknowledgment of every rank (or the abort flag), then frees the exchange. */
void exchange_destroy(Exchange *exchange);
/* Once per reduction, by the coordinator of `rank`, before the job that writes the partial; blocks until the buffer is
 * free. Returns NULL after an abort. Calls for one rank must alternate with the reduction of that generation. */
float *exchange_partial(Exchange *exchange, int rank);
/* Called by every worker of `rank` inside a TeamFn, after the local projection wrote `elements` values to the pointer
 * exchange_partial returned. A no-op after an abort. */
void exchange_reduce_add(Exchange *exchange, int rank, int worker, int workers, float *residual, int elements);
/* Flag form of the reduction (decode's fused Wo/W2 projection in tp.c): no team barrier at all. Each rank keeps one
 * generation flag per output row next to its partial buffers. A member that finished output rows [r0, r1) of the
 * partial calls exchange_rows_done (the kernels' RowsDoneFn, with the Exchange and rank as context via a thin wrapper);
 * then, for its own add range, exchange_reduce_add_flags waits for the flags of those rows of ALL ranks (its own
 * included) and adds, so it starts as soon as the producers of its rows are done and never waits for the rest of the
 * team. Partial buffer reuse is still guarded by `consumed`, which the rank's coordinator publishes with
 * exchange_reduce_finish after the team job has joined (every add of the generation is then finished). Same arithmetic
 * and operand order as exchange_reduce_add. The generation is that of the last exchange_partial of the rank. Do not mix
 * the forms within one generation. */
void exchange_rows_done(Exchange *exchange, int rank, int r0, int r1);
void exchange_reduce_add_flags(Exchange *exchange, int rank, int worker, int workers, float *residual, int elements);
void exchange_reduce_finish(Exchange *exchange, int rank);
/* Block form (the batched Wo/W2, interleaved with the projection; tp.c): the flags count stored blocks of the partial
 * instead of rows, numbered as the producer's GEMM numbers them (every rank uses the same numbering). A worker that
 * stored blocks [b0, b1) of its rank's partial calls exchange_blocks_done; exchange_block_ready (non-blocking) and
 * exchange_block_wait (0 on abort) tell whether EVERY OTHER rank stored block b of this generation. exchange_add_span
 * adds `count` elements at element offset `at` of all partials of this generation to residual[at..], in the fixed
 * order; exchange_buffers_all gives those N partials, and exchange_buffers the two of a two-rank exchange (it fails
 * for any other rank count), whose add residual += p0 + p1 is the same order. exchange_reduce_finish closes the
 * generation as in the flag form. Blocks must not exceed exchange_block_capacity. */
int exchange_block_capacity(const Exchange *exchange);
void exchange_blocks_done(Exchange *exchange, int rank, int b0, int b1);
int exchange_block_ready(const Exchange *exchange, int rank, int b);
int exchange_block_wait(const Exchange *exchange, int rank, int b);
void exchange_add_span(const Exchange *exchange, int rank, float *residual, size_t at, int count);
void exchange_buffers_all(const Exchange *exchange, int rank, const float **p);
void exchange_buffers(const Exchange *exchange, int rank, const float **p0, const float **p1);
/* Two-level form (the batched Wo/W2 after the projection, design 4.4 step 2): the same operand order, so the residual
 * is bitwise that of the flat forms, but each rank reads the whole partial of no other rank. Group k's elements are
 * split into `group` slices on cache-line boundaries; rank (k, j) = k * group + j owns slice j.
 *   1. reduce-scatter in the group: rank (k, j) adds the slice of the group's partials, s_k, left to right, and stores
 *      it in place over the same slice of its own partial (only it reads that slice of its partial in the group);
 *   2. across the groups: it reads the slice sums of rank (m, j) of every other group m (the only cross-socket read,
 *      one per element) and adds residual += (s_0 + s_1) + ... over its slice; with one group step 1 adds s_0 to the
 *      residual directly, with one rank per group s_k is the rank's partial itself;
 *   3. all-gather in the group: it copies the other slices of the residual from the residuals of its group's ranks.
 * Called by every worker of `rank` inside a TeamFn, as exchange_reduce_add (and in its place). Every rank's `residual`
 * must be bitwise the same before the reduction. Its group peers copy its slice of it in step 3; the leader returns
 * only after every group peer published `consumed` for the generation, so once the team job has joined the caller may
 * write the residual again. A partial is read by its group (step 1) and by the ranks of its slice in the other groups
 * (step 2), both before their `consumed`, so the reuse rule of exchange_partial covers the in-place sums. A no-op
 * after an abort. */
void exchange_reduce_two_level(Exchange *exchange, int rank, int worker, int workers, float *residual, int elements);
/* Two-level flag form (decode's fused Wo/W2 with LLAMA_TP_DECODE_REDUCE=two-level, tp.c): the three steps of the
 * two-level form with the flag form's synchronization, no team barrier. Each member owns a part of its rank's slice
 * (inner boundaries on cache lines): step 1 waits for the row flags of that part on the ranks of its group, step 2 for
 * the members of the other groups' rank of the same slice that summed that part (per-member counters), step 3 for the
 * group peers' members that updated the parts of their slices it copies. Same arithmetic and operand order as every
 * other form, so the residual is bitwise theirs. Called by every member of `rank` inside the team job that wrote the
 * partial rows (exchange_rows_done), in place of exchange_reduce_add_flags; the coordinator closes the generation with
 * exchange_reduce_two_level_finish after the job has joined: it publishes `consumed` and waits until every group peer
 * has copied this rank's residual slice, so the caller may write the residual again (0 on abort). Do not mix the forms
 * within one generation. With one rank per group it is the flag form's reads in the fixed order. */
void exchange_reduce_two_level_flags(Exchange *exchange, int rank, int worker, int workers, float *residual,
                                     int elements);
int exchange_reduce_two_level_finish(Exchange *exchange, int rank);
/* With timing on (LLAMA_PROFILE), the leader of each rank accumulates where its reductions spend time:
 * seconds[0] waiting for the team's last partial write (the slowest member of the rank),
 * [1] waiting for every other rank's partial, [2] adding, [3] the closing barrier, [4] waiting for a free partial
 * buffer in exchange_partial. In the two-level form [1] holds every wait for another rank (partials, slice sums,
 * residual slices), [2] the adds and the copies of step 3, [3] the barriers between the steps and the closing one.
 * Leader only. Read it only while no reduction is running. */
void exchange_set_timing(Exchange *exchange, int on);
void exchange_timing_detail(const Exchange *exchange, int rank, double seconds[5]);

/* fail() sets this before running exit handlers, so no wait loop outlives the memory it spins on. After it, stop
 * the pool; barrier and exchange state is not consistent any more. workers_abort_clear is for tests only. */
void workers_abort(void);
int workers_aborted(void);
void workers_abort_clear(void);

#endif
