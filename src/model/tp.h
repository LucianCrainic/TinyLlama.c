#ifndef LLAMA_TP_H
#define LLAMA_TP_H

#include "model/loader.h"
#include "core/runtime.h"
#include "model/shards.h"

/* The shard engine: the one forward pass of both executables (F3). One rank runs it with S = 1, where every shard is
 * a whole tensor viewed in the loader's weight store and Wo/W2 add straight into the residual (tp_create_local).
 * Several ranks run it tensor-parallel (B5, B6): one model instance split into rank-owned shards, each run by its own
 * worker team, with two cross-rank reductions per layer (B4). A rank is a memory domain (LLAMA_TP_UNIT=domain, the
 * default) or a socket (LLAMA_TP_UNIT=socket); on a Quadrant node the two are the same, so the ranks are the sockets
 * of LLAMA_SOCKETS=2 (tp_layout). It runs on worker teams and a topology with as many ranks (real, or
 * LLAMA_TOPOLOGY=virtual:SxT / virtual:PxDxT where the teams are unpinned and the regions portable).
 *
 * The caller is the coordinator of rank 0 (worker 0 of team 0); threads of this module are the coordinators of ranks
 * 1 .. S - 1 (worker 0 of their teams). Each coordinator drives its team with the ordinary kernels
 * (kernels_set_thread_team), the ranks meet in exchange_reduce_add after Wo and W2, and the classifier writes each
 * rank's vocabulary range into one logits buffer. Every residual copy stays bitwise identical (the operand order of
 * the reduction is fixed); LLAMA_TP_CHECK=1 compares every rank's against rank 0's after every layer (with
 * LLAMA_TP_RESIDUAL=split, the gathered W1/W3 inputs of a batch). */
typedef struct Tp Tp;

/* Packed copies of the seven per-layer matrices of every shard for the AMX tiles (D1), built at load into a ROLE_PACKED
 * region on the shard's own node: BF16 (LLAMA_PRECISION=bf16, FP32 checkpoints) or int8 (AMX-INT8, W8A8). The shards
 * stay: decode reads them. */
typedef enum { TP_PACK_NONE, TP_PACK_BF16, TP_PACK_INT8 } TpPack;

/* LLAMA_SOCKETS validated (1 or 2). Unset, it is 2 on a discovered topology whose two sockets each have an allowed HBM
 * node (tp_hbm_pair), unless LLAMA_TOPOLOGY or LLAMA_PLACEMENT=file|ddr is set; else 1. Resolved once per process, at
 * the first call (kernels_backend_init, before any worker is pinned). */
int tp_sockets_requested(void);
/* Every rank of the default two-socket layout has an HBM node in this job's allowed memory set: both sockets on a
 * Quadrant node, every used domain of both sockets with LLAMA_TP_UNIT=domain on a sub-NUMA node. */
int tp_hbm_pair(void);

/* One rank of the layout: its socket, its memory domain, its cores and its nodes. */
typedef struct {
  int socket; /* index in Topology.socket[] */
  int domain; /* index in Topology.domain[], or -1 when the rank is its whole socket (Quadrant, LLAMA_TP_UNIT=socket,
               * one rank) or no topology was consulted */
  int ncpus;  /* 0 when no topology was consulted: the team runs on the process affinity */
  const int *cpus;              /* NULL when virtual or not consulted */
  int ddr_node, hbm_node;       /* -1 when absent, virtual, or a socket rank of a sub-NUMA node */
  int ddr_allowed, hbm_allowed; /* the node is in this job's allowed memory set */
  size_t ddr_bytes, hbm_bytes;  /* node MemTotal, informational; the sum over the set of an interleaved rank */
  /* A socket rank of a sub-NUMA node (LLAMA_TP_UNIT=socket, or one rank that is a whole socket): its regions of each
   * tier interleave over the allowed nodes of that tier of its socket's domains (numa_socket_nodes), and its HBM budget
   * is the sum of those nodes' (placement_hbm_budget_for_nodes). Never on a Quadrant node or a virtual topology. */
  int interleave;
  NodeSet ddr_set, hbm_set; /* empty unless interleave */
} TpRankLayout;

/* The ranks of this process, resolved once (kernels_pool_config) from LLAMA_SOCKETS, LLAMA_TP_UNIT=domain|socket and
 * LLAMA_DOMAINS_PER_SOCKET=1|2|4. Unit socket: ranks = sockets. Unit domain: ranks = sockets x D, where D is the knob
 * (each used socket must have that many allowed domains) or, unset, every allowed domain of each socket on two
 * sockets (equal counts) and 1 on one. Ranks are numbered socket-major: rank = socket x D + domain of the socket. One
 * rank is the one-rank engine (tp_create_local), on the process affinity unless the topology was consulted. */
typedef struct {
  int sockets, domains_per_socket, ranks;
  int unit_domain; /* LLAMA_TP_UNIT=domain */
  int group;       /* ranks per group of the reduction's operand order (exchange_create): D, or 1 for unit socket */
  /* Every rank is a whole socket of a Quadrant node (or of virtual:SxT, or the process affinity): one or two sockets as
   * the engine always ran them, whose messages name the sockets as they always did. 0 when the ranks are memory
   * domains or sockets of a sub-NUMA node. */
  int quadrant;
  const Topology *topology; /* NULL when no topology was consulted */
  TpRankLayout rank[SHARD_RANKS_MAX];
} TpLayout;
const TpLayout *tp_layout(void);
/* LLAMA_TP_UNIT validated, resolved once per process: "domain" (the default) or "socket". */
const char *tp_unit_name(void);
/* Fails, with the reason and the knob to change, unless every rank of the layout can bind its regions to its own
 * node of `placement` (file, ddr or hbm), or interleave them over its own node set (TpRankLayout.interleave); `mode`
 * is the LLAMA_PLACEMENT that asked for it. */
void tp_check_placement(const TpLayout *layout, const char *placement, const char *mode);

/* LLAMA_TP_BATCH_REDUCE validated, resolved for the engine created (the value asked for before one exists):
 * "interleaved" adds each stored block of the multi-rank batched W8A8 Wo and W2 partials into the residual while the
 * projection still runs, "barrier" reduces after the whole projection (the way back); both are flat, every rank reads
 * every partial. "two-level" reduces after the projection within each socket's group of ranks first, then across the
 * sockets, then copies within the group. Unset: interleaved on up to two ranks or one rank per socket, two-level on
 * more ranks per socket; two-level asked for where there is no group runs interleaved. Bitwise the same residual in
 * every mode. */
const char *tp_batch_reduce_name(void);
/* LLAMA_TP_DECODE_REDUCE validated, resolved per engine as tp_batch_reduce_name: decode's fused Wo/W2 reduction, "flat"
 * (every rank reads every rank's partial) or "two-level" (within each socket's group first, then one slice sum per
 * other socket, then copies within the group). Unset: two-level above two ranks with several per socket, else flat;
 * two-level asked for where there is no group runs flat. Bitwise the same residual in both forms. */
const char *tp_decode_reduce_name(void);
/* LLAMA_TP_RESIDUAL validated, resolved once per process: "full" (the default) keeps every residual row on every rank
 * of the batched forward; "split" (the sequence-parallel residual, two-rank W8A8 with the interleaved reduction)
 * keeps each row on one rank, all-gathers the quantized rows before QKV and W1/W3 and reduce-scatters Wo and W2.
 * Bitwise the same logits in both modes; configurations that cannot split (one rank, FP32, the barrier reduction,
 * row-split Wo/W2) keep the full residual, and more than two ranks are refused. */
const char *tp_residual_name(void);

/* Plans the shards, reserves and loads the regions, and starts the coordinators of ranks 1 .. S - 1. The pool must
 * hold one team per rank of tp_layout. `quantized` selects the Q8_0 path with group size gs; fp32_activations is W8A32
 * (LLAMA_Q8_ACTIVATIONS=fp32).
 */
Tp *tp_create_planned(const Model *model, const TensorManifest *m, int fd, int quantized, int gs, int fp32_activations,
                      TpPack pack, int plan_only);
void tp_placement_report(FILE *f);
/* The HBM budget of `rank`, for the report: the plan's effective one (placement_plan.nodes[].budget_bytes, bounded by
 * the nodes' MemTotal) when a plan exists, else placement_rank_hbm_budget as the engine recorded it at creation. -1 when
 * neither is known. */
int tp_rank_hbm_budget(int rank, size_t *bytes);
/* The distinct nodes the placement plan gives the arenas of `rank`, ascending, at most `capacity`; their count, or -1
 * without a plan or for a rank it does not have. */
int tp_placement_rank_nodes(int rank, int *nodes, int capacity);
float *tp_all_logits(Tp *tp, int rows);
Tp *tp_create(const Config *p, const TensorManifest *m, int fd, int quantized, int gs, int fp32_activations,
              int max_batch, TpPack pack);
/* One rank: the shards are views into `store` (which must outlive the engine), the KV caches and work buffers live in
 * the loader's run memory and the packed copies in its packed store, so LLAMA_PLACEMENT=file|ddr|hbm places them as
 * before (A4, A5, C5). Runs on the calling thread and the default worker team. */
Tp *tp_create_local(const Config *p, const TensorManifest *m, const WeightStore *store, int quantized, int gs,
                    int fp32_activations, int max_batch, TpPack pack);
/* One token at `pos`. With `logits` 0 the final norm and classifier are skipped (a prompt row whose logits nobody asked
 * for) and NULL is returned. */
float *tp_forward(Tp *tp, int token, int pos, int logits);
/* D1: `count` consecutive positions from pos0 in one pass over the weights (FP32 and W8A8; W8A32 stays per token,
 * so its capacity is 1).
 * Same return contract as engine_forward_batch: LAST one row, ALL count rows, NONE NULL; the storage belongs to tp. */
float *tp_forward_batch(Tp *tp, const int *tokens, int count, int pos0, LogitsWanted want);
#ifdef LLAMA_ENABLE_SYNTHETIC_KV
/* Synthetic-K/V builds only (see engine_synthetic_kv). */
void tp_synthetic_kv(Tp *tp, int positions);
#endif
/* Switches the exchange's own clock (a no-op on one rank); LLAMA_PROFILE alone only decides it at creation. */
void tp_set_exchange_timing(Tp *tp, int enabled);

/* Accounting of every rank's KV caches; with `verify`, also a page-placement query of every cache (A5's evidence). */
void tp_kv_stats(Tp *tp, int position, int verify, KvStats *out);
/* Region sizes, exposed for tests/unit/sizing.c. Per-rank ROLE_WORK bytes for `rows` activation rows at two ranks and
 * at `ranks` ranks (what tp_create reserves), and the bytes of one rank's exchange region for `rows` rows (the same at
 * any rank count: a rank's partial is always rows x dim). */
size_t tp_work_bytes(const Config *p, int quantized, int gs, int rows);
size_t tp_work_bytes_ranks(const Config *p, int ranks, int quantized, int gs, int rows);
size_t tp_exchange_bytes(const Config *p, int rows);

void tp_free(Tp *tp);

#endif
