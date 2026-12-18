/* Dump the discovered topology as JSON; used by tests (sysfs fixtures) and by the cluster check (real machine).
 *   numa_probe                          real /sys, real affinity and allowed nodes, LLAMA_TOPOLOGY
 *   numa_probe --sysfs ROOT [--topology SPEC] [--cpus LIST] [--mems LIST]
 *   either form: [--sockets N] [--placement file|ddr|hbm] checks that the layout can run;
 *                [--domain N] --placement P checks domain N (an index into "domains") instead
 *   either form: --socket N [--placement P] prints, instead of the topology, the nodes socket N as one rank interleaves
 *                its regions over ({"socket": N, "ddr_nodes": [...], "hbm_nodes": [...]}) and checks P for it
 *   numa_probe --defaults 1             the engine's socket count and placement for this environment (LLAMA_SYSFS_ROOT
 *                                       stands in for /sys), as {"sockets": N, "placement": "..."}; with --sysfs,
 *                                       --cpus or --mems, the engine discovers from those instead */
#include "model/loader.h"
#include "system/numa.h"
#include "core/runtime.h"
#include "model/tp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_list(const int *values, int n) {
  putchar('[');
  for (int i = 0; i < n; i++)
    printf("%s%d", i ? ", " : "", values[i]);
  putchar(']');
}

static void print_topology(const Topology *t) {
  printf("{\n  \"classification\": \"%s\",\n  \"nsockets\": %d,\n  \"max_node\": %d,\n",
         numa_class_name(t->classification), t->nsockets, t->max_node);
  printf("  \"mems_allowed_list\": \"%s\",\n  \"proc_mems_allowed_list\": \"%s\",\n  \"mems_allowed\": [",
         t->mems_allowed_list, t->proc_mems_allowed_list);
  int first = 1;
  for (int n = 0; n <= t->max_node; n++)
    if (t->mems_allowed[n / (8 * sizeof(unsigned long))] >> (n % (8 * sizeof(unsigned long))) & 1) {
      printf("%s%d", first ? "" : ", ", n);
      first = 0;
    }
  printf("],\n  \"sockets\": [\n");
  for (int s = 0; s < t->nsockets; s++) {
    const SocketTopo *k = &t->socket[s];
    printf("    {\"package\": %d, \"ncpus\": %d, \"cpus\": ", k->package, k->ncpus);
    if (k->cpus)
      print_list(k->cpus, k->ncpus);
    else
      printf("null");
    printf(", \"ddr_node\": %d, \"hbm_node\": %d, \"ddr_allowed\": %s, \"hbm_allowed\": %s, \"ddr_bytes\": %zu, "
           "\"hbm_bytes\": %zu, \"ndomains\": %d, \"first_domain\": %d}%s\n",
           k->ddr_node, k->hbm_node, k->ddr_allowed ? "true" : "false", k->hbm_allowed ? "true" : "false", k->ddr_bytes,
           k->hbm_bytes, k->ndomains, k->first_domain, s + 1 < t->nsockets ? "," : "");
  }
  printf("  ],\n  \"clustering\": \"%s\",\n  \"ndomains\": %d,\n  \"domains\": [\n",
         numa_clustering_name(t->clustering), t->ndomains);
  for (int d = 0; d < t->ndomains; d++) {
    const DomainTopo *k = &t->domain[d];
    printf("    {\"package\": %d, \"socket\": %d, \"ddr_node\": %d, \"hbm_node\": %d, \"ncpus\": %d, \"cpus\": ",
           k->package, k->socket, k->ddr_node, k->hbm_node, k->ncpus);
    if (k->cpus)
      print_list(k->cpus, k->ncpus);
    else
      printf("null");
    printf(", \"ddr_allowed\": %s, \"hbm_allowed\": %s, \"ddr_bytes\": %zu, \"hbm_bytes\": %zu}%s\n",
           k->ddr_allowed ? "true" : "false", k->hbm_allowed ? "true" : "false", k->ddr_bytes, k->hbm_bytes,
           d + 1 < t->ndomains ? "," : "");
  }
  printf("  ]\n}\n");
}

int main(int argc, char **argv) {
  NumaInputs in = {0};
  const char *placement = NULL;
  int sockets = 0, defaults = 0, domain = -1, socket = -1;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) {
      fprintf(stderr, "usage: numa_probe [--sysfs ROOT] [--topology SPEC] [--cpus LIST] [--mems LIST] [--sockets N] "
                      "[--placement P] [--domain N] [--socket N]\n");
      return 2;
    }
    if (!strcmp(argv[i], "--sysfs"))
      in.sysfs_root = argv[i + 1];
    else if (!strcmp(argv[i], "--topology"))
      in.spec = argv[i + 1];
    else if (!strcmp(argv[i], "--cpus"))
      in.allowed_cpus = argv[i + 1];
    else if (!strcmp(argv[i], "--mems"))
      in.allowed_mems = argv[i + 1];
    else if (!strcmp(argv[i], "--sockets"))
      sockets = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--placement"))
      placement = argv[i + 1];
    else if (!strcmp(argv[i], "--domain"))
      domain = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--socket"))
      socket = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--defaults"))
      defaults = atoi(argv[i + 1]);
    else {
      fprintf(stderr, "unknown argument '%s'\n", argv[i]);
      return 2;
    }
  }
  if (defaults) {
    if (in.sysfs_root || in.allowed_cpus || in.allowed_mems) /* the engine's own discovery reads the given inputs */
      numa_topology_inputs(&in);
    int n = tp_sockets_requested();
    const char *mode = placement_mode();
    const TpLayout *layout = tp_layout();
    printf("{\"sockets\": %d, \"placement\": \"%s\", \"ranks\": %d, \"domains_per_socket\": %d, \"unit\": \"%s\"}\n", n,
           mode, layout->ranks, layout->domains_per_socket, tp_unit_name());
    return 0;
  }
  char err[512];
  Topology local;
  const Topology *t;
  int own = 0;
  if (in.sysfs_root || in.allowed_cpus || in.allowed_mems) {
    if (numa_discover(&local, &in, err, sizeof(err))) {
      fprintf(stderr, "[ERROR] %s\n", err);
      return 1;
    }
    t = &local;
    own = 1;
  } else {
    if (in.spec)
      setenv("LLAMA_TOPOLOGY", in.spec, 1);
    t = numa_topology();
  }
  int status = 0;
  int refused = 0;
  if (socket >= 0) {
    NodeSet ddr, hbm;
    numa_socket_nodes(t, socket, 0, &ddr);
    numa_socket_nodes(t, socket, 1, &hbm);
    printf("{\"socket\": %d, \"ddr_nodes\": ", socket);
    print_list(ddr.node, ddr.count);
    printf(", \"hbm_nodes\": ");
    print_list(hbm.node, hbm.count);
    printf("}\n");
    refused = numa_check_socket_placement(t, socket, placement, err, sizeof(err));
  } else {
    print_topology(t);
    if (domain >= 0)
      refused = numa_check_domain_placement(t, domain, placement, err, sizeof(err));
    else if (sockets || placement)
      refused = numa_check_placement(t, sockets ? sockets : 1, placement, err, sizeof(err));
  }
  if (refused) {
    fprintf(stderr, "[ERROR] %s\n", err);
    status = 1;
  }
  if (own)
    numa_topology_free(&local);
  return status;
}
