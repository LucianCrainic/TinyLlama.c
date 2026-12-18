"""Check the placement evidence in one engine report (schema v2) against what the run asked for.

    check_placement.py report.json --weights-node 2 --embedding-node 0 --kv-node 2
    check_placement.py report.json --weights-node 8,9,10,11,12,13,14,15 --embedding-node 0 --kv-node 8,9,10,11,12,13,14,15
    check_placement.py report.json --weights-node 8+9+10+11,12+13+14+15 --embedding-node 0+1+2+3 --kv-node 8+9+10+11,12+13+14+15

Every weights/embedding region must be on its node, fully verified, with no mismatched or missing page. With
--kv-node the KV caches and the work region must be on that node too, the post-prompt and final KV snapshots must be
verified with no page elsewhere, and active <= resident <= reserved (plus one page per layer of slack, one per layer and KV
head with LLAMA_KV_LAYOUT=head, whose touched positions are a prefix of each head's span) must hold.
A comma-separated list gives one node per rank, in rank order (ranks are socket-major: rank r of R ranks on S sockets is
on socket r // (R / S), as on a Flat/SNC4 node where each rank is a memory domain with its own HBM and DDR node): every
region of the role must be on one of the nodes, every node must hold the role's regions of its rank, on the rank's
socket, and the KV snapshots report rank 0's node. One node keeps its meaning for any number of ranks.
A rank whose regions interleave over several nodes (a socket rank of a Flat/SNC4 node, LLAMA_TP_UNIT=socket) gives them
joined by '+': its regions must name exactly that set ("nodes", with "node" its first) and every queried page must be on
one of them, as the region's per-node page counts ("node_pages") must add up to; the KV snapshots report the set's first
node. With --planned, the regions and the plan's arenas must agree on the set as on the node.
Prints one PASS or FAIL line per check and exits non-zero if any failed. Reads only; never touches the engine.
"""
import argparse
from collections import Counter
import json
import sys
from pathlib import Path

PAGE = 4096


def node_list(text):
    """A node, or a comma-separated list of nodes, one per rank; a rank that interleaves over several nodes is a tuple
    of them (written joined by '+')."""
    try:
        nodes = [tuple(int(node) for node in item.split('+')) for item in text.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected a node or a comma-separated list of nodes, got {text!r}')
    every = [node for item in nodes for node in item]
    if not nodes or len(set(every)) != len(every) or min(every) < 0:
        raise argparse.ArgumentTypeError(f'expected distinct nonnegative nodes, got {text!r}')
    return [item[0] if len(item) == 1 else item for item in nodes]


def one_place(text):
    """One node, or one set of interleaved nodes joined by '+'."""
    nodes = node_list(text)
    if len(nodes) != 1:
        raise argparse.ArgumentTypeError(f'expected one node or one set of nodes joined by +, got {text!r}')
    return nodes[0]


def members(item):
    """The nodes of one entry of a node list: the node itself, or the interleaved set."""
    return item if isinstance(item, tuple) else (item,)


def placed_on(region):
    """Where a region is: its node, or the tuple of nodes it interleaves over."""
    return tuple(region['nodes']) if region.get('nodes') else region.get('node')


def pages_spread_ok(region):
    """An interleaved region's per-node page counts name only its nodes and account for every page found on them."""
    if not region.get('nodes'):
        return True
    spread = region.get('node_pages')
    if spread is None:
        return region.get('verified') == 'unverified'
    found = (region.get('pages_queried') or 0) - (region.get('pages_mismatched') or 0) - (region.get('pages_missing') or 0)
    return set(map(int, spread)) <= set(region['nodes']) and sum(spread.values()) == found


def rank_count(report, teams=True):
    """The ranks of a run: the report's own rank count when it has one, else the ranks of its placement plan, else (with
    `teams`) its worker teams, one per rank, else its sockets (a rank was a socket before memory domains)."""
    runtime = report.get('runtime') or {}
    for ranks in (report.get('ranks'), runtime.get('ranks')):
        if isinstance(ranks, list):
            return len(ranks)
        if isinstance(ranks, int) and not isinstance(ranks, bool):
            return ranks
    plan = report.get('placement_plan') or {}
    planned = {node.get('rank') for node in plan.get('nodes') or [] if node.get('rank') is not None}
    if planned:
        return len(planned)
    return len(report['teams']) if teams and report.get('teams') else runtime.get('sockets')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('report')
    parser.add_argument('--placement', help='expected runtime.placement (ddr or hbm)')
    parser.add_argument('--weights-node', type=node_list,
                        help='a node, or one node per rank (comma-separated); A+B+... for a rank interleaved over them')
    parser.add_argument('--embedding-node', type=one_place,
                        help='node of an untied embedding region, if the model has one (A+B+...: interleaved)')
    parser.add_argument('--kv-node', type=node_list,
                        help='a node, or one node per rank (comma-separated); A+B+... for a rank interleaved over them')
    parser.add_argument('--planned', action='store_true', help='check every arena against the admitted placement plan')
    parser.add_argument('--allow-sampled', action='store_true', help='accept sampled verification with --planned')
    parser.add_argument('--layers', type=int, default=0, help='layer count, for the resident <= reserved slack')
    args = parser.parse_args(argv)
    report = json.loads(Path(args.report).read_text())
    failures = 0

    def check(name, ok, detail=''):
        nonlocal failures
        failures += not ok
        print(('PASS' if ok else 'FAIL'), name, detail)

    check('run completed', report.get('status') == 'completed', str(report.get('status')))
    runtime = report.get('runtime') or {}
    if args.placement:
        check(f'placement is {args.placement}', runtime.get('placement') == args.placement, str(runtime.get('placement')))
    regions = report.get('regions') or []
    by_role = {}
    for region in regions:
        by_role.setdefault(region['role'], []).append(region)

    def region_ok(region, node):
        return (placed_on(region) == node and region.get('verified') == 'full' and (region.get('pages_queried') or 0) > 0
                and region.get('pages_mismatched') == 0 and region.get('pages_missing') == 0 and pages_spread_ok(region))

    if args.planned:
        plan = report.get('placement_plan') or {}
        check('physical plan admitted', plan.get('admitted') is True and plan.get('simulated') is False)

        def arena_key(arena):
            return tuple(arena.get(field) for field in ('socket', 'node', 'role', 'bytes')) + (tuple(arena.get('nodes') or ()),)

        expected = Counter(map(arena_key, plan.get('arenas', [])))
        actual = Counter(map(arena_key, regions))
        check('region inventory matches plan', bool(expected) and actual == expected,
              f'missing={list((expected - actual).elements())} unexpected={list((actual - expected).elements())}')
        verification = {'full', 'sampled'} if args.allow_sampled else {'full'}
        for region in regions:
            verified = (region.get('node') is not None and region.get('verified') in verification
                        and (region.get('pages_queried') or 0) > 0 and region.get('pages_mismatched') == 0
                        and region.get('pages_missing') == 0 and pages_spread_ok(region))
            where = (f"nodes {'+'.join(map(str, region['nodes']))} {region.get('node_pages')}" if region.get('nodes')
                     else f"node {region.get('node')}")
            check(f"socket {region.get('socket')} {region.get('role')} on {where}", verified)
        kv = report.get('kv') or {}
        for label, snapshot in (('final', kv), ('after prompt', kv.get('after_prompt') or {})):
            check(f'{label}: active KV pages verified',
                  snapshot.get('verified') is True and (args.allow_sampled or snapshot.get('full') is True)
                  and snapshot.get('pages_wrong_node') == 0 and snapshot.get('pages_missing') == 0
                  and (snapshot.get('pages_queried') or 0) > 0
                  and snapshot['active_bytes'] <= snapshot['resident_bytes'])
        copies = [a for a in plan.get('arenas', []) if a.get('role') == 'kv.bf16']
        if copies:  # LLAMA_ATTN=amx: the persistent BF16 K/V copy is planned, verified above and reported with the caches
            for label, snapshot in (('final', kv), ('after prompt', kv.get('after_prompt') or {})):
                copy = snapshot.get('bf16_copy') or {}
                check(f'{label}: BF16 K/V copy reported',
                      copy.get('reserved_bytes') == sum(a['bytes'] for a in copies)
                      and 0 < copy.get('active_bytes', 0) <= copy.get('reserved_bytes', 0)
                      and copy.get('active_bytes', 0) <= (copy.get('resident_bytes') or 0),
                      str(copy))
        teams = report.get('teams') or []
        check('worker affinity', len(teams) == rank_count(report, teams=False)
              and all(team.get('affinity_verified') is True for team in teams))

    def check_ranks(role, nodes):
        """One node per rank: rank r's regions of `role` on nodes[r], on its socket (and of rank r, when a region names
        its rank)."""
        if len(nodes) < 2:
            return
        sockets = runtime.get('sockets') or 1
        check(f'{len(nodes)} ranks on {sockets} socket(s)', len(nodes) % sockets == 0 and rank_count(report) == len(nodes),
              f'ranks={rank_count(report)}')
        per_socket = max(len(nodes) // sockets, 1)
        for rank, node in enumerate(nodes):
            mine = [r for r in by_role.get(role, []) if placed_on(r) == node]
            check(f'rank {rank} {role} on its node {node} and socket {rank // per_socket}',
                  bool(mine) and all(r.get('socket') == rank // per_socket and r.get('rank', rank) == rank for r in mine),
                  str([(r.get('socket'), r.get('node')) for r in mine]))

    for role, nodes in (('weights', args.weights_node), ('embedding', args.embedding_node)):
        if nodes is None:
            continue
        nodes = nodes if isinstance(nodes, list) else [nodes]
        node = nodes[0] if len(nodes) == 1 else nodes
        found = by_role.get(role, [])
        if role == 'embedding' and not found:
            print('INFO no separate embedding region (tied classifier or none requested)')
            continue
        check(f'{role} regions: {len(found)} found', bool(found))
        for region in found:
            check(f'{role} on node {node}, fully verified, nothing elsewhere or missing',
                  any(region_ok(region, n) for n in nodes),
                  f"node={region.get('node')} verified={region.get('verified')} queried={region.get('pages_queried')} "
                  f"mismatched={region.get('pages_mismatched')} missing={region.get('pages_missing')} "
                  f"thp_bytes={region.get('thp_bytes')} bytes={region.get('bytes')}")
        check_ranks(role, nodes)
    if args.kv_node is not None:
        nodes = args.kv_node
        node = nodes[0] if len(nodes) == 1 else nodes
        for role in ('kv.k', 'kv.v', 'work'):
            found = by_role.get(role, [])
            check(f'{role} region reserved on node {node}', bool(found) and all(placed_on(r) in nodes for r in found))
        for role in ('kv.k', 'kv.v'):
            check_ranks(role, nodes)
        kv = report.get('kv') or {}
        for label, snapshot in (('final', kv), ('after prompt', kv.get('after_prompt') or {})):
            check(f'kv {label}: verified on node {nodes[0]}, no page elsewhere',
                  snapshot.get('verified') is True and snapshot.get('node') == members(nodes[0])[0] and
                  snapshot.get('pages_wrong_node') == 0 and (snapshot.get('pages_queried') or 0) > 0,
                  f"verified={snapshot.get('verified')} queried={snapshot.get('pages_queried')} "
                  f"elsewhere={snapshot.get('pages_wrong_node')} missing={snapshot.get('pages_missing')} full={snapshot.get('full')}")
            if snapshot.get('verified'):
                slack = PAGE * max(args.layers, 1)
                if (report.get('build') or {}).get('kv_layout') == 'head':  # one partly touched page per (layer, KV head)
                    slack *= max(((report.get('model') or {}).get('configuration') or {}).get('n_kv_heads') or 1, 1)
                check(f'kv {label}: active <= resident <= reserved',
                      snapshot['active_bytes'] <= snapshot['resident_bytes'] <= snapshot['reserved_bytes'] + slack,
                      f"active={snapshot['active_bytes']} resident={snapshot['resident_bytes']} reserved={snapshot['reserved_bytes']}")
    memory = report.get('memory_bytes') or {}
    print('INFO peak_resident=%s owned_weights_peak=%s mapped_checkpoint=%s' % (
        memory.get('peak_resident'), memory.get('owned_weights_peak'), memory.get('mapped_checkpoint')))
    timing = report.get('timing_seconds') or {}
    print('INFO checkpoint_load=%s placement_populate=%s placement_verify=%s' % (
        timing.get('checkpoint_load'), timing.get('placement_populate'), timing.get('placement_verify')))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
