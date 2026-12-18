"""The additive fields of the run report for memory domains (topology.clustering, topology.domains, ranks), on the virtual
domain topology and on synthetic sysfs trees, and the invariance of everything else against a develop build.

    test_report.py BUILD_DIR

The invariance tests run only when LLAMA_DEVELOP_BUILD names the build directory of a tree before the domain engine; a
Quadrant report must equal that tree's apart from the added keys and volatile values (times, process data, host)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'support'))
import sysfs_fixtures as fx  # noqa: E402
from fixtures import TP8_CONFIG, TP_CONFIG, create  # noqa: E402

BUILD = Path(sys.argv.pop(1)).resolve()
DEVELOP = os.environ.get('LLAMA_DEVELOP_BUILD')

ADDED = (('topology', 'clustering'), ('topology', 'domains'), ('ranks',))
VOLATILE = (('timestamp_utc',), ('system', 'hostname'), ('timing_seconds',), ('throughput_tokens_per_second',),
            ('profile_seconds',), ('phase_epoch_ns',), ('phase_seconds',), ('prefill', 'seconds'), ('memory_bytes',),
            ('system', 'kernel'), ('build',))


def drop(report, path):
    node = report
    for key in path[:-1]:
        node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            return
    if isinstance(node, dict):
        node.pop(path[-1], None)


def strip_plan(report, added):
    """free_bytes_at_plan is a live reading; `rank` on the plan's nodes and arenas is a key the domain engine added."""
    plan = report.get('placement_plan') or {}
    for node in plan.get('nodes') or []:
        node.pop('free_bytes_at_plan', None)
    if added:
        for entry in (plan.get('nodes') or []) + (plan.get('arenas') or []):
            entry.pop('rank', None)


class Fixtures(unittest.TestCase):
    """Checkpoints, trees and the engine runner; no tests of its own."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.tp8 = create(root/'tp8', config=TP8_CONFIG, gs=64)
        cls.wide = create(root/'small', config=TP_CONFIG, gs=4)
        cls.snc4 = fx.snc4_flat(root/'sysfs-snc4')
        cls.flat = fx.flat(root/'sysfs-flat')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_engine(self, build, fixture, *args, **knobs):
        """Runs the engine with the report option; returns (result, report or None)."""
        report = Path(self.temp.name)/'report.json'
        report.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        env.update(knobs)
        result = subprocess.run([str(build/'runq'), str(fixture/'int8.bin'), '--json', str(report), *args],
                                capture_output=True, text=True, timeout=120, env=env)
        return result, (json.loads(report.read_text()) if report.exists() else None)

    def plan(self, build, fixture, **knobs):
        result, report = self.run_engine(build, fixture, '--plan-only', **knobs)
        self.assertEqual(result.returncode, 0, result.stderr)
        return report


class ReportTests(Fixtures):
    def test_virtual_domain_topology(self):
        report = self.plan(BUILD, self.tp8, LLAMA_SOCKETS='2', LLAMA_TOPOLOGY='virtual:2x4x2', LLAMA_PLACEMENT='hbm-only')
        self.assertEqual(report['schema_version'], 2)
        self.assertEqual(report['runtime']['sockets'], 2)
        self.assertEqual(len(report['topology']['sockets']), 2)
        self.assertEqual(report['topology']['clustering'], 'snc4')
        domains = report['topology']['domains']
        self.assertEqual([(d['package'], d['socket'], d['ddr_node'], d['hbm_node'], d['ncpus']) for d in domains],
                         [(-1, d // 4, -1, -1, 2) for d in range(8)])
        self.assertTrue(all(d['ddr_allowed'] and d['hbm_allowed'] and d['cpus'] is None for d in domains))
        ranks = report['ranks']
        self.assertEqual([(r['rank'], r['socket'], r['domain'], r['threads']) for r in ranks],
                         [(r, r // 4, r, 2) for r in range(8)])
        self.assertTrue(all(r['bound_nodes'] == [] and r['planned_nodes'] == [] for r in ranks))

    def test_snc4_fixture_plan(self):
        """Eight domains from the Flat/SNC4 tree; every rank's planned nodes are its own HBM node."""
        report = self.plan(BUILD, self.tp8, LLAMA_SYSFS_ROOT=str(self.snc4), LLAMA_SOCKETS='2',
                           LLAMA_PLACEMENT='hbm-only')
        topology = report['topology']
        self.assertEqual(topology['clustering'], 'snc4')
        self.assertEqual(len(topology['sockets']), 2)
        kib = fx.SNC4_CAPTURED_MEM_KIB  # the model's MemTotal per node is the captured node's
        for d, domain in enumerate(topology['domains']):
            self.assertEqual((domain['package'], domain['socket'], domain['ddr_node'], domain['hbm_node']),
                             (d // 4, d // 4, d, 8 + d))
            self.assertEqual((domain['ncpus'], domain['cpus']), (14, list(range(14 * d, 14 * d + 14))))
            self.assertEqual((domain['ddr_bytes'], domain['hbm_bytes']), (kib[d] * 1024, kib[8 + d] * 1024))
            self.assertTrue(domain['ddr_allowed'] and domain['hbm_allowed'])
        self.assertEqual(report['runtime']['sockets'], 2)
        self.assertEqual(len(report['ranks']), 8)
        for r, rank in enumerate(report['ranks']):
            self.assertEqual((rank['rank'], rank['socket'], rank['domain'], rank['threads']), (r, r // 4, r, 14))
            self.assertEqual((rank['ddr_node'], rank['hbm_node'], rank['planned_nodes']), (r, 8 + r, [8 + r]))
            self.assertEqual(rank['cpus'], list(range(14 * r, 14 * r + 14)))

    def test_snc4_fixture_run_without_binding(self):
        """A real run with file placement against the fixture: ranks recorded, nothing bound, nothing planned."""
        result, report = self.run_engine(BUILD, self.tp8, '-z', str(self.tp8/'tokenizer.bin'), '-n', '2', '-t', '0',
                                         LLAMA_SYSFS_ROOT=str(self.snc4), LLAMA_SOCKETS='2', LLAMA_PLACEMENT='file')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(len(report['ranks']), 8)
        self.assertTrue(all(r['bound_nodes'] == [] and r['planned_nodes'] is None for r in report['ranks']))
        self.assertEqual(len(report['teams']), 8)

    def test_quadrant_ranks_are_the_sockets(self):
        report = self.plan(BUILD, self.wide, LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_SOCKETS='2',
                           LLAMA_PLACEMENT='hbm-only')
        topology = report['topology']
        self.assertEqual(topology['clustering'], 'quadrant')
        self.assertEqual(len(topology['sockets']), len(topology['domains']))
        for socket, domain in zip(topology['sockets'], topology['domains']):
            self.assertEqual({k: socket[k] for k in ('package', 'cpus', 'ddr_node', 'hbm_node')},
                             {k: domain[k] for k in ('package', 'cpus', 'ddr_node', 'hbm_node')})
        self.assertEqual([(r['rank'], r['socket'], r['domain'], r['ddr_node'], r['hbm_node'], r['planned_nodes'])
                          for r in report['ranks']], [(0, 0, None, 0, 2, [2]), (1, 1, None, 1, 3, [3])])

    def test_a_failed_run_before_the_engine_has_no_ranks(self):
        result, report = self.run_engine(BUILD, self.tp8, '--plan-only', LLAMA_SOCKETS='3')
        self.assertNotEqual(result.returncode, 0)
        if report is not None:
            self.assertIsNone(report['ranks'])


GIB = 1 << 30
SNC4_BUDGET = fx.SNC4_GIB['hbm'] * GIB // 8 * 7  # the default budget of one 16 GiB HBM node (below 60e9 bytes)


class RankBudgetTests(Fixtures):
    """hbm_budget_bytes of every rank, and the DDR and HBM node sets of a socket rank on a sub-NUMA node."""

    def test_socket_ranks_of_snc4_list_their_node_sets(self):
        report = self.plan(BUILD, self.tp8, LLAMA_SYSFS_ROOT=str(self.snc4), LLAMA_SOCKETS='2',
                           LLAMA_TP_UNIT='socket', LLAMA_PLACEMENT='hbm-only')
        self.assertEqual(report['schema_version'], 2)
        self.assertEqual(len(report['ranks']), 2)
        for r, rank in enumerate(report['ranks']):
            self.assertEqual((rank['rank'], rank['socket'], rank['domain'], rank['threads']), (r, r, None, 56))
            self.assertEqual((rank['ddr_nodes'], rank['hbm_nodes']),
                             (list(range(4 * r, 4 * r + 4)), list(range(8 + 4 * r, 12 + 4 * r))))
            self.assertEqual(rank['planned_nodes'], rank['hbm_nodes'])
            self.assertEqual(rank['bound_nodes'], [])
            self.assertEqual(rank['hbm_budget_bytes'], 4 * SNC4_BUDGET)
        plan = report['placement_plan']
        for entry in plan['nodes'] + plan['arenas']:
            own = report['ranks'][entry['rank']][entry['tier'] + '_nodes']
            self.assertEqual((entry['node'], entry['nodes']), (own[0], own), entry)

    def test_socket_ranks_without_a_plan_still_list_their_sets(self):
        result, report = self.run_engine(BUILD, self.tp8, '-z', str(self.tp8/'tokenizer.bin'), '-n', '2', '-t', '0',
                                         LLAMA_SYSFS_ROOT=str(self.snc4), LLAMA_SOCKETS='2', LLAMA_TP_UNIT='socket',
                                         LLAMA_PLACEMENT='file')
        self.assertEqual(result.returncode, 0, result.stderr)
        for r, rank in enumerate(report['ranks']):
            self.assertEqual((rank['ddr_nodes'], rank['hbm_nodes']),
                             (list(range(4 * r, 4 * r + 4)), list(range(8 + 4 * r, 12 + 4 * r))))
            self.assertEqual((rank['bound_nodes'], rank['planned_nodes']), ([], None))
            self.assertEqual(rank['hbm_budget_bytes'], 4 * SNC4_BUDGET)
        self.assertTrue(report['regions'])
        self.assertTrue(all(g['node'] is None and 'nodes' not in g for g in report['regions']))

    def test_domain_ranks_have_the_budget_of_their_node(self):
        report = self.plan(BUILD, self.tp8, LLAMA_SYSFS_ROOT=str(self.snc4), LLAMA_SOCKETS='2',
                           LLAMA_PLACEMENT='hybrid')
        self.assertEqual(len(report['ranks']), 8)
        for rank in report['ranks']:
            self.assertEqual(rank['hbm_budget_bytes'], SNC4_BUDGET)
            self.assertNotIn('ddr_nodes', rank)
            self.assertNotIn('hbm_nodes', rank)

    def test_quadrant_ranks_have_56_gib_and_no_sets(self):
        report = self.plan(BUILD, self.wide, LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_SOCKETS='2',
                           LLAMA_PLACEMENT='hbm-only')
        for rank in report['ranks']:
            self.assertEqual(rank['hbm_budget_bytes'], 56 * GIB)
            self.assertNotIn('ddr_nodes', rank)
            self.assertNotIn('hbm_nodes', rank)
        self.assertTrue(all('nodes' not in e for e in report['placement_plan']['nodes'] +
                            report['placement_plan']['arenas']))
        # an explicit budget is the rank's
        report = self.plan(BUILD, self.wide, LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_SOCKETS='2',
                           LLAMA_PLACEMENT='hbm-only', LLAMA_HBM_BUDGET_GIB='3')
        self.assertEqual({r['hbm_budget_bytes'] for r in report['ranks']}, {3 * GIB})


@unittest.skipUnless(DEVELOP and (Path(DEVELOP)/'runq').exists(), 'LLAMA_DEVELOP_BUILD is not set to a built tree')
class QuadrantInvarianceTests(Fixtures):
    """Reports of the two builds differ by the added keys and volatile values only."""

    def normalized(self, report, added):
        report = json.loads(json.dumps(report))
        for path in VOLATILE + (ADDED if added else ()):
            drop(report, path)
        strip_plan(report, added)
        return report

    def both(self, fixture, args=(), **knobs):
        mine = self.run_engine(BUILD, fixture, *args, **knobs)
        theirs = self.run_engine(Path(DEVELOP).resolve(), fixture, *args, **knobs)
        for result, _ in (mine, theirs):
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(mine[1]['ranks'])
        self.assertNotIn('ranks', theirs[1])
        self.assertEqual(self.normalized(mine[1], True), self.normalized(theirs[1], False))
        self.assertEqual(mine[0].stdout, theirs[0].stdout)

    def test_virtual_two_sockets(self):
        for placement in ('hbm-only', 'ddr'):
            with self.subTest(placement=placement):
                self.both(self.wide, ('--plan-only', '--seed', '1'), LLAMA_SOCKETS='2', LLAMA_TOPOLOGY='virtual:2x3',
                          LLAMA_PLACEMENT=placement)
        self.both(self.wide, ('-z', str(self.wide/'tokenizer.bin'), '-n', '2', '-t', '0', '--seed', '1'),
                  LLAMA_SOCKETS='2', LLAMA_TOPOLOGY='virtual:2x3', LLAMA_BACKEND='teams', LLAMA_THREADS='3')

    def test_quadrant_fixture(self):
        self.both(self.wide, ('--plan-only', '--seed', '1'), LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_SOCKETS='2',
                  LLAMA_PLACEMENT='hbm-only')
        self.both(self.wide, ('--plan-only', '--seed', '1'), LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_PLACEMENT='hybrid')
        self.both(self.wide, ('-z', str(self.wide/'tokenizer.bin'), '-n', '2', '-t', '0', '--seed', '1'),
                  LLAMA_SYSFS_ROOT=str(self.flat), LLAMA_SOCKETS='2', LLAMA_PLACEMENT='file')


if __name__ == '__main__':
    unittest.main()
