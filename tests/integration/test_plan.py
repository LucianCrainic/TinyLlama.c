"""Plan gates with the real Llama 3 shapes: --plan-only (and the budget checks of the default hbm path, which run before
any region is reserved) on sparse 1B, 8B and 70B checkpoints (tests/support/fixtures.py) under the Flat/SNC4 and the
Flat/Quadrant sysfs fixtures (tests/support/sysfs_fixtures.py). Nothing is loaded: the checkpoints are holes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'support'))
from fixtures import sparse_checkpoint  # noqa: E402
import sysfs_fixtures  # noqa: E402

BUILD = Path(sys.argv.pop(1)).resolve()
GIB = 1 << 30
RANKS = 8
SNC4_HBM = sysfs_fixtures.SNC4_GIB['hbm'] * GIB
SNC4_BUDGET = SNC4_HBM // 8 * 7  # the default per-rank budget on an HBM node below 60e9 bytes


class SparsePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.snc4 = sysfs_fixtures.snc4_flat(root/'sysfs-snc4')
        cls.quadrant = sysfs_fixtures.flat(root/'sysfs-flat')
        cls.models = {}
        for shape in ('1b', '8b', '70b'):
            cls.models[shape, 'fp32'] = sparse_checkpoint(root/f'{shape}-fp32.bin', shape)
            for gs in (64, 32):
                cls.models[shape, f'gs{gs}'] = sparse_checkpoint(root/f'{shape}-q8-gs{gs}.bin', shape, gs)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_engine(self, shape, precision, sysfs, *args, **knobs):
        """The AMX-emulating build with LLAMA_KERNELS=amx, so the plan holds the packed copies of the batched prefill
        (BF16 for FP32 with LLAMA_PRECISION=bf16, int8 for W8A8): (result, parsed report or None)."""
        report = Path(self.temp.name)/'report.json'
        report.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        env.update(LLAMA_SYSFS_ROOT=str(sysfs), LLAMA_KERNELS='amx', **knobs)
        binary = 'run-amx-emul' if precision == 'fp32' else 'runq-amx-emul'
        if precision == 'fp32':
            env['LLAMA_PRECISION'] = 'bf16'
        result = subprocess.run([str(BUILD/binary), str(self.models[shape, precision]), *args, '--json', str(report)],
                                capture_output=True, text=True, timeout=120, env=env)
        return result, (json.loads(report.read_text()) if report.exists() else None)

    def plan(self, shape, precision, placement, sysfs=None, sockets='2', **knobs):
        return self.run_engine(shape, precision, sysfs or self.snc4, '--plan-only', LLAMA_SOCKETS=sockets,
                               LLAMA_PLACEMENT=placement, **knobs)

    def assert_own_nodes(self, plan, budget=SNC4_BUDGET):
        """Eight ranks, rank r on socket r // 4 with HBM node 8 + r and DDR node r; every arena on its rank's node of
        its tier; every rank's HBM budget is `budget`."""
        nodes = plan['nodes']
        self.assertEqual(sorted((n['rank'], n['socket'], n['tier'], n['node']) for n in nodes),
                         sorted([(r, r // 4, 'hbm', 8 + r) for r in range(RANKS)] +
                                [(r, r // 4, 'ddr', r) for r in range(RANKS)]))
        self.assertEqual({n['budget_bytes'] for n in nodes if n['tier'] == 'hbm'}, {budget})
        self.assertTrue(plan['arenas'])
        for arena in plan['arenas']:
            own = 8 + arena['rank'] if arena['tier'] == 'hbm' else arena['rank']
            self.assertEqual((arena['node'], arena['socket']), (own, arena['rank'] // 4), arena)

    def packed(self, plan):
        return [a for a in plan['arenas'] if a['role'] == 'packed']

    def test_1b_and_8b_fit_on_eight_ranks_with_their_packed_copies_in_hbm(self):
        for shape in ('1b', '8b'):
            for precision in ('fp32', 'gs64', 'gs32'):
                for placement in ('hbm-only', 'hybrid'):
                    with self.subTest(shape=shape, precision=precision, placement=placement):
                        result, report = self.plan(shape, precision, placement)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        plan = report['placement_plan']
                        self.assertTrue(plan['admitted'])
                        self.assertEqual(report['regions'], [])
                        self.assert_own_nodes(plan)
                        layers = 16 if shape == '1b' else 32
                        self.assertEqual((plan['weights_hbm_layers'], plan['kv_hbm_layers']), (layers, layers))
                        tier = 'hbm' if placement == 'hbm-only' else 'ddr'
                        self.assertEqual(plan['packed'], tier)
                        packed = self.packed(plan)
                        self.assertEqual(sorted(a['rank'] for a in packed), list(range(RANKS)))
                        self.assertEqual({a['tier'] for a in packed}, {tier})

    def test_70b_q8_fits_eight_ranks_under_hybrid_with_the_packed_copies_in_ddr(self):
        for precision in ('gs64', 'gs32'):
            with self.subTest(precision=precision):
                result, report = self.plan('70b', precision, 'hybrid')
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = report['placement_plan']
                self.assertTrue(plan['admitted'])
                self.assert_own_nodes(plan)
                self.assertEqual((plan['weights_hbm_layers'], plan['kv_hbm_layers']), (80, 80))
                self.assertEqual(plan['packed'], 'ddr')
                packed = self.packed(plan)
                self.assertEqual(sorted(a['rank'] for a in packed), list(range(RANKS)))
                self.assertEqual({a['tier'] for a in packed}, {'ddr'})
                for node in plan['nodes']:
                    self.assertLessEqual(node['charged_bytes'], node['budget_bytes'], node)

    def test_70b_q8_in_hbm_only_is_refused_and_names_hybrid(self):
        for precision in ('gs64', 'gs32'):
            with self.subTest(precision=precision):
                result, report = self.plan('70b', precision, 'hbm-only')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('rank 0 (socket 0) node 8 needs', result.stderr)
                self.assertIn(f'over its {SNC4_BUDGET}-byte budget', result.stderr)
                self.assertIn('LLAMA_HBM_BUDGET_GIB', result.stderr)
                self.assertIn('LLAMA_PLACEMENT=hybrid', result.stderr)
                self.assertFalse(report['placement_plan']['admitted'])
                self.assertEqual(report['regions'], [])

    def test_70b_fp32_spills_layers_under_hybrid(self):
        result, _ = self.plan('70b', 'fp32', 'hbm-only')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('rank 0 (socket 0) node 8 needs', result.stderr)
        result, report = self.plan('70b', 'fp32', 'hybrid')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = report['placement_plan']
        self.assert_own_nodes(plan)
        self.assertLess(plan['weights_hbm_layers'], 80)
        self.assertEqual(plan['packed'], 'ddr')

    def test_row_split_puts_each_rank_ddr_rows_on_its_own_node(self):
        """LLAMA_HYBRID_SPLIT=rows: both weight arenas of a rank are on its own nodes, and LLAMA_HYBRID_DDR_CORES is
        bounded by the 14 members of a domain's team."""
        result, report = self.plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = report['placement_plan']
        self.assertEqual(plan['split'], 'rows')
        self.assert_own_nodes(plan)
        weights = {(a['rank'], a['tier']) for a in plan['arenas'] if a['role'] == 'weights'}
        self.assertEqual(weights, {(r, t) for r in range(RANKS) for t in ('hbm', 'ddr')})
        result, report = self.plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows', LLAMA_HYBRID_DDR_CORES='13')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['placement_plan']['ddr_cores'], 13)
        result, _ = self.plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows', LLAMA_HYBRID_DDR_CORES='14')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('between 1 and 13 (one fewer than the threads of a rank)', result.stderr)

    def test_explicit_budget_is_per_rank_and_wins(self):
        result, report = self.plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='10')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_own_nodes(report['placement_plan'], budget=10 * GIB)
        # above the node's size, the node's MemTotal still bounds the plan
        result, report = self.plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='20')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_own_nodes(report['placement_plan'], budget=SNC4_HBM)
        result, _ = self.plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'over its {GIB}-byte budget: LLAMA_HBM_BUDGET_GIB, or the node\'s size', result.stderr)

    def test_quadrant_budgets_stay_56_gib(self):
        """A Quadrant HBM node (64 GiB, above 60e9 bytes) keeps the 56 GiB default of every rank."""
        for sockets in ('1', '2'):
            with self.subTest(sockets=sockets):
                result, report = self.plan('8b', 'gs64', 'hbm-only', sysfs=self.quadrant, sockets=sockets)
                self.assertEqual(result.returncode, 0, result.stderr)
                nodes = report['placement_plan']['nodes']
                self.assertEqual(sorted((n['rank'], n['tier'], n['node']) for n in nodes),
                                 sorted([(r, 'hbm', 2 + r) for r in range(int(sockets))] +
                                        [(r, 'ddr', r) for r in range(int(sockets))]))
                self.assertEqual({n['budget_bytes'] for n in nodes if n['tier'] == 'hbm'}, {56 * GIB})

    # ---- the default hbm path and the one-rank loader check their budgets before any region is reserved --------------

    def test_default_hbm_path_refuses_70b_q8_and_names_hybrid(self):
        """No LLAMA_PLACEMENT on the Flat/SNC4 fixture: eight ranks with hbm placement. The int8 packed copies do not
        fit beside 70B's weights in a domain's budget, so the run stops before reserving anything."""
        result, report = self.run_engine('70b', 'gs64', self.snc4, '-n', '1', '-i', 'hi')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('8 ranks: 2 socket(s) x 4', result.stderr)
        self.assertIn('rank 0 (socket 0, domain 0) needs', result.stderr)
        self.assertIn('HBM on node 8', result.stderr)
        self.assertIn(f'its budget is {SNC4_BUDGET}, 7/8 of the node\'s {SNC4_HBM} bytes', result.stderr)
        self.assertIn('LLAMA_HBM_BUDGET_GIB', result.stderr)
        self.assertIn('LLAMA_PLACEMENT=hybrid', result.stderr)
        self.assertIn('DDR node 0', result.stderr)
        self.assertEqual(report['regions'], [])
        # an explicit budget is named as the knob
        result, report = self.run_engine('8b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_HBM_BUDGET_GIB='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'LLAMA_HBM_BUDGET_GIB allows {GIB} per rank', result.stderr)
        self.assertEqual(report['regions'], [])

    def test_one_domain_loader_uses_the_domain_budget(self):
        result, report = self.run_engine('70b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='1',
                                         LLAMA_DOMAINS_PER_SOCKET='1', LLAMA_PLACEMENT='hbm')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'the budget of rank 0 on node 8, 7/8 of the node\'s {SNC4_HBM} bytes', result.stderr)
        self.assertEqual(report['regions'], [])
        # on a Quadrant node the one-rank budget is 56 GiB, and the message is the one it always was
        result, report = self.run_engine('70b', 'gs64', self.quadrant, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='1',
                                         LLAMA_PLACEMENT='hbm')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'LLAMA_HBM_BUDGET_GIB leaves {56 * GIB} of {56 * GIB} (rank 0, node 2)', result.stderr)
        self.assertEqual(report['regions'], [])


if __name__ == '__main__':
    unittest.main()
