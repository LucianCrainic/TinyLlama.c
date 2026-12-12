"""Plan gates with the real Llama 3 shapes: --plan-only (and the budget checks of the default hbm path, which run before
any region is reserved) on sparse 1B, 8B and 70B checkpoints (tests/support/fixtures.py) under the Flat/SNC4 and the
Flat/Quadrant sysfs fixtures (tests/support/sysfs_fixtures.py), the Flat/SNC4 ones both modelled and captured on the
node. Nothing is loaded: the checkpoints are holes."""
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
ROOT = Path(__file__).resolve().parents[2]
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

    def skip_if_sanitizer_cannot_map(self, result):
        """ThreadSanitizer on Linux reserves most of the address space for its shadow memory, so mapping a checkpoint of
        tens of GB (32 GB for the real 8B in FP32, 75 GB for the 70B in Q8) fails with ENOMEM: skip then, and only
        then (a ThreadSanitizer build on Linux, the engine's own mapping error). Any other failure stays a failure."""
        if (sys.platform.startswith('linux') and '-fsanitize=thread' in (BUILD/'config').read_text()
                and 'cannot map checkpoint' in result.stderr and 'Cannot allocate memory' in result.stderr):
            self.skipTest("ThreadSanitizer's shadow memory leaves too little address space to map this checkpoint")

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
        self.skip_if_sanitizer_cannot_map(result)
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
        self.assertRegex(result.stderr, rf'(?m)^\[ERROR\] the weights need \d+ bytes of HBM but LLAMA_HBM_BUDGET_GIB '
                                        rf'leaves {56 * GIB} of {56 * GIB}$')
        self.assertEqual(report['regions'], [])

    def test_quadrant_budget_refusals_keep_their_messages(self):
        """On the Flat/Quadrant fixture the ranks are the sockets: the planner's and the hbm path's budget refusals are
        the messages they always were, word for word (the hbm path now checks both sockets before reserving)."""
        result, report = self.plan('70b', 'gs64', 'hbm-only', sysfs=self.quadrant)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, rf'(?m)^\[ERROR\] socket 0 node 2 needs \d+ bytes of hbm \(\d+ over its '
                                        rf'{56 * GIB}-byte budget\)$')
        result, report = self.run_engine('8b', 'gs64', self.quadrant, '--plan-only', '--log-level', 'info',
                                         LLAMA_SOCKETS='2', LLAMA_PLACEMENT='hbm-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        for s in (0, 1):
            self.assertRegex(result.stderr, rf'(?m)^\[INFO\] socket {s}: HBM \d+ of {56 * GIB} bytes, DDR \d+ of \d+ '
                                            rf'bytes$')
        self.assertNotIn('rank', result.stderr)
        result, report = self.run_engine('70b', 'gs64', self.quadrant, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='2',
                                         LLAMA_PLACEMENT='hbm')
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r'(?m)^\[ERROR\] socket 0 needs \d+ bytes of HBM \(\d+ of shards, \d+ of packed '
                                        rf'int8 copies, \d+ of KV caches\) but LLAMA_HBM_BUDGET_GIB allows {56 * GIB} '
                                        r'per socket$')
        self.assertEqual(report['regions'], [])

    # ---- the socket unit: each rank interleaves over the nodes of its socket's four domains -------------------------

    def assert_socket_sets(self, plan, budget=4 * SNC4_BUDGET):
        """Two ranks, rank r on socket r with HBM nodes 8 + 4r .. 11 + 4r and DDR nodes 4r .. 3 + 4r; `node` is the
        first node of the set; every arena carries its rank's set of its tier; every rank's HBM budget is `budget`."""
        sets = {(r, t): [4 * r + i + (8 if t == 'hbm' else 0) for i in range(4)]
                for r in range(2) for t in ('hbm', 'ddr')}
        nodes = plan['nodes']
        self.assertEqual(sorted((n['rank'], n['socket'], n['tier'], n['node'], tuple(n['nodes'])) for n in nodes),
                         sorted((r, r, t, s[0], tuple(s)) for (r, t), s in sets.items()))
        self.assertEqual({n['budget_bytes'] for n in nodes if n['tier'] == 'hbm'}, {budget})
        self.assertTrue(plan['arenas'])
        for arena in plan['arenas']:
            own = sets[arena['rank'], arena['tier']]
            self.assertEqual((arena['node'], arena['nodes'], arena['socket']), (own[0], own, arena['rank']), arena)

    def socket_plan(self, shape, precision, placement, **knobs):
        return self.plan(shape, precision, placement, LLAMA_TP_UNIT='socket', **knobs)

    def test_socket_unit_plans_8b_over_the_nodes_of_each_socket(self):
        for precision in ('fp32', 'gs64', 'gs32'):
            for placement in ('hbm-only', 'hybrid'):
                with self.subTest(precision=precision, placement=placement):
                    result, report = self.socket_plan('8b', precision, placement)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('2 ranks: 2 socket(s) x 1', result.stderr)
                    plan = report['placement_plan']
                    self.assertTrue(plan['admitted'])
                    self.assertEqual(report['regions'], [])
                    self.assert_socket_sets(plan)
                    self.assertEqual((plan['weights_hbm_layers'], plan['kv_hbm_layers']), (32, 32))
                    self.assertEqual({a['tier'] for a in self.packed(plan)},
                                     {'hbm' if placement == 'hbm-only' else 'ddr'})

    def test_socket_unit_plans_70b_q8_under_hybrid_and_refuses_hbm_only(self):
        for precision in ('gs64', 'gs32'):
            with self.subTest(precision=precision):
                result, report = self.socket_plan('70b', precision, 'hybrid')
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = report['placement_plan']
                self.assertTrue(plan['admitted'])
                self.assert_socket_sets(plan)
                self.assertEqual((plan['weights_hbm_layers'], plan['kv_hbm_layers']), (80, 80))
                self.assertEqual({a['tier'] for a in self.packed(plan)}, {'ddr'})
                for node in plan['nodes']:
                    self.assertLessEqual(node['charged_bytes'], node['budget_bytes'], node)
                result, report = self.socket_plan('70b', precision, 'hbm-only')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('rank 0 (socket 0) nodes 8,9,10,11 needs', result.stderr)
                self.assertIn(f'over its {4 * SNC4_BUDGET}-byte budget: the sum of its nodes\' budgets', result.stderr)
                self.assertIn('LLAMA_PLACEMENT=hybrid', result.stderr)
                self.assertIn('the rank\'s DDR nodes', result.stderr)
                self.assertFalse(report['placement_plan']['admitted'])
                self.assertEqual(report['regions'], [])

    def test_socket_unit_row_split_and_its_ddr_cores(self):
        """LLAMA_HYBRID_SPLIT=rows under the socket unit: both weight arenas of a rank on its own sets, and
        LLAMA_HYBRID_DDR_CORES bounded by the 56 members of a socket's team."""
        result, report = self.socket_plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = report['placement_plan']
        self.assertEqual(plan['split'], 'rows')
        self.assert_socket_sets(plan)
        weights = {(a['rank'], a['tier']) for a in plan['arenas'] if a['role'] == 'weights'}
        self.assertEqual(weights, {(r, t) for r in range(2) for t in ('hbm', 'ddr')})
        result, report = self.socket_plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows',
                                          LLAMA_HYBRID_DDR_CORES='55')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['placement_plan']['ddr_cores'], 55)
        result, _ = self.socket_plan('70b', 'gs64', 'hybrid', LLAMA_HYBRID_SPLIT='rows', LLAMA_HYBRID_DDR_CORES='56')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('between 1 and 55 (one fewer than the threads of a socket)', result.stderr)

    def test_socket_unit_explicit_budget_is_per_rank(self):
        """LLAMA_HBM_BUDGET_GIB is the budget of the rank, not of each of its nodes; the MemTotal of the rank's nodes
        together still bounds it."""
        result, report = self.socket_plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='20')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_socket_sets(report['placement_plan'], budget=20 * GIB)
        result, report = self.socket_plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='100')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_socket_sets(report['placement_plan'], budget=4 * SNC4_HBM)
        result, _ = self.socket_plan('8b', 'gs64', 'hbm-only', LLAMA_HBM_BUDGET_GIB='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'rank 0 (socket 0) nodes 8,9,10,11 needs', result.stderr)
        self.assertIn(f'over its {GIB}-byte budget: LLAMA_HBM_BUDGET_GIB', result.stderr)

    def assert_reached_reservation(self, result, report):
        """Past every layout and budget check: the run stops at the first region it reserves, on its own nodes (on
        macOS there is no binding at all; on Linux LLAMA_NUMA_FAULT fails the call or the fixture's nodes do not
        exist on the host)."""
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r'cannot (bind|interleave) .*NUMA nodes? \d|is not a possible node|'
                                        r'would exceed node')
        self.assertNotIn('LLAMA_PLACEMENT=hybrid', result.stderr)
        self.assertEqual(report['regions'], [])

    def test_socket_unit_default_hbm_path_reaches_its_reservation(self):
        result, report = self.run_engine('8b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='2',
                                         LLAMA_TP_UNIT='socket', LLAMA_PLACEMENT='hbm', LLAMA_NUMA_FAULT='EPERM')
        self.assertIn('2 ranks: 2 socket(s) x 1', result.stderr)
        self.assert_reached_reservation(result, report)
        if sys.platform != 'linux':
            self.assertIn('cannot interleave memory over NUMA nodes 8,9,10,11', result.stderr)
        # 70B Q8 does not fit a socket's 56 GiB beside its packed copies: refused before reserving, naming hybrid
        result, report = self.run_engine('70b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='2',
                                         LLAMA_TP_UNIT='socket', LLAMA_PLACEMENT='hbm')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('rank 0 (socket 0) needs', result.stderr)
        self.assertIn('interleaved over nodes 8,9,10,11', result.stderr)
        self.assertIn('LLAMA_PLACEMENT=hybrid', result.stderr)
        self.assertIn('DDR nodes 0,1,2,3', result.stderr)
        self.assertEqual(report['regions'], [])

    def test_one_rank_on_a_whole_snc4_socket_interleaves(self):
        """One rank on all of socket 0 (no LLAMA_DOMAINS_PER_SOCKET) interleaves over its four HBM nodes and has
        their summed budget."""
        result, report = self.run_engine('70b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='1',
                                         LLAMA_PLACEMENT='hbm')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'the budget of rank 0 interleaved over nodes 8,9,10,11, the sum of its nodes\' budgets',
                      result.stderr)
        self.assertIn(f'leaves {4 * SNC4_BUDGET} of {4 * SNC4_BUDGET}', result.stderr)
        self.assertEqual(report['regions'], [])
        result, report = self.run_engine('8b', 'gs64', self.snc4, '-n', '1', '-i', 'hi', LLAMA_SOCKETS='1',
                                         LLAMA_PLACEMENT='hbm', LLAMA_NUMA_FAULT='EPERM')
        self.assert_reached_reservation(result, report)

    # ---- the engine configurations of scripts/snc4-bringup.sbatch ---------------------------------------------------

    def bringup_configurations(self):
        """Every distinct engine configuration of the bring-up job's DRY_RUN matrix (STAGE=all): its RUN cells and
        both sides of its compare gates, as (shape, precision, context or None, sorted knobs)."""
        with tempfile.TemporaryDirectory() as out:
            env = {'PATH': os.environ['PATH'], 'SLURM_JOB_ID': '1', 'ROOT': str(ROOT), 'OUT': str(Path(out)/'job'),
                   'PYTHON': sys.executable, 'MODELS': '8b:/models/8b:/hf/8b 70b:/models/70b:/hf/70b',
                   'DRY_RUN': '1', 'STAGE': 'all'}
            result = subprocess.run(['bash', str(ROOT/'scripts'/'snc4-bringup.sbatch')], capture_output=True,
                                    text=True, env=env, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        configurations = set()
        for line in result.stdout.splitlines():
            words = line.split()
            if line.startswith('RUN '):
                shape, precision = words[1].split('-')[:2]
                context = next(w[4:] for w in words if w.startswith('ctx='))
                knobs = line.split(' env=', 1)[1].split()
                configurations.add((shape, precision, context, tuple(sorted(knobs))))
            elif line.startswith('EXPECT compare-'):
                shape, precision = Path(words[words.index('--checkpoint') + 1]).name.split('-')[:2]
                for side in ('--env-a', '--env-b'):
                    knobs = [words[i + 1] for i, w in enumerate(words) if w == side]
                    configurations.add((shape, precision, None, tuple(sorted(knobs))))
        return configurations

    def test_every_bringup_configuration_is_accepted(self):
        """Planned cells plan and are admitted (--plan-only); hbm cells pass every layout and budget check and stop at
        their first reservation (LLAMA_NUMA_FAULT); file cells (one rank, no binding) have a layout numa_probe
        accepts. 8B and 70B are the real shapes; int8 is Q8_0 gs 64 with the int8 packed copies of LLAMA_KERNELS=amx."""
        configurations = self.bringup_configurations()
        seen = set()
        for shape, precision, context, knobs in sorted(configurations, key=str):
            knobs = dict(k.split('=', 1) for k in knobs)
            placement = knobs.get('LLAMA_PLACEMENT')
            seen.add((shape, placement, knobs.get('LLAMA_TP_UNIT', 'one')))
            with self.subTest(shape=shape, precision=precision, context=context, **knobs):
                if placement == 'file':
                    self.assertEqual(knobs['LLAMA_SOCKETS'], '1')
                    result = subprocess.run([str(BUILD/'numa_probe'), '--sysfs', str(self.snc4), '--sockets', '1',
                                             '--placement', 'file'], capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertLessEqual(int(knobs['LLAMA_THREADS']), json.loads(result.stdout)['sockets'][0]['ncpus'])
                    continue
                args = ['--context-length', context] if context else []
                model = 'fp32' if precision == 'fp32' else 'gs64'
                binary = 'run-amx-emul' if precision == 'fp32' else 'runq-amx-emul'
                report = Path(self.temp.name)/'report.json'
                report.unlink(missing_ok=True)
                env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
                env.update(knobs, LLAMA_SYSFS_ROOT=str(self.snc4))
                if precision != 'fp32':  # the job's FP32 runs keep FP32 execution (no packed BF16 copies)
                    env['LLAMA_KERNELS'] = 'amx'
                if placement == 'hbm':
                    env['LLAMA_NUMA_FAULT'] = 'EPERM'
                    args += ['-n', '1', '-i', 'hi']
                else:
                    args += ['--plan-only']
                result = subprocess.run([str(BUILD/binary), str(self.models[shape, model]), *args, '--json',
                                         str(report)], capture_output=True, text=True, timeout=120, env=env)
                self.skip_if_sanitizer_cannot_map(result)
                parsed = json.loads(report.read_text())
                if placement == 'hbm':
                    self.assert_reached_reservation(result, parsed)
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = parsed['placement_plan']
                self.assertTrue(plan['admitted'])
                ranks = 8 if knobs['LLAMA_TP_UNIT'] == 'domain' else 2
                self.assertEqual({n['rank'] for n in plan['nodes']}, set(range(ranks)))
                if knobs['LLAMA_TP_UNIT'] == 'socket':
                    self.assert_socket_sets(plan)
                else:
                    self.assert_own_nodes(plan)
        # the cells the bring-up job exists for are all in the matrix
        for cell in (('8b', 'hbm', 'socket'), ('8b', 'hbm-only', 'socket'), ('8b', 'hbm-only', 'domain'),
                     ('70b', 'hybrid', 'socket'), ('70b', 'hybrid', 'domain'), ('8b', 'file', 'one')):
            self.assertIn(cell, seen)


class CapturedSparsePlanTests(SparsePlanTests):
    """The Flat/SNC4 plan gates on the tree captured on the node (its HBM nodes are 16 GiB, as the model's); the
    Quadrant tests are not inherited (a None attribute is not collected)."""
    test_quadrant_budgets_stay_56_gib = None
    test_quadrant_budget_refusals_keep_their_messages = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.snc4 = sysfs_fixtures.snc4_flat_captured(Path(cls.temp.name)/'sysfs-snc4-captured')


if __name__ == '__main__':
    unittest.main()
