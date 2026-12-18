"""Tests of scripts/snc4-bringup.sbatch (its DRY_RUN matrix) and of the clustering check of scripts/lib/cresco8-common.sh
against synthetic sysfs trees (tests/support/sysfs_fixtures.py). No cluster, no engine."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests'/'support'))
import sysfs_fixtures as fx  # noqa: E402

SCRIPT = ROOT/'scripts'/'snc4-bringup.sbatch'
LIBRARY = ROOT/'scripts'/'lib'/'cresco8-common.sh'
SNC4_MAP = 'explicit:0/8/0,0/9/1,0/10/2,0/11/3,1/12/4,1/13/5,1/14/6,1/15/7'
MODELS = '8b:/models/8b:/hf/8b 70b:/models/70b:/hf/70b'


def job_env(out, **extra):
    env = {'PATH': os.environ['PATH'], 'SLURM_JOB_ID': '1', 'ROOT': str(ROOT), 'OUT': str(out), 'PYTHON': sys.executable,
           'MODELS': MODELS, 'DRY_RUN': '1'}
    env.update(extra)
    return env


class DryRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.count = 0

    def tearDown(self):
        self.temp.cleanup()

    def dry(self, **extra):
        self.count += 1
        out = Path(self.temp.name)/f'out{self.count}'
        return subprocess.run(['bash', str(SCRIPT)], capture_output=True, text=True, env=job_env(out, **extra), timeout=120)

    def lines(self, prefix, **extra):
        result = self.dry(**extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [line for line in result.stdout.splitlines() if line.startswith(prefix)], result.stdout

    def test_the_full_matrix(self):
        result = self.dry(STAGE='all')
        self.assertEqual(result.returncode, 0, result.stderr)
        out = result.stdout
        runs = [line.split()[1] for line in out.splitlines() if line.startswith('RUN ')]
        # capture
        for name in ('capture', 'capture-fixture', 'probe-live-vs-captured', 'probe-live-vs-modelled'):
            self.assertIn(f'EXPECT {name} (ok)', out)
        # check: the hardware tier on socket 0's four nodes, S = 8 and S = 2 (socket) against S = 1
        self.assertIn('TEST ctest --preset hw cpu=0-3 mem=0-3', out)
        for name in ('fp32-s8-vs-s1', 'fp32-s2socket-vs-s1', 'int8-w8a8-s8-vs-s1', 'int8-w8a32-s8-vs-s1',
                     'int8-w8a8-s2socket-vs-s1'):
            line = next(x for x in out.splitlines() if f'EXPECT compare-8b-{name} ' in x)
            self.assertIn('tools/compare_engines.py', line)
            self.assertIn('--env-a LLAMA_SOCKETS=1', line)
            self.assertIn('--env-b LLAMA_TP_CHECK=1', line)
            self.assertIn('--env-b LLAMA_TP_UNIT=' + ('socket' if 'socket' in name else 'domain'), line)
        self.assertEqual(sum('xsmoke-' in r for r in runs), 4)
        # bandwidth: the cells
        cells = {tuple(re.search(r'xbw-(.+)-c(\d+)-m(\d+)$', r).groups()) for r in runs if '-xbw-' in r}
        expected = ({('local-hbm', str(d), str(8 + d)) for d in range(8)} | {('local-ddr', str(d), str(d)) for d in range(8)} |
                    {('cross-tile', '0', m) for m in ('1', '9', '10', '11')} |
                    {('cross-socket', '0', m) for m in ('4', '12', '15')} |
                    {('all-hbm', str(d), str(8 + d)) for d in range(8)} | {('all-ddr', str(d), str(d)) for d in range(8)})
        self.assertEqual(cells, expected)
        for mem in list(range(16)):
            self.assertIn(f'STAGE 8b int8 on node {mem}', out)
        # bench: 8B on the default placement, 70B hybrid, S = 8 domain and S = 2 socket, prefill and decode
        bench = {r for r in runs if '-xdomain-' in r or '-xsocket-' in r}
        self.assertEqual(bench, {f'{m}-int8-teams-{p}-s{s}-t{t}-x{u}-{c}' for m, p in (('8b', 'hbm'), ('70b', 'hybrid'))
                                 for u, s, t in (('domain', 8, 14), ('socket', 2, 56)) for c in ('p2048', 'dec512')})
        self.assertEqual(sum('xdomain' in r for r in runs if r.startswith('70b')), 6)  # three repeats of two cells
        self.assertTrue(all('LLAMA_PLACEMENT=hybrid' in x for x in out.splitlines() if x.startswith('RUN 70b')))
        self.assertTrue(all('LLAMA_TP_UNIT=' in x and 'LLAMA_SOCKETS=2' in x for x in out.splitlines()
                            if x.startswith('RUN') and ('-xdomain-' in x or '-xsocket-' in x)))

    def test_estimates_are_printed_labelled_and_fit_the_limit(self):
        lines, out = self.lines('ESTIMATE', STAGE='all')
        self.assertEqual([line.split()[1] for line in lines], ['build', 'capture', 'check', 'bandwidth', 'bench', 'total'])
        self.assertTrue(all('estimate' in line for line in lines))
        minutes = {line.split()[1]: int(line.split()[2]) for line in lines}
        self.assertEqual(sum(v for k, v in minutes.items() if k != 'total'), minutes['total'])
        limit = re.search(r'#SBATCH --time=(\d+):(\d+):(\d+)', SCRIPT.read_text())
        hours = int(limit.group(1)) + int(limit.group(2)) / 60
        self.assertLess(hours, 24)
        self.assertLess(minutes['total'] / 60, hours)

    def test_one_stage_prints_only_its_own(self):
        for stage, marker, absent in (('capture', 'EXPECT capture ', 'EXPECT compare'), ('check', 'EXPECT compare', '-xbw-'),
                                      ('bandwidth', '-xbw-', 'EXPECT compare'), ('bench', '-xdomain-', '-xbw-')):
            with self.subTest(stage=stage):
                result = self.dry(STAGE=stage)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(marker, result.stdout)
                self.assertNotIn(absent, result.stdout)

    def test_skip_test_applies_to_the_dry_run(self):
        lines, _ = self.lines('TEST ', STAGE='check')
        self.assertEqual(lines, ['TEST ctest --preset hw cpu=0-3 mem=0-3'])
        lines, _ = self.lines('TEST ', STAGE='check', SKIP_TEST='1')
        self.assertEqual(lines, ['TEST skipped (SKIP_TEST=1)'])

    def test_without_models_the_model_steps_are_skipped(self):
        for stage in ('check', 'bandwidth', 'bench'):
            with self.subTest(stage=stage):
                result = self.dry(STAGE=stage, MODELS='')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn('RUN ', result.stdout)

    def test_the_topology_knob(self):
        _, out = self.lines('RUN', STAGE='bench', REPEATS='1')
        self.assertNotIn('LLAMA_TOPOLOGY', out)  # discovery by default
        _, out = self.lines('RUN', STAGE='bench', REPEATS='1', TOPOLOGY='default')
        self.assertIn(f'LLAMA_TOPOLOGY={SNC4_MAP}', out)
        _, out = self.lines('RUN', STAGE='bench', REPEATS='1', TOPOLOGY='explicit:0/8/0')
        self.assertIn('LLAMA_TOPOLOGY=explicit:0/8/0', out)

    def test_bad_requests_are_refused(self):
        for extra, text in (({'STAGE': 'nope'}, 'STAGE must be capture or check or bandwidth or bench or all'),
                            ({'CLUSTERING': 'quadrant'}, 'scripts/cresco8.sbatch is the Quadrant one'),
                            ({'CLUSTERING': 'snc2'}, 'CLUSTERING must be quadrant or snc4'),
                            ({'BENCH_PROMPTS': '0'}, 'token counts'), ({'REPEATS': '0'}, 'REPEATS must be')):
            with self.subTest(extra=extra):
                result = self.dry(**extra)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(text, result.stderr)

    def test_the_script_names_no_host_account_or_cluster_path(self):
        text = SCRIPT.read_text() + LIBRARY.read_text()
        self.assertNotRegex(text, r'--account|--partition=|#SBATCH -A|--nodelist=|--qos')
        self.assertNotRegex(text, r'/(home|work|scratch|gpfs|afs|lustre)/')
        self.assertNotRegex(text, r'\b[\w.-]+@[\w.-]+\.\w+')

    def test_existing_jobs_keep_their_quadrant_defaults(self):
        script = (ROOT/'scripts'/'cresco8.sbatch').read_text()
        self.assertIn('EXPLICIT=$(default_topology "$CLUSTERING")', script)
        result = shell('default_topology; default_topology snc4; CLUSTERING=snc4 default_topology')
        self.assertEqual(result.stdout.splitlines(), ['explicit:0/2/0,1/3/1', SNC4_MAP, SNC4_MAP])
        result = shell('socket_nodes quadrant 0; socket_nodes quadrant 1; socket_nodes snc4 0; socket_nodes snc4 1')
        self.assertEqual(result.stdout.splitlines(), ['0', '1', '0-3', '4-7'])


def shell(script, env=None):
    return subprocess.run(['bash', '-c', f'set -euo pipefail; source "{LIBRARY}"; {script}'], capture_output=True, text=True,
                          env={'PATH': os.environ['PATH'], **(env or {})})


class ClusteringCheckTests(unittest.TestCase):
    """check_clustering reads sysfs through SYSFS_ROOT and /proc/cpuinfo through CPUINFO."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.cpuinfo = root/'cpuinfo'
        cls.cpuinfo.write_text('model name\t: Intel(R) Xeon(R) CPU Max 9480\n')
        cls.other_cpu = root/'other'
        cls.other_cpu.write_text('model name\t: Some Other CPU\n')
        cls.trees = {'quadrant': fx.flat(root/'quadrant'), 'snc4': fx.snc4_flat(root/'snc4'),
                     'snc4-captured': fx.snc4_flat_captured(root/'snc4-captured'),
                     'cache': fx.cache(root/'cache'), 'snc4-ddr-only': fx.snc4(root/'snc4-ddr'),
                     'small-hbm': fx.flat(root/'small-hbm')}
        for node in (2, 3):  # a Quadrant HBM node of 32 GiB: not the node the check knows
            (cls.trees['small-hbm']/f'devices/system/node/node{node}/meminfo').write_text(
                f'Node {node} MemTotal:       {32 * fx.GIB} kB\n')
        cls.snc2 = fx.build(root/'snc2', ddr_per_package=2, hbm=())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check(self, tree, clustering=None, cpuinfo=None, entry='check_clustering'):
        with tempfile.TemporaryDirectory() as out:
            env = {'SYSFS_ROOT': str(tree), 'CPUINFO': str(cpuinfo or self.cpuinfo)}
            if clustering:
                env['CLUSTERING'] = clustering
            result = shell(f'OUT={out}; {entry}; printf "found=%s\\n" "$FOUND_CLUSTERING"; cat {out}/flat-mode.json', env)
            record = Path(out)/'flat-mode.json'
            return result, (json.loads(record.read_text()) if result.returncode == 0 else None)

    def test_quadrant_is_the_default_and_the_record_is_what_it_was(self):
        for entry in ('check_clustering', 'check_flat_mode'):
            result, record = self.check(self.trees['quadrant'], entry=entry)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('found=quadrant', result.stdout)
            self.assertEqual({k: v for k, v in record.items() if k != 'clustering'},
                             {'mode': 'flat', 'ddr_nodes': [0, 1], 'hbm_nodes': [2, 3], 'nodes': record['nodes']})
            self.assertEqual(sorted(record['nodes']), ['node0', 'node1', 'node2', 'node3'])
            self.assertEqual((record['clustering'], record['nodes']['node2']['cpus']), ('quadrant', ''))

    def test_snc4_is_recorded_and_asserted(self):
        for tree in ('snc4', 'snc4-captured'):  # the model and the tree captured on the node
            with self.subTest(tree=tree):
                result, record = self.check(self.trees[tree], 'snc4')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('found=snc4', result.stdout)
                self.assertEqual((record['clustering'], record['ddr_nodes'], record['hbm_nodes']),
                                 ('snc4', list(range(8)), list(range(8, 16))))
                self.assertEqual(record['nodes']['node8']['mem_bytes'], 16 * 2**30)

    def test_the_wrong_clustering_fails_and_says_which_node_it_is(self):
        for tree, want, found in (('snc4', 'quadrant', 'snc4'), ('snc4-captured', 'quadrant', 'snc4'),
                                  ('quadrant', 'snc4', 'quadrant')):
            with self.subTest(tree=tree):
                result, _ = self.check(self.trees[tree], want)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f'the node is {found}', result.stderr)
                self.assertIn(f'CLUSTERING={want}', result.stderr)

    def test_nodes_that_are_not_the_expected_machine_fail(self):
        cases = [('cache', 'quadrant', None), ('snc4-ddr-only', 'snc4', None), ('small-hbm', 'quadrant', None),
                 ('quadrant', 'quadrant', self.other_cpu), ('snc4', 'snc4', self.other_cpu)]
        for tree, want, cpuinfo in cases:
            with self.subTest(tree=tree, cpuinfo=cpuinfo):
                result, _ = self.check(self.trees[tree], want, cpuinfo)
                self.assertNotEqual(result.returncode, 0)
        result, _ = self.check(self.snc2, 'quadrant')
        self.assertIn('unsupported (4 CPU-bearing nodes)', result.stderr)

    def test_a_memory_side_cache_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            tree = fx.flat(Path(temp)/'tree')
            cache = tree/'devices/system/node/node2/memory_side_cache/index1'
            cache.mkdir(parents=True)
            (cache/'size').write_text('1\n')
            result, _ = self.check(tree)
            self.assertIn('memory-side cache present', result.stderr)

    def test_clustering_is_validated_and_exported(self):
        base = {'SLURM_JOB_ID': '1', 'ROOT': str(ROOT), 'PYTHON': 'python3'}
        with tempfile.TemporaryDirectory() as temp:
            result = shell('require_env; printf "%s" "$CLUSTERING"', {**base, 'OUT': str(Path(temp)/'a')})
            self.assertEqual((result.returncode, result.stdout), (0, 'quadrant'), result.stderr)
            result = shell('require_env; printf "%s" "$CLUSTERING"', {**base, 'OUT': str(Path(temp)/'b'), 'CLUSTERING': 'snc4'})
            self.assertEqual(result.stdout, 'snc4')
            result = shell('require_env', {**base, 'OUT': str(Path(temp)/'c'), 'CLUSTERING': 'x'})
            self.assertIn('CLUSTERING must be quadrant or snc4', result.stderr)


if __name__ == '__main__':
    unittest.main()
