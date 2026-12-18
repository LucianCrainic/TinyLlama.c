"""Tests of tools/capture_sysfs.py: a capture of a synthetic sysfs tree, its conversion into a fixture, and that
numa_probe (the engine's own discovery) reports the same topology for the original tree and for the converted one. Needs
BUILD_DIR (the build directory with numa_probe) for the discovery checks; the rest runs without it."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT/'tests'/'support'))
import capture_sysfs as cs  # noqa: E402
import sysfs_fixtures as fx  # noqa: E402

BUILD = Path(os.environ['BUILD_DIR']) if os.environ.get('BUILD_DIR') else None
TOOL = ROOT/'tools'/'capture_sysfs.py'


def decorate(root):
    """Make a synthetic tree look more like the real /sys: initiators are symlinks to nodes, and there are attributes
    and memory-side caches the engine never reads."""
    root = Path(root)
    node_dir = root/'devices/system/node'
    for node in sorted(node_dir.glob('node[0-9]*')):
        for access in ('access0', 'access1'):
            initiators = node/access/'initiators'
            initiators.mkdir(parents=True, exist_ok=True)
            for entry in list(initiators.glob('node*')):
                entry.rmdir()
                entry.symlink_to(f'../../../{entry.name}')
            for name, value in (('read_bandwidth', '123456'), ('write_bandwidth', '65432'), ('read_latency', '100'),
                                ('write_latency', '110')):
                (initiators/name).write_text(value + '\n')
        (node/'numastat').write_text('numa_hit 1\n')
        (node/'memory_side_cache/index1').mkdir(parents=True, exist_ok=True)
        (node/'memory_side_cache/index1/size').write_text('4096\n')
        text = (node/'meminfo').read_text()
        (node/'meminfo').write_text(text + f'Node {node.name[4:]} MemFree:        1 kB\nNode {node.name[4:]} Active: 7 kB\n')
    for cpu in sorted((root/'devices/system/cpu').glob('cpu[0-9]*')):
        (cpu/'topology/die_id').write_text('0\n')
        (cpu/'topology/core_siblings_list').write_text('0-55\n')
        (cpu/'topology/cpu_secret').write_text('not a topology file\n')
    (root/'devices/system/cpu/offline').write_text('\n')
    return root


def files(root):
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file())


def run_tool(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def capture(self, tree, name='cap', *extra):
        result = run_tool('capture', '--sysfs', tree, '--out', self.root/name, '--no-commands', *extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.root/name

    def test_capture_keeps_numaperf_and_cache_files_and_initiator_names(self):
        tree = decorate(fx.snc4_flat(self.root/'tree'))
        cap = self.capture(tree)
        node = cap/'sysfs/devices/system/node/node8'
        self.assertEqual((node/'cpulist').read_text().strip(), '')
        for access in ('access0', 'access1'):
            self.assertEqual((node/access/'initiators/read_bandwidth').read_text().strip(), '123456')
            self.assertEqual((node/access/'initiators/read_latency').read_text().strip(), '100')
        self.assertTrue((node/'access0/initiators/node0').is_dir())  # a symlink in the tree, a marker in the capture
        self.assertEqual((node/'memory_side_cache/index1/size').read_text().strip(), '4096')
        self.assertIn('MemFree', (node/'meminfo').read_text())
        topology = cap/'sysfs/devices/system/cpu/cpu5/topology'
        self.assertEqual(sorted(p.name for p in topology.iterdir()),
                         ['core_id', 'core_siblings_list', 'die_id', 'physical_package_id', 'thread_siblings_list'])
        record = json.loads((cap/'capture.json').read_text())
        self.assertEqual((record['format'], record['commands'], record['unreadable']), (1, {}, []))
        self.assertNotIn(os.uname().nodename, (cap/'capture.json').read_text())

    def test_capture_refuses_an_existing_output_and_a_tree_without_nodes(self):
        tree = fx.flat(self.root/'tree')
        cap = self.capture(tree)
        result = run_tool('capture', '--sysfs', tree, '--out', cap, '--no-commands')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already exists', result.stderr)
        result = run_tool('capture', '--sysfs', self.root, '--out', self.root/'other', '--no-commands')
        self.assertIn('no devices/system/node', result.stderr)

    def test_commands_are_captured_when_present_and_the_host_name_is_replaced(self):
        tree = fx.flat(self.root/'tree')
        bin_dir = self.root/'bin'
        bin_dir.mkdir()
        host = os.uname().nodename
        (bin_dir/'numactl').write_text(f'#!/bin/sh\necho "available: 4 nodes (0-3) on {host}"\n')
        (bin_dir/'numactl').chmod(stat.S_IRWXU)
        env = {**os.environ, 'PATH': f'{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin'}
        result = subprocess.run([sys.executable, str(TOOL), 'capture', '--sysfs', str(tree), '--out',
                                 str(self.root/'cap')], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (self.root/'cap/commands/numactl-H.txt').read_text()
        self.assertIn('available: 4 nodes', text)
        self.assertNotIn(host, text)
        record = json.loads((self.root/'cap/capture.json').read_text())
        self.assertEqual(record['commands']['numactl-H.txt'], 'exit 0')
        self.assertIn(record['commands']['lscpu.txt'], ('not found', 'exit 0'))

    def test_the_fixture_holds_only_what_the_engine_reads(self):
        tree = decorate(fx.snc4_flat(self.root/'tree'))
        cap = self.capture(tree)
        result = run_tool('fixture', cap, '--out', self.root/'fixture')
        self.assertEqual(result.returncode, 0, result.stderr)
        kept = files(self.root/'fixture')
        allowed = {'node/online', 'node/possible', 'cpu/online'} | {f'node/node{n}/{f}' for n in range(16) for f in
                                                                    ('cpulist', 'meminfo', 'distance')}
        for path in kept:
            relative = path.replace('devices/system/', '')
            ok = (relative in allowed or relative.endswith('access0/initiators/read_bandwidth') or
                  relative.rsplit('/', 1)[-1] in ('physical_package_id', 'thread_siblings_list'))
            self.assertTrue(ok, path)
        self.assertEqual((self.root/'fixture/devices/system/node/node8/meminfo').read_text(),
                         f'Node 8 MemTotal:       {16 * fx.GIB} kB\n')
        self.assertTrue((self.root/'fixture/devices/system/node/node8/access0/initiators/node0').is_dir())
        self.assertFalse((self.root/'fixture/devices/system/node/node8/access1').exists())
        self.assertFalse(any('cpu_secret' in p or 'numastat' in p or 'memory_side_cache' in p for p in kept))
        self.assertEqual(run_tool('fixture', cap, '--out', self.root/'fixture').returncode, 1)

    def test_archive_round_trip(self):
        tree = fx.flat(self.root/'tree')
        archive = self.capture(tree, 'cap.tar.gz')
        self.assertTrue(tarfile.is_tarfile(archive))
        result = run_tool('fixture', archive, '--out', self.root/'fixture')
        self.assertEqual(result.returncode, 0, result.stderr)
        direct = self.capture(tree, 'direct')
        run_tool('fixture', direct, '--out', self.root/'fixture2')
        self.assertEqual(files(self.root/'fixture'), files(self.root/'fixture2'))

    def test_unsafe_archives_are_refused(self):
        archive = self.root/'bad.tar'
        with tarfile.open(archive, 'w') as tar:
            info = tarfile.TarInfo('capture/../escape')
            info.size = 0
            tar.addfile(info)
        result = run_tool('fixture', archive, '--out', self.root/'fixture')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('refusing member', result.stderr)
        self.assertFalse((self.root/'fixture').exists())

    def test_a_directory_that_is_no_capture_is_refused(self):
        result = run_tool('fixture', self.root, '--out', self.root/'fixture')
        self.assertIn('not a capture', result.stderr)


@unittest.skipUnless(BUILD and (BUILD/'numa_probe').exists(), 'BUILD_DIR with numa_probe is not set')
class DiscoveryTests(unittest.TestCase):
    """The engine's discovery cannot tell a converted capture from the tree it was captured from."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def probe(self, tree, *args):
        result = subprocess.run([str(BUILD/'numa_probe'), '--sysfs', str(tree), *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_same_discovery_before_and_after(self):
        trees = {'quadrant': fx.flat, 'quadrant-smt': lambda p: fx.build(p, cores=4, smt=2),
                 'quadrant-cache': fx.cache, 'snc4': fx.snc4_flat, 'snc4-smt': lambda p: fx.snc4_flat(p, smt=2),
                 'snc4-socket-initiators': lambda p: fx.snc4_flat(p, initiators='socket'),
                 'snc4-permuted': lambda p: fx.snc4_flat(p, hbm_order=[3, 2, 1, 0, 7, 6, 5, 4]),
                 'snc4-cache': fx.snc4_cache, 'snc4-captured': fx.snc4_flat_captured}
        explicit = 'explicit:' + ','.join(f'{d // 4}/{8 + d}/{d}' for d in range(8))
        trees['snc4-no-numaperf'] = lambda p: fx.snc4_flat(p, numaperf=False)
        for name, make in trees.items():
            for decorated in ((False,) if name == 'snc4-no-numaperf' else (False, True)):
                with self.subTest(tree=name, decorated=decorated):
                    tree = make(self.root/f'{name}-{decorated}')
                    if decorated:
                        decorate(tree)
                    cap = self.root/f'{name}-{decorated}-cap'
                    fixture = self.root/f'{name}-{decorated}-fixture'
                    self.assertEqual(run_tool('capture', '--sysfs', tree, '--out', cap, '--no-commands').returncode, 0)
                    self.assertEqual(run_tool('fixture', cap, '--out', fixture).returncode, 0)
                    topology = ('--topology', explicit) if name == 'snc4-no-numaperf' else ()
                    for extra in (topology, (*topology, '--cpus', '0-13'), (*topology, '--mems', '0,8')):
                        self.assertEqual(self.probe(tree, *extra), self.probe(fixture, *extra), extra)
        # the two clusterings are what the probe says they are
        quadrant = self.probe(self.root/'quadrant-False-fixture')
        snc4 = self.probe(self.root/'snc4-False-fixture')
        self.assertEqual((quadrant['clustering'], quadrant['ndomains']), ('quadrant', 2))
        self.assertEqual((snc4['clustering'], snc4['ndomains']), ('snc4', 8))


if __name__ == '__main__':
    unittest.main()
