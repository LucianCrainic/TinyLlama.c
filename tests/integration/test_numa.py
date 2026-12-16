"""Topology discovery against synthetic sysfs trees (tests/support/sysfs_fixtures.py) through
tests/support/numa_probe.c."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'support'))
import sysfs_fixtures as fx  # noqa: E402

BUILD = Path(sys.argv.pop(1)).resolve()


class TopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.flat = fx.flat(root / 'flat')
        cls.no_numaperf = fx.flat(root / 'no-numaperf', numaperf=False)
        cls.cache = fx.cache(root / 'cache')
        cls.snc = fx.snc4(root / 'snc4')
        cls.hole = fx.flat(root / 'hole', possible='0-7')
        cls.smt = fx.build(root / 'smt', cores=4, smt=2)
        cls.slow = fx.flat(root / 'slow', hbm_bandwidth=100000)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def probe(self, sysfs, *args, success=True, env=None):
        result = subprocess.run([str(BUILD/'numa_probe'), '--sysfs', str(sysfs), *map(str, args)],
                                capture_output=True, text=True, timeout=30, env={**os.environ, **(env or {})})
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('[ERROR]', result.stderr)
        self.assertNotIn('runtime error', result.stderr)
        return result.stderr

    def test_flat_numaperf(self):
        t = self.probe(self.flat)
        self.assertEqual(t['classification'], 'numaperf')
        self.assertEqual((t['nsockets'], t['max_node'], t['mems_allowed']), (2, 3, [0, 1, 2, 3]))
        s0, s1 = t['sockets']
        self.assertEqual(s0['cpus'], list(range(0, 56)))
        self.assertEqual(s1['cpus'], list(range(56, 112)))
        self.assertEqual((s0['ddr_node'], s0['hbm_node'], s1['ddr_node'], s1['hbm_node']), (0, 2, 1, 3))
        self.assertEqual((s0['hbm_bytes'], s0['ddr_bytes']), (64 * fx.GIB * 1024, 256 * fx.GIB * 1024))
        self.assertTrue(s0['ddr_allowed'] and s0['hbm_allowed'] and s1['ddr_allowed'] and s1['hbm_allowed'])
        self.probe(self.flat, '--sockets', 2, '--placement', 'hbm')

    def test_cache_mode_has_no_hbm(self):
        t = self.probe(self.cache)
        self.assertEqual(t['classification'], 'ddr-only')
        self.assertEqual([s['hbm_node'] for s in t['sockets']], [-1, -1])
        self.probe(self.cache, '--placement', 'ddr', '--sockets', 2)
        message = self.probe(self.cache, '--placement', 'hbm', success=False)
        self.assertIn('no HBM node', message)

    def test_snc_is_accepted_and_more_than_two_sockets_are_rejected(self):
        t = self.probe(self.snc)
        self.assertEqual((t['clustering'], t['nsockets'], t['ndomains']), ('snc4', 2, 8))
        self.assertIn('more than two sockets', self.probe(fx.build(Path(self.temp.name)/'four', packages=4, cores=2,
                                                                  hbm=()), success=False))

    def test_missing_numaperf_needs_the_explicit_map(self):
        message = self.probe(self.no_numaperf, success=False)
        self.assertIn('explicit:C0/H0/D0,C1/H1/D1', message)
        t = self.probe(self.no_numaperf, '--topology', 'explicit:0/2/0,1/3/1')
        self.assertEqual(t['classification'], 'explicit')
        self.assertEqual([(s['ddr_node'], s['hbm_node']) for s in t['sockets']], [(0, 2), (1, 3)])

    def test_explicit_map_is_checked_against_the_machine(self):
        for spec, text in [('explicit:0/3/0,1/2/1', 'nearer'),   # HBM crossed: distance relation fails
                           ('explicit:0/2/1,1/3/0', 'not the CPU-bearing DDR node'),
                           ('explicit:0/1/0,1/3/1', 'not an online CPU-less'),
                           ('explicit:0/2/0', 'machine has 2'),
                           ('explicit:0/2/0,0/3/1', 'not the CPU-bearing DDR node'),
                           ('explicit:0/2/0,5/3/1', 'package 5 does not exist'),
                           ('explicit:0/2/0,1/2/1', 'share a node'),
                           ('explicit:nonsense', 'invalid explicit'),
                           ('bogus', 'invalid topology')]:
            with self.subTest(spec=spec):
                self.assertIn(text, self.probe(self.no_numaperf, '--topology', spec, success=False))

    def test_memory_only_node_that_is_not_faster_is_not_hbm(self):
        t = self.probe(self.slow)
        self.assertEqual([s['hbm_node'] for s in t['sockets']], [-1, -1])
        self.assertIn('no HBM node', self.probe(self.slow, '--placement', 'hbm', success=False))

    def test_offline_node_ids_size_the_mask(self):
        t = self.probe(self.hole)
        self.assertEqual((t['max_node'], t['mems_allowed']), (7, [0, 1, 2, 3]))
        self.assertEqual(t['mems_allowed_list'], '0-3')

    def test_restricted_memory_nodes(self):
        t = self.probe(self.flat, '--mems', '0,1,2')
        self.assertEqual(t['mems_allowed'], [0, 1, 2])
        s0, s1 = t['sockets']
        self.assertTrue(s0['hbm_allowed'] and s1['ddr_allowed'])
        self.assertFalse(s1['hbm_allowed'])
        self.assertEqual(s1['hbm_node'], 3)
        message = self.probe(self.flat, '--mems', '0,1,2', '--sockets', 2, '--placement', 'hbm', success=False)
        self.assertIn('node 3', message)
        self.assertIn('allowed memory nodes (0-2)', message)
        # One socket on node 2 is still fine; so is DDR placement on both.
        self.probe(self.flat, '--mems', '0,2', '--cpus', '0-55', '--sockets', 1, '--placement', 'hbm')
        self.probe(self.flat, '--mems', '0,1,2', '--sockets', 2, '--placement', 'ddr')

    def test_restricted_cpus(self):
        t = self.probe(self.flat, '--cpus', '0-27,56-60')
        self.assertEqual([s['cpus'] for s in t['sockets']], [list(range(28)), list(range(56, 61))])
        t = self.probe(self.flat, '--cpus', '0-55')
        self.assertEqual((t['nsockets'], t['sockets'][0]['package']), (1, 0))
        message = self.probe(self.flat, '--cpus', '0-55', '--sockets', 2, success=False)
        self.assertIn('only 1', message)
        t = self.probe(self.flat, '--cpus', '60-70')            # only the second socket is allowed
        self.assertEqual((t['nsockets'], t['sockets'][0]['package'], t['sockets'][0]['hbm_node']), (1, 1, 3))
        self.assertIn('no allowed CPU', self.probe(self.flat, '--cpus', '500', success=False))

    def test_smt_keeps_one_cpu_per_core(self):
        t = self.probe(self.smt, '--topology', 'auto')
        self.assertEqual([s['cpus'] for s in t['sockets']], [[0, 1, 2, 3], [4, 5, 6, 7]])
        # The lowest allowed sibling represents a core, so CPU 8 stands for core 0 (its sibling 0 is not allowed).
        t = self.probe(self.smt, '--cpus', '1-2,8-9')
        self.assertEqual([s['cpus'] for s in t['sockets']], [[1, 2, 8]])

    def test_virtual_topology(self):
        t = self.probe(self.flat, '--topology', 'virtual:2x3')
        self.assertEqual((t['classification'], t['nsockets']), ('virtual', 2))
        self.assertEqual([(s['ncpus'], s['cpus'], s['ddr_node']) for s in t['sockets']], [(3, None, -1)] * 2)
        self.probe(self.flat, '--topology', 'virtual:1x1', '--sockets', 1)
        self.assertIn('needs real NUMA nodes', self.probe(self.flat, '--topology', 'virtual:2x2', '--placement', 'hbm',
                                                          success=False))
        for bad in ('virtual:3x2', 'virtual:2', 'virtual:2x0', 'virtual:2x2x'):
            self.assertIn('invalid virtual topology', self.probe(self.flat, '--topology', bad, success=False))
        # an attempt at the SxT form keeps the message that form always had
        for bad in ('virtual:3x2', 'virtual:2', 'virtual:2x0'):
            with self.subTest(bad=bad):
                self.assertEqual(self.probe(self.flat, '--topology', bad, success=False).strip(),
                                 f"[ERROR] invalid virtual topology '{bad}': expected virtual:SxT with S in 1..2 and T "
                                 ">= 1")

    def test_broken_fixtures_fail_cleanly(self):
        broken = Path(self.temp.name)/'broken'
        shutil.copytree(self.flat, broken)
        (broken/'devices/system/node/node1/distance').write_text('10 21\n')
        self.assertIn('distances', self.probe(broken, success=False))
        (broken/'devices/system/node/node1/distance').unlink()
        self.assertIn('cannot read', self.probe(broken, success=False))
        self.assertIn('cannot read', self.probe(Path(self.temp.name)/'absent', success=False))

    def test_quadrant_domains_are_the_sockets(self):
        for sysfs, args in [(self.flat, ()), (self.cache, ()), (self.flat, ('--cpus', '60-70')),
                            (self.flat, ('--mems', '0,1,2'))]:
            with self.subTest(sysfs=sysfs.name, args=args):
                t = self.probe(sysfs, *args)
                self.assertEqual((t['clustering'], t['ndomains']), ('quadrant', t['nsockets']))
                for index, (socket, domain) in enumerate(zip(t['sockets'], t['domains'])):
                    self.assertEqual((socket['ndomains'], socket['first_domain'], domain['socket']), (1, index, index))
                    for key in ('package', 'ncpus', 'cpus', 'ddr_node', 'hbm_node', 'ddr_allowed', 'hbm_allowed',
                                'ddr_bytes', 'hbm_bytes'):
                        self.assertEqual(domain[key], socket[key], key)


class SncTests(unittest.TestCase):
    """Flat/SNC4 and SNC4 Cache mode on the modelled trees of sysfs_fixtures.snc4_flat; the expectations come from
    DOMAINS and MEM_KIB, so CapturedSncTests runs the same tests on the tree captured on the node with its tables."""
    PERMUTATION = (3, 1, 0, 2, 7, 4, 6, 5)
    DOMAINS = fx.SNC4_DOMAINS
    MEM_KIB = fx.SNC4_CAPTURED_MEM_KIB  # MemTotal (kB) per node: the model writes the captured node's

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.flat = fx.snc4_flat(root / 'flat')
        cls.no_numaperf = fx.snc4_flat(root / 'no-numaperf', numaperf=False)
        cls.socket_hmat = fx.snc4_flat(root / 'socket-hmat', initiators='socket')
        cls.tie = fx.snc4_flat(root / 'tie', initiators='socket', hbm_local=14)
        cls.permuted = fx.snc4_flat(root / 'permuted', hbm_order=cls.PERMUTATION)
        cls.permuted_socket = fx.snc4_flat(root / 'permuted-socket', hbm_order=cls.PERMUTATION, initiators='socket')
        cls.permuted_no_numaperf = fx.snc4_flat(root / 'permuted-no-numaperf', hbm_order=cls.PERMUTATION,
                                                numaperf=False)
        cls.smt = fx.snc4_flat(root / 'smt', smt=2)
        cls.cache = fx.snc4_cache(root / 'cache')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    probe = TopologyTests.probe

    @classmethod
    def expected(cls, hbm_order=None):
        """(package, ddr_node, hbm_node, cpus) per domain from the table, with the HBM numbering permuted."""
        out = []
        for package, ddr, hbm, first, cores in cls.DOMAINS:
            if hbm_order is not None:
                hbm = 8 + hbm_order[ddr]
            out.append((package, ddr, hbm, list(range(first, first + cores))))
        return out

    @staticmethod
    def explicit(pairs):
        return 'explicit:' + ','.join(f'{package}/{hbm}/{ddr}' for package, ddr, hbm, _ in pairs)

    def domains(self, t):
        return [(d['package'], d['ddr_node'], d['hbm_node'], d['cpus']) for d in t['domains']]

    def test_flat_numaperf_pairs_every_domain_with_its_hbm_node(self):
        t = self.probe(self.flat)
        self.assertEqual((t['classification'], t['clustering']), ('numaperf', 'snc4'))
        self.assertEqual((t['nsockets'], t['ndomains'], t['max_node']), (2, 8, 15))
        self.assertEqual(self.domains(t), self.expected())
        self.assertEqual([d['socket'] for d in t['domains']], [0] * 4 + [1] * 4)
        for d in t['domains']:
            self.assertEqual((d['ddr_bytes'], d['hbm_bytes']),
                             (self.MEM_KIB[d['ddr_node']] * 1024, self.MEM_KIB[d['hbm_node']] * 1024))
            self.assertTrue(d['ddr_allowed'] and d['hbm_allowed'])
        # The socket view has no node of its own: a socket spans four domains.
        for index, s in enumerate(t['sockets']):
            self.assertEqual(s['cpus'], list(range(56 * index, 56 * index + 56)))
            self.assertEqual((s['ddr_node'], s['hbm_node'], s['ndomains'], s['first_domain']), (-1, -1, 4, 4 * index))
        for placement in ('hbm', 'ddr'):
            with self.subTest(placement=placement):
                message = self.probe(self.flat, '--sockets', 2, '--placement', placement, success=False)
                self.assertIn('4 memory domains (sub-NUMA clustering, snc4)', message)
                self.assertIn('placement is per domain', message)
        self.probe(self.flat, '--sockets', 2, '--placement', 'file')
        for domain in range(8):
            self.probe(self.flat, '--domain', domain, '--placement', 'hbm')
            self.probe(self.flat, '--domain', domain, '--placement', 'ddr')
        self.assertIn('invalid domain 8', self.probe(self.flat, '--domain', 8, '--placement', 'hbm', success=False))

    def test_missing_numaperf_needs_the_explicit_map(self):
        message = self.probe(self.no_numaperf, success=False)
        self.assertIn('explicit:C0/H0/D0,C1/H1/D1', message)
        self.assertIn('one triple package/HBM node/DDR node per domain (8 on this machine)', message)
        t = self.probe(self.no_numaperf, '--topology', self.explicit(self.expected()))
        self.assertEqual((t['classification'], t['clustering']), ('explicit', 'snc4'))
        self.assertEqual(self.domains(t), self.expected())
        self.probe(self.no_numaperf, '--topology', self.explicit(self.expected()), '--domain', 7, '--placement', 'hbm')

    def test_explicit_map_is_checked_against_the_machine(self):
        good = self.expected()

        def spec(**change):
            pairs = [list(p) for p in good]
            for index, (package, ddr, hbm) in change.items():
                pairs[int(index[1:])][:3] = [package, ddr, hbm]
            return self.explicit(pairs)

        for topology, text in [(spec(d0=(0, 4, 8)), 'node 4 is not a CPU-bearing DDR node of package 0'),
                               (spec(d0=(1, 0, 8)), 'node 0 is not a CPU-bearing DDR node of package 1'),
                               (spec(d1=(0, 0, 9)), 'node 0 is in two triples'),
                               (spec(d1=(0, 1, 8)), 'node 8 is in two triples'),
                               (spec(d0=(0, 0, 1)), 'node 1 is not an online CPU-less'),
                               (spec(d0=(0, 0, 9), d1=(0, 1, 8)), 'node 0 is not nearer to HBM node 9 than to node 8'),
                               (spec(d0=(0, 0, 12), d4=(1, 4, 8)), 'not nearer'),
                               ('explicit:0/8/0,1/12/4', 'describes 2 domain(s) but the machine has 8'),
                               ('explicit:0/8/0;0/9/1', 'expected a comma between triples'),
                               ('explicit:nonsense', 'invalid explicit topology'),
                               (spec(d0=(5, 0, 8)), 'package 5 does not exist')]:
            with self.subTest(topology=topology):
                self.assertIn(text, self.probe(self.no_numaperf, '--topology', topology, success=False))
        message = self.probe(self.no_numaperf, '--topology', 'explicit:nonsense', success=False)
        self.assertIn('one triple package/hbm node/ddr node per domain', message)
        self.assertIn('more than 16 triples', self.probe(self.no_numaperf, '--topology',
                                                         'explicit:' + ','.join(['0/8/0'] * 17), success=False))

    def test_socket_level_initiators_are_paired_by_distance(self):
        t = self.probe(self.socket_hmat)
        self.assertEqual(t['classification'], 'numaperf')
        self.assertEqual(self.domains(t), self.expected())
        message = self.probe(self.tie, success=False)
        self.assertIn('equally near (SLIT distance 14)', message)
        self.assertIn('LLAMA_TOPOLOGY=explicit:', message)
        self.assertIn('one triple package/HBM node/DDR node per domain', message)

    def test_permuted_hbm_numbering_follows_the_machine_not_the_ids(self):
        expected = self.expected(self.PERMUTATION)
        self.assertNotEqual(expected, self.expected())
        for sysfs in (self.permuted, self.permuted_socket):
            with self.subTest(sysfs=sysfs.name):
                self.assertEqual(self.domains(self.probe(sysfs)), expected)
        t = self.probe(self.permuted_no_numaperf, '--topology', self.explicit(expected))
        self.assertEqual(self.domains(t), expected)
        # HBM = DDR + 8 is wrong on this machine, and the distances say so.
        self.assertIn('not nearer', self.probe(self.permuted_no_numaperf, '--topology', self.explicit(self.expected()),
                                               success=False))

    def test_smt_keeps_one_cpu_per_core(self):
        t = self.probe(self.smt)
        self.assertEqual(self.domains(t), self.expected())
        self.assertEqual([d['ncpus'] for d in t['domains']], [14] * 8)
        t = self.probe(self.smt, '--cpus', '112-125')                  # the siblings of domain 0's cores
        self.assertEqual((t['ndomains'], t['domains'][0]['ddr_node'], t['domains'][0]['cpus']),
                         (1, 0, list(range(112, 126))))

    def test_cache_mode_has_ddr_only_domains(self):
        t = self.probe(self.cache)
        self.assertEqual((t['classification'], t['clustering'], t['ndomains']), ('ddr-only', 'snc4', 8))
        self.assertEqual([(d['package'], d['ddr_node'], d['hbm_node'], d['ncpus']) for d in t['domains']],
                         [(i // 4, i, -1, 14) for i in range(8)])
        self.probe(self.cache, '--domain', 3, '--placement', 'ddr')
        self.assertIn('domain 3 (node 3, package 0) has no HBM node',
                      self.probe(self.cache, '--domain', 3, '--placement', 'hbm', success=False))

    def test_job_confined_to_a_socket_or_a_node(self):
        t = self.probe(self.flat, '--cpus', '0-55')
        self.assertEqual((t['nsockets'], t['ndomains'], t['clustering']), (1, 4, 'snc4'))
        self.assertEqual((t['sockets'][0]['ndomains'], t['sockets'][0]['first_domain']), (4, 0))
        self.assertEqual(self.domains(t), self.expected()[:4])
        t = self.probe(self.flat, '--cpus', '0-13', '--mems', '0,8')
        self.assertEqual((t['nsockets'], t['ndomains'], t['clustering']), (1, 1, 'snc4'))
        self.assertEqual(self.domains(t), self.expected()[:1])
        self.probe(self.flat, '--cpus', '0-13', '--mems', '0,8', '--domain', 0, '--placement', 'hbm')
        t = self.probe(self.flat, '--cpus', '60-70')                   # two domains of the second socket only
        self.assertEqual([(d['socket'], d['ddr_node'], d['cpus']) for d in t['domains']],
                         [(0, 4, list(range(60, 70))), (0, 5, [70])])
        self.assertEqual((t['sockets'][0]['package'], t['sockets'][0]['ndomains']), (1, 2))

    def test_hbm_node_outside_the_allowed_memory_nodes(self):
        t = self.probe(self.flat, '--mems', '0-7,8-14')
        self.assertEqual([d['hbm_allowed'] for d in t['domains']], [True] * 7 + [False])
        self.assertEqual(t['domains'][7]['hbm_node'], 15)
        message = self.probe(self.flat, '--mems', '0-7,8-14', '--domain', 7, '--placement', 'hbm', success=False)
        self.assertIn('node 15 (domain 7 HBM)', message)
        self.assertIn('allowed memory nodes (0-14)', message)
        self.probe(self.flat, '--mems', '0-7,8-14', '--domain', 7, '--placement', 'ddr')
        self.probe(self.flat, '--mems', '0-7,8-14', '--domain', 6, '--placement', 'hbm')

    def test_virtual_domains(self):
        for shape, sockets, clustering in [('2x4x2', 2, 'snc4'), ('1x4x2', 1, 'snc4'), ('2x2x3', 2, 'snc2'),
                                           ('2x1x3', 2, 'quadrant')]:
            with self.subTest(shape=shape):
                per, threads = int(shape.split('x')[1]), int(shape.split('x')[2])
                t = self.probe(self.flat, '--topology', 'virtual:' + shape)
                self.assertEqual((t['classification'], t['clustering']), ('virtual', clustering))
                self.assertEqual((t['nsockets'], t['ndomains']), (sockets, sockets * per))
                self.assertEqual([(s['ncpus'], s['ndomains'], s['first_domain'], s['ddr_node']) for s in t['sockets']],
                                 [(per * threads, per, per * i, -1) for i in range(sockets)])
                self.assertEqual([(d['socket'], d['ncpus'], d['cpus'], d['ddr_node'], d['hbm_node'])
                                  for d in t['domains']],
                                 [(i // per, threads, None, -1, -1) for i in range(sockets * per)])
        t = self.probe(self.flat, '--topology', 'virtual:2x3')
        self.assertEqual((t['clustering'], t['ndomains'], [d['ncpus'] for d in t['domains']]), ('quadrant', 2, [3, 3]))
        self.assertIn('needs real NUMA nodes', self.probe(self.flat, '--topology', 'virtual:2x4x2', '--domain', 0,
                                                          '--placement', 'hbm', success=False))
        for bad in ('virtual:2x3x2', 'virtual:3x4x2', 'virtual:0x4x2', 'virtual:2x4x0', 'virtual:2x0x2',
                    'virtual:2x4x2x', 'virtual:2x4x', 'virtual:x4x2', 'virtual:2x4x600000000'):
            with self.subTest(bad=bad):
                message = self.probe(self.flat, '--topology', bad, success=False)
                self.assertIn('invalid virtual topology', message)
                self.assertIn('virtual:SxT', message)
                self.assertIn('virtual:PxDxT', message)

    def test_a_socket_interleaves_over_the_allowed_nodes_of_its_domains(self):
        """A socket as one rank (LLAMA_TP_UNIT=socket) spreads its regions over the allowed nodes of each tier of its
        domains, ascending, whatever the HBM numbering; a job without any of them is refused with the allowed nodes."""
        for sysfs, order in ((self.flat, None), (self.permuted, self.PERMUTATION)):
            for socket in (0, 1):
                with self.subTest(sysfs=sysfs.name, socket=socket):
                    mine = [(ddr, hbm) for package, ddr, hbm, _ in self.expected(order) if package == socket]
                    nodes = self.probe(sysfs, '--socket', socket, '--placement', 'hbm')
                    self.assertEqual(nodes, {'socket': socket, 'ddr_nodes': sorted(d for d, _ in mine),
                                             'hbm_nodes': sorted(h for _, h in mine)})
                    self.probe(sysfs, '--socket', socket, '--placement', 'ddr')
        nodes = self.probe(self.flat, '--mems', '0-7,8-14', '--socket', 1, '--placement', 'hbm')
        self.assertEqual((nodes['ddr_nodes'], nodes['hbm_nodes']), ([4, 5, 6, 7], [12, 13, 14]))
        message = self.probe(self.flat, '--mems', '0-7', '--socket', 0, '--placement', 'hbm', success=False)
        self.assertIn('none of the 4 memory domains of socket 0 (package 0) has an allowed HBM node', message)
        self.assertIn('allowed memory nodes: 0-7', message)
        self.probe(self.flat, '--mems', '0-7', '--socket', 0, '--placement', 'ddr')
        self.probe(self.cache, '--socket', 0, '--placement', 'ddr')
        self.assertIn('has an allowed HBM node', self.probe(self.cache, '--socket', 0, '--placement', 'hbm',
                                                            success=False))
        self.assertIn('needs real NUMA nodes', self.probe(self.flat, '--topology', 'virtual:2x4x2', '--socket', 0,
                                                          '--placement', 'hbm', success=False))

    def test_unsupported_clustering_is_refused(self):
        root = Path(self.temp.name)
        three = shutil.copytree(self.cache, root / 'three')        # package 0: nodes 0, 1 and 3 (node 2 loses its CPUs)
        (three/'devices/system/node/node2/cpulist').write_text('\n')
        (three/'devices/system/node/node3/cpulist').write_text('28-55\n')
        self.assertIn('package 0 has 3 CPU-bearing NUMA nodes', self.probe(three, success=False))
        mixed = shutil.copytree(self.cache, root / 'mixed')        # package 0: one node; package 1: four
        (mixed/'devices/system/node/node0/cpulist').write_text('0-55\n')
        for n in (1, 2, 3):
            (mixed/f'devices/system/node/node{n}/cpulist').write_text('\n')
        message = self.probe(mixed, success=False)
        self.assertIn('package 0 has 1 CPU-bearing NUMA nodes but package 1 has 4', message)
        self.assertIn('mixed clustering', message)


class CapturedSncTests(SncTests):
    """SncTests on the Flat/SNC4 tree captured on the node (sysfs_fixtures.snc4_flat_captured), with and without its
    numaperf data, against the node's own tables. The variants the node cannot show stay with the model: the trees of
    the shared socket test that are not the Flat/SNC4 one are modelled, and the tests of the other variants are not
    inherited (a None attribute is not collected)."""
    DOMAINS = fx.SNC4_CAPTURED_DOMAINS
    MEM_KIB = fx.SNC4_CAPTURED_MEM_KIB
    test_socket_level_initiators_are_paired_by_distance = None
    test_permuted_hbm_numbering_follows_the_machine_not_the_ids = None
    test_smt_keeps_one_cpu_per_core = None
    test_cache_mode_has_ddr_only_domains = None
    test_unsupported_clustering_is_refused = None

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.flat = fx.snc4_flat_captured(root / 'flat')
        cls.no_numaperf = fx.snc4_flat_captured(root / 'no-numaperf', numaperf=False)
        cls.permuted = fx.snc4_flat(root / 'permuted', hbm_order=cls.PERMUTATION)
        cls.cache = fx.snc4_cache(root / 'cache')

    def test_the_captured_tree_is_what_the_capture_tool_writes(self):
        # The committed tree holds only the files numa.c reads, in the layout of tools/capture_sysfs.py fixture.
        system = self.flat / 'devices/system'
        names = sorted(str(p.relative_to(system)) for p in system.rglob('*') if p.is_file())
        self.assertEqual(len(names), 3 + 16 * 4 + 112 * 2, names)
        for name in names:
            self.assertRegex(name, r'^(node/(online|possible)|cpu/online|node/node\d+/(cpulist|meminfo|distance|'
                                   r'access0/initiators/read_bandwidth)|cpu/cpu\d+/topology/(physical_package_id|'
                                   r'thread_siblings_list))$')
        for n in range(16):
            initiators = sorted(p.name for p in (system / f'node/node{n}/access0/initiators').iterdir() if p.is_dir())
            self.assertEqual(initiators, [f'node{n % 8}'], n)
        self.assertFalse(any((self.no_numaperf / 'devices/system/node').glob('node*/access0')))

    def test_the_model_defaults_are_the_captured_node(self):
        # snc4_flat() with its defaults writes every file of the capture with the same contents and initiators (and
        # the core_id files the capture does not keep), so discovery cannot tell them apart.
        model = fx.snc4_flat(Path(self.temp.name) / 'model')
        for path in sorted(self.flat.rglob('*')):
            relative = path.relative_to(self.flat)
            with self.subTest(path=str(relative)):
                self.assertEqual((model / relative).is_dir(), path.is_dir())
                if path.is_file():
                    self.assertEqual((model / relative).read_text(), path.read_text())
        extra = {str(p.relative_to(model)) for p in model.rglob('*') if not (self.flat / p.relative_to(model)).exists()}
        self.assertTrue(extra and all(p.endswith('/topology/core_id') for p in extra), sorted(extra)[:4])
        for args in ((), ('--cpus', '0-55'), ('--cpus', '0-13', '--mems', '0,8'), ('--mems', '0-7,8-14')):
            with self.subTest(args=args):
                self.assertEqual(self.probe(model, *args), self.probe(self.flat, *args))


def allowed_memory_nodes():
    """This process's allowed NUMA nodes that have memory (Linux), ascending; empty elsewhere."""
    status = Path('/proc/self/status')
    if not status.exists():
        return []
    line = next((x for x in status.read_text().splitlines() if x.startswith('Mems_allowed_list:')), '')
    nodes = []
    for part in line.split(':', 1)[-1].strip().split(','):
        if part:
            first, _, last = part.partition('-')
            nodes += range(int(first), int(last or first) + 1)
    meminfo = lambda n: Path(f'/sys/devices/system/node/node{n}/meminfo')
    return [n for n in nodes if meminfo(n).exists() and ' 0 kB' not in
            next((x for x in meminfo(n).read_text().splitlines() if 'MemTotal:' in x), ' 0 kB')]


class RegionTests(unittest.TestCase):
    def run_regions(self, *args, env=None):
        import os
        return subprocess.run([str(BUILD/'test-regions'), *map(str, args)], capture_output=True, text=True, timeout=60,
                              env={**os.environ, **(env or {})})

    def test_failure_during_startup_leaves_nothing_behind(self):
        result = self.run_regions('fail3')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('[ERROR] injected startup failure after 3 regions', result.stderr)
        self.assertEqual(result.stdout.strip(), 'live=0 current=0')

    @unittest.skipUnless(Path('/sys/devices/system/node/node0').exists(), 'needs a NUMA Linux host')
    def test_bind_to_node0_and_injected_failures(self):
        result = self.run_regions('bind', '0', 4 << 20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('node 0', result.stdout)
        for fault, text in [('EPERM', 'Operation not permitted'), ('ENOSYS', 'not implemented'), ('EINVAL', 'Invalid')]:
            with self.subTest(fault=fault):
                result = self.run_regions('bind', '0', 4 << 20, env={'LLAMA_NUMA_FAULT': fault})
                self.assertEqual(result.returncode, 1)
                self.assertIn('cannot bind', result.stderr)
                self.assertIn('NUMA node 0', result.stderr)
                self.assertIn('allowed memory nodes:', result.stderr)
        result = self.run_regions('bind', '999', 4096)
        self.assertEqual(result.returncode, 1)
        self.assertIn('not a possible node', result.stderr)

    def verify(self, *args):
        result = self.run_regions('verify', *map(str, args))
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_portable_region_has_nothing_to_verify(self):
        v = self.verify(-1, 1 << 20, 'half')
        self.assertEqual((v['verify_status'], v['queried'], v['populated_bytes']), (-1, 0, 1 << 19))

    @unittest.skipUnless(Path('/sys/devices/system/node/node0').exists(), 'needs a NUMA Linux host')
    def test_verify_counts_unpopulated_and_correct_pages(self):
        v = self.verify(0, 64 << 20, 'half')
        self.assertEqual(v['verify_status'], 0)
        self.assertTrue(v['full'])
        self.assertEqual(v['wrong_node'] + v['errors'], 0)
        self.assertAlmostEqual(v['missing'] / v['queried'], 0.5, delta=0.02)
        self.assertAlmostEqual(v['on_node'] / v['queried'], 0.5, delta=0.02)
        self.assertEqual(v['numa_maps_policy'], 'bind:0')
        v = self.verify(0, 64 << 20, 'all')
        self.assertEqual((v['on_node'], v['missing']), (v['queried'], 0))
        v = self.verify(0, 64 << 20, 'all', 'samples=64')
        self.assertFalse(v['full'])
        self.assertLessEqual(v['queried'], 64)
        self.assertEqual(v['scheme'], 'stride+extent-endpoints')
        self.assertEqual(v['on_node'], v['queried'])
        v = self.verify(0, 64 << 20, 'all', 'expect=1')            # wrong expectation is reported, not hidden
        self.assertEqual((v['on_node'], v['wrong_node']), (0, v['queried']))


    def test_interleave_outside_linux_names_its_nodes(self):
        if sys.platform.startswith('linux'):
            self.skipTest('binds for real on Linux')
        result = self.run_regions('interleave', '8,9,10,11', 4096)
        self.assertEqual(result.returncode, 1)
        self.assertIn('cannot interleave memory over NUMA nodes 8,9,10,11: explicit placement requires Linux',
                      result.stderr)

    @unittest.skipUnless(len(allowed_memory_nodes()) >= 2, 'needs a Linux host with two allowed memory nodes')
    def test_interleave_spreads_the_pages_over_its_nodes(self):
        nodes = allowed_memory_nodes()[:4]
        result = self.run_regions('interleave', ','.join(map(str, nodes)), 64 << 20, env={'LLAMA_THP': ''})
        self.assertEqual(result.returncode, 0, result.stderr)
        v = json.loads(result.stdout)
        self.assertEqual((v['interleaved'], v['verify_status']), (len(nodes), 0))
        self.assertEqual(v['place'], 'nodes ' + ','.join(map(str, nodes)))
        self.assertEqual((v['on_node'], v['wrong_node'], v['missing'], v['errors']), (v['queried'], 0, 0, 0))
        self.assertEqual(sorted(map(int, v['node_pages'])), nodes)
        for node, pages in v['node_pages'].items():
            self.assertAlmostEqual(pages / v['queried'], 1 / len(nodes), delta=0.05, msg=node)
        self.assertTrue((v['numa_maps_policy'] or 'interleave').startswith('interleave'), v['numa_maps_policy'])
        # LLAMA_THP unset (auto): an interleaved region gets 4 KiB pages; off leaves the system's choice
        self.assertEqual(v['thp_bytes'], 0)
        always = '[always]' in Path('/sys/kernel/mm/transparent_hugepage/enabled').read_text()
        off = json.loads(self.run_regions('interleave', ','.join(map(str, nodes)), 64 << 20,
                                          env={'LLAMA_THP': 'off'}).stdout)
        if always and off['thp_bytes'] is not None:
            self.assertGreater(off['thp_bytes'], 0)
        result = self.run_regions('interleave', ','.join(map(str, nodes)), 4 << 20, env={'LLAMA_NUMA_FAULT': 'EPERM'})
        self.assertEqual(result.returncode, 1)
        self.assertIn('cannot interleave', result.stderr)
        self.assertIn('allowed memory nodes:', result.stderr)


class WorkerTests(unittest.TestCase):
    def run_workers(self, *args, timeout=120):
        return subprocess.run([str(BUILD/'test-workers'), *map(str, args)], capture_output=True, text=True,
                              timeout=timeout)

    def test_barrier_stress_with_random_delays(self):
        for threads in (2, 5, 8):
            with self.subTest(threads=threads):
                result = self.run_workers('barrier', 100000, threads)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_fail_in_a_worker_ends_the_process(self):
        for mode, text in [('fail-worker', 'injected failure in worker 1'), ('fail-leader', 'in the leader')]:
            with self.subTest(mode=mode):
                result = self.run_workers(mode, timeout=30)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(text, result.stderr)

    def test_exchange_stress(self):
        for teams, elements in [((1, 1), 7), ((3, 3), 4096), ((7, 7), 1), ((2, 5), 4096 * 16)]:
            with self.subTest(teams=teams, elements=elements):
                result = self.run_workers('exchange', 2000, *teams, elements, timeout=300)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_fail_during_a_reduction_ends_the_process(self):
        for mode, text in [('exchange-fail-worker', 'exchange worker 1 of socket 1'),
                           ('exchange-fail-leader', 'coordinator of socket 0'),
                           ('exchange-fail-two-level', 'exchange worker 1 of socket 1')]:
            with self.subTest(mode=mode):
                result = self.run_workers(mode, timeout=30)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(text, result.stderr)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'pinning is Linux-only')
    def test_pinned_workers_read_back_their_cpu(self):
        result = self.run_workers('affinity', 4)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        if data['supported']:
            self.assertEqual(data['verified'], 1)
            self.assertTrue(all(w['assigned'] == w['observed'] for w in data['workers']))


class DefaultTests(unittest.TestCase):
    """D2 §7: with LLAMA_SOCKETS and LLAMA_PLACEMENT unset, a node whose two sockets each have an allowed HBM node runs
    on both sockets with the shards in HBM; anything else, or a knob that names a one-socket setup, keeps one socket."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.flat = fx.flat(root / 'flat')
        cls.cache = fx.cache(root / 'cache')
        cls.no_numaperf = fx.flat(root / 'no-numaperf', numaperf=False)
        cls.one = fx.build(root / 'one', packages=1, hbm=(1,))
        cls.snc4 = fx.snc4_flat(root / 'snc4')
        cls.snc4_cache = fx.snc4_cache(root / 'snc4-cache')
        cls.snc4_no_numaperf = fx.snc4_flat(root / 'snc4-no-numaperf', numaperf=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def defaults(self, sysfs, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        result = subprocess.run([str(BUILD/'numa_probe'), '--defaults', '1'], capture_output=True, text=True, timeout=30,
                                env={**base, 'LLAMA_SYSFS_ROOT': str(sysfs), **env})
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        return data['sockets'], data['placement']

    def test_dual_socket_hbm_node_runs_both_sockets_from_hbm(self):
        self.assertEqual(self.defaults(self.flat), (2, 'hbm'))
        self.assertEqual(self.defaults(self.flat, LLAMA_BACKEND='teams', LLAMA_PLACEMENT='hbm'), (2, 'hbm'))
        self.assertEqual(self.defaults(self.flat, LLAMA_SOCKETS='2'), (2, 'hbm'))

    def test_one_socket_where_the_node_or_the_knobs_say_so(self):
        for sysfs in (self.cache, self.no_numaperf, self.one):
            with self.subTest(sysfs=sysfs.name):
                self.assertEqual(self.defaults(sysfs), (1, 'file'))
        for env, expected in (({'LLAMA_SOCKETS': '1'}, (1, 'file')),
                              ({'LLAMA_PLACEMENT': 'ddr'}, (1, 'ddr')), ({'LLAMA_PLACEMENT': 'file'}, (1, 'file')),
                              ({'LLAMA_TOPOLOGY': 'virtual:2x2'}, (1, 'file'))):
            with self.subTest(env=env):
                self.assertEqual(self.defaults(self.flat, **env), expected)

    def test_snc4_flat_runs_a_rank_per_domain_from_hbm(self):
        # Placement is per domain on SNC4: with every domain's HBM node allowed, both sockets run, one rank per domain,
        # each binding its regions to its own HBM node. A given topology still keeps one socket.
        self.assertEqual(self.defaults(self.snc4), (2, 'hbm'))
        self.assertEqual(self.defaults(self.snc4, LLAMA_TOPOLOGY='virtual:2x4x2'), (1, 'file'))

    def layout(self, sysfs, **env):
        """The whole --defaults line: sockets, placement, ranks, domains_per_socket and unit."""
        base = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        result = subprocess.run([str(BUILD/'numa_probe'), '--defaults', '1'], capture_output=True, text=True, timeout=30,
                                env={**base, 'LLAMA_SYSFS_ROOT': str(sysfs), **env})
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def refused(self, sysfs, text, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        result = subprocess.run([str(BUILD/'numa_probe'), '--defaults', '1'], capture_output=True, text=True, timeout=30,
                                env={**base, 'LLAMA_SYSFS_ROOT': str(sysfs), **env})
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(text, result.stderr)

    @staticmethod
    def expect(sockets, placement, ranks, domains, unit='domain'):
        return {'sockets': sockets, 'placement': placement, 'ranks': ranks, 'domains_per_socket': domains, 'unit': unit}

    def test_defaults_line_keeps_its_first_two_keys(self):
        # The keys added for the rank layout come after the two keys the line always had, byte for byte.
        base = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        result = subprocess.run([str(BUILD/'numa_probe'), '--defaults', '1'], capture_output=True, text=True, timeout=30,
                                env={**base, 'LLAMA_SYSFS_ROOT': str(self.flat)})
        self.assertTrue(result.stdout.startswith('{"sockets": 2, "placement": "hbm", "ranks": '), result.stdout)

    def test_quadrant_layouts_have_one_domain_per_socket(self):
        self.assertEqual(self.layout(self.flat), self.expect(2, 'hbm', 2, 1))
        self.assertEqual(self.layout(self.flat, LLAMA_DOMAINS_PER_SOCKET='1'), self.expect(2, 'hbm', 2, 1))
        self.assertEqual(self.layout(self.flat, LLAMA_TP_UNIT='socket'), self.expect(2, 'hbm', 2, 1, 'socket'))
        for sysfs in (self.cache, self.no_numaperf, self.one):
            with self.subTest(sysfs=sysfs.name):
                self.assertEqual(self.layout(sysfs), self.expect(1, 'file', 1, 1))
        self.assertEqual(self.layout(self.flat, LLAMA_TOPOLOGY='virtual:2x3', LLAMA_SOCKETS='2'),
                         self.expect(2, 'file', 2, 1))

    def test_snc4_flat_layouts(self):
        self.assertEqual(self.layout(self.snc4), self.expect(2, 'hbm', 8, 4))
        self.assertEqual(self.layout(self.snc4, LLAMA_PLACEMENT='hbm'), self.expect(2, 'hbm', 8, 4))
        self.assertEqual(self.layout(self.snc4, LLAMA_DOMAINS_PER_SOCKET='2'), self.expect(2, 'hbm', 4, 2))
        self.assertEqual(self.layout(self.snc4, LLAMA_DOMAINS_PER_SOCKET='1'), self.expect(2, 'hbm', 2, 1))
        self.assertEqual(self.layout(self.snc4, LLAMA_DOMAINS_PER_SOCKET='4'), self.expect(2, 'hbm', 8, 4))

    def test_snc4_confined_to_socket_0(self):
        # LLAMA_SOCKETS=1 keeps today's one-rank file run; a domain count splits socket 0 into that many ranks (the
        # default placement rule needs two sockets, so they read the file).
        self.assertEqual(self.layout(self.snc4, LLAMA_SOCKETS='1'), self.expect(1, 'file', 1, 1))
        self.assertEqual(self.layout(self.snc4, LLAMA_SOCKETS='1', LLAMA_DOMAINS_PER_SOCKET='4'),
                         self.expect(1, 'file', 4, 4))
        self.assertEqual(self.layout(self.snc4, LLAMA_SOCKETS='1', LLAMA_DOMAINS_PER_SOCKET='2'),
                         self.expect(1, 'file', 2, 2))

    def test_snc4_cache_mode_and_no_hbm_keep_one_rank(self):
        self.assertEqual(self.layout(self.snc4_cache), self.expect(1, 'file', 1, 1))
        self.assertEqual(self.layout(self.snc4_no_numaperf), self.expect(1, 'file', 1, 1))
        self.assertEqual(self.layout(self.snc4, LLAMA_PLACEMENT='file'), self.expect(1, 'file', 1, 1))
        self.assertEqual(self.layout(self.snc4, LLAMA_TOPOLOGY='virtual:2x4x2'), self.expect(1, 'file', 1, 1))

    def test_virtual_domain_layouts(self):
        self.assertEqual(self.layout(self.flat, LLAMA_TOPOLOGY='virtual:2x4x2', LLAMA_SOCKETS='2'),
                         self.expect(2, 'file', 8, 4))
        self.assertEqual(self.layout(self.flat, LLAMA_TOPOLOGY='virtual:1x4x2', LLAMA_SOCKETS='1',
                                     LLAMA_DOMAINS_PER_SOCKET='4'), self.expect(1, 'file', 4, 4))
        self.assertEqual(self.layout(self.flat, LLAMA_TOPOLOGY='virtual:2x2x2', LLAMA_SOCKETS='2'),
                         self.expect(2, 'file', 4, 2))

    def test_unit_socket_keeps_a_rank_per_socket(self):
        # A socket rank of an SNC4 node spans four domains, so it has no HBM node: the defaults keep one socket, and
        # two sockets read the file.
        self.assertEqual(self.layout(self.snc4, LLAMA_TP_UNIT='socket'), self.expect(1, 'file', 1, 1, 'socket'))
        self.assertEqual(self.layout(self.snc4, LLAMA_TP_UNIT='socket', LLAMA_SOCKETS='2'),
                         self.expect(2, 'file', 2, 1, 'socket'))

    def test_bad_layout_knobs_are_refused(self):
        self.refused(self.snc4, 'LLAMA_TP_UNIT must be domain or socket', LLAMA_TP_UNIT='tile')
        for value in ('3', '8', '0', 'two', '2 '):
            with self.subTest(value=value):
                self.refused(self.snc4, 'LLAMA_DOMAINS_PER_SOCKET must be 1, 2 or 4', LLAMA_DOMAINS_PER_SOCKET=value)
        # More domains than a used socket has
        self.refused(self.flat, 'LLAMA_DOMAINS_PER_SOCKET=2 but socket 0 has 1 allowed memory domain',
                     LLAMA_DOMAINS_PER_SOCKET='2')
        self.refused(self.flat, 'LLAMA_DOMAINS_PER_SOCKET=4 but socket 0 has 1 allowed memory domain',
                     LLAMA_TOPOLOGY='virtual:2x3', LLAMA_SOCKETS='2', LLAMA_DOMAINS_PER_SOCKET='4')
        self.refused(self.flat, 'LLAMA_DOMAINS_PER_SOCKET=4 but socket 0 has 2 allowed memory domain',
                     LLAMA_TOPOLOGY='virtual:2x2x2', LLAMA_SOCKETS='2', LLAMA_DOMAINS_PER_SOCKET='4')
        # A domain count asks for domain ranks
        self.refused(self.snc4, 'LLAMA_DOMAINS_PER_SOCKET=4 needs LLAMA_TP_UNIT=domain', LLAMA_TP_UNIT='socket',
                     LLAMA_DOMAINS_PER_SOCKET='4')

    def confined(self, cpus, **env):
        """--defaults on the Flat/SNC4 fixture with the job's allowed CPUs `cpus` (domain d has cores 14d..14d+13)."""
        base = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        return subprocess.run([str(BUILD/'numa_probe'), '--sysfs', str(self.snc4), '--cpus', cpus, '--defaults', '1'],
                              capture_output=True, text=True, timeout=30, env={**base, **env})

    def test_unequal_domains_name_a_count_both_sockets_have(self):
        # Two sockets with different numbers of allowed domains: the refusal suggests the largest of 4, 2 and 1 that
        # both sockets have, never a count the knob refuses.
        for cpus, counts, fits in (('0-55,56-97', (4, 3), 2), ('0-55,56-83', (4, 2), 2), ('0-55,56-69', (4, 1), 1),
                                   ('0-41,56-111', (3, 4), 2)):
            with self.subTest(cpus=cpus):
                result = self.confined(cpus, LLAMA_SOCKETS='2')
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(f'socket 0 has {counts[0]} allowed memory domains and socket 1 has {counts[1]}',
                              result.stderr)
                self.assertIn(f'(LLAMA_DOMAINS_PER_SOCKET={fits} fits both)', result.stderr)
                result = self.confined(cpus, LLAMA_SOCKETS='2', LLAMA_DOMAINS_PER_SOCKET=str(fits))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['ranks'], 2 * fits)


class CapturedDefaultTests(DefaultTests):
    """The Flat/SNC4 defaults and layouts of DefaultTests on the tree captured on the node, with and without its
    numaperf data (SNC4 Cache mode stays modelled); the Quadrant tests are not inherited (a None attribute is not
    collected)."""
    test_dual_socket_hbm_node_runs_both_sockets_from_hbm = None
    test_one_socket_where_the_node_or_the_knobs_say_so = None
    test_defaults_line_keeps_its_first_two_keys = None
    test_quadrant_layouts_have_one_domain_per_socket = None
    test_virtual_domain_layouts = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        root = Path(cls.temp.name)
        cls.snc4 = fx.snc4_flat_captured(root / 'snc4-captured')
        cls.snc4_no_numaperf = fx.snc4_flat_captured(root / 'snc4-captured-no-numaperf', numaperf=False)


class RealMachineTests(unittest.TestCase):
    def run_probe(self, *args):
        return subprocess.run([str(BUILD/'numa_probe'), *args], capture_output=True, text=True, timeout=30)

    def test_virtual_topology_from_the_environment_path(self):
        result = self.run_probe('--topology', 'virtual:1x2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['classification'], 'virtual')

    @unittest.skipUnless(sys.platform.startswith('linux'), 'real /sys and affinity are Linux-only')
    def test_real_machine_is_classified_or_refused(self):
        result = self.run_probe()
        if result.returncode == 0:
            t = json.loads(result.stdout)
            self.assertGreaterEqual(t['nsockets'], 1)
            self.assertTrue(all(s['cpus'] for s in t['sockets']))
        else:
            self.assertIn('[ERROR] topology discovery failed', result.stderr)


if __name__ == '__main__':
    unittest.main()
