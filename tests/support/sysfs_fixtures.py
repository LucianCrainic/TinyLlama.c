"""Sysfs trees for the discovery tests: synthetic ones shaped like /sys on the two-socket Xeon Max node (their contents
are made up), and the Flat/SNC4 tree captured on the node (tests/support/captured)."""
from pathlib import Path
import shutil

GIB = 1024 * 1024


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + '\n')


def _rng(cpus):
    cpus = sorted(cpus)
    out, start = [], None
    for i, c in enumerate(cpus):
        if start is None:
            start = prev = c
        elif c == prev + 1:
            prev = c
        else:
            out.append((start, prev))
            start = prev = c
    if start is not None:
        out.append((start, prev))
    return ','.join(str(a) if a == b else f'{a}-{b}' for a, b in out)


def build(root, *, packages=2, cores=56, smt=1, ddr_per_package=1, hbm=(2, 3), numaperf=True,
          possible=None, hbm_bandwidth=550000, ddr_bandwidth=300000, mem_kib=256 * GIB):
    """Package p owns cores [p*cores, (p+1)*cores) and, with smt=2, siblings offset by packages*cores.

    DDR nodes are numbered first (package-major), then the CPU-less `hbm` nodes. HBM node hbm[p] is
    nearest to package p (distance 13 local, 23 remote, as on node A)."""
    root = Path(root)
    total_cores = packages * cores
    ncpu = total_cores * smt
    _write(root / 'devices/system/cpu/online', f'0-{ncpu - 1}')
    for cpu in range(ncpu):
        core = cpu % total_cores
        package = core // cores
        siblings = [core + t * total_cores for t in range(smt)]
        base = root / f'devices/system/cpu/cpu{cpu}/topology'
        _write(base / 'physical_package_id', str(package))
        _write(base / 'core_id', str(core % cores))
        _write(base / 'thread_siblings_list', _rng(siblings))
    ddr_nodes = packages * ddr_per_package
    hbm = tuple(hbm)[:packages] if hbm else ()
    nodes = list(range(ddr_nodes)) + list(hbm)
    online = sorted(nodes)
    _write(root / 'devices/system/node/online', _rng(online))
    _write(root / 'devices/system/node/possible', possible or _rng(online))
    per_node = cores // ddr_per_package
    for n in online:
        base = root / f'devices/system/node/node{n}'
        if n < ddr_nodes:
            package, slot = divmod(n, ddr_per_package)
            first = package * cores + slot * per_node
            cpus = [first + i + t * total_cores for i in range(per_node) for t in range(smt)]
            _write(base / 'cpulist', _rng(cpus))
            _write(base / 'meminfo', f'Node {n} MemTotal:       {mem_kib} kB')
        else:
            _write(base / 'cpulist', '')
            _write(base / 'meminfo', f'Node {n} MemTotal:       {64 * GIB} kB')
        row = []
        for m in online:
            if m == n:
                row.append(10)
            elif n < ddr_nodes and m < ddr_nodes:
                row.append(21 if n // ddr_per_package != m // ddr_per_package else 12)
            elif n >= ddr_nodes and m >= ddr_nodes:
                row.append(20)
            else:
                ddr, other = (n, m) if n < ddr_nodes else (m, n)
                package = ddr // ddr_per_package
                row.append(13 if hbm and hbm[package] == other else 23)
        _write(base / 'distance', ' '.join(map(str, row)))
        if numaperf:
            init = base / 'access0/initiators'
            if n < ddr_nodes:
                (init / f'node{n}').mkdir(parents=True, exist_ok=True)
                _write(init / 'read_bandwidth', str(ddr_bandwidth))
            else:
                package = hbm.index(n)
                for slot in range(ddr_per_package):
                    (init / f'node{package * ddr_per_package + slot}').mkdir(parents=True, exist_ok=True)
                _write(init / 'read_bandwidth', str(hbm_bandwidth))
    return root


def flat(root, **kw):
    """node A in Flat mode: 4 nodes, 112 cores, DDR 0/1, HBM 2/3."""
    return build(root, **kw)


def cache(root, **kw):
    """Cache mode: HBM is invisible, two DDR nodes only."""
    return build(root, hbm=(), **kw)


def snc4(root, **kw):
    """Sub-NUMA clustering: four CPU-bearing nodes per package."""
    return build(root, ddr_per_package=4, hbm=(), **kw)


def snc4_cache(root, **kw):
    """SNC4 in Cache mode: eight CPU-bearing DDR nodes of 14 cores, HBM invisible (the same tree as snc4)."""
    return snc4(root, **kw)


# Flat/SNC4, modelled on the literature (Intel tuning guide, OSC Cardinal; see docs/research/snc4-design.md): two
# packages of four domains; domain i is CPU-bearing node i with cores 14i..14i+13 (package i // 4), and its HBM node is
# 8 + i unless snc4_flat(hbm_order=...) permutes the numbering. SNC4_DOMAINS is what discovery must report for that
# default tree: (package, ddr_node, hbm_node, first core, cores) per domain, socket-major. The tests read their
# expectations from these tables only, so the tree captured on the node (snc4_flat_captured(), below) runs the same
# tests with its own tables; the model keeps the variants the node cannot show (a permuted numbering, socket-level
# HMAT, SMT, Cache mode).
SNC4_DOMAINS = [(i // 4, i, 8 + i, 14 * i, 14) for i in range(8)]
# Every HBM node is 16 GiB (captured on the SNC4 node, December 2026). The DDR nodes are not whole GiB: the model writes
# the captured MemTotal of every node (SNC4_CAPTURED_MEM_KIB), about 126 GiB of DDR per node where the literature-based
# model had 64.
SNC4_GIB = {'hbm': 16}


# The Flat/SNC4 node as captured on it in December 2026 (scripts/snc4-bringup.sbatch STAGE=capture, converted by
# tools/capture_sysfs.py fixture, which keeps only the files src/system/numa.c reads and nothing that names the
# machine); numa_probe on the live node and on this tree agreed. What the node shows: CPU-bearing nodes 0-7 of 14 cores
# (no SMT), package i // 4; CPU-less HBM nodes 8-15, node 8 + i the HBM node of domain i; access0 (HMAT) initiators per
# domain (an HBM node lists only its own domain's node; access1 is the same); the SLIT matrix of snc4_flat(); MemTotal
# in kB as below (the DDR nodes are not all equal, every HBM node is exactly 16 GiB); access0 read_bandwidth 262100 on
# a DDR node and 869100 on an HBM node; no memory-side cache. snc4_flat() with its defaults writes the same tree.
CAPTURED = Path(__file__).resolve().parent / 'captured'
SNC4_CAPTURED_DOMAINS = [(i // 4, i, 8 + i, 14 * i, 14) for i in range(8)]
SNC4_CAPTURED_MEM_KIB = {0: 131246720, 1: 132116776, 2: 132116772, 3: 132074052, 4: 132116776, 5: 132116776,
                         6: 132116776, 7: 132109628, **{n: 16 * GIB for n in range(8, 16)}}


def captured(name, root, *, numaperf=True):
    """Copy the committed capture tests/support/captured/<name> to `root` and return it.

    An access0 initiator is a directory in the tool's output (a symlink in /sys) and only its name is read; git keeps no
    empty directory, so it is committed as an empty file and turned back into a directory here. numaperf=False drops
    every access0 directory, as a firmware without HMAT would."""
    root = Path(root)
    shutil.copytree(CAPTURED / name, root)
    for node in sorted((root / 'devices/system/node').glob('node[0-9]*')):
        if not numaperf:
            shutil.rmtree(node / 'access0', ignore_errors=True)
            continue
        for marker in (node / 'access0/initiators').glob('node[0-9]*'):
            if marker.is_file():
                marker.unlink()
                marker.mkdir()
    return root


def snc4_flat_captured(root, *, numaperf=True):
    """The Flat/SNC4 node as captured: expectations in SNC4_CAPTURED_DOMAINS and SNC4_CAPTURED_MEM_KIB."""
    return captured('snc4-flat', root, numaperf=numaperf)


def snc4_flat(root, *, smt=1, numaperf=True, initiators='domain', hbm_order=None, hbm_local=13,
              hbm_bandwidth=869100, ddr_bandwidth=262100):
    """Flat/SNC4: CPU-bearing nodes 0-7 of 14 cores (about 126 GiB DDR each), CPU-less HBM nodes 8-15 of 16 GiB.

    With the defaults the tree is the one captured on the SNC4 node in December 2026, file for file (bar the core_id
    files, which the capture does not keep): its MemTotal per node (SNC4_CAPTURED_MEM_KIB), its SLIT matrix and its
    access0 read_bandwidth (262100 on a DDR node, 869100 on an HBM node, where the literature-based model had 60000 and
    200000). The parameters turn it into the variants the node cannot show.

    hbm_order: a permutation of range(8); domain i's HBM node is 8 + hbm_order[i] (default: the identity).
    initiators: 'domain' (each HBM node's access0 initiator is its own domain's node) or 'socket' (all four
    CPU-bearing nodes of its package, as a firmware with socket-level HMAT would publish).
    smt=2: CPU c + 112 is the sibling of CPU c, as build() lays them out.

    The SLIT distances are the captured node's: local 10; DDR-DDR 12 in a package, 21 across; a DDR node to its own HBM
    node `hbm_local` (13), to another HBM node of its package 14, to an HBM node of the other package 23; HBM-HBM 14 in
    a package, 23 across. hbm_local=14 makes a DDR node as near to every HBM node of its package as to its own."""
    root = Path(root)
    packages, domains, cores = 2, 8, 14
    total_cores = domains * cores
    order = list(hbm_order) if hbm_order is not None else list(range(domains))
    assert sorted(order) == list(range(domains)), 'hbm_order must be a permutation of range(8)'
    hbm_of = {d: domains + order[d] for d in range(domains)}           # domain -> HBM node
    domain_of = {h: d for d, h in hbm_of.items()}                       # HBM node -> domain
    ncpu = total_cores * smt
    _write(root / 'devices/system/cpu/online', f'0-{ncpu - 1}')
    for cpu in range(ncpu):
        core = cpu % total_cores
        base = root / f'devices/system/cpu/cpu{cpu}/topology'
        _write(base / 'physical_package_id', str(core // (total_cores // packages)))
        _write(base / 'core_id', str(core % (total_cores // packages)))
        _write(base / 'thread_siblings_list', _rng([core + t * total_cores for t in range(smt)]))
    online = list(range(2 * domains))
    _write(root / 'devices/system/node/online', _rng(online))
    _write(root / 'devices/system/node/possible', _rng(online))

    def package(node):
        return (node if node < domains else domain_of[node]) // (domains // packages)

    def distance(a, b):
        if a == b:
            return 10
        same = package(a) == package(b)
        if a < domains and b < domains:
            return 12 if same else 21
        if a >= domains and b >= domains:
            return 14 if same else 23
        ddr, hbm = (a, b) if a < domains else (b, a)
        return hbm_local if hbm_of[ddr] == hbm else 14 if same else 23

    for n in online:
        base = root / f'devices/system/node/node{n}'
        if n < domains:
            cpus = [n * cores + i + t * total_cores for i in range(cores) for t in range(smt)]
            _write(base / 'cpulist', _rng(cpus))
        else:
            _write(base / 'cpulist', '')
        _write(base / 'meminfo', f'Node {n} MemTotal:       {SNC4_CAPTURED_MEM_KIB[n]} kB')
        _write(base / 'distance', ' '.join(str(distance(n, m)) for m in online))
        if numaperf:
            init = base / 'access0/initiators'
            if n < domains:
                nodes, bandwidth = [n], ddr_bandwidth
            elif initiators == 'socket':
                nodes, bandwidth = [d for d in range(domains) if package(d) == package(n)], hbm_bandwidth
            else:
                nodes, bandwidth = [domain_of[n]], hbm_bandwidth
            for k in nodes:
                (init / f'node{k}').mkdir(parents=True, exist_ok=True)
            _write(init / 'read_bandwidth', str(bandwidth))
    return root
