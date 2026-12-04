#!/usr/bin/env python3
"""Snapshot the NUMA and CPU topology of a Linux node, and turn a snapshot into a sysfs fixture the engine accepts.

    capture_sysfs.py capture --out DIR_OR_ARCHIVE [--sysfs /sys] [--no-commands]
    capture_sysfs.py fixture CAPTURE --out DIR

`capture` copies, under sysfs/devices/system: every NUMA node's cpulist, meminfo and distance, its access0 and access1
attributes and initiator names (the numaperf data) and its memory-side caches; the node and CPU online lists; and every
CPU's topology files. It adds the output of `numactl -H` and `lscpu` when those commands exist (commands/*.txt) and
capture.json (the tool's version, the files and commands that could not be read). The result is a directory, or a
.tar.gz/.tgz/.tar archive when --out names one; --out must not exist. The host name is neither recorded nor kept in the
command output.

`fixture` reads a capture (directory or archive) and writes only the files src/system/numa.c reads, in the layout
LLAMA_SYSFS_ROOT takes: node online and possible lists, per node cpulist, the MemTotal line of meminfo, distance, the
numaperf read bandwidth and the names of its initiators, and per CPU the online list, package id and thread siblings.
Nothing else survives, so the fixture holds no host name and nothing else that identifies the machine.

Standard library only. Reading /sys needs no privilege; a file that cannot be read is listed in capture.json."""
import argparse
import datetime
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile

FORMAT = 1
SYSTEM = Path('devices/system')
COMMANDS = {'numactl-H.txt': ['numactl', '-H'], 'lscpu.txt': ['lscpu']}
ARCHIVES = ('.tar.gz', '.tgz', '.tar')
LIMIT = 1 << 20  # no sysfs attribute read here is larger
NODE_FILES = ('cpulist', 'meminfo', 'distance')
CPU_FILES = ('physical_package_id', 'core_id', 'thread_siblings_list', 'core_siblings_list', 'die_id', 'cluster_id')
ACCESS = ('access0', 'access1')
# What numa.c reads of a node's access0, and of every CPU.
FIXTURE_ACCESS_FILES = ('read_bandwidth',)
FIXTURE_CPU_FILES = ('physical_package_id', 'thread_siblings_list')


def numbered(directory, prefix):
    """Sorted (number, path) of the entries `prefix<N>` of a directory."""
    found = []
    for entry in directory.iterdir() if directory.is_dir() else ():
        match = re.fullmatch(prefix + r'(\d+)', entry.name)
        if match:
            found.append((int(match.group(1)), entry))
    return sorted(found)


def read_bytes(path, errors):
    try:
        with open(path, 'rb') as stream:
            return stream.read(LIMIT)
    except OSError as error:
        errors.append(f'{path}: {error.strerror or error}')
        return None


def copy_file(source, target, errors):
    data = read_bytes(source, errors)
    if data is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def copy_directory_files(source, target, errors):
    """The regular files of a directory (symlinks are not followed: initiator entries are links to nodes)."""
    if not source.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.is_symlink() or entry.is_dir():
            if re.fullmatch(r'node\d+', entry.name):
                (target / entry.name).mkdir(exist_ok=True)  # an initiator or target node: its name is the datum
        elif entry.is_file():
            copy_file(entry, target / entry.name, errors)


def capture_sysfs(sysfs, out, errors):
    """Copy the topology attributes of `sysfs` into out/sysfs/devices/system."""
    base = out / 'sysfs' / SYSTEM
    source = sysfs / SYSTEM
    for name in ('node/online', 'node/possible', 'cpu/online', 'cpu/present', 'cpu/possible'):
        if (source / name).is_file():
            copy_file(source / name, base / name, errors)
    for number, node in numbered(source / 'node', 'node'):
        target = base / 'node' / f'node{number}'
        for name in NODE_FILES:
            if (node / name).is_file():
                copy_file(node / name, target / name, errors)
        for access in ACCESS:
            for sub in ('initiators', 'targets'):
                copy_directory_files(node / access / sub, target / access / sub, errors)
        cache = node / 'memory_side_cache'
        for _, index in numbered(cache, 'index'):
            copy_directory_files(index, target / 'memory_side_cache' / index.name, errors)
    for number, cpu in numbered(source / 'cpu', 'cpu'):
        for name in CPU_FILES:
            if (cpu / 'topology' / name).is_file():
                copy_file(cpu / 'topology' / name, base / 'cpu' / f'cpu{number}' / 'topology' / name, errors)


def capture_commands(out, errors):
    """numactl -H and lscpu, when present; the host name is replaced. Returns the status of each."""
    status = {}
    host = socket.gethostname()
    for name, command in COMMANDS.items():
        if not shutil.which(command[0]):
            status[name] = 'not found'
            continue
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as error:
            status[name] = f'failed: {error}'
            continue
        text = result.stdout
        for word in {host, host.split('.')[0]} - {''}:
            text = text.replace(word, '<host>')
        (out / 'commands').mkdir(exist_ok=True)
        (out / 'commands' / name).write_text(text)
        status[name] = f'exit {result.returncode}'
        if result.returncode:
            errors.append(f'{" ".join(command)}: exit {result.returncode}')
    return status


def build_capture(sysfs, out, commands):
    errors = []
    out.mkdir(parents=True)
    capture_sysfs(Path(sysfs), out, errors)
    status = capture_commands(out, errors) if commands else {}
    (out / 'capture.json').write_text(json.dumps({
        'format': FORMAT, 'captured_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'commands': status, 'unreadable': errors}, indent=2) + '\n')
    return errors


def capture(args):
    target = Path(args.out)
    if target.exists():
        raise SystemExit(f'{target} already exists')
    archive = target.name.endswith(ARCHIVES)
    if not Path(args.sysfs, SYSTEM / 'node').is_dir():
        raise SystemExit(f'{args.sysfs} has no devices/system/node: pass --sysfs (the root of /sys)')
    with tempfile.TemporaryDirectory() as temp:
        staging = Path(temp) / 'capture'
        errors = build_capture(args.sysfs, staging, not args.no_commands)
        if archive:
            mode = 'w' if target.name.endswith('.tar') else 'w:gz'
            target.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(target, mode) as tar:
                tar.add(staging, arcname='capture')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(staging, target)
    for error in errors:
        print(f'warning: {error}', file=sys.stderr)
    print(f'captured into {target}')


def extract(archive, destination):
    """Unpack a capture archive, refusing anything but plain files and directories inside the destination."""
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            inside = Path(member.name)
            if inside.is_absolute() or '..' in inside.parts or not (member.isfile() or member.isdir()):
                raise SystemExit(f'{archive}: refusing member {member.name!r}')
        options = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
        for member in tar.getmembers():
            tar.extract(member, destination, **options)
    inner = [p for p in Path(destination).iterdir()]
    return inner[0] if len(inner) == 1 and (inner[0] / 'sysfs').is_dir() else Path(destination)


def mem_total_line(text, node):
    match = re.search(r'MemTotal:\s*(\d+)\s*kB', text)
    if not match:
        raise SystemExit(f'node{node}/meminfo has no MemTotal line')
    return f'Node {node} MemTotal:       {match.group(1)} kB'


def write_fixture(source, out):
    """Write the files numa.c reads, from the capture tree `source` (it holds sysfs/devices/system)."""
    system = source / 'sysfs' / SYSTEM
    if not (system / 'node').is_dir():
        raise SystemExit(f'{source} is not a capture: no sysfs/devices/system/node')
    base = out / SYSTEM

    def put(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.strip() + '\n')

    for name in ('node/online', 'node/possible', 'cpu/online'):
        if not (system / name).is_file():
            raise SystemExit(f'{source} has no {name}')
        put(base / name, (system / name).read_text())
    for number, node in numbered(system / 'node', 'node'):
        target = base / 'node' / f'node{number}'
        for name in ('cpulist', 'distance'):
            if not (node / name).is_file():
                raise SystemExit(f'{node} has no {name}')
            put(target / name, (node / name).read_text())
        put(target / 'meminfo', mem_total_line((node / 'meminfo').read_text(), number))
        initiators = node / 'access0' / 'initiators'
        if initiators.is_dir():
            (target / 'access0' / 'initiators').mkdir(parents=True, exist_ok=True)
            for _, entry in numbered(initiators, 'node'):
                (target / 'access0' / 'initiators' / entry.name).mkdir(exist_ok=True)
            for name in FIXTURE_ACCESS_FILES:
                if (initiators / name).is_file():
                    put(target / 'access0' / 'initiators' / name, (initiators / name).read_text())
    for number, cpu in numbered(system / 'cpu', 'cpu'):
        for name in FIXTURE_CPU_FILES:
            if (cpu / 'topology' / name).is_file():
                put(base / 'cpu' / f'cpu{number}' / 'topology' / name, (cpu / 'topology' / name).read_text())


def fixture(args):
    target = Path(args.out)
    if target.exists():
        raise SystemExit(f'{target} already exists')
    with tempfile.TemporaryDirectory() as temp:
        source = Path(args.capture)
        if source.is_file():
            source = extract(source, Path(temp) / 'unpacked')
        elif not source.is_dir():
            raise SystemExit(f'{source}: no such capture')
        write_fixture(source, target)
    print(f'fixture written to {target}: LLAMA_SYSFS_ROOT={target}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    cap = commands.add_parser('capture', help='snapshot a node')
    cap.add_argument('--out', required=True, help='new directory, or a .tar.gz/.tgz/.tar archive')
    cap.add_argument('--sysfs', default='/sys', help='root of the sysfs tree (default /sys)')
    cap.add_argument('--no-commands', action='store_true', help='do not run numactl -H and lscpu')
    cap.set_defaults(run=capture)
    fix = commands.add_parser('fixture', help='convert a capture into a LLAMA_SYSFS_ROOT tree')
    fix.add_argument('capture', help='a capture directory or archive')
    fix.add_argument('--out', required=True, help='new directory')
    fix.set_defaults(run=fixture)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
