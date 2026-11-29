"""Parser of the perf stat CSV of the HBM/DDR research campaigns, and the byte factor of one counter unit.

parse_perf turns the output of `perf stat -a --per-socket -I 200 -x,` into a time series per (socket, event); the
constants are the bytes one CAS or flit count stands for and the nominal core frequency. Stdlib only."""
from pathlib import Path
import re

# ---- byte factors --------------------------------------------------------------------------------------------------
DDR_CAS_BYTES = 64  # uncore_imc event 0x05 umask 0xcf (CAS_COUNT.RD): one 64-byte line per count
# uncore_type_14 hbm_cas_rd counts 32-byte units, not 64: calibrated with `--calibrate` of tools/xengine_summary.py
# (at develop 6647545) on c / 1S / D decode runs (check job 5892172): 1S-DDR reads 7.87 GB/token (64 B per
# ddr_cas_rd), 1S-HBM 15.67 GB/token at 64 B but 7.84 GB/token at 32 B, against the nominal 7.97 GB of weights.
HBM_CAS_BYTES = 32
# UNC_UPI_RxL_FLITS.ALL_DATA / TxL: a 64-byte cache line travels as 9 data flits (8 payload flits + 1 header flit), so one
# data flit stands for 64/9 bytes of payload (the convention of Intel PCM for Skylake-SP and later). ASSUMPTION: recalled
# from PCM, not verified on this CPU; edit this constant (e.g. 8 for raw 8-byte payload per flit) to change it.
UPI_DATA_FLIT_BYTES = 64 / 9
NOMINAL_GHZ = 1.9  # Xeon Max 9480 base frequency = TSC = ref-cycles rate

EVENT_NAMES = {
    'ddr_cas_rd': 'ddr', 'hbm_cas_rd': 'hbm', 'ddr_cas_wr': 'ddr_wr', 'hbm_cas_wr': 'hbm_wr',
    'unc_upi_rxl_flits.all_data': 'upi_rx', 'unc_upi_txl_flits.all_data': 'upi_tx',
    'power/energy-pkg/': 'pkg_j', 'power/energy-ram/': 'ram_j', 'cycles': 'cycles', 'ref-cycles': 'ref_cycles',
    'context-switches': 'context_switches', 'cpu-migrations': 'cpu_migrations',
    'instructions': 'instructions', 'exe.amx_busy': 'amx_busy', 'amx_ops_retired.int8': 'amx_ops',
}


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def parse_perf(path):
    """{(socket, event): [(t0, t1, value|None, pct)]}. Per-socket and plain, with and without -I, are all accepted;
    plain (system- or process-wide) counts go to socket 0."""
    series = {}
    last_t = {}
    text = Path(path).read_text() if path and Path(path).exists() else ''
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        f = line.split(',')
        t = None
        socket = 0
        i = 0
        if re.fullmatch(r'S\d+', f[0]):  # S0,ncpu,value,...
            socket, i = int(f[0][1:]), 2
        elif len(f) > 1 and re.fullmatch(r'S\d+', f[1]):  # time,S0,ncpu,value,...
            t, socket, i = _number(f[0]), int(f[1][1:]), 3
        elif len(f) > 1 and _number(f[0]) is not None and (_number(f[1]) is not None or f[1].startswith('<')):
            t, i = _number(f[0]), 1  # time,value,...
        try:
            value, event, run_ns, pct = f[i], f[i + 2], f[i + 3], f[i + 4]
        except IndexError:
            continue
        event = re.sub(r':[A-Za-z]+$', '', event.strip()).lower()
        name = EVENT_NAMES.get(event)
        if name is None:
            continue
        v = _number(value)
        p = _number(pct)
        key = (socket, name)
        if t is None:  # one count for the whole run: a single interval [0, run time]
            rt = (_number(run_ns) or 0) / 1e9
            series.setdefault(key, []).append((0.0, rt, v, p))
            continue
        t0 = last_t.get(key, 0.0)
        last_t[key] = t
        series.setdefault(key, []).append((t0, t, v, p))
    return series
