# shellcheck shell=bash
# The steps of scripts/cresco8.sbatch (STAGE=check and STAGE=bench on a CRESCO8 Flat node). Source this file after
# `set -euo pipefail`. Hosts, gateways and credentials never belong here, and model locations only ever arrive through
# MODELS="NAME:ARTIFACTS:HF ...". The phase scripts of the finished campaigns (A1-A6, B1-B7, C1-C7, D1-D3, E0-E6) are at
# the tag campaigns-2026-11.

die() {
  printf '%s\n' "$*" >&2
  exit 1
}

# DRY_RUN=1 prints every command a stage would run instead of running it, so a run matrix can be checked on a laptop:
# each step that honours it (run_engine, hf_gate, run_test_tiers) appends one line to OUT/dry-run.txt and returns. The
# skips a submitter sets still apply (with SKIP_TEST=1, run_test_tiers prints that the tiers are skipped). The Quadrant
# job (scripts/cresco8.sbatch) skips its whole check prelude in a dry run, so its test tiers are not listed.
dry_run() {
  [[ ${DRY_RUN:-0} == 1 ]]
}

# Required: ROOT (tree under test), OUT (must not exist yet), PYTHON. Optional: MODELS (without it every model-based step
# is skipped and recorded as such), STAGE=check|bench (default check), REPEATS (default 3), PRECISIONS (default
# "fp32 int8": the checkpoints; the bench stage adds the BF16 prefill of the FP32 checkpoint), CLUSTERING=quadrant|snc4
# (default quadrant: the BIOS clustering the job asks for; check_clustering asserts that the node has it). A job with other
# stage names sets STAGES (default "check bench") before require_env.
require_env() {
  : "${SLURM_JOB_ID:?submit through Slurm}"
  : "${ROOT:?tree under test required}"
  : "${OUT:?unique results directory required}"
  : "${PYTHON:?validation Python required}"
  MODELS=${MODELS:-}
  STAGE=${STAGE:-check}
  REPEATS=${REPEATS:-3}
  PRECISIONS=${PRECISIONS:-"fp32 int8"}
  CLUSTERING=${CLUSTERING:-quadrant}
  DRY_RUN=${DRY_RUN:-0}
  [[ $DRY_RUN == 0 || $DRY_RUN == 1 ]] || die "DRY_RUN must be 0 or 1, got '$DRY_RUN'"
  STAGES=${STAGES:-"check bench"}
  [[ " $STAGES " == *" $STAGE "* ]] || die "STAGE must be ${STAGES// / or }, got '$STAGE'"
  [[ $REPEATS =~ ^[1-9][0-9]*$ ]] || die "REPEATS must be a positive integer, got '$REPEATS'"
  [[ $CLUSTERING == quadrant || $CLUSTERING == snc4 ]] || die "CLUSTERING must be quadrant or snc4, got '$CLUSTERING'"
  local precision entry
  for precision in $PRECISIONS; do
    [[ $precision == fp32 || $precision == int8 ]] || die "PRECISIONS must list fp32 and/or int8, got '$PRECISIONS'"
  done
  [[ -z ${PHASE:-} ]] || die "PHASE is gone (F6): STAGE=check or STAGE=bench; the phase scripts are at tag campaigns-2026-11"
  [[ ! -e $OUT ]] || die "OUT '$OUT' already exists"
  for entry in $MODELS; do
    [[ $entry =~ ^[^:]+:[^:]+:[^:]+$ ]] || die "MODELS entry '$entry' is not NAME:ARTIFACTS:HF"
  done
  export STAGE REPEATS PRECISIONS MODELS DRY_RUN CLUSTERING
}

# Creates OUT, records the exit status, removes the staging directory, and tees job output into OUT. Engine knobs a
# submitter exports apply to every run of the job (record_environment writes them down); unset, runs take the engine's
# defaults (architecture.md section 2.1), except where a step names its configuration.
job_begin() {
  mkdir "$OUT"
  shm=
  finish() {
    local status=$?
    printf 'exit_code=%s\n' "$status" > "$OUT/exit-status.txt"
    [[ -z $shm ]] || rm -rf -- "$shm"
    exit "$status"
  }
  trap finish EXIT
  exec > >(tee "$OUT/job.stdout") 2> >(tee "$OUT/job.stderr" >&2)
  export USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
}

record_environment() {
  {
    date -u +%FT%TZ; hostname; uname -a; lscpu; numactl -H
    # Platform state that can change across a maintenance (a confound of any before/after comparison).
    printf 'microcode: %s\n' "$(grep -m1 '^microcode' /proc/cpuinfo | sed 's/.*: //')"
    printf 'bios: %s %s\n' "$(cat /sys/class/dmi/id/bios_version 2> /dev/null)" "$(cat /sys/class/dmi/id/bios_date 2> /dev/null)"
    printf 'thp_enabled: %s\nthp_defrag: %s\n' "$(cat /sys/kernel/mm/transparent_hugepage/enabled 2> /dev/null)" \
      "$(cat /sys/kernel/mm/transparent_hugepage/defrag 2> /dev/null)"
    printf 'no_turbo: %s\nboost: %s\n' "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2> /dev/null)" \
      "$(cat /sys/devices/system/cpu/cpufreq/boost 2> /dev/null)"
    printf 'scaling_driver: %s\ngovernor: %s\nepp: %s\n' \
      "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2> /dev/null)" \
      "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2> /dev/null)" \
      "$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2> /dev/null)"
    printf 'smt_control: %s\nnuma_balancing: %s\n' "$(cat /sys/devices/system/cpu/smt/control 2> /dev/null)" \
      "$(cat /proc/sys/kernel/numa_balancing 2> /dev/null)"
    printf 'cmdline: %s\n' "$(cat /proc/cmdline)"
    scontrol show job "$SLURM_JOB_ID"
    gcc --version; pkg-config --modversion libpcre2-8
    printf "%s %s\n" "$ROOT" "$(cat "$ROOT/COMMIT" 2> /dev/null || git -C "$ROOT" rev-parse HEAD)"
    printf 'STAGE=%s REPEATS=%s PRECISIONS=%s MODELS=%s\n' "$STAGE" "$REPEATS" "$PRECISIONS" "$MODELS"
    printf 'engine knobs exported job-wide: %s\n' "$(env | grep '^LLAMA_' | sort | tr '\n' ' ')"
  } > "$OUT/environment.txt"
  (cd "$ROOT" && find src tests tools scripts cmake CMakeLists.txt CMakePresets.json -type f ! -path '*/__pycache__/*' -print0 | sort -z |
    xargs -0 sha256sum) > "$OUT/source-$(basename "$ROOT").sha256"
}

# The explicit memory-domain map (package/HBM node/DDR node, one triple per domain) of a clustering on a Flat node: what
# LLAMA_TOPOLOGY takes where a job must not depend on discovery. Quadrant: one domain per socket. SNC4: four per socket,
# DDR nodes 0-7 and HBM nodes 8-15 (the numbering the design assumes; check_clustering records what the node shows).
default_topology() {
  case ${1:-${CLUSTERING:-quadrant}} in
    quadrant) printf '%s\n' 'explicit:0/2/0,1/3/1' ;;
    snc4) printf '%s\n' 'explicit:0/8/0,0/9/1,0/10/2,0/11/3,1/12/4,1/13/5,1/14/6,1/15/7' ;;
    *) die "no default topology for clustering '${1:-}'" ;;
  esac
}

# socket_nodes CLUSTERING SOCKET: the NUMA nodes of a socket's CPUs, as a numactl node list (the DDR nodes: HBM nodes have
# no CPUs). A job that must run on one whole socket binds CPUs and memory to these.
socket_nodes() {
  case $1 in
    quadrant) printf '%s\n' "$2" ;;
    snc4) printf '%s\n' "$(($2 * 4))-$(($2 * 4 + 3))" ;;
    *) die "no socket nodes for clustering '$1'" ;;
  esac
}

# Clustering evidence in OUT/flat-mode.json: no ACPI memory-side cache (Flat mode), the nodes of the clustering the job
# asks for (CLUSTERING; Quadrant: DDR 0-1 and two CPU-less ~64 GiB HBM nodes 2-3; SNC4: eight DDR nodes with equal CPU
# counts and eight CPU-less HBM nodes 8-15 of about 16 GiB), and the CPU model. The clustering found is recorded either way
# ("clustering" in the file, FOUND_CLUSTERING in the shell); a node that is not what the job asked for fails the check.
# SYSFS_ROOT (default /sys) and CPUINFO (default /proc/cpuinfo) point it at a fixture.
check_clustering() {
  local want=${CLUSTERING:-quadrant}
  SYSFS_ROOT=${SYSFS_ROOT:-/sys} CPUINFO=${CPUINFO:-/proc/cpuinfo} WANT_CLUSTERING=$want python3 - << 'PY' > "$OUT/flat-mode.json"
import glob, json, os
from pathlib import Path
sysfs, want = os.environ['SYSFS_ROOT'], os.environ['WANT_CLUSTERING']
assert not glob.glob(f'{sysfs}/devices/system/node/node*/memory_side_cache/index*/size'), 'memory-side cache present'
nodes = {}
for path in sorted(glob.glob(f'{sysfs}/devices/system/node/node[0-9]*'), key=lambda p: int(p.rsplit('node', 1)[1])):
    total = int(Path(path, 'meminfo').read_text().split('MemTotal:')[1].split()[0]) * 1024
    nodes[Path(path).name] = dict(cpus=Path(path, 'cpulist').read_text().strip(), mem_bytes=total)
def cpu_count(cpulist):
    return sum(int(b) - int(a) + 1 for a, b in (item.partition('-')[::2] if '-' in item else (item, item)
                                                  for item in cpulist.split(',')))
ddr = [int(n[4:]) for n, v in nodes.items() if v['cpus']]
hbm = [int(n[4:]) for n, v in nodes.items() if not v['cpus']]
# the clustering follows from the CPU-bearing nodes of the two packages
found = {2: 'quadrant', 8: 'snc4'}.get(len(ddr), f'unsupported ({len(ddr)} CPU-bearing nodes)')
assert found == want, f'the node is {found} (CPU-bearing nodes {ddr}, CPU-less {hbm}) but CLUSTERING={want}: {nodes}'
if want == 'quadrant':
    assert set(nodes) == {'node0', 'node1', 'node2', 'node3'}, nodes
    assert ddr == [0, 1] and hbm == [2, 3], nodes
    assert all(60e9 < nodes[n]['mem_bytes'] < 70e9 for n in ('node2', 'node3')), nodes
else:
    assert ddr == list(range(8)) and hbm == list(range(8, 16)), nodes
    assert len({cpu_count(nodes[f'node{n}']['cpus']) for n in ddr}) == 1, f'unequal CPU counts: {nodes}'
    assert all(14e9 < nodes[f'node{n}']['mem_bytes'] < 18e9 for n in hbm), nodes
assert 'Max 9480' in Path(os.environ['CPUINFO']).read_text(), 'unexpected CPU model'
print(json.dumps(dict(mode='flat', clustering=found, ddr_nodes=ddr, hbm_nodes=hbm, nodes=nodes), indent=2))
PY
  FOUND_CLUSTERING=$(sed -n 's/^  "clustering": "\([a-z0-9]*\)".*/\1/p' "$OUT/flat-mode.json")
  printf 'clustering=%s\n' "$FOUND_CLUSTERING" >> "$OUT/environment.txt"
}

# The name this check had when it only knew Quadrant.
check_flat_mode() {
  check_clustering
}

# build_tree MODE [targets...]; the log and the build configuration go to OUT. Configures the preset MODE (CC=gcc applies at
# the first configure of a build directory) and builds everything, plus the named targets (all is the default target).
build_tree() {
  local mode=$1
  shift
  (cd "$ROOT" && CC=gcc cmake --preset "$mode" && cmake --build --preset "$mode" -j "$(nproc)" --target run runq "$@") \
    > "$OUT/build-$(basename "$ROOT").log"
  cp "$ROOT/build/$mode/config" "$OUT/build-config-$(basename "$ROOT").txt"
}

# Uncore CAS counters show which tier served the reads: ddr_cas_rd counts 64-byte lines (DDR 64 B), hbm_cas_rd counts
# 32-byte units (HBM 32 B, calibrated in job 5892172). Perf is optional: whether it ran is recorded.
EVENTS='uncore_imc/event=0x05,umask=0xcf,name=ddr_cas_rd/,uncore_type_14/event=0x05,umask=0xcf,name=hbm_cas_rd/,unc_upi_rxl_flits.all_data'
PERF=0
perf_available() {
  PERF=0
  if sudo -n /usr/bin/perf stat -a -x , -e "$EVENTS" -- true 2> /dev/null; then PERF=1; fi
  printf 'perf_uncore=%s\n' "$PERF" >> "$OUT/environment.txt"
}

# perf_attach PID PREFIX: counts until PID exits; never fails the run.
perf_attach() {
  [[ $PERF == 1 ]] || return 0
  sudo -n /usr/bin/perf stat -a --per-socket -x , -e "$EVENTS" -- tail -s 0.1 --pid="$1" -f /dev/null \
    2> "$2.perf.csv" || true
}

# run_label MODEL PRECISION BACKEND PLACEMENT SOCKETS THREADS [m=M] [p=PROMPT] [c=CTX] [k=KERNEL] [x=TAG]
#   {model}-{precision}-{backend}-{placement}-s{sockets}-t{threads}[-m{M}][-p{prompt}][-c{ctx}][-k{kernel}][-x{tag}]
# (the repeat suffix -{rep} is added by run_engine; tools/summarize_campaign.py parses these labels).
run_label() {
  local label="$1-$2-$3-$4-s$5-t$6" extra
  shift 6
  for extra in m p c k x; do
    local value
    for arg in "$@"; do
      [[ $arg == "$extra="* ]] && value=${arg#*=} && label+="-$extra$value"
    done
  done
  printf '%s\n' "$label"
}

# run_engine LABEL ENGINE CHECKPOINT TOKENIZER PROMPT_FILE REPEATS PERF [env...]
# One benchmark label, REPEATS independent launches. CPU_BIND and MEM_BIND (numactl arguments) bind the run; left unset,
# the engine places itself. CONTEXT and GENERATION size the run; WARM=N adds --warm-context N (an untimed prefill of N
# tokens, so the timed decode starts from a retained context of that length: CONTEXT must exceed N plus the prompt and
# the generation); LOG_LEVEL (default warn) is info for runs whose per-socket profile lines (LLAMA_PROFILE=1) are wanted.
run_engine() {
  local label=$1 engine=$2 checkpoint=$3 tokenizer=$4 prompt=$5 repeats=$6 perf=$7
  shift 7
  local binding=()
  [[ -z ${CPU_BIND:-} ]] || binding+=(--cpunodebind="$CPU_BIND")
  [[ -z ${MEM_BIND:-} ]] || binding+=(--membind="$MEM_BIND")
  local launcher=()
  [[ ${#binding[@]} -eq 0 ]] || launcher=(numactl "${binding[@]}")
  # REP=n runs only repetition n of this label, so a caller can interleave configurations across repeats.
  local r first=1 last=$repeats
  [[ -z ${REP:-} ]] || first=$REP last=$REP
  if dry_run; then
    printf 'RUN %s reps=%s-%s cpu=%s mem=%s ctx=%s gen=%s warm=%s env=%s\n' "$label" "$first" "$last" "${CPU_BIND:-}" \
      "${MEM_BIND:-}" "${CONTEXT:-2048}" "${GENERATION:-128}" "${WARM:-0}" "$*" | tee -a "$OUT/dry-run.txt"
    return 0
  fi
  for ((r = first; r <= last; r++)); do
    local prefix="$OUT/$label-$r"
    env "$@" "${launcher[@]}" \
      "$ROOT/build/release/$engine" "$checkpoint" -z "$tokenizer" --context-length "${CONTEXT:-2048}" --benchmark \
      --chat-template --prompt-file "$prompt" -t 0 --seed 42 -n 0 --generation-length "${GENERATION:-128}" --no-text \
      ${WARM:+--warm-context "$WARM"} --log-level "${LOG_LEVEL:-warn}" --json "$prefix.json" > "$prefix.stdout" 2> "$prefix.stderr" &
    local pid=$!
    if [[ $perf == 1 && $r == "$first" ]]; then perf_attach "$pid" "$prefix"; fi
    # A failed launch is recorded and the job goes on (its report says status error, the summary shows it as failed, and
    # OVERALL makes the job exit non-zero): one bad configuration must not cost the hours of the rest.
    local rc=0
    wait "$pid" || rc=$?
    [[ $rc -eq 0 ]] || record_result "run-$label-$r" FAIL "exit=$rc"
  done
}

# make_prompt PROBE TOKENIZER VOCAB [LENGTHS|none]: short.txt (86 tokens) and prompt-{N}.txt in OUT, with their achieved
# token counts and SHA-256 in prompts.json. LENGTHS is a comma list, or none for short.txt only.
make_prompt() {
  dry_run && return 0
  python3 "$ROOT/tools/make_prompts.py" --probe "$1" --tokenizer "$2" --vocab "$3" --out "$OUT" \
    --lengths "${4:-512,2048,8192,32768}" > /dev/null
}

# OVERALL is the job's exit status: any failed expectation or unit test makes it non-zero, but the evidence that is
# still collectable is collected.
OVERALL=0

# record_result NAME PASS|FAIL [detail]: one line in phase-results.txt.
record_result() {
  printf '%s %s %s\n' "$2" "$1" "${3:-}" >> "$OUT/phase-results.txt"
  [[ $2 == PASS ]] || OVERALL=1
}

# expect NAME ok|fail|any DIR -- COMMAND...: runs the command with output in DIR/NAME.{out,err} and checks its exit
# status against the expectation ("any" records whatever happened); the command never stops the job.
expect() {
  local name=$1 want=$2 dir=$3 rc=0
  shift 4
  if dry_run; then
    printf 'EXPECT %s (%s): %s\n' "$name" "$want" "$*" | tee -a "$OUT/dry-run.txt"
    return 0
  fi
  "$@" > "$dir/$name.out" 2> "$dir/$name.err" || rc=$?
  if [[ $want == any ]] || [[ $want == ok && $rc -eq 0 ]] || [[ $want == fail && $rc -ne 0 ]]; then
    record_result "$name" PASS "exit=$rc expected=$want"
  else
    record_result "$name" FAIL "exit=$rc expected=$want"
  fi
  return 0
}

# prompts DIR [LENGTHS]: writes the prompts (short.txt, prompt-N.txt) and tokenizes short.txt per model into
# DIR/NAME-tokens.txt (the token ids the logit gates compare at).
prompts() {
  local dir=$1 entry name artifacts hf
  for entry in $MODELS; do
    IFS=: read -r name artifacts hf <<< "$entry"
    make_prompt "$ROOT/build/release/probe-fp32" "$artifacts/tokenizer-v2.bin" 128256 "${2:-none}"
    dry_run || "$ROOT/build/release/probe-fp32" tokenize "$artifacts/tokenizer-v2.bin" 128256 "@$OUT/short.txt" \
      > "$dir/$name-tokens.txt"
  done
}

# W8A8 requantizes its activations: any change in FP32 operation order (another ISA, AMX, a split over two sockets) moves
# the logits by a noise floor that is the same whatever the cause, and that grows with the model and the context. Measured
# on 8B (D1/D3, job 5704685): AMX against AVX-512 rms 0.086 / max 1.41 on 86 tokens and 0.115 / 7.58 on the last row of
# 2048; two sockets against one 0.136 / 4.12 and 0.112 / 8.86; W8A32 agrees to 7e-5 in the same runs. The bounds sit a
# factor of 1.5-2 above the largest observed values: rms and argmax carry the judgment, the max only catches a
# catastrophic error.
W8A8_GATE=(--max-abs 16 --rms-max 0.2 --argmax-min 0.9)
# The AMX-BF16 gate (C5, fixed from the records of K1, jobs 5830324 and 5694396): AMX-BF16 prefill against the FP32
# per-token path, all positions: max 0.057-1.48, rms 0.0096-0.024, argmax agreement 98.1-100%. The bounds sit 1.3-2x
# above the observed values. BF16 is never judged against the FP32 1e-3 budget.
BF16_GATE=(--max-abs 2 --rms-max 0.05 --argmax-min 0.97)

# stage_model_on NODE NAME PRECISION ARTIFACTS: copies a checkpoint into tmpfs ($shm, created by need_shm in the parent
# shell) with its pages on NODE, and prints the staged path.
stage_model_on() {
  local node=$1 staged="$shm/$2-$3-node$1.bin"
  if dry_run; then
    printf '%s\n' "$staged"
    return 0
  fi
  if [[ ! -e $staged ]]; then
    numactl --membind="$node" cp "$4/$3-v3.bin" "$staged"
    numactl -H > "$staged.numa.txt"
  fi
  printf '%s\n' "$staged"
}

# unstage_model_on NODE NAME PRECISION: frees the tmpfs copy (copies must not accumulate).
unstage_model_on() {
  dry_run || rm -f -- "$shm/$2-$3-node$1.bin" "$shm/$2-$3-node$1.bin.numa.txt"
}

# need_shm: creates the tmpfs staging directory in the caller's shell (finish() removes it).
need_shm() {
  if dry_run; then
    shm=/dev/shm/dry-run
  elif [[ -z $shm ]]; then
    shm=$(mktemp -d "/dev/shm/llama-campaign-$SLURM_JOB_ID-XXXXXX")
  fi
}

# check_stage: environment, clustering check, build, the full and hw ctest tiers (`ctest --preset hw`, with the engine knobs
# unset, so the tests see the engine's own defaults) on socket 0: all of its CPU nodes and DDR nodes (node 0 on Quadrant, the
# four DDR nodes 0-3 on SNC4). SKIP_TEST=1 builds but does not run the tests (recorded as skipped):
# for a follow-up job on a tree whose full test run already passed on the same hardware.
check_stage() {
  record_environment
  check_clustering
  build_tree release all
  run_test_tiers
  perf_available
}

# run_test_tiers: the full and hw ctest tiers on socket 0, or a skip note with SKIP_TEST=1. DRY_RUN=1 prints the one or
# the other to OUT/dry-run.txt.
run_test_tiers() {
  local status=0 nodes
  nodes=$(socket_nodes "$CLUSTERING" 0)
  if dry_run; then
    if [[ ${SKIP_TEST:-0} == 1 ]]; then
      printf 'TEST skipped (SKIP_TEST=1)\n'
    else
      printf 'TEST ctest --preset hw cpu=%s mem=%s\n' "$nodes" "$nodes"
    fi | tee -a "$OUT/dry-run.txt"
  elif [[ ${SKIP_TEST:-0} == 1 ]]; then
    echo 'SKIP_TEST=1: the full and hw test tiers were not run in this job' | tee "$OUT/test-skipped.txt"
  else
    (cd "$ROOT" && env -u LLAMA_ATTN -u LLAMA_ATTN_DECODE -u LLAMA_KV_LAYOUT -u LLAMA_SOCKETS -u LLAMA_PREFILL_BATCH \
      -u LLAMA_KERNELS -u LLAMA_BACKEND -u LLAMA_PRECISION -u LLAMA_PLACEMENT \
      -u LLAMA_TEST_QUICK -u LLAMA_TEST_TEAMS -u LLAMA_TEST_LARGE \
      numactl --cpunodebind="$nodes" --membind="$nodes" ctest --preset hw) > "$OUT/test.log" 2>&1 || status=$?
    if [[ $status -eq 0 ]]; then record_result make-test PASS; else record_result make-test FAIL "exit=$status"; fi
  fi
}

# hf_gate NAME ARTIFACTS HF PRECISION LABEL [env...]: tools/validate.py against Hugging Face with the engine under test
# (per token, no job-wide binding). FP32 failure is fatal for the job; INT8 is recorded against its budget without gating
# (W8A8 requantizes activations, so FP32 reordering moves its Hugging Face deviation).
hf_gate() {
  local name=$1 artifacts=$2 hf=$3 precision=$4 label=$5 status=0
  shift 5
  if dry_run; then
    printf 'VALIDATE %s %s %s env=%s\n' "$name" "$precision" "$label" "$*" | tee -a "$OUT/dry-run.txt"
    return 0
  fi
  local extra=()
  [[ $precision != int8 ]] || extra+=(--max-abs 1.0 --rtol 0.05)
  (cd "$ROOT" && env "$@" "$PYTHON" tools/validate.py --hf "$hf" --checkpoint "$artifacts/$precision-v3.bin" \
    --tokenizer "$artifacts/tokenizer-v2.bin" --precision "$precision" --threads 56 \
    --output "$OUT/correctness-$name-$label.json" "${extra[@]}") \
    > "$OUT/correctness-$name-$label.stdout" 2> "$OUT/correctness-$name-$label.stderr" || status=$?
  printf '%s %s exit=%s env=%s\n' "$name" "$label" "$status" "$*" >> "$OUT/correctness-status.txt"
  if [[ $precision == fp32 ]]; then
    if [[ $status -eq 0 ]]; then record_result "hf-$name-$label" PASS; else record_result "hf-$name-$label" FAIL "exit=$status"; fi
  fi
}

# check_placement REPORT [kv] [packed]: both sockets' weights regions fully verified on HBM 2 and HBM 3, an untied
# embedding on DDR 0; with `kv`, the K/V caches of both sockets; with `packed`, one packed (BF16 or int8 shard copies)
# region per socket on its node, fully verified.
check_placement() {
  python3 - "$@" << 'PY'
import json, sys
report = json.load(open(sys.argv[1]))
regions = report.get('regions') or []
bad = 0
def check(name, ok, detail=''):
    global bad
    bad += not ok
    print(('PASS' if ok else 'FAIL'), name, detail)
check('run completed', report.get('status') == 'completed', str(report.get('status')))
check('two sockets', (report.get('runtime') or {}).get('sockets') == 2)
for socket, node in ((0, 2), (1, 3)):
    found = [r for r in regions if r['role'] == 'weights' and r['socket'] == socket]
    check(f'socket {socket} weights: one region on node {node}, fully verified, nothing elsewhere or missing',
          len(found) == 1 and found[0]['node'] == node and found[0]['verified'] == 'full' and
          (found[0]['pages_queried'] or 0) > 0 and found[0]['pages_mismatched'] == 0 and found[0]['pages_missing'] == 0,
          str(found))
if 'kv' in sys.argv[2:]:
    kv = report.get('kv') or {}
    check('KV caches of both sockets verified, none on another node, none missing', bool(kv.get('verified')) and
          kv.get('pages_wrong_node') == 0 and (kv.get('pages_queried') or 0) > 0, str({k: kv.get(k) for k in
          ('verified', 'full', 'pages_queried', 'pages_wrong_node', 'pages_missing')}))
if 'packed' in sys.argv[2:]:
    for socket, node in ((0, 2), (1, 3)):
        found = [r for r in regions if r['role'] == 'packed' and r['socket'] == socket]
        check(f'socket {socket} packed shards: on node {node}, fully verified',
              len(found) >= 1 and all(r['node'] == node and r['verified'] == 'full' and r['pages_mismatched'] == 0 and
                                      r['pages_missing'] == 0 for r in found), str(found))
for r in regions:
    if r['role'] == 'embedding':
        check('global embedding on DDR node 0', r['node'] == 0 and r['verified'] == 'full' and r['pages_mismatched'] == 0, str(r))
sys.exit(1 if bad else 0)
PY
}

# compare DIR NAME PRECISION STAGED LABEL [FLAGS...] -- ENVA... -- ENVB...: logits of configuration A against B at every
# position of the 86-token prompt (tools/compare_engines.py; default budget max |delta logit| <= 1e-3, FLAGS replace it
# and may add --batch-a/--batch-b M). No job-wide binding, so the engine places and pins itself on both sides.
compare() {
  local dir=$1 name=$2 precision=$3 staged=$4 label=$5 side=flags flags=() args=()
  shift 5
  while (($#)); do
    if [[ $1 == -- ]]; then
      [[ $side == flags ]] && side=a || side=b
    elif [[ $side == flags ]]; then
      flags+=("$1")
    else
      args+=("--env-$side" "$1")
    fi
    shift
  done
  [[ " ${flags[*]-} " == *" --max-abs "* ]] || flags+=(--max-abs 1e-3)
  expect "compare-$name-$precision-$label" ok "$dir" -- "$PYTHON" "$ROOT/tools/compare_engines.py" --probe \
    "$ROOT/build/release/probe-$precision" --checkpoint "$staged" --tokens-file "$dir/$name-tokens.txt" \
    ${args[@]+"${args[@]}"} "${flags[@]}" --output "$dir/compare-$name-$precision-$label.json"
}
