#!/usr/bin/env bash
#SBATCH --job-name=snc4-bringup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
# Day one on a dual-socket Xeon Max 9480 node in Flat/SNC4 (docs/research/snc4-design.md section 8): eight memory domains
# of 14 cores, DDR nodes 0-7 and HBM nodes 8-15. Submit with a verified --partition/--nodelist and separate -o/-e paths.
# Required: ROOT (tree under test), OUT (new directory), PYTHON. Required by the stages that load a model: MODELS ("NAME:
# ARTIFACT_DIR:HF_SNAPSHOT ..." as in cresco8.sbatch; the names 8b and 70b are the ones used here, the artifact directory
# holds fp32-v3.bin, int8-v3.bin, tokenizer-v2.bin; the Hugging Face snapshot is not used). Without MODELS the model-based
# steps are skipped and recorded as such. The exit status is non-zero if any gate failed.
# STAGE=capture|check|bandwidth|bench|all (default all), DRY_RUN=1 prints every command and the matrix instead of running
# it (and the per-stage wall-time estimate, which is printed in every run).
#
# STAGE=capture    build, then tools/capture_sysfs.py of the live node (capture/, with numactl -H and lscpu), its conversion
#                  into a fixture, and numa_probe on the live machine against numa_probe on the fixture (they must agree) and
#                  against the modelled fixture of tests/support/sysfs_fixtures.py (domains, nodes, CPUs). Disagreement
#                  means the fixture and the design are corrected first.
# STAGE=check      the clustering check (CLUSTERING=snc4: eight CPU-bearing nodes, eight CPU-less HBM nodes), the hardware
#                  test tier (ctest --preset hw, bound to the four nodes of socket 0), then per 8B checkpoint
#                  tools/compare_engines.py of S = 8 (LLAMA_TP_UNIT=domain) and S = 2 (LLAMA_TP_UNIT=socket) against S = 1,
#                  with LLAMA_TP_CHECK=1: FP32 under the FP32 gate, Q8_0 under the W8A8 gate (and W8A32 at 1e-3 for S = 8),
#                  then one planned run of each (hbm-only) with tools/check_placement.py on its report.
# STAGE=bandwidth  8B Q8_0 decode through the engine's own streams, file placement, 14 workers bound to one CPU node (no memory
#                  binding), the checkpoint staged in tmpfs on one NUMA node: local HBM and local DDR of each of the eight
#                  domains, cross-tile within a socket (CPU node 0 against nodes 1, 9, 10, 11), cross-socket (CPU node 0
#                  against nodes 4, 12, 15), and all eight domains at once (eight engines, each on its own HBM node, then
#                  each on its own DDR node). Per cell: decode tokens/s, the weight bytes streamed per second (derived: tokens/s
#                  x the 8B Q8_0 weight bytes per token), and, with perf, the uncore CAS counters of the first repeat
#                  (perf_attach: HBM 32-byte, DDR 64-byte lines), as in concurrent-tiers.sbatch. bandwidth-table.tsv.
# STAGE=bench      Q8_0 decode and prefill, 8B and 70B, at S = 8 (LLAMA_TP_UNIT=domain, 14 workers per rank) and S = 2
#                  (LLAMA_TP_UNIT=socket, 56 workers per rank), BENCH_PROMPTS ("2048") prompt tokens with 32 generated and
#                  BENCH_CONTEXTS ("512") retained-context decode with 128 generated, REPEATS interleaved repetitions. 8B
#                  places with the default (hbm), 70B with LLAMA_PLACEMENT=hybrid (the packed copies go to DDR; at S = 8 a
#                  rank's weights and packs do not both fit its 16 GiB node). bench-table.tsv.
# Optional: REPEATS (3), PRECISIONS (check stage: "fp32 int8"), TOPOLOGY (unset: the engine discovers the domains; "default":
# the explicit map of default_topology snc4; any other value is LLAMA_TOPOLOGY as given), BENCH_PROMPTS, BENCH_CONTEXTS,
# SKIP_TEST=1 (build, but skip the ctest tiers). Engine knobs exported by the submitter apply to every run of the job.
# Locations, accounts and hosts arrive through the environment and the submit command; none appears in this file.
set -euo pipefail
# Slurm runs a copy of this script, so the library is found through ROOT, not through the script's own path.
: "${ROOT:?tree under test required}"
# shellcheck source=lib/cresco8-common.sh
source "$ROOT/scripts/lib/cresco8-common.sh"
STAGES="capture check bandwidth bench all"
STAGE=${STAGE:-all}
CLUSTERING=${CLUSTERING:-snc4}
require_env
[[ $CLUSTERING == snc4 ]] || die "snc4-bringup.sbatch is the SNC4 job (CLUSTERING=$CLUSTERING); scripts/cresco8.sbatch is the Quadrant one"
TOPOLOGY=${TOPOLOGY:-}
BENCH_PROMPTS=${BENCH_PROMPTS:-2048}
BENCH_CONTEXTS=${BENCH_CONTEXTS:-512}
for value in $BENCH_PROMPTS $BENCH_CONTEXTS; do [[ $value =~ ^[1-9][0-9]*$ ]] || die "BENCH_PROMPTS and BENCH_CONTEXTS are token counts, got '$value'"; done
job_begin

# ---- the matrix --------------------------------------------------------------------------------------------------------
# One rank is the S = 1 reference of every gate: a single team on the process affinity, weights from the file mapping.
REF_ENV=(LLAMA_BACKEND=teams LLAMA_THREADS=56 LLAMA_SOCKETS=1 LLAMA_PLACEMENT=file)
case $TOPOLOGY in
  '') topology_env=() ;;
  default) topology_env=("LLAMA_TOPOLOGY=$(default_topology snc4)") ;;
  *) topology_env=("LLAMA_TOPOLOGY=$TOPOLOGY") ;;
esac
# tp_env UNIT PLACEMENT: sets the array TP_ENV to the engine knobs of S = 8 (domain, 14 workers per rank) or S = 2 (socket, 56
# workers per rank) on both sockets. (No mapfile or nameref: the dry run must work on a laptop's bash 3.2.)
tp_env() {
  local threads=14
  [[ $1 == domain ]] || threads=56
  TP_ENV=(LLAMA_BACKEND=teams "LLAMA_THREADS=$threads" LLAMA_SOCKETS=2 "LLAMA_TP_UNIT=$1" "LLAMA_PLACEMENT=$2"
    ${topology_env[@]+"${topology_env[@]}"})
}
# Weight bytes one decode step of 8B Q8_0 gs 64 streams (7.97 GB, tools/hybrid_limits.py; derived, not measured).
WEIGHT_BYTES_8B=7970000000

# ---- wall-time estimates -----------------------------------------------------------------------------------------------
# Estimates, not measurements (no SNC4 node has run this job): 15 min for the build and 5 for the capture stage; for the check
# stage 60 min for the hw test tier (the cresco8.sbatch check stage documents about 1.5 h for 1B and 8B with its gates), 5 min
# per compare_engines run of 8B (two probe launches over 86 tokens) and 3 min per planned smoke run; for the bandwidth stage
# 1 min per cell and repeat (128 decode steps of 8 GB each from tmpfs at 10-100 GB/s, plus the load) and 0.5 min per staged
# copy of the checkpoint; for the bench stage 1.5 min per 8B run and 6 min per 70B run (70B decodes 8-11 tok/s on Quadrant,
# docs/results/hbm-ddr-70b.md, and the load of its 75 GB dominates the rest).
count_words() {
  # shellcheck disable=SC2086
  set -- $1
  echo $#
}
BANDWIDTH_CELLS=23 # bandwidth_cells, plus the two all-domain cells counted as one each below
estimate_minutes() {
  local precision minutes runs tenths entry
  case $1 in
    build) echo 15 ;;
    capture) echo 5 ;;
    check)
      minutes=60
      for precision in $PRECISIONS; do
        [[ $precision == fp32 ]] && minutes=$((minutes + 2 * 5 + 2 * 3)) || minutes=$((minutes + 3 * 5 + 2 * 3))
      done
      echo "$minutes"
      ;;
    bandwidth) echo $(((BANDWIDTH_CELLS + 2) * REPEATS + 32 / 2)) ;;
    bench)
      runs=$((REPEATS * 2 * ($(count_words "$BENCH_PROMPTS") + $(count_words "$BENCH_CONTEXTS"))))
      tenths=0 # minutes x 10 of one run of each model in MODELS (both models when it is empty, as in a dry run)
      for entry in ${MODELS:-8b: 70b:}; do
        case ${entry%%:*} in 8b) tenths=$((tenths + 15)) ;; 70b) tenths=$((tenths + 60)) ;; esac
      done
      echo $((runs * tenths / 10))
      ;;
  esac
}
print_estimates() {
  local stage total=0 minutes shown=$STAGE
  [[ $STAGE != all ]] || shown="capture check bandwidth bench"
  for stage in build $shown; do
    minutes=$(estimate_minutes "$stage")
    total=$((total + minutes))
    printf 'ESTIMATE %-9s %4d min (estimate, not measured)\n' "$stage" "$minutes"
  done
  printf 'ESTIMATE total     %4d min = %d.%d h of the 12 h limit (estimate; the partition maximum is 24 h)\n' "$total" \
    $((total / 60)) $((total % 60 * 10 / 60))
}

# ---- capture ----------------------------------------------------------------------------------------------------------
# probe_agrees LIVE FIXTURE: the live node and its converted capture give the same discovery, field for field, except
# proc_mems_allowed_list: numa_probe reads it from the process's own /proc/self/status (a diagnostic, not used for
# discovery), which a sysfs capture does not carry, so on the fixture it is always empty.
probe_agrees() {
  "$ROOT/build/release/numa_probe" > "$OUT/capture/probe-live.json"
  "$ROOT/build/release/numa_probe" --sysfs "$OUT/capture/fixture" > "$OUT/capture/probe-fixture.json"
  "$PYTHON" - "$OUT/capture/probe-live.json" "$OUT/capture/probe-fixture.json" << 'PY'
import json, sys
live, fixture = (json.load(open(path)) for path in sys.argv[1:3])
for probe in (live, fixture):
    probe.pop('proc_mems_allowed_list', None)
differing = sorted(key for key in live.keys() | fixture.keys() if live.get(key) != fixture.get(key))
print('differing fields:', ', '.join(differing) or 'none')
sys.exit(1 if differing else 0)
PY
}

# probe_models_fixture: the live discovery has the domains the modelled fixture (tests/support/sysfs_fixtures.snc4_flat) has.
# Node sizes are not compared (the model's sizes come from the December 2026 capture; this check is about structure).
probe_models_fixture() {
  "$PYTHON" - "$ROOT" "$OUT/capture" << 'PY'
import json, subprocess, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / 'tests' / 'support'))
import sysfs_fixtures
sysfs_fixtures.snc4_flat(out / 'modelled')
modelled = json.loads(subprocess.run([root / 'build/release/numa_probe', '--sysfs', out / 'modelled'], capture_output=True,
                                     text=True, check=True).stdout)
live = json.loads((out / 'probe-live.json').read_text())
keys = ('package', 'socket', 'ddr_node', 'hbm_node', 'ncpus', 'cpus')
shape = lambda probe: (probe['clustering'], probe['classification'], [{k: d[k] for k in keys} for d in probe['domains']])
print('live    ', shape(live))
print('modelled', shape(modelled))
sys.exit(0 if shape(live) == shape(modelled) else 1)
PY
}

stage_capture() {
  local dir="$OUT/capture"
  mkdir -p "$dir"
  expect capture ok "$dir" -- "$PYTHON" "$ROOT/tools/capture_sysfs.py" capture --out "$dir/capture.tar.gz"
  expect capture-fixture ok "$dir" -- "$PYTHON" "$ROOT/tools/capture_sysfs.py" fixture "$dir/capture.tar.gz" --out "$dir/fixture"
  expect probe-live-vs-captured ok "$dir" -- probe_agrees
  expect probe-live-vs-modelled ok "$dir" -- probe_models_fixture
}

# ---- check ------------------------------------------------------------------------------------------------------------
# smoke DIR NAME PRECISION ENGINE STAGED TOKENIZER TAG UNIT: one planned (hbm-only) run and its placement evidence.
smoke() {
  local dir=$1 name=$2 precision=$3 engine=$4 staged=$5 tokenizer=$6 tag=$7 unit=$8 label ranks=8 threads=14
  [[ $unit == domain ]] || { ranks=2; threads=56; }
  tp_env "$unit" hbm-only
  label=$(run_label "$name" "$precision" teams hbm-only "$ranks" "$threads" "x=$tag")
  GENERATION=128 CONTEXT=2048 REP=1 LOG_LEVEL=info run_engine "$label" "$engine" "$staged" "$tokenizer" "$OUT/short.txt" 1 0 \
    "${TP_ENV[@]}" LLAMA_PLACEMENT_STRICT=1 LLAMA_VERIFY_SAMPLES=16384 LLAMA_KV_VERIFY=1 LLAMA_PROFILE=1
  dry_run && return 0
  if "$PYTHON" "$ROOT/tools/check_placement.py" "$OUT/$label-1.json" --planned --allow-sampled > "$dir/placement-$tag.txt"; then
    record_result "placement-$name-$precision-$tag" PASS
  else
    record_result "placement-$name-$precision-$tag" FAIL "$(grep ^FAIL "$dir/placement-$tag.txt" | head -3)"
  fi
}

stage_check() {
  local dir="$OUT/check" entry name artifacts hf precision staged tokenizer domain socket
  mkdir -p "$dir"
  run_test_tiers
  if [[ -z $MODELS ]]; then
    echo 'MODELS is empty: only the build, the clustering check and the test tiers ran' | tee "$dir/no-models.txt"
    return 0
  fi
  need_shm
  prompts "$dir"
  tp_env domain hbm
  domain=("${TP_ENV[@]}")
  tp_env socket hbm
  socket=("${TP_ENV[@]}")
  for entry in $MODELS; do
    IFS=: read -r name artifacts hf <<< "$entry"
    [[ $name == 8b ]] || continue
    tokenizer="$artifacts/tokenizer-v2.bin"
    for precision in $PRECISIONS; do
      staged=$(stage_model_on 0 "$name" "$precision" "$artifacts")
      if [[ $precision == fp32 ]]; then
        compare "$dir" "$name" fp32 "$staged" s8-vs-s1 -- "${REF_ENV[@]}" -- "${domain[@]}" LLAMA_TP_CHECK=1
        compare "$dir" "$name" fp32 "$staged" s2socket-vs-s1 -- "${REF_ENV[@]}" -- "${socket[@]}" LLAMA_TP_CHECK=1
        smoke "$dir" "$name" fp32 run "$staged" "$tokenizer" smoke-s8 domain
        smoke "$dir" "$name" fp32 run "$staged" "$tokenizer" smoke-s2socket socket
      else
        compare "$dir" "$name" int8 "$staged" w8a8-s8-vs-s1 "${W8A8_GATE[@]}" -- "${REF_ENV[@]}" -- "${domain[@]}" \
          LLAMA_TP_CHECK=1
        compare "$dir" "$name" int8 "$staged" w8a32-s8-vs-s1 -- "${REF_ENV[@]}" LLAMA_Q8_ACTIVATIONS=fp32 -- "${domain[@]}" \
          LLAMA_TP_CHECK=1 LLAMA_Q8_ACTIVATIONS=fp32
        compare "$dir" "$name" int8 "$staged" w8a8-s2socket-vs-s1 "${W8A8_GATE[@]}" -- "${REF_ENV[@]}" -- "${socket[@]}" \
          LLAMA_TP_CHECK=1
        smoke "$dir" "$name" int8 runq "$staged" "$tokenizer" smoke-s8 domain
        smoke "$dir" "$name" int8 runq "$staged" "$tokenizer" smoke-s2socket socket
      fi
      unstage_model_on 0 "$name" "$precision"
    done
  done
}

# ---- bandwidth --------------------------------------------------------------------------------------------------------
# The cells: "KIND CPU_NODE MEMORY_NODE", one CPU node whose 14 cores read a checkpoint that sits on one memory node.
bandwidth_cells() {
  local d
  for d in 0 1 2 3 4 5 6 7; do echo "local-hbm $d $((8 + d))"; done
  for d in 0 1 2 3 4 5 6 7; do echo "local-ddr $d $d"; done
  for d in 1 9 10 11; do echo "cross-tile 0 $d"; done
  for d in 4 12 15; do echo "cross-socket 0 $d"; done
}

# bandwidth_run NAME ARTIFACTS KIND CPU MEM STAGED REP PERF: one engine, 14 workers on CPU node CPU, the weights from the file
# mapping of STAGED (pages on node MEM); PERF is 1 where the uncore counters should be attached (first repeat only).
bandwidth_run() {
  local name=$1 artifacts=$2 kind=$3 cpu=$4 mem=$5 staged=$6 rep=$7 perf=$8 label
  label=$(run_label "$name" int8 teams file 1 14 "x=bw-$kind-c$cpu-m$mem")
  CPU_BIND=$cpu REP=$rep CONTEXT=1024 GENERATION=128 run_engine "$label" runq "$staged" "$artifacts/tokenizer-v2.bin" \
    "$OUT/short.txt" 1 "$perf" LLAMA_BACKEND=teams LLAMA_THREADS=14 LLAMA_SOCKETS=1 LLAMA_PLACEMENT=file
}

# bandwidth_all NAME ARTIFACTS KIND FIRST_MEM REP: eight engines at once, domain d on CPU node d with its checkpoint on node
# FIRST_MEM + d (all-hbm: 8, all-ddr: 0); each is its own process and report, and the counters are attached to the first.
bandwidth_all() {
  local name=$1 artifacts=$2 kind=$3 first=$4 rep=$5 d pids=() staged perf
  for d in 0 1 2 3 4 5 6 7; do
    staged=$(stage_model_on $((first + d)) "$name" int8 "$artifacts")
    ! dry_run || printf 'STAGE %s int8 on node %s\n' "$name" $((first + d)) | tee -a "$OUT/dry-run.txt"
    perf=0
    [[ $d != 0 || $rep != 1 ]] || perf=$PERF
    bandwidth_run "$name" "$artifacts" "$kind" "$d" $((first + d)) "$staged" "$rep" "$perf" &
    pids+=($!)
  done
  wait "${pids[@]}" || true
}

stage_bandwidth() {
  local dir="$OUT/bandwidth" entry name artifacts hf kind cpu mem rep cell staged found=0
  local cells=()
  mkdir -p "$dir"
  for entry in $MODELS; do
    IFS=: read -r name artifacts hf <<< "$entry"
    [[ $name == 8b ]] || continue
    found=1
    need_shm
    prompts "$dir"
    # one staged copy per memory node, used by every cell that reads from it
    for mem in $(seq 0 15); do
      cells=()
      while IFS= read -r cell; do cells+=("$cell"); done < <(bandwidth_cells | awk -v m="$mem" '$3 == m')
      [[ ${#cells[@]} -gt 0 ]] || continue
      staged=$(stage_model_on "$mem" "$name" int8 "$artifacts")
      ! dry_run || printf 'STAGE %s int8 on node %s\n' "$name" "$mem" | tee -a "$OUT/dry-run.txt"
      for ((rep = 1; rep <= REPEATS; rep++)); do
        for cell in "${cells[@]}"; do
          read -r kind cpu _ <<< "$cell"
          bandwidth_run "$name" "$artifacts" "$kind" "$cpu" "$mem" "$staged" "$rep" "$([[ $rep == 1 ]] && echo "$PERF" || echo 0)"
        done
      done
      unstage_model_on "$mem" "$name" int8
    done
    for kind in all-hbm all-ddr; do
      for ((rep = 1; rep <= REPEATS; rep++)); do
        bandwidth_all "$name" "$artifacts" "$kind" "$([[ $kind == all-hbm ]] && echo 8 || echo 0)" "$rep"
      done
      for mem in $(seq 0 15); do unstage_model_on "$mem" "$name" int8; done
    done
  done
  if [[ $found == 0 ]]; then
    echo 'MODELS has no 8b entry: no bandwidth cell was run' | tee "$dir/no-models.txt"
    return 0
  fi
  dry_run || bandwidth_table "$dir"
}

# bandwidth_table DIR: bandwidth-table.tsv from the reports of the cells (median over the repeats).
bandwidth_table() {
  "$PYTHON" - "$OUT" "$WEIGHT_BYTES_8B" > "$1/bandwidth-table.tsv" << 'PY'
import json, re, statistics, sys
from collections import defaultdict
from pathlib import Path
out, weight_bytes = Path(sys.argv[1]), float(sys.argv[2])
cells = defaultdict(list)
for path in sorted(out.glob('*-xbw-*.json')):
    match = re.search(r'-xbw-(.+)-c(\d+)-m(\d+)-(\d+)\.json$', path.name)
    report = json.loads(path.read_text())
    if not match or report.get('status') != 'completed':
        continue
    kind, cpu, mem, _ = match.groups()
    cells[(kind, int(cpu), int(mem))].append(report['throughput_tokens_per_second']['decode'])
print('kind\tcpu_node\tmemory_node\trepeats\tdecode_tok_s_median\tdecode_tok_s_min\tdecode_tok_s_max\tweight_gb_s_derived')
for (kind, cpu, mem), values in sorted(cells.items()):
    median = statistics.median(values)
    print(f'{kind}\t{cpu}\t{mem}\t{len(values)}\t{median:.3f}\t{min(values):.3f}\t{max(values):.3f}\t{median * weight_bytes / 1e9:.1f}')
PY
}

# ---- bench ------------------------------------------------------------------------------------------------------------
# bench_cell NAME CHECKPOINT TOKENIZER UNIT REP PROMPT_FILE TAG [CONTEXT GENERATION WARM]: one run of one configuration.
bench_cell() {
  local name=$1 checkpoint=$2 tokenizer=$3 unit=$4 rep=$5 prompt=$6 tag=$7 context=$8 generation=$9 warm=${10:-} placement=hbm
  local ranks=8 threads=14 label perf=0
  [[ $name != 70b ]] || placement=hybrid
  [[ $unit == domain ]] || { ranks=2; threads=56; }
  tp_env "$unit" "$placement"
  [[ $rep != 1 ]] || perf=$PERF
  label=$(run_label "$name" int8 teams "$placement" "$ranks" "$threads" "x=$unit-$tag")
  CONTEXT=$context GENERATION=$generation WARM=$warm REP=$rep \
    run_engine "$label" runq "$checkpoint" "$tokenizer" "$prompt" 1 "$perf" "${TP_ENV[@]}"
}

stage_bench() {
  local dir="$OUT/bench" entry name artifacts hf rep unit n ctx tokenizer
  mkdir -p "$dir"
  if [[ -z $MODELS ]]; then
    echo 'MODELS is empty: no benchmark was run' | tee "$dir/no-models.txt"
    return 0
  fi
  prompts "$dir" "$(tr ' ' ',' <<< "$BENCH_PROMPTS")"
  for entry in $MODELS; do
    IFS=: read -r name artifacts hf <<< "$entry"
    [[ $name == 8b || $name == 70b ]] || continue
    tokenizer="$artifacts/tokenizer-v2.bin"
    for ((rep = 1; rep <= REPEATS; rep++)); do
      for unit in domain socket; do
        for n in $BENCH_PROMPTS; do
          bench_cell "$name" "$artifacts/int8-v3.bin" "$tokenizer" "$unit" "$rep" "$OUT/prompt-$n.txt" "p$n" $((n + 256)) 32
        done
        for ctx in $BENCH_CONTEXTS; do
          bench_cell "$name" "$artifacts/int8-v3.bin" "$tokenizer" "$unit" "$rep" "$OUT/short.txt" "dec$ctx" $((ctx + 256)) 128 "$ctx"
        done
      done
    done
  done
  dry_run || bench_table "$dir"
}

# bench_table DIR: bench-table.tsv, one row per run: label, status, prefill and decode tokens/s, TTFT.
bench_table() {
  "$PYTHON" - "$OUT" > "$1/bench-table.tsv" << 'PY'
import json, sys
from pathlib import Path
print('run\tstatus\tprefill_tok_s\tdecode_tok_s\tplacement')
for path in sorted(Path(sys.argv[1]).glob('*-x[ds]*-*.json')):
    if '-xbw-' in path.name:
        continue
    report = json.loads(path.read_text())
    rate = report.get('throughput_tokens_per_second') or {}
    print(f"{path.stem}\t{report.get('status')}\t{rate.get('prefill')}\t{rate.get('decode')}\t"
          f"{(report.get('runtime') or {}).get('placement')}")
PY
}

# ---- run --------------------------------------------------------------------------------------------------------------
print_estimates
if ! dry_run; then
  record_environment
  check_clustering
  build_tree release all
  perf_available
fi
case $STAGE in
  all) stage_capture; stage_check; stage_bandwidth; stage_bench ;;
  *) "stage_$STAGE" ;;
esac
# failures recorded inside the concurrent bandwidth subshells reach OVERALL through phase-results.txt
[[ ! -f $OUT/phase-results.txt ]] || ! grep -q '^FAIL' "$OUT/phase-results.txt" || OVERALL=1
exit "$OVERALL"
