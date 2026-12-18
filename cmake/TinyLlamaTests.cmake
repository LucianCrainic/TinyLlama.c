# The test tiers as ctest tests: labels quick (plus one label per lane), full, hw (the extra step on top of full; run
# with -L '^(full|hw)$') and reference. Every test runs in the source directory. ctest does not build: build first
# (cmake --build --preset <mode>).
enable_testing()

set(TINYLLAMA_QUICK_LIMIT "" CACHE STRING
    "Default wall-time limit in seconds of each quick-tier command (empty: by build type); QUICK_LIMIT in the environment overrides it")
# Empty follows the build type, so a cache reconfigured from Release to Tsan gets the Tsan limit. The limit bounds the
# wall time in seconds of every command of a quick lane. It is a guard against hangs, sized from the slowest command
# measured with about 2x headroom: 779 s on a cluster node in release (limit 1800 s), 3788 s on a laptop under tsan
# (limit 14400 s, also used for sanitize).
if(TINYLLAMA_QUICK_LIMIT STREQUAL "")
  if(TL_MODE MATCHES "^(sanitize|tsan)$")
    set(TL_QUICK_LIMIT 14400)
  else()
    set(TL_QUICK_LIMIT 1800)
  endif()
else()
  set(TL_QUICK_LIMIT "${TINYLLAMA_QUICK_LIMIT}")
endif()
# quick: python3 tests/support/time_limit.py $(QUICK_LIMIT) <command>, with QUICK_LIMIT read from the environment at
# test time and this cache value as the default.
set(TL_QUICK sh -c "exec python3 tests/support/time_limit.py \"\${QUICK_LIMIT:-${TL_QUICK_LIMIT}}\" \"\$@\"" tl-quick)
set(TL_B "${CMAKE_BINARY_DIR}")
set(TL_SKV "${CMAKE_BINARY_DIR}/synthetic-kv")

# tl_test(<name> TIER quick|full|hw|reference [LANE <lane>] [ENV <name=value>...] [NEEDS <target>...]
#         COMMAND <arg>...)
# quick: wrapped in tests/support/time_limit.py, labels "quick;<lane>", RESOURCE_LOCK <lane> (the commands of one lane
#   run one at a time, lanes run in parallel under ctest -j; the quick preset uses -j4).
# full, hw, reference: RUN_SERIAL (they run as one serial sequence). Within a lane, and along full then hw,
# and along reference, DEPENDS keeps the order of the sequence. NEEDS: REQUIRED_FILES, so a missing binary reports
# "Not Run" instead of a confusing failure (the binaries the step needs).
function(tl_test name)
  cmake_parse_arguments(A "" "TIER;LANE" "ENV;NEEDS;COMMAND" ${ARGN})
  set(cmd ${A_COMMAND})
  if(A_TIER STREQUAL "quick")
    set(cmd ${TL_QUICK} ${cmd})
  endif()
  add_test(NAME ${name} COMMAND ${cmd} WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set(files)
  foreach(t IN LISTS A_NEEDS)
    list(APPEND files "$<TARGET_FILE:${t}>")
  endforeach()
  set_tests_properties(${name} PROPERTIES REQUIRED_FILES "${files}")
  if(A_ENV)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${A_ENV}")
  endif()
  if(A_TIER STREQUAL "quick")
    set(chain "${A_LANE}")
    set_tests_properties(${name} PROPERTIES LABELS "quick;${A_LANE}" RESOURCE_LOCK "${A_LANE}")
  else()
    set(chain "${A_TIER}")
    if(A_TIER STREQUAL "hw")
      set(chain "full")
    endif()
    set_tests_properties(${name} PROPERTIES LABELS "${A_TIER}" RUN_SERIAL TRUE)
  endif()
  get_property(prev GLOBAL PROPERTY TL_LAST_${chain})
  if(prev)
    set_tests_properties(${name} PROPERTIES DEPENDS "${prev}")
  endif()
  set_property(GLOBAL PROPERTY TL_LAST_${chain} ${name})
endfunction()

set(TL_TP_BINS run runq probe-fp32 probe-int8 probe-fp32-amx-emul probe-int8-amx-emul probe-fp32-avx512-emul
    probe-int8-avx512-emul run-amx-emul runq-amx-emul)
set(TL_RUNTIME_BINS run runq probe-fp32 probe-int8 test-fp32 test-int8 test-manifest run-amx-emul runq-amx-emul
    test-prefill-fp32 test-prefill-int8 test-bf16-engine test-bf16-engine-emul test-q8-engine test-q8-engine-emul)
set(TL_TOOLS_BINS run runq probe-fp32 probe-int8 probe-fp32-amx-emul probe-int8-amx-emul probe-fp32-avx512-emul
    probe-int8-avx512-emul)
set(TL_NUMA_BINS test-regions test-workers numa_probe)

# ----------------------------------------------------------------------------------------- quick (ctest --preset quick)
tl_test(quick-q8-emul.test-q8-emul TIER quick LANE quick-q8-emul ENV LLAMA_TEST_TEAMS=3 NEEDS test-q8-emul
        COMMAND $<TARGET_FILE:test-q8-emul>)
tl_test(quick-tp.test_tp TIER quick LANE quick-tp ENV LLAMA_TEST_QUICK=1 NEEDS ${TL_TP_BINS}
        COMMAND python3 tests/integration/test_tp.py ${TL_B} TensorParallelTests)
tl_test(quick-tp-ranks.test_tp TIER quick LANE quick-tp-ranks ENV LLAMA_TEST_QUICK=1 NEEDS ${TL_TP_BINS}
        COMMAND python3 tests/integration/test_tp.py ${TL_B} RankTests)
tl_test(quick-tp-reduce.test_tp TIER quick LANE quick-tp-reduce ENV LLAMA_TEST_QUICK=1 NEEDS ${TL_TP_BINS}
        COMMAND python3 tests/integration/test_tp.py ${TL_B} TwoLevelReductionTests)
tl_test(quick-runtime.test_runtime TIER quick LANE quick-runtime NEEDS ${TL_RUNTIME_BINS}
        COMMAND python3 tests/integration/test_runtime.py ${TL_B})
tl_test(quick-tools.test_tools TIER quick LANE quick-tools ENV BUILD_DIR=${TL_B} NEEDS ${TL_TOOLS_BINS}
        COMMAND python3 tests/tools/test_tools.py)
tl_test(quick-tools.test_capture_sysfs TIER quick LANE quick-tools ENV BUILD_DIR=${TL_B} NEEDS numa_probe
        COMMAND python3 tests/tools/test_capture_sysfs.py)
foreach(bin test-kernels-emul test-kernels test-q8)
  tl_test(quick-kernels.${bin} TIER quick LANE quick-kernels ENV LLAMA_TEST_TEAMS=3 NEEDS ${bin}
          COMMAND $<TARGET_FILE:${bin}>)
endforeach()
tl_test(quick-numa.test_numa TIER quick LANE quick-numa NEEDS ${TL_NUMA_BINS}
        COMMAND python3 tests/integration/test_numa.py ${TL_B})
tl_test(quick-report.test_report TIER quick LANE quick-report NEEDS runq
        COMMAND python3 tests/integration/test_report.py ${TL_B})
tl_test(quick-workers.test-workers TIER quick LANE quick-workers NEEDS test-workers
        COMMAND $<TARGET_FILE:test-workers>)
foreach(bin test-gemm test-gemm-emul test-amx test-amx-emul test-bf16 test-bf16-emul test-manifest test-shards
            test-regions test-sizing)
  tl_test(quick-units.${bin} TIER quick LANE quick-units NEEDS ${bin} COMMAND $<TARGET_FILE:${bin}>)
endforeach()
foreach(suite test_hbm_ddr test_hybrid_limits test_hybrid_campaign test_bringup)
  tl_test(quick-suites.${suite} TIER quick LANE quick-suites
          COMMAND python3 tests/tools/${suite}.py)
endforeach()

# ------------------------------------------------------------------------------------------- full (ctest --preset full)
foreach(bin test-kernels test-kernels-emul test-gemm test-gemm-emul test-amx test-amx-emul test-bf16 test-bf16-emul
            test-q8 test-q8-emul test-manifest test-shards test-regions test-workers test-sizing)
  tl_test(full.${bin} TIER full NEEDS ${bin} COMMAND $<TARGET_FILE:${bin}>)
endforeach()
tl_test(full.test_runtime TIER full NEEDS ${TL_RUNTIME_BINS} COMMAND python3 tests/integration/test_runtime.py ${TL_B})
tl_test(full.test_numa TIER full NEEDS ${TL_NUMA_BINS} COMMAND python3 tests/integration/test_numa.py ${TL_B})
tl_test(full.test_report TIER full NEEDS runq COMMAND python3 tests/integration/test_report.py ${TL_B})
tl_test(full.test_tp TIER full ENV LLAMA_TEST_QUICK= NEEDS ${TL_TP_BINS}
        COMMAND python3 tests/integration/test_tp.py ${TL_B})
tl_test(full.test_tp-synthetic-kv TIER full ENV LLAMA_TEST_QUICK= NEEDS ${TL_SYNTHETIC_KV_BINS}
        COMMAND python3 tests/integration/test_tp.py ${TL_SKV}
                TensorParallelTests.test_synthetic_kv_tracks_active_prefix_across_tiers
                TensorParallelTests.test_synthetic_kv_keeps_the_bf16_kv_copy_consistent)
tl_test(full.test_tools TIER full ENV BUILD_DIR=${TL_B} NEEDS ${TL_TOOLS_BINS}
        COMMAND python3 tests/tools/test_tools.py)
tl_test(full.test_capture_sysfs TIER full ENV BUILD_DIR=${TL_B} NEEDS numa_probe
        COMMAND python3 tests/tools/test_capture_sysfs.py)
foreach(suite test_hbm_ddr test_hybrid_limits test_hybrid_campaign test_bringup)
  tl_test(full.${suite} TIER full COMMAND python3 tests/tools/${suite}.py)
endforeach()

# ----------------------------------------------------------------------------------------------------- hw (full + this)
tl_test(hw.test-q8-large TIER hw ENV LLAMA_TEST_LARGE=1 NEEDS test-q8 COMMAND $<TARGET_FILE:test-q8>)

# --------------------------------------------------------------------------------- reference (ctest --preset reference)
# PYTHON (default python3) from the environment at test time, split into words.
tl_test(reference.test_reference TIER reference NEEDS run runq probe-fp32 probe-int8
        COMMAND sh -c "exec \${PYTHON:-python3} tests/reference/test_reference.py \"\$1\"" tl-reference ${TL_B})

# ------------------------------------------------- plan gates with the real Llama 3 shapes on sparse checkpoints (SNC4)
set(TL_PLAN_BINS run-amx-emul runq-amx-emul)
tl_test(quick-plan.test_plan TIER quick LANE quick-plan NEEDS ${TL_PLAN_BINS}
        COMMAND python3 tests/integration/test_plan.py ${TL_B})
tl_test(full.test_plan TIER full NEEDS ${TL_PLAN_BINS} COMMAND python3 tests/integration/test_plan.py ${TL_B})
# The bring-up configurations of test_plan check the layout of the one-rank file cells with numa_probe.
set_property(TEST quick-plan.test_plan full.test_plan APPEND PROPERTY REQUIRED_FILES "$<TARGET_FILE:numa_probe>")
