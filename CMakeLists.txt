cmake_minimum_required(VERSION 3.25)

# The generator writes its Makefile or build.ninja, CMakeCache.txt and CMakeFiles/ into the build directory; in-source
# that would litter the source tree.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "An in-source build would litter the source tree. Use a preset (cmake --preset release) or "
                      "-B build/<mode>, and remove CMakeCache.txt and CMakeFiles/ from the source directory.")
endif()

# One set of flags per build mode (the presets release, debug, profile, sanitize and tsan). Cache entries made before
# project() take precedence over the platform defaults (-O3 -DNDEBUG for Release, -g for Debug); a -D on the command
# line still overrides them. Release keeps asserts live.
set(CMAKE_C_FLAGS_RELEASE "-O3" CACHE STRING "C flags of MODE=release")
set(CMAKE_C_FLAGS_DEBUG "-O0 -g3" CACHE STRING "C flags of MODE=debug")
set(CMAKE_C_FLAGS_PROFILE "-O2 -g -fno-omit-frame-pointer" CACHE STRING "C flags of MODE=profile")
set(CMAKE_C_FLAGS_SANITIZE "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined"
    CACHE STRING "C flags of MODE=sanitize")
set(CMAKE_C_FLAGS_TSAN "-O1 -g -fno-omit-frame-pointer -fsanitize=thread" CACHE STRING "C flags of MODE=tsan")
set(CMAKE_EXE_LINKER_FLAGS_SANITIZE "-fsanitize=address,undefined" CACHE STRING "Link flags of MODE=sanitize")
set(CMAKE_EXE_LINKER_FLAGS_TSAN "-fsanitize=thread" CACHE STRING "Link flags of MODE=tsan")

project(TinyLlama LANGUAGES C)

# ---------------------------------------------------------------------------------------------------------- mode
get_property(_tl_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_tl_multi)
  message(FATAL_ERROR "TinyLlama needs a single-configuration generator (Unix Makefiles or Ninja)")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release, Debug, Profile, Sanitize or Tsan" FORCE)
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Release Debug Profile Sanitize Tsan)
string(TOLOWER "${CMAKE_BUILD_TYPE}" TL_MODE)
string(TOUPPER "${CMAKE_BUILD_TYPE}" _tl_cfg)
set(_tl_modes release debug profile sanitize tsan)
if(NOT TL_MODE IN_LIST _tl_modes)
  message(FATAL_ERROR "MODE must be release, debug, profile, sanitize, or tsan")
endif()

# The OPENMP guard: any value other than empty or 0 (OFF and FALSE included), from -DOPENMP=... or the
# environment. The value is dropped from the cache so that the next configure judges only what it is given. The leading
# space keeps CMake from re-wrapping the message, so it prints on one line, as it always has.
if(DEFINED OPENMP)
  set(_tl_omp "${OPENMP}")
else()
  set(_tl_omp "$ENV{OPENMP}")
endif()
separate_arguments(_tl_omp UNIX_COMMAND "${_tl_omp}")
list(REMOVE_ITEM _tl_omp 0)
if(NOT _tl_omp STREQUAL "")
  unset(OPENMP CACHE)
  message(FATAL_ERROR " OPENMP is no longer supported: the OpenMP backend was removed (docs/audit-2026-11.md F2); every build runs on the worker teams")
endif()

# ------------------------------------------------------------------------------------------------------- options
option(TINYLLAMA_NATIVE "Compile with -march=native" OFF)
option(TINYLLAMA_PCRE2 "Link PCRE2 for the regex pre-tokenizer" ON)
option(TINYLLAMA_SYNTHETIC_KV "Define LLAMA_ENABLE_SYNTHETIC_KV everywhere" OFF)
option(TINYLLAMA_BUILD_TESTS "Build the test binaries (the test set and synthetic-kv) and register the tests" ON)
option(TINYLLAMA_BUILD_BENCH "Build the benchmarks (the bench set)" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# --------------------------------------------------------------------------------------------------------- flags
# The lists keep the order of CPPFLAGS, CFLAGS and LDLIBS that BUILD_FLAGS has always recorded; the targets and
# BUILD_FLAGS both come from them. -pthread is given explicitly to the compiler and the linker (no Threads package).
set(TL_DEFINES _POSIX_C_SOURCE=200809L _GNU_SOURCE _DARWIN_C_SOURCE _FILE_OFFSET_BITS=64)
set(TL_DEFINES_LATE)       # the CPPFLAGS appended after -Iinclude: SYNTHETIC_KV, then PCRE2
set(TL_OPTIONS -Wall -Wextra -Wpedantic -pthread)
set(TL_ARCH)               # CFLAGS appended after the MODE flags: NATIVE
set(TL_LINK_OPTIONS -pthread)
set(TL_LIBS m)
set(TL_PC_CFLAGS)          # pkg-config --cflags libpcre2-8, as printed
set(TL_PC_LIBS)            # pkg-config --libs libpcre2-8, as printed
set(TL_INCLUDES)           # the -I entries of TL_PC_CFLAGS (as -I, not -isystem)
set(TL_CFLAGS_OTHER)       # the rest of TL_PC_CFLAGS
# Keep __FILE__ relative to the source tree (src/kernels/gemv.c), as it always has been, so assertion messages are
# the same. It is left out of BUILD_FLAGS: it does not change the code, and the text would carry the checkout path.
set(TL_PREFIX_MAP "-fmacro-prefix-map=${PROJECT_SOURCE_DIR}/=")
if(TINYLLAMA_SYNTHETIC_KV)
  list(APPEND TL_DEFINES_LATE LLAMA_ENABLE_SYNTHETIC_KV)
endif()
if(TINYLLAMA_PCRE2)
  find_package(PkgConfig REQUIRED)
  # Fails at configure time, with pkg-config's own message, when libpcre2-8 is missing.
  pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
  list(APPEND TL_DEFINES_LATE LLAMA_PCRE2)
  # The flags are pkg-config's own output, run as a shell command would. The PCRE2_* results of
  # pkg_check_modules are not: they are computed with PKG_CONFIG_ALLOW_SYSTEM_LIBS set (and, from CMake 4,
  # PKG_CONFIG_ALLOW_SYSTEM_CFLAGS), which adds the system directories plain pkg-config omits, e.g. -L/usr/lib64.
  # TL_PC_*_TEXT is the output as a shell command substitution gives it (newlines become spaces, the final one is
  # removed, any trailing space stays) for BUILD_FLAGS; TL_PC_* is the same split into arguments for the targets.
  foreach(_tl_kind cflags libs)
    execute_process(COMMAND "${PKG_CONFIG_EXECUTABLE}" --${_tl_kind} libpcre2-8
                    OUTPUT_VARIABLE _tl_out COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX REPLACE "\n+$" "" _tl_out "${_tl_out}")
    string(REPLACE "\n" " " _tl_out "${_tl_out}")
    string(TOUPPER ${_tl_kind} _tl_var)
    set(TL_PC_${_tl_var}_TEXT "${_tl_out}")
    separate_arguments(TL_PC_${_tl_var} UNIX_COMMAND "${_tl_out}")
  endforeach()
  foreach(_tl_flag IN LISTS TL_PC_CFLAGS)
    if(_tl_flag MATCHES "^-I(.+)$")
      list(APPEND TL_INCLUDES "${CMAKE_MATCH_1}")
    else()
      list(APPEND TL_CFLAGS_OTHER "${_tl_flag}")
    endif()
  endforeach()
  list(APPEND TL_LIBS ${TL_PC_LIBS})
endif()
if(TINYLLAMA_NATIVE)
  list(APPEND TL_ARCH -march=native)
endif()

add_library(tl_flags INTERFACE)
target_compile_definitions(tl_flags INTERFACE ${TL_DEFINES} ${TL_DEFINES_LATE})
target_include_directories(tl_flags INTERFACE "${PROJECT_SOURCE_DIR}/src" ${TL_INCLUDES})
target_compile_options(tl_flags INTERFACE ${TL_OPTIONS} ${TL_ARCH} ${TL_PREFIX_MAP} ${TL_CFLAGS_OTHER})
target_link_options(tl_flags INTERFACE ${TL_LINK_OPTIONS})
target_link_libraries(tl_flags INTERFACE ${TL_LIBS})

# BUILD_FLAGS (recorded in the --json report) in the order it has always recorded, CPPFLAGS CFLAGS LDFLAGS LDLIBS, and
# BUILD_DIR/config ("<the compiler> <the same>"), which tests/integration/test_runtime.py reads to see whether PCRE2 is
# on.
list(TRANSFORM TL_DEFINES PREPEND "-D" OUTPUT_VARIABLE _tl_d)
list(TRANSFORM TL_DEFINES_LATE PREPEND "-D" OUTPUT_VARIABLE _tl_d_late)
string(JOIN " " _tl_cppflags ${_tl_d} -Isrc ${_tl_d_late})
string(JOIN " " _tl_cflags ${CMAKE_C11_STANDARD_COMPILE_OPTION} ${TL_OPTIONS} ${CMAKE_C_FLAGS}
       ${CMAKE_C_FLAGS_${_tl_cfg}} ${TL_ARCH})
string(JOIN " " _tl_ldflags ${CMAKE_EXE_LINKER_FLAGS} ${CMAKE_EXE_LINKER_FLAGS_${_tl_cfg}})
string(JOIN " " _tl_ldlibs -lm ${TL_LINK_OPTIONS})
if(TINYLLAMA_PCRE2)
  # pkg-config's cflags go on CPPFLAGS and its libs on LDLIBS: the -DLLAMA_PCRE2 above is the last define.
  string(APPEND _tl_cppflags " ${TL_PC_CFLAGS_TEXT}")
  string(APPEND _tl_ldlibs " ${TL_PC_LIBS_TEXT}")
endif()
# One space between the four parts even when one is empty, so the text does not depend on which parts are set.
set(TL_BUILD_FLAGS "${_tl_cppflags} ${_tl_cflags} ${_tl_ldflags} ${_tl_ldlibs}")
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/config" CONTENT "${CMAKE_C_COMPILER} ${TL_BUILD_FLAGS}\n" @ONLY)

# ------------------------------------------------------------------------------------------------------- sources
set(TL_SRC_common src/core/runtime.c src/kernels/kernels.c src/kernels/kernels_simd.c src/kernels/gemv.c
    src/kernels/attention.c src/core/profile.c src/system/numa.c src/model/shards.c src/system/workers.c src/model/tp.c
    src/kernels/gemm.c src/model/loader.c src/model/prefill.c src/text/tokenizer.c src/text/sampler.c)
set(TL_SRC_engine src/model/engine.c)
set(TL_SRC_fp32 src/model/format_fp32.c)
set(TL_SRC_int8 src/model/format_q8.c)
set(TL_SRC_app src/app/app.c src/app/report.c)

# tl_define_set(<set> [DEFINES <macro>...] [OPTIONS <flag>...] PARTS <part>... [BUILD_FLAGS <string>])
# One INTERFACE target tl_set_<set> (the set's extra defines and flags on top of tl_flags) and one OBJECT library
# tl_<part>_<set> per part: every shared source is compiled once per define set. The app part carries BUILD_MODE and
# BUILD_FLAGS (only src/app/report.c reads them). EXCLUDE_FROM_ALL: a part is built only when a wanted binary links it.
function(tl_define_set set)
  cmake_parse_arguments(A "" "BUILD_FLAGS" "DEFINES;OPTIONS;PARTS" ${ARGN})
  add_library(tl_set_${set} INTERFACE)
  target_link_libraries(tl_set_${set} INTERFACE tl_flags)
  target_compile_definitions(tl_set_${set} INTERFACE ${A_DEFINES})
  target_compile_options(tl_set_${set} INTERFACE ${A_OPTIONS})
  foreach(part IN LISTS A_PARTS)
    add_library(tl_${part}_${set} OBJECT EXCLUDE_FROM_ALL ${TL_SRC_${part}})
    target_link_libraries(tl_${part}_${set} PRIVATE tl_set_${set})
    if(part STREQUAL "app")
      target_compile_definitions(tl_${part}_${set} PRIVATE BUILD_MODE="${TL_MODE}" BUILD_FLAGS="${A_BUILD_FLAGS}")
    endif()
  endforeach()
endfunction()

# The binary groups, in a fixed order. A binary is declared only when its group is enabled.
set(TL_TEST_BINS test-fp32 test-int8 test-kernels test-kernels-emul test-gemm test-gemm-emul test-amx test-amx-emul
    test-bf16 test-bf16-emul test-q8 test-q8-emul test-q8-engine test-q8-engine-emul runq-amx-emul test-bf16-engine
    test-bf16-engine-emul run-amx-emul gemm-bench gemm-bench-emul amx-bench-emul attention-bench test-manifest
    test-shards numa_probe test-regions test-workers test-sizing test-prefill-fp32 test-prefill-int8 probe-fp32
    probe-int8 probe-fp32-amx-emul probe-int8-amx-emul probe-fp32-avx512-emul probe-int8-avx512-emul xengine70-fp32
    xengine70-q8)
set(TL_BENCH_BINS amx-bench gemm-bench gemm-bench-emul amx-bench-emul attention-bench stream-bench reduce-bench)
set(TL_SYNTHETIC_KV_BINS synthetic-kv-runq synthetic-kv-probe-int8-amx-emul)
set(TL_WANTED run runq xengine70-profile-q8)
if(TINYLLAMA_BUILD_TESTS)
  list(APPEND TL_WANTED ${TL_TEST_BINS} ${TL_SYNTHETIC_KV_BINS})
endif()
if(TINYLLAMA_BUILD_BENCH)
  list(APPEND TL_WANTED ${TL_BENCH_BINS})
endif()
list(REMOVE_DUPLICATES TL_WANTED)

# tl_binary(<target> SET <set> [MAIN <source>] PARTS <part>... [OUTPUT_DIR <dir>] [OUTPUT_NAME <name>])
# Objects are linked in PARTS order after MAIN (main, the format unit, engine.c, the common sources, the app sources).
function(tl_binary target)
  if(NOT target IN_LIST TL_WANTED)
    return()
  endif()
  cmake_parse_arguments(A "" "SET;MAIN;OUTPUT_DIR;OUTPUT_NAME" "PARTS" ${ARGN})
  add_executable(${target} ${A_MAIN})
  foreach(part IN LISTS A_PARTS)
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:tl_${part}_${A_SET}>)
  endforeach()
  target_link_libraries(${target} PRIVATE tl_set_${A_SET})
  if(A_OUTPUT_DIR)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${A_OUTPUT_DIR}")
  endif()
  if(A_OUTPUT_NAME)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${A_OUTPUT_NAME}")
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------------- define sets
tl_define_set(native PARTS common engine fp32 int8 app BUILD_FLAGS "${TL_BUILD_FLAGS}")
tl_define_set(amx DEFINES GEMM_EMULATE_AMX PARTS common engine fp32 int8 app BUILD_FLAGS "emulated AMX")
tl_define_set(avx512 DEFINES KERNELS_EMULATE_AVX512 OPTIONS -ffp-contract=off PARTS common engine fp32 int8)
tl_define_set(avx512_amx DEFINES KERNELS_EMULATE_AVX512 GEMM_EMULATE_AMX OPTIONS -ffp-contract=off PARTS common)
tl_define_set(gemm512 DEFINES GEMM_EMULATE_AVX512 PARTS common)
tl_define_set(amx_gemm512 DEFINES GEMM_EMULATE_AMX GEMM_EMULATE_AVX512 PARTS common)
tl_define_set(skv DEFINES LLAMA_ENABLE_SYNTHETIC_KV PARTS common engine int8 app BUILD_FLAGS "synthetic kv")
tl_define_set(skv_amx DEFINES LLAMA_ENABLE_SYNTHETIC_KV GEMM_EMULATE_AMX PARTS common engine int8)

# ------------------------------------------------------------------------------------------------------- binaries
tl_binary(run SET native PARTS fp32 engine common app)
tl_binary(runq SET native PARTS int8 engine common app)
tl_binary(test-fp32 SET native MAIN tests/integration/runtime_api.c PARTS fp32 engine common)
tl_binary(test-int8 SET native MAIN tests/integration/runtime_api.c PARTS int8 engine common)
tl_binary(test-kernels SET native MAIN tests/unit/kernels.c PARTS common)
tl_binary(test-kernels-emul SET avx512_amx MAIN tests/unit/kernels.c PARTS common)
tl_binary(test-gemm SET native MAIN tests/unit/gemm.c PARTS common)
tl_binary(test-gemm-emul SET gemm512 MAIN tests/unit/gemm.c PARTS common)
tl_binary(test-amx SET native MAIN tests/unit/amx.c PARTS common)
tl_binary(test-amx-emul SET amx MAIN tests/unit/amx.c PARTS common)
tl_binary(test-bf16 SET native MAIN tests/unit/bf16.c PARTS common)
tl_binary(test-bf16-emul SET amx MAIN tests/unit/bf16.c PARTS common)
tl_binary(test-bf16-engine SET native MAIN tests/integration/bf16_engine.c PARTS fp32 engine common)
tl_binary(test-bf16-engine-emul SET amx MAIN tests/integration/bf16_engine.c PARTS fp32 engine common)
tl_binary(run-amx-emul SET amx PARTS fp32 engine common app)
tl_binary(test-q8 SET native MAIN tests/unit/q8.c PARTS common)
tl_binary(test-q8-emul SET amx_gemm512 MAIN tests/unit/q8.c PARTS common)
tl_binary(test-q8-engine SET native MAIN tests/integration/q8_engine.c PARTS int8 engine common)
tl_binary(test-q8-engine-emul SET amx MAIN tests/integration/q8_engine.c PARTS int8 engine common)
tl_binary(runq-amx-emul SET amx PARTS int8 engine common app)
tl_binary(amx-bench SET native MAIN bench/amx_bench.c PARTS common)
tl_binary(gemm-bench SET native MAIN bench/gemm_bench.c PARTS common)
tl_binary(gemm-bench-emul SET amx_gemm512 MAIN bench/gemm_bench.c PARTS common)
tl_binary(amx-bench-emul SET amx MAIN bench/amx_bench.c PARTS common)
tl_binary(attention-bench SET native MAIN bench/attention_bench.c PARTS common)
tl_binary(test-manifest SET native MAIN tests/unit/manifest.c PARTS common)
tl_binary(test-sizing SET native MAIN tests/unit/sizing.c PARTS common)
tl_binary(test-workers SET native MAIN tests/unit/workers.c PARTS common)
tl_binary(stream-bench SET native MAIN bench/stream_bench.c PARTS common)
tl_binary(reduce-bench SET native MAIN bench/reduce_bench.c PARTS common)
tl_binary(test-shards SET native MAIN tests/unit/shards.c PARTS common)
tl_binary(test-regions SET native MAIN tests/unit/regions.c PARTS common)
tl_binary(numa_probe SET native MAIN tests/support/numa_probe.c PARTS common)
tl_binary(test-prefill-fp32 SET native MAIN tests/integration/prefill.c PARTS fp32 engine common)
tl_binary(test-prefill-int8 SET native MAIN tests/integration/prefill.c PARTS int8 engine common)
tl_binary(synthetic-kv-runq SET skv PARTS int8 engine common app
          OUTPUT_DIR "${CMAKE_BINARY_DIR}/synthetic-kv" OUTPUT_NAME runq)
tl_binary(synthetic-kv-probe-int8-amx-emul SET skv_amx MAIN tests/support/probe.c PARTS int8 engine common
          OUTPUT_DIR "${CMAKE_BINARY_DIR}/synthetic-kv" OUTPUT_NAME probe-int8-amx-emul)
tl_binary(probe-fp32 SET native MAIN tests/support/probe.c PARTS fp32 engine common)
tl_binary(probe-int8 SET native MAIN tests/support/probe.c PARTS int8 engine common)
tl_binary(probe-fp32-amx-emul SET amx MAIN tests/support/probe.c PARTS fp32 engine common)
tl_binary(probe-int8-amx-emul SET amx MAIN tests/support/probe.c PARTS int8 engine common)
tl_binary(probe-fp32-avx512-emul SET avx512 MAIN tests/support/probe.c PARTS fp32 engine common)
tl_binary(probe-int8-avx512-emul SET avx512 MAIN tests/support/probe.c PARTS int8 engine common)
tl_binary(xengine70-fp32 SET native MAIN tools/xengine70/native_c.c PARTS fp32 engine common)
tl_binary(xengine70-q8 SET native MAIN tools/xengine70/native_c.c PARTS int8 engine common)
# The profiled driver of scripts/ttft-diagnosis.sbatch, built on request only (--target xengine70-profile-q8).
tl_binary(xengine70-profile-q8 SET native MAIN tools/xengine70/native_profile.c PARTS int8 engine common)
if(TARGET xengine70-profile-q8)
  set_target_properties(xengine70-profile-q8 PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

# ----------------------------------------------------------------------------------------- aggregates and tests
if(TINYLLAMA_BUILD_TESTS)
  add_custom_target(test-bins)
  add_dependencies(test-bins run runq ${TL_TEST_BINS})
  include(cmake/TinyLlamaTests.cmake)
endif()
if(TINYLLAMA_BUILD_BENCH)
  add_custom_target(bench)
  add_dependencies(bench ${TL_BENCH_BINS})
endif()
