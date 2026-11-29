CC ?= cc
MODE ?= release
NATIVE ?= 0
PCRE2 ?= 1
SYNTHETIC_KV ?= 0
BUILD_DIR ?= build/$(MODE)
CPPFLAGS += -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE -D_DARWIN_C_SOURCE -D_FILE_OFFSET_BITS=64 -Isrc
CFLAGS ?= -std=c11 -Wall -Wextra -Wpedantic -pthread
LDLIBS += -lm -pthread

ifeq ($(MODE),release)
CFLAGS += -O3
else ifeq ($(MODE),debug)
CFLAGS += -O0 -g3
else ifeq ($(MODE),profile)
CFLAGS += -O2 -g -fno-omit-frame-pointer
else ifeq ($(MODE),sanitize)
CFLAGS += -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS += -fsanitize=address,undefined
else ifeq ($(MODE),tsan)
CFLAGS += -O1 -g -fno-omit-frame-pointer -fsanitize=thread
LDFLAGS += -fsanitize=thread
else
$(error MODE must be release, debug, profile, sanitize, or tsan)
endif
ifneq ($(filter-out 0,$(OPENMP)),)
$(error OPENMP is no longer supported: the OpenMP backend was removed (docs/audit-2026-11.md F2); every build runs on the worker teams)
endif
ifeq ($(NATIVE),1)
CFLAGS += -march=native
endif
ifeq ($(SYNTHETIC_KV),1)
CPPFLAGS += -DLLAMA_ENABLE_SYNTHETIC_KV
else ifneq ($(SYNTHETIC_KV),0)
$(error SYNTHETIC_KV must be 0 or 1)
endif
ifeq ($(PCRE2),1)
CPPFLAGS += -DLLAMA_PCRE2 $(shell pkg-config --cflags libpcre2-8)
LDLIBS += $(shell pkg-config --libs libpcre2-8)
endif
COMMON = src/core/runtime.c src/kernels/kernels.c src/kernels/kernels_simd.c src/kernels/gemv.c src/kernels/attention.c src/core/profile.c src/system/numa.c src/model/shards.c src/system/workers.c src/model/tp.c src/kernels/gemm.c src/model/loader.c src/model/prefill.c src/text/tokenizer.c src/text/sampler.c
APP = src/app/app.c src/app/report.c
HEADERS = src/core/runtime.h src/app/app.h src/kernels/kernels.h src/core/profile.h src/system/numa.h src/model/shards.h src/system/workers.h src/model/tp.h src/kernels/gemm.h src/model/loader.h src/model/prefill.h src/kernels/testing.h src/kernels/kernels_internal.h src/kernels/simd_exp.h
# Regenerate the configuration stamp only when flags change; changing CC or MODE
# must not silently reuse an executable from an earlier build.
.PHONY: all clean test FORCE
all: $(BUILD_DIR)/run $(BUILD_DIR)/runq
$(BUILD_DIR):
	mkdir -p $@
$(BUILD_DIR)/config: FORCE | $(BUILD_DIR)
	@printf '%s\n' '$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(LDLIBS)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@
$(BUILD_DIR)/run: src/model/format_fp32.c src/model/engine.c $(COMMON) $(APP) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DBUILD_MODE='"$(MODE)"' -DBUILD_FLAGS='"$(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(LDLIBS)"' $(CFLAGS) src/model/format_fp32.c src/model/engine.c $(COMMON) $(APP) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/runq: src/model/format_q8.c src/model/engine.c $(COMMON) $(APP) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DBUILD_MODE='"$(MODE)"' -DBUILD_FLAGS='"$(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(LDLIBS)"' $(CFLAGS) src/model/format_q8.c src/model/engine.c $(COMMON) $(APP) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-fp32: tests/integration/runtime_api.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/runtime_api.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-int8: tests/integration/runtime_api.c src/model/format_q8.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/runtime_api.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-kernels: tests/unit/kernels.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/kernels.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
# test-kernels with the AVX-512 kernels (src/kernels/kernels_simd.c, gemv.c, attention.c) on the scalar model of the intrinsics,
# and the AMX tiles (the LLAMA_ATTN=amx products) on their software model.
$(BUILD_DIR)/test-kernels-emul: tests/unit/kernels.c src/kernels/avx512_emul.h src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DKERNELS_EMULATE_AVX512 -DGEMM_EMULATE_AMX -ffp-contract=off $(CFLAGS) tests/unit/kernels.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-gemm: tests/unit/gemm.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/gemm.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
# The same test with the AVX-512 microkernel running on a scalar emulation, so its code is exercised on any host.
$(BUILD_DIR)/test-gemm-emul: tests/unit/gemm.c src/kernels/avx512_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AVX512 $(CFLAGS) tests/unit/gemm.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-amx: tests/unit/amx.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/amx.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
# The same test with the AMX tile instructions replaced by the software model of tests/amx_emul.h.
$(BUILD_DIR)/test-amx-emul: tests/unit/amx.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/unit/amx.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-bf16: tests/unit/bf16.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/bf16.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-bf16-emul: tests/unit/bf16.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/unit/bf16.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-bf16-engine: tests/integration/bf16_engine.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/bf16_engine.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-bf16-engine-emul: tests/integration/bf16_engine.c src/model/format_fp32.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/integration/bf16_engine.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
# The CLI with the AMX tile instructions on the software model, for the report, mode-guard and fixture tests.
$(BUILD_DIR)/run-amx-emul: src/model/format_fp32.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(APP) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX -DBUILD_MODE='"$(MODE)"' -DBUILD_FLAGS='"emulated AMX"' $(CFLAGS) src/model/format_fp32.c src/model/engine.c $(COMMON) $(APP) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-q8: tests/unit/q8.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/q8.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-q8-emul: tests/unit/q8.c src/kernels/amx_emul.h src/kernels/avx512_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX -DGEMM_EMULATE_AVX512 $(CFLAGS) tests/unit/q8.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-q8-engine: tests/integration/q8_engine.c src/model/format_q8.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/q8_engine.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-q8-engine-emul: tests/integration/q8_engine.c src/model/format_q8.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/integration/q8_engine.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/runq-amx-emul: src/model/format_q8.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(APP) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX -DBUILD_MODE='"$(MODE)"' -DBUILD_FLAGS='"emulated AMX"' $(CFLAGS) src/model/format_q8.c src/model/engine.c $(COMMON) $(APP) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/amx-bench: bench/amx_bench.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) bench/amx_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/gemm-bench: bench/gemm_bench.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) bench/gemm_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/gemm-bench-emul: bench/gemm_bench.c src/kernels/amx_emul.h src/kernels/avx512_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX -DGEMM_EMULATE_AVX512 $(CFLAGS) bench/gemm_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/amx-bench-emul: bench/amx_bench.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) bench/amx_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/attention-bench: bench/attention_bench.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) bench/attention_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-manifest: tests/unit/manifest.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/manifest.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-sizing: tests/unit/sizing.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/sizing.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-workers: tests/unit/workers.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/workers.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/stream-bench: bench/stream_bench.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) bench/stream_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/reduce-bench: bench/reduce_bench.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) bench/reduce_bench.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-shards: tests/unit/shards.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/shards.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-regions: tests/unit/regions.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/unit/regions.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/numa_probe: tests/support/numa_probe.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/support/numa_probe.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-prefill-fp32: tests/integration/prefill.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/prefill.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/test-prefill-int8: tests/integration/prefill.c src/model/format_q8.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/integration/prefill.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
TEST_BINS := $(BUILD_DIR)/test-fp32 $(BUILD_DIR)/test-int8 $(BUILD_DIR)/test-kernels $(BUILD_DIR)/test-kernels-emul $(BUILD_DIR)/test-gemm $(BUILD_DIR)/test-gemm-emul $(BUILD_DIR)/test-amx $(BUILD_DIR)/test-amx-emul $(BUILD_DIR)/test-bf16 $(BUILD_DIR)/test-bf16-emul $(BUILD_DIR)/test-q8 $(BUILD_DIR)/test-q8-emul $(BUILD_DIR)/test-q8-engine $(BUILD_DIR)/test-q8-engine-emul $(BUILD_DIR)/runq-amx-emul $(BUILD_DIR)/test-bf16-engine $(BUILD_DIR)/test-bf16-engine-emul $(BUILD_DIR)/run-amx-emul $(BUILD_DIR)/gemm-bench $(BUILD_DIR)/gemm-bench-emul $(BUILD_DIR)/amx-bench-emul $(BUILD_DIR)/attention-bench $(BUILD_DIR)/test-manifest $(BUILD_DIR)/test-shards $(BUILD_DIR)/numa_probe $(BUILD_DIR)/test-regions $(BUILD_DIR)/test-workers $(BUILD_DIR)/test-sizing $(BUILD_DIR)/test-prefill-fp32 $(BUILD_DIR)/test-prefill-int8 $(BUILD_DIR)/probe-fp32 $(BUILD_DIR)/probe-int8 $(BUILD_DIR)/probe-fp32-amx-emul $(BUILD_DIR)/probe-int8-amx-emul $(BUILD_DIR)/probe-fp32-avx512-emul $(BUILD_DIR)/probe-int8-avx512-emul $(BUILD_DIR)/xengine70-fp32 $(BUILD_DIR)/xengine70-q8
BENCH_BINS := $(BUILD_DIR)/amx-bench $(BUILD_DIR)/gemm-bench $(BUILD_DIR)/gemm-bench-emul $(BUILD_DIR)/amx-bench-emul $(BUILD_DIR)/attention-bench $(BUILD_DIR)/stream-bench $(BUILD_DIR)/reduce-bench
# The SYNTHETIC_KV tests of tests/integration/test_tp.py need the engine and the AMX-emulated probe built with the knob; the rest of
# the suite runs on the normal build.
SYNTHETIC_KV_DIR := $(BUILD_DIR)/synthetic-kv
SYNTHETIC_KV_TESTS := TensorParallelTests.test_synthetic_kv_tracks_active_prefix_across_tiers TensorParallelTests.test_synthetic_kv_keeps_the_bf16_kv_copy_consistent
$(SYNTHETIC_KV_DIR)/runq: src/model/format_q8.c src/model/engine.c $(COMMON) $(APP) $(HEADERS) $(BUILD_DIR)/config
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -DLLAMA_ENABLE_SYNTHETIC_KV -DBUILD_MODE='"$(MODE)"' -DBUILD_FLAGS='"synthetic kv"' $(CFLAGS) src/model/format_q8.c src/model/engine.c $(COMMON) $(APP) $(LDFLAGS) $(LDLIBS) -o $@
$(SYNTHETIC_KV_DIR)/probe-int8-amx-emul: tests/support/probe.c src/model/format_q8.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -DLLAMA_ENABLE_SYNTHETIC_KV -DGEMM_EMULATE_AMX $(CFLAGS) tests/support/probe.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
SYNTHETIC_KV_BINS := $(SYNTHETIC_KV_DIR)/runq $(SYNTHETIC_KV_DIR)/probe-int8-amx-emul

test-bins: all $(TEST_BINS)
bench: $(BENCH_BINS)

# Tiers. test-quick: the lanes below run in parallel under `make -jN test-quick` (about a minute at -j4 on a laptop), with
# smaller worker-team sets and the lighter Python methods. test: every unit and suite. test-hw: test plus the Q8 shape of
# the 8B model on the native kernels, for hosts with AVX-512 and AMX. test-reference: comparison with Hugging Face.
# QUICK_LIMIT bounds the wall time in seconds of every command of a quick lane. It is a guard against hangs, sized from
# the slowest command measured with about 2x headroom: 779 s on a cluster node in release, 3788 s on a laptop under tsan.
QUICK_LIMIT ?= $(if $(filter sanitize tsan,$(MODE)),14400,1800)
QUICK_LANES := quick-q8-emul quick-tp quick-runtime quick-tools quick-kernels quick-numa quick-workers quick-units quick-suites
.PHONY: test-quick test-hw bench test-bins $(QUICK_LANES)
test-quick: $(QUICK_LANES)
quick-q8-emul: $(BUILD_DIR)/test-q8-emul
	@echo '== $@'
	LLAMA_TEST_TEAMS=3 python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-q8-emul
quick-tp: all $(BUILD_DIR)/probe-fp32 $(BUILD_DIR)/probe-int8 $(BUILD_DIR)/probe-fp32-amx-emul $(BUILD_DIR)/probe-int8-amx-emul $(BUILD_DIR)/probe-fp32-avx512-emul $(BUILD_DIR)/probe-int8-avx512-emul $(BUILD_DIR)/run-amx-emul $(BUILD_DIR)/runq-amx-emul
	@echo '== $@'
	LLAMA_TEST_QUICK=1 python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/integration/test_tp.py $(BUILD_DIR)
quick-runtime: all $(BUILD_DIR)/probe-fp32 $(BUILD_DIR)/probe-int8 $(BUILD_DIR)/test-fp32 $(BUILD_DIR)/test-int8 $(BUILD_DIR)/test-manifest $(BUILD_DIR)/run-amx-emul $(BUILD_DIR)/runq-amx-emul $(BUILD_DIR)/test-prefill-fp32 $(BUILD_DIR)/test-prefill-int8 $(BUILD_DIR)/test-bf16-engine $(BUILD_DIR)/test-bf16-engine-emul $(BUILD_DIR)/test-q8-engine $(BUILD_DIR)/test-q8-engine-emul
	@echo '== $@'
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/integration/test_runtime.py $(BUILD_DIR)
quick-tools: all $(BUILD_DIR)/probe-fp32 $(BUILD_DIR)/probe-int8 $(BUILD_DIR)/probe-fp32-amx-emul $(BUILD_DIR)/probe-int8-amx-emul $(BUILD_DIR)/probe-fp32-avx512-emul $(BUILD_DIR)/probe-int8-avx512-emul $(BUILD_DIR)/gemm-bench $(BUILD_DIR)/gemm-bench-emul $(BUILD_DIR)/amx-bench-emul
	@echo '== $@'
	BUILD_DIR=$(BUILD_DIR) python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_tools.py
quick-kernels: $(BUILD_DIR)/test-kernels $(BUILD_DIR)/test-kernels-emul $(BUILD_DIR)/test-q8
	@echo '== $@'
	LLAMA_TEST_TEAMS=3 python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-kernels-emul
	LLAMA_TEST_TEAMS=3 python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-kernels
	LLAMA_TEST_TEAMS=3 python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-q8
quick-numa: $(BUILD_DIR)/test-regions $(BUILD_DIR)/test-workers $(BUILD_DIR)/numa_probe
	@echo '== $@'
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/integration/test_numa.py $(BUILD_DIR)
quick-workers: $(BUILD_DIR)/test-workers
	@echo '== $@'
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-workers
quick-units: $(BUILD_DIR)/test-gemm $(BUILD_DIR)/test-gemm-emul $(BUILD_DIR)/test-amx $(BUILD_DIR)/test-amx-emul $(BUILD_DIR)/test-bf16 $(BUILD_DIR)/test-bf16-emul $(BUILD_DIR)/test-manifest $(BUILD_DIR)/test-shards $(BUILD_DIR)/test-regions $(BUILD_DIR)/test-sizing $(BUILD_DIR)/attention-bench
	@echo '== $@'
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-gemm
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-gemm-emul
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-amx
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-amx-emul
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-bf16
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-bf16-emul
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-manifest
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-shards
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-regions
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/test-sizing
	python3 tests/support/time_limit.py $(QUICK_LIMIT) $(BUILD_DIR)/attention-bench --mode prefill --shape 8/2/64 --prompt 200 --m 32 --reps 2 --portable > /dev/null
quick-suites: $(BUILD_DIR)/xengine70-fp32 $(BUILD_DIR)/xengine70-q8
	@echo '== $@'
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_xengine.py
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_hbm_ddr.py
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_hybrid_limits.py
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_hybrid_campaign.py
	python3 tests/support/time_limit.py $(QUICK_LIMIT) python3 tests/tools/test_xengine70.py $(BUILD_DIR)

test: test-bins $(SYNTHETIC_KV_BINS)
	$(BUILD_DIR)/test-kernels
	$(BUILD_DIR)/test-kernels-emul
	$(BUILD_DIR)/test-gemm
	$(BUILD_DIR)/test-gemm-emul
	$(BUILD_DIR)/test-amx
	$(BUILD_DIR)/test-amx-emul
	$(BUILD_DIR)/test-bf16
	$(BUILD_DIR)/test-bf16-emul
	$(BUILD_DIR)/test-q8
	$(BUILD_DIR)/test-q8-emul
	$(BUILD_DIR)/test-manifest
	$(BUILD_DIR)/test-shards
	$(BUILD_DIR)/test-regions
	$(BUILD_DIR)/test-workers
	$(BUILD_DIR)/test-sizing
	$(BUILD_DIR)/attention-bench --mode prefill --shape 8/2/64 --prompt 200 --m 32 --reps 2 --portable > /dev/null
	python3 tests/integration/test_runtime.py $(BUILD_DIR)
	python3 tests/integration/test_numa.py $(BUILD_DIR)
	LLAMA_TEST_QUICK= python3 tests/integration/test_tp.py $(BUILD_DIR)
	LLAMA_TEST_QUICK= python3 tests/integration/test_tp.py $(SYNTHETIC_KV_DIR) $(SYNTHETIC_KV_TESTS)
	BUILD_DIR=$(BUILD_DIR) python3 tests/tools/test_tools.py
	python3 tests/tools/test_xengine.py
	python3 tests/tools/test_hbm_ddr.py
	python3 tests/tools/test_hybrid_limits.py
	python3 tests/tools/test_hybrid_campaign.py
	python3 tests/tools/test_xengine70.py $(BUILD_DIR)
# The full tier, with test-q8 on the real 8B W1 shape (LLAMA_TEST_LARGE=1) so the native kernels see it.
test-hw: test
	LLAMA_TEST_LARGE=1 $(BUILD_DIR)/test-q8
clean:
	rm -rf build

$(BUILD_DIR)/probe-fp32: tests/support/probe.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/support/probe.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/probe-int8: tests/support/probe.c src/model/format_q8.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/support/probe.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
.PHONY: test-reference
# The probes with the AMX tile instructions on the software model: the two-socket packed rungs (D1) on any host.
$(BUILD_DIR)/probe-fp32-amx-emul: tests/support/probe.c src/model/format_fp32.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/support/probe.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/probe-int8-amx-emul: tests/support/probe.c src/model/format_q8.c src/model/engine.c src/kernels/amx_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DGEMM_EMULATE_AMX $(CFLAGS) tests/support/probe.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
# The probes with the AVX-512 kernels (src/kernels/kernels_simd.c, gemv.c, attention.c) on the scalar intrinsic model, so
# LLAMA_KERNELS=avx512 LLAMA_ATTN=tiled runs inside the engine on any host (real rounding and speed need AVX-512).
$(BUILD_DIR)/probe-fp32-avx512-emul: tests/support/probe.c src/model/format_fp32.c src/model/engine.c src/kernels/avx512_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DKERNELS_EMULATE_AVX512 -ffp-contract=off $(CFLAGS) tests/support/probe.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/probe-int8-avx512-emul: tests/support/probe.c src/model/format_q8.c src/model/engine.c src/kernels/avx512_emul.h $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) -DKERNELS_EMULATE_AVX512 -ffp-contract=off $(CFLAGS) tests/support/probe.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@

test-reference: all $(BUILD_DIR)/probe-fp32 $(BUILD_DIR)/probe-int8
	$(if $(PYTHON),$(PYTHON),python3) tests/reference/test_reference.py $(BUILD_DIR)

# The native 70B drivers of the cross-engine comparison (tools/xengine70, scripts/xengine70.sbatch): one request per workload through the
# public engine API, FP32 and Q8.
$(BUILD_DIR)/xengine70-fp32: tools/xengine70/native_c.c tools/xengine70/bench.h src/model/format_fp32.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tools/xengine70/native_c.c src/model/format_fp32.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/xengine70-q8: tools/xengine70/native_c.c tools/xengine70/bench.h src/model/format_q8.c src/model/engine.c $(COMMON) $(HEADERS) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) tools/xengine70/native_c.c src/model/format_q8.c src/model/engine.c $(COMMON) $(LDFLAGS) $(LDLIBS) -o $@
