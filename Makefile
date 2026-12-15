# Phase 1 to Phase 4: scaffold, oracle, exact baseline, packer, ADC search,
# out-of-core backends, AVX2 kernels, query threads and the three-way runner.
#
# Strict flags are part of the contract, not a preference:
#   -std=c++20 -O3 -Wall -Wextra -Werror -mavx2 -fno-exceptions -fno-rtti
# Phase 4 adds -pthread (the query worker pool); it does not relax any flag.
#
# `make` builds ./build/{baseline_scan,index_pack,index_train,ivfpq_search,ivfpq_compare,ivfpq_topk};
# `make check` runs the Phase 2 acceptance (which includes the Phase 1 baseline),
# `make check1` runs the Phase 1 acceptance alone,
# `make check3` runs the Phase 3 out-of-core acceptance (BIG_GEN=1 adds the
# 1M tier),
# `make check4` runs the Phase 4 SIMD/threads/runner acceptance,
# `make checktrain` runs the trainer's acceptance (BIG_TRAIN=1 requires its
# 1M corpus tier, BIG_TRAIN=0 skips it; it is on when data/phase3 exists),
# `make checkconvert` runs the converter acceptance (numpy tables -> train
# bundle and back),
# `make checkreal` runs the real-corpus acceptance when data/real is prepared
# (VIBE embeddings; see the README),
# `make checktopk` runs the ivfpq_topk acceptance (the 100-row distance table
# and its identity with the production top 64; also part of `make check`).

CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -g -Wall -Wextra -Werror -mavx2 -fno-exceptions -fno-rtti -fno-omit-frame-pointer -pthread
# _POSIX_C_SOURCE makes pread/mmap/pwrite visible under -std=c++20 (strict ANSI
# hides them in <unistd.h>); _FILE_OFFSET_BITS keeps off_t 64-bit on 32-bit
# targets. Both are no-ops beyond that on glibc.
CPPFLAGS ?= -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -Iinclude -MMD -MP
LDFLAGS  ?=
LDLIBS   ?=

BUILD      := build
TOOLS      := baseline_scan index_pack index_train ivfpq_search ivfpq_compare ivfpq_topk
TOOL_BINS  := $(addprefix $(BUILD)/,$(TOOLS))
SRCS       := $(wildcard src/*.cpp)
OBJS       := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(SRCS))
TOOL_OBJS  := $(patsubst tools/%.cpp,$(BUILD)/obj/tools/%.o,$(wildcard tools/*.cpp))
DEPS       := $(OBJS:.o=.d) $(TOOL_OBJS:.o=.d)

# Generator defaults (override on the command line, e.g. GEN_DIM=768 GEN_M=32).
DATA_DIR      ?= data/phase1
GEN_VECTORS   ?= 100000
GEN_DIM       ?= 128
GEN_QUERIES   ?= 200
GEN_NLIST     ?= 256
GEN_M         ?= 16
GEN_KPQ       ?= 256
GEN_ARGS      := --out $(DATA_DIR) --vectors $(GEN_VECTORS) --dim $(GEN_DIM) \
                  --queries $(GEN_QUERIES) --nlist $(GEN_NLIST) --m $(GEN_M) --kpq $(GEN_KPQ)

.PHONY: all clean check check1 check2 check3 check4 checktrain checkconvert checkreal checktopk data pack baseline search

all: $(TOOL_BINS)

$(BUILD)/baseline_scan: $(BUILD)/obj/tools/baseline_scan.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/index_pack: $(BUILD)/obj/tools/index_pack.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/index_train: $(BUILD)/obj/tools/index_train.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ivfpq_search: $(BUILD)/obj/tools/ivfpq_search.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ivfpq_compare: $(BUILD)/obj/tools/ivfpq_compare.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ivfpq_topk: $(BUILD)/obj/tools/ivfpq_topk.o $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/obj/%.o: src/%.cpp | $(BUILD)/obj
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/tools/%.o: tools/%.cpp | $(BUILD)/obj/tools
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD) $(BUILD)/obj $(BUILD)/obj/tools:
	mkdir -p $@

data: all
	python3 scripts/gen_data.py $(GEN_ARGS) --force

pack: all
	./$(BUILD)/index_pack --train $(DATA_DIR)/train.ivfpq --out $(DATA_DIR)/index.ivfpq

baseline: all
	./$(BUILD)/baseline_scan --vectors $(DATA_DIR)/vectors.vset \
	  --queries $(DATA_DIR)/queries.vset --gt $(DATA_DIR)/groundtruth.igt \
	  --train $(DATA_DIR)/train.ivfpq --k 10 --ram-budget-mb 256

search: all
	./$(BUILD)/ivfpq_search --index $(DATA_DIR)/index.ivfpq \
	  --queries $(DATA_DIR)/queries.vset --gt $(DATA_DIR)/groundtruth.igt \
	  --nprobe 8 --k 10 --ram-budget-mb 256

check: check2 checktopk

check1:
	bash scripts/phase1_check.sh

check2:
	bash scripts/phase2_check.sh

check3:
	bash scripts/phase3_check.sh

check4:
	bash scripts/phase4_check.sh

checktrain:
	bash scripts/train_check.sh

checkconvert:
	bash scripts/convert_check.sh

checkreal:
	bash scripts/real_check.sh

checktopk:
	bash scripts/topk_check.sh

clean:
	rm -rf $(BUILD)

-include $(DEPS)
