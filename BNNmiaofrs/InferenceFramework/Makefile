# InferenceFramework — 纯 CPU BNN 推理内核（C11 + 可选汇编）
#
# 目标：
#   make            构建静态库 + 测试 + 基准
#   make test       运行全部测试
#   make bench      运行基准
#   make ARCH32=1   以 i686（-m32）构建，验证 x86 32 位路径
#   make ARM=1      交叉编译（需 aarch64-linux-gnu-gcc）
#   make clean

CC ?= cc
AR ?= ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC -fvisibility=default
CPPFLAGS += -Iinclude -Isrc
LDLIBS += -lm

ifeq ($(ARCH32),1)
CFLAGS += -m32
LDLIBS +=
endif

ifeq ($(ARM),1)
CC := aarch64-linux-gnu-gcc
endif

BUILD := build
SRC := $(wildcard src/*.c)
OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(SRC))
LIB := $(BUILD)/libbnn_infer.a

TESTS := $(BUILD)/test_kernel $(BUILD)/test_layers $(BUILD)/test_model $(BUILD)/test_ternary
BENCH := $(BUILD)/bench_kernel
BENCH_MEMBW := $(BUILD)/bench_membw
BENCH_POOL := $(BUILD)/bench_pool

# BitNet LLM 模块（InferenceFramework/llm）：独立静态库，避免与 CNN 图执行器耦联
LLM_SRC := $(wildcard llm/src/*.c)
LLM_OBJ := $(patsubst llm/src/%.c,$(BUILD)/llm_%.o,$(LLM_SRC))
LLM_LIB := $(BUILD)/libbnn_llm.a
LLM_TEST := $(BUILD)/test_llm

.PHONY: all test bench clean info

all: $(LIB) $(LLM_LIB) $(TESTS) $(BENCH) $(BENCH_MEMBW) $(BENCH_POOL) $(LLM_TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJ)
	$(AR) rcs $@ $^

$(BUILD)/test_%: tests/test_%.c $(LIB) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@ $(LIB) $(LDLIBS)

$(BUILD)/bench_kernel: bench/bench.c $(LIB) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@ $(LIB) $(LDLIBS)

$(BENCH_MEMBW): bench/bench_membw.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@ $(LDLIBS) -lpthread

$(BENCH_POOL): bench/bench_pool.c $(LLM_LIB) | $(BUILD)
	$(CC) $(CPPFLAGS) -Illm/include -Illm/src $(CFLAGS) $< -o $@ $(LLM_LIB) $(LDLIBS) -lpthread

$(BUILD)/llm_%.o: llm/src/%.c | $(BUILD)
	$(CC) $(CPPFLAGS) -Illm/include -Illm/src $(CFLAGS) -c $< -o $@

$(LLM_LIB): $(LLM_OBJ)
	$(AR) rcs $@ $^

$(LLM_TEST): llm/tests/test_llm.c $(LLM_LIB) | $(BUILD)
	$(CC) $(CPPFLAGS) -Illm/include -Illm/src $(CFLAGS) $< -o $@ $(LLM_LIB) $(LDLIBS) -lpthread

test: $(TESTS) $(LLM_TEST)
	@for t in $(TESTS) $(LLM_TEST); do echo "== $$t"; ./$$t || exit 1; done
	@echo "全部测试通过"

bench: $(BENCH) $(BENCH_MEMBW)
	./$(BENCH)

info: $(LIB)
	@$(CC) --version | head -1
	@echo "sources: $(SRC)"

clean:
	rm -rf $(BUILD)
