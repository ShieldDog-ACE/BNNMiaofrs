# TrainingFramework — 纯 CPU BNN 训练（C11）
#
#   make            构建静态库 + 测试
#   make test       运行梯度校验与端到端训练
#   make ARCH32=1   i686 构建（-m32）
#   make ARM=1      ARM 交叉构建

CC ?= cc
AR ?= ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC
CPPFLAGS += -Iinclude -Isrc -I../InferenceFramework/include
LDLIBS += -lm

ifeq ($(ARCH32),1)
CFLAGS += -m32
endif
ifeq ($(ARM),1)
CC := aarch64-linux-gnu-gcc
endif

BUILD := build
SRC := $(wildcard src/*.c)
OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(SRC))
LIB := $(BUILD)/libbnn_train.a
TESTS := $(BUILD)/test_grad $(BUILD)/test_train

.PHONY: all test clean

all: $(LIB) $(TESTS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJ)
	$(AR) rcs $@ $^

$(BUILD)/test_%: tests/test_%.c $(LIB) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@ $(LIB) $(LDLIBS)

test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; ./$$t || exit 1; done
	@echo "训练框架测试全部通过"

clean:
	rm -rf $(BUILD)
