CC       ?= cc
CFLAGS   ?= -O3 -fno-math-errno -ffp-contract=fast -std=c11 -Wall -Wextra -Werror=implicit-function-declaration -D_POSIX_C_SOURCE=200809L
CPPFLAGS ?=
LDFLAGS  ?=
LDLIBS   ?= -lm

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS ?= -mavx2 -mfma
else ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS ?= -march=armv8-a+simd
else
  ARCH_FLAGS ?=
endif

SRCS := gtts.c
OBJS := $(SRCS:%.c=build/%.o)
BIN  := gtts

.PHONY: all clean asan

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(OBJS) $(LDFLAGS) $(LDLIBS) -o $@

build/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

asan: CFLAGS = -O1 -g -std=c11 -Wall -Wextra -Werror=implicit-function-declaration -D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined -fno-omit-frame-pointer
asan: LDFLAGS += -fsanitize=address,undefined
asan: ARCH_FLAGS =
asan: clean $(BIN)

clean:
	rm -rf build $(BIN)
