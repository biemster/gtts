CC ?= cc
CFLAGS_COMMON = -std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -D_POSIX_C_SOURCE=200809L
LDFLAGS_COMMON = -lm

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS ?= -mavx2 -mfma
else ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS ?= -march=armv8-a+simd
else
  ARCH_FLAGS ?=
endif

all: gtts

gtts: gtts.c
	$(CC) $(CFLAGS_COMMON) $(ARCH_FLAGS) -o $@ $< $(LDFLAGS_COMMON)

# Cross-compile static binaries via zig cc (optional: `make static-x86_64 static-aarch64`)
static-x86_64: gtts.c
	zig cc -target x86_64-linux-musl $(CFLAGS_COMMON) -mavx2 -mfma -static -o gtts-x86_64 $< $(LDFLAGS_COMMON)

static-aarch64: gtts.c
	zig cc -target aarch64-linux-musl $(CFLAGS_COMMON) -mcpu=generic+neon -static -o gtts-aarch64 $< $(LDFLAGS_COMMON)

clean:
	rm -f gtts gtts-x86_64 gtts-aarch64
