CC      ?= cc
CFLAGS  ?= -O3 -Wall -Wextra -Wno-unused-function -Iinclude
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS ?= -march=native -mavx2 -mfma
else
  ARCH_FLAGS ?=
endif

SRCS := src/autoprize_gemm.c \
        src/gemm_n8.c src/gemm_n16.c src/gemm_n32.c \
        src/gemm_n64.c src/gemm_n128.c src/gemm_n256.c src/gemm_n512.c
OBJS := $(SRCS:.c=.o)

.PHONY: all bench bench-openblas clean

all: libautoprize_gemm.a

%.o: %.c include/autoprize_gemm.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

libautoprize_gemm.a: $(OBJS)
	ar rcs $@ $(OBJS)

bench/bench: bench/bench.c libautoprize_gemm.a
	$(CC) $(CFLAGS) $(ARCH_FLAGS) bench/bench.c libautoprize_gemm.a -lm -o $@

bench: bench/bench
	./bench/bench

bench-openblas: bench/bench.c libautoprize_gemm.a
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -DUSE_OPENBLAS bench/bench.c libautoprize_gemm.a -lopenblas -lm -o bench/bench_openblas
	OPENBLAS_NUM_THREADS=1 ./bench/bench_openblas

clean:
	rm -f $(OBJS) libautoprize_gemm.a bench/bench bench/bench_openblas
