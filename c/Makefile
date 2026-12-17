# SPDX-License-Identifier: MIT
# Bit-exactness with the Python coder needs plain IEEE double arithmetic in source order:
# no fused multiply-add contraction (-ffp-contract=off) and no -ffast-math.
CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -ffp-contract=off
grcli: gr.c gr.h grcli.c
	$(CC) $(CFLAGS) -o $@ gr.c grcli.c -lm
clean:
	rm -f grcli
