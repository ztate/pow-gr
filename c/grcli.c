/* SPDX-License-Identifier: MIT */
/* grcli -- command-line driver for gr.c.
 *
 *   grcli enc   <in.bin> <out.gr>  key=value ...   encode one channel; prints "bytes nfr"
 *   grcli dec   <in.bin> <in.gr>   key=value ...   decode with refs from in.bin; prints "ok"/"mismatch"
 *   grcli bench <in.bin> <reps>    key=value ...   time the coding pass and the decoder, ns per sample
 *   grcli trace <in.bin> <every>   key=value ...   encode; print the bits written after every <every> samples
 *
 * in.bin: int64 n, int64 R, then n int64 samples, then n*R doubles (reference first differences).
 * Parameters (floats may be given in hex, e.g. 0x1.ffcp-1): p h ncyc lam delta q mu frame key prior
 * reset adapt kavg xcyc nbits T w0a w0b rl lam0 lgrow.
 */
#define _POSIX_C_SOURCE 199309L
#include "gr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: grcli enc|dec|bench|trace in.bin out|reps|every key=value...\n"); return 2; }
    gr_cfg c = {16, 1, 4, 0.9995, 10.0, 32, 0.032, 1 << 30, 0, 1, 32, 1, 0, 0, 0.99, 0.05};
    int nbits = 16, T = 256, rl = 0;
    double w0[2] = {2.0, -1.0};
    for (int i = 4; i < argc; i++) {
        char *eq = strchr(argv[i], '='); if (!eq) continue;
        *eq = 0; const char *k = argv[i]; double val = strtod(eq + 1, NULL);
        if (!strcmp(k, "p")) c.p = (int)val; else if (!strcmp(k, "h")) c.h = (int)val;
        else if (!strcmp(k, "ncyc")) c.ncyc = (int)val; else if (!strcmp(k, "lam")) c.lam = val;
        else if (!strcmp(k, "delta")) c.delta = val; else if (!strcmp(k, "q")) c.q = (int)val;
        else if (!strcmp(k, "mu")) c.mu = val; else if (!strcmp(k, "frame")) c.frame = (int64_t)val;
        else if (!strcmp(k, "key")) c.key = (int)val; else if (!strcmp(k, "prior")) c.prior = (int)val;
        else if (!strcmp(k, "reset")) c.reset = (int)val; else if (!strcmp(k, "adapt")) c.adapt = (int)val;
        else if (!strcmp(k, "kavg")) c.kavg = (int)val; else if (!strcmp(k, "xcyc")) c.xcyc = (int)val;
        else if (!strcmp(k, "nbits")) nbits = (int)val; else if (!strcmp(k, "T")) T = (int)val;
        else if (!strcmp(k, "w0a")) w0[0] = val; else if (!strcmp(k, "w0b")) w0[1] = val;
        else if (!strcmp(k, "rl")) rl = (int)val;
        else if (!strcmp(k, "lam0")) c.lam0 = val; else if (!strcmp(k, "lgrow")) c.lgrow = val;
        else { fprintf(stderr, "unknown parameter %s\n", k); return 2; }
    }
    FILE *f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 1; }
    int64_t n, R;
    if (fread(&n, 8, 1, f) != 1 || fread(&R, 8, 1, f) != 1) return 1;
    int64_t *x = malloc(n * 8); double *ref = R > 0 ? malloc(n * R * 8) : NULL;
    if (fread(x, 8, n, f) != (size_t)n) return 1;
    if (R > 0 && fread(ref, 8, n * R, f) != (size_t)(n * R)) return 1;
    fclose(f);
    int Rr = rl > 0 ? (int)R : 0;
    size_t cap = (size_t)n * 8 + 64;
    uint8_t *buf = malloc(cap);
    int64_t nfr = 0;

    if (!strcmp(argv[1], "enc")) {
        size_t nb = gr_encode(&c, T, w0, 2, nbits, x, n, Rr ? ref : NULL, Rr, rl, buf, cap, &nfr);
        FILE *o = fopen(argv[3], "wb"); fwrite(buf, 1, nb, o); fclose(o);
        printf("%zu %lld\n", nb, (long long)nfr);
    } else if (!strcmp(argv[1], "dec")) {
        FILE *g = fopen(argv[3], "rb"); fseek(g, 0, SEEK_END); long len = ftell(g); fseek(g, 0, SEEK_SET);
        uint8_t *in = malloc(len); if (fread(in, 1, len, g) != (size_t)len) return 1; fclose(g);
        int64_t *y = malloc(n * 8);
        gr_decode(&c, T, w0, 2, nbits, in, len, n, Rr ? ref : NULL, Rr, rl, y);
        printf("%s\n", memcmp(x, y, n * 8) ? "mismatch" : "ok");
    } else if (!strcmp(argv[1], "trace")) {
        int64_t every = atoll(argv[3]);
        gr_state s; gr_bits b = {buf, cap, 0, 0, 0};
        gr_init(&s, &c, T, w0, 2, nbits, Rr, rl);
        for (int64_t i = 0; i < n; i++) {
            int64_t xi = x[i];
            gr_sample(&s, &b, 0, 0, &xi, Rr ? ref + (size_t)i * Rr : NULL);
            if ((i + 1) % every == 0 || i + 1 == n) printf("%lld %lld\n", (long long)(i + 1), (long long)(8 * b.pos + b.nacc));
        }
        gr_free(&s);
    } else if (!strcmp(argv[1], "bench")) {
        int reps = atoi(argv[3]);
        size_t nb = gr_encode(&c, T, w0, 2, nbits, x, n, Rr ? ref : NULL, Rr, rl, buf, cap, &nfr);
        /* encoder and decoder timing (both single pass) */
        double te = 1e30, td = 1e30;
        int64_t *y = malloc(n * 8);
        for (int r = 0; r < reps; r++) {
            gr_state s; gr_bits b = {buf, cap, 0, 0, 0};
            double t0 = now();
            gr_init(&s, &c, T, w0, 2, nbits, Rr, rl);
            for (int64_t i = 0; i < n; i++) {
                int64_t xi = x[i];
                gr_sample(&s, &b, 0, 0, &xi, Rr ? ref + (size_t)i * Rr : NULL);
            }
            gr_free(&s);
            double t1 = now(); if (t1 - t0 < te) te = t1 - t0;
            t0 = now();
            gr_decode(&c, T, w0, 2, nbits, buf, nb, n, Rr ? ref : NULL, Rr, rl, y);
            t1 = now(); if (t1 - t0 < td) td = t1 - t0;
        }
        gr_state ms; gr_init(&ms, &c, T, w0, 2, nbits, Rr, rl); size_t mem = ms.mem_bytes; gr_free(&ms);
        printf("M=%d enc_ns=%.1f dec_ns=%.1f state_bytes=%zu stream_bytes=%zu %s\n",
               c.p + c.ncyc * (2 * c.h + 1) + Rr * rl, 1e9 * te / n, 1e9 * td / n, mem, nb,
               memcmp(x, y, n * 8) ? "mismatch" : "ok");
    }
    return 0;
}
