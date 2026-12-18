/* SPDX-License-Identifier: MIT */
/* gr.c -- see gr.h. Mirrors powgr/coder.py _kernel operation by operation. */
#include "gr.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- bit I/O (MSB first) */
static void put(gr_bits *b, int64_t val, int nb) {
    int64_t acc = (b->acc << nb) | (val & (((int64_t)1 << nb) - 1));
    int nacc = b->nacc + nb;
    while (nacc >= 8) {
        nacc -= 8;
        if (b->pos < b->cap) b->buf[b->pos] = (uint8_t)((acc >> nacc) & 0xFF);
        b->pos++;
    }
    b->acc = acc & (((int64_t)1 << nacc) - 1);
    b->nacc = nacc;
}

static int64_t get(gr_bits *b, int nb) {
    int64_t acc = b->acc; int nacc = b->nacc;
    while (nacc < nb) {
        int64_t byte = b->pos < b->cap ? b->buf[b->pos] : 0;
        acc = (acc << 8) | byte;
        nacc += 8;
        b->pos++;
    }
    int64_t v = (acc >> (nacc - nb)) & (((int64_t)1 << nb) - 1);
    nacc -= nb;
    b->acc = acc & (((int64_t)1 << nacc) - 1);
    b->nacc = nacc;
    return v;
}

/* ---------------------------------------------------------------- state */
static int64_t ring(int64_t lag) {             /* mask of the smallest power-of-two ring holding lag+1 */
    int64_t sz = 1;
    while (sz < lag + 1) sz <<= 1;
    return sz - 1;
}

int gr_init(gr_state *s, const gr_cfg *c, int T, const double *w0, int nw0, int nbits, int R, int rl) {
    memset(s, 0, sizeof *s);
    s->c = *c; s->T = T; s->w0 = w0; s->nw0 = nw0; s->nbits = nbits;
    /* keep the short-term taps d[n-1..n-p] clear of the cycle-lag taps (offsets from -h): with p >= T - h,
       d[n-T] would be both, and the duplicated regressor makes RLS unstable on long records */
    if ((c->ncyc > 0 || c->kavg > 0) && s->c.p > T - c->h - 1) s->c.p = T - c->h - 1 > 0 ? T - c->h - 1 : 0;
    c = &s->c;
    s->R = rl > 0 ? R : 0; s->rl = rl > 0 ? rl : 0;
    s->xmin = -((int64_t)1 << (nbits - 1)); s->xmax = ((int64_t)1 << (nbits - 1)) - 1;
    int g = 2 * c->h + 1;
    s->M = c->p + c->ncyc * g + (c->kavg > 0 ? g : 0) + s->R * s->rl;
    /* each history is a ring sized (power of two) to its own look-back */
    int64_t cyc = (int64_t)(c->ncyc > c->kavg ? c->ncyc : c->kavg) * T + c->h + 1;
    int64_t lag_d = c->p + 1 > cyc ? c->p + 1 : cyc;          /* d: short-term and cycle taps */
    int64_t lag_x = c->xcyc ? cyc : 1;                         /* x: x[n-1]; cycle levels if xcyc */
    int64_t lag_r1 = c->q + 1;                                 /* stage-1 residual: NLMS taps */
    int64_t lag_rf = s->rl + 1;                                /* reference differences */
    s->mask_d = ring(lag_d); s->mask_x = ring(lag_x); s->mask_r1 = ring(lag_r1); s->mask_rf = ring(lag_rf);
    int M = s->M, q = c->q > 0 ? c->q : 1, Rr = s->R > 0 ? s->R : 1;
    size_t bytes = (s->mask_x + 1) * sizeof(int64_t) + (s->mask_d + 1 + s->mask_r1 + 1) * sizeof(double)
                 + (s->mask_rf + 1) * Rr * sizeof(double)
                 + ((size_t)M * 3 + (size_t)M * M + 2 * (size_t)q) * sizeof(double);
    s->mem = calloc(1, bytes);
    if (!s->mem) return -1;
    s->mem_bytes = bytes;
    char *p = (char *)s->mem;
    s->xr = (int64_t *)p; p += (s->mask_x + 1) * sizeof(int64_t);
    s->dr = (double *)p; p += (s->mask_d + 1) * sizeof(double);
    s->r1r = (double *)p; p += (s->mask_r1 + 1) * sizeof(double);
    s->refr = (double *)p; p += (s->mask_rf + 1) * Rr * sizeof(double);
    s->w = (double *)p; p += M * sizeof(double);
    s->u = (double *)p; p += M * sizeof(double);
    s->Pu = (double *)p; p += M * sizeof(double);
    s->P = (double *)p; p += (size_t)M * M * sizeof(double);
    s->v = (double *)p; p += q * sizeof(double);
    s->rh = (double *)p;
    return 0;
}

void gr_free(gr_state *s) { free(s->mem); s->mem = NULL; }

#define XR(m) s->xr[(m) & s->mask_x]
#define DR(m) s->dr[(m) & s->mask_d]
#define R1(m) s->r1r[(m) & s->mask_r1]
#define RF(m, r) s->refr[((m) & s->mask_rf) * s->R + (r)]

int64_t gr_sample(gr_state *s, gr_bits *b, int decode, int dry, int64_t *xio, const double *refd) {
    const gr_cfg *c = &s->c;
    const int M = s->M, p = c->p, h = c->h, q = c->q, T = s->T;
    const int64_t n = s->n;
    double *w = s->w, *P = s->P, *u = s->u, *Pu = s->Pu, *v = s->v, *rh = s->rh;

    /* ---- frame / keyframe handling */
    if (n % c->frame == 0) {
        int iskey = (n == 0) || (c->key > 0 && s->nfr % c->key == 0);
        s->nfr++;
        if (iskey) {
            s->s0 = n;
            for (int i = 0; i < M; i++) {
                w[i] = 0.0;
                for (int j = 0; j < M; j++) P[i * M + j] = 0.0;
                P[i * M + i] = 1.0 / c->delta;
            }
            if (c->prior == 3) { for (int i = 0; i < M; i++) w[i] = s->w0[i]; }
            else if (c->prior >= 1) { w[0] = s->w0[0]; if (p > 1) w[1] = s->w0[1]; }
            for (int i = 0; i < (q > 0 ? q : 1); i++) v[i] = 0.0;
            /* Rice statistics start after the raw first difference (warm == 1, below) */
            s->kidx++;
            s->Nc = 1; s->A = 1;
        }
    }
    const int64_t s0 = s->s0;
    /* reference values at this instant enter the history before the regression vector is built */
    for (int r = 0; r < s->R; r++) RF(n, r) = refd[r];

    /* ---- regression vector */
    for (int j = 0; j < p; j++) {
        int64_t m = n - 1 - j;
        u[j] = m >= s0 + 1 ? DR(m) : 0.0;
    }
    int idx = p;
    for (int cc = 1; cc <= c->ncyc; cc++) {
        for (int j = -h; j <= h; j++) {
            int64_t m = n - (int64_t)cc * T + j;
            if (c->xcyc)
                u[idx] = (m >= s0 && m < n && n - 1 >= s0) ? (double)(XR(m) - XR(n - 1)) : 0.0;
            else
                u[idx] = (m >= s0 + 1 && m < n) ? DR(m) : 0.0;
            idx++;
        }
    }
    if (c->kavg > 0) {
        for (int j = -h; j <= h; j++) {
            double sacc = 0.0;
            for (int cc = 1; cc <= c->kavg; cc++) {
                int64_t m = n - (int64_t)cc * T + j;
                if (m >= s0 + 1 && m < n) sacc += DR(m);
            }
            u[idx] = sacc / c->kavg;
            idx++;
        }
    }
    for (int r = 0; r < s->R; r++)
        for (int j = 0; j < s->rl; j++) {
            int64_t m = n - j;
            u[idx] = m >= s0 + 1 ? RF(m, r) : 0.0;
            idx++;
        }
    if (c->prior == 2 && c->ncyc > 0 && n - s0 == (int64_t)T + h + 1) {
        for (int i = 0; i < M; i++) w[i] = 0.0;
        w[p + h] = 1.0;
    }
    double y1 = 0.0;
    for (int i = 0; i < M; i++) y1 += w[i] * u[i];
    double y2 = 0.0;
    if (q > 0)
        for (int j = 0; j < q; j++) {
            int64_t m = n - 1 - j;
            rh[j] = m >= s0 + 1 ? R1(m) : 0.0;
            y2 += v[j] * rh[j];
        }
    int64_t xprev = n - 1 >= s0 ? XR(n - 1) : 0;
    int64_t pred = n > s0 ? xprev + (int64_t)nearbyint(y1 + y2) : 0;
    if (pred < s->xmin) pred = s->xmin;
    if (pred > s->xmax) pred = s->xmax;

    /* ---- residual + Rice */
    int k = 0;
    while ((s->Nc << (k + 1)) <= s->A) k++;
    int64_t warm = n - s0, e, uu = 0, xn;
    const int nb = s->nbits;
    if (warm == 0) {
        if (!decode) { xn = *xio; if (!dry) put(b, xn - s->xmin, nb); }
        else { xn = get(b, nb) + s->xmin; *xio = xn; }
        e = xn - pred;
        uu = 0;
    } else if (warm == 1) {
        if (!decode) {
            e = *xio - pred;
            uu = e >= 0 ? 2 * e : -2 * e - 1;
            if (!dry) put(b, uu, nb + 2);
            xn = *xio;
        } else {
            uu = get(b, nb + 2);
            e = (uu & 1) == 0 ? uu >> 1 : -((uu + 1) >> 1);
            xn = pred + e; *xio = xn;
        }
        /* Rice start from the first-difference residual, known to both sides:
         * k0 = max(floor(log2 uu) - GR_K0_OFFSET, GR_K0_MIN): bit length of (uu >> (GR_K0_OFFSET + 1)), at least GR_K0_MIN */
        int k0 = 0;
        for (int64_t t = uu >> (GR_K0_OFFSET + 1); t > 0; t >>= 1) k0++;
        if (k0 < GR_K0_MIN) k0 = GR_K0_MIN;
        s->Nc = 1; s->A = (int64_t)1 << k0;
    } else if (!decode) {
        e = *xio - pred;
        uu = e >= 0 ? 2 * e : -2 * e - 1;
        int64_t qq = uu >> k;
        if (!dry) {
            if (qq < GR_QMAX) {
                put(b, 1, (int)qq + 1);
                if (k > 0) put(b, uu & (((int64_t)1 << k) - 1), k);
            } else {
                put(b, 0, GR_QMAX);
                put(b, uu, nb + 2);
            }
        }
        xn = *xio;
    } else {
        int64_t qq = 0;
        while (qq < GR_QMAX && get(b, 1) == 0) qq++;
        if (qq < GR_QMAX) uu = (qq << k) | (k > 0 ? get(b, k) : 0);
        else uu = get(b, nb + 2);
        e = (uu & 1) == 0 ? uu >> 1 : -((uu + 1) >> 1);
        xn = pred + e; *xio = xn;
    }
    XR(n) = xn;
    if (warm >= 2) {
        s->A += uu; s->Nc += 1;
        if (s->Nc >= c->reset) { s->A = (s->A + 1) >> 1; s->Nc = s->Nc >> 1; }
    }

    /* ---- predictor updates (identical in encoder and decoder) */
    if (n > s0) {
        double dn = (double)(xn - XR(n - 1));
        DR(n) = dn;
        double e1 = dn - y1;
        R1(n) = e1;
        if (c->adapt) {
            /* Pu = P u: rows are independent, so four are summed side by side to hide the add latency;
             * each row keeps its own left-to-right order, so the result is bit-identical */
            int i = 0;
            for (; i + 4 <= M; i += 4) {
                const double *P0 = P + (size_t)i * M, *P1 = P0 + M, *P2 = P1 + M, *P3 = P2 + M;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int j = 0; j < M; j++) {
                    double uj = u[j];
                    s0 += P0[j] * uj; s1 += P1[j] * uj; s2 += P2[j] * uj; s3 += P3[j] * uj;
                }
                Pu[i] = s0; Pu[i + 1] = s1; Pu[i + 2] = s2; Pu[i + 3] = s3;
            }
            for (; i < M; i++) {
                double sm = 0.0;
                const double *Pi = P + (size_t)i * M;
                for (int j = 0; j < M; j++) sm += Pi[j] * u[j];
                Pu[i] = sm;
            }
            /* growing forgetting factor: memory 1/(1-lam0) + lgrow*(n-s0) samples, capped at lam's.
             * Same operations in the same order as the Python coder (no fused multiply-add). */
            double ln = c->lam;
            if (c->lam0 > 0.0) {
                double mem = 1.0 / (1.0 - c->lam0);
                double grow = c->lgrow * (double)(n - s0);
                ln = 1.0 - 1.0 / (mem + grow);
                if (ln > c->lam) ln = c->lam;
            }
            double den = ln;
            for (i = 0; i < M; i++) den += u[i] * Pu[i];   /* same order as powgr/coder.py */
#ifndef GR_RECIP
            /* reference formulation (bit-exact with powgr/coder.py): 2 M^2 divisions per sample */
            for (int i = 0; i < M; i++) w[i] += Pu[i] / den * e1;
            for (int i = 0; i < M; i++) {
                double *Pi = P + (size_t)i * M;
                for (int j = 0; j < M; j++) Pi[j] = (Pi[j] - Pu[i] * Pu[j] / den) / ln;
            }
#elif GR_RECIP == 1
            /* textbook one-division update: P loses exact symmetry (gain_i*Pu_j != gain_j*Pu_i after
             * rounding) and the recursion diverges on long records -- kept only to document that */
            double iden = 1.0 / den, ilam = 1.0 / ln;
            for (int i = 0; i < M; i++) w[i] += Pu[i] * iden * e1;
            for (int i = 0; i < M; i++) {
                double *Pi = P + (size_t)i * M;
                double gi = Pu[i] * iden;
                for (int j = 0; j < M; j++) Pi[j] = (Pi[j] - gi * Pu[j]) * ilam;
            }
#else
            /* one division, exactly symmetric update: (Pu_i*Pu_j) is formed first, so element (i,j)
             * equals (j,i) bit for bit; only the upper triangle is computed and mirrored */
            double iden = 1.0 / den, ilam = 1.0 / ln;
            for (int i = 0; i < M; i++) w[i] += Pu[i] * iden * e1;
            for (int i = 0; i < M; i++) {
                double *Pi = P + (size_t)i * M;
                for (int j = i; j < M; j++) {
                    double v2 = (Pi[j] - (Pu[i] * Pu[j]) * iden) * ilam;
                    Pi[j] = v2;
                    P[(size_t)j * M + i] = v2;
                }
            }
#endif
        }
        if (q > 0) {
            double e2 = e1 - y2;
            double nrm = 1e-3;
            for (int j = 0; j < q; j++) nrm += rh[j] * rh[j];
            double g = c->mu * e2 / nrm;
            for (int j = 0; j < q; j++) v[j] += g * rh[j];
        }
    }
    s->n = n + 1;
    return e;
}

/* ---------------------------------------------------------------- whole-channel helpers */
size_t gr_encode(const gr_cfg *c, int T, const double *w0, int nw0, int nbits, const int64_t *x, int64_t n,
                 const double *refd, int R, int rl, uint8_t *out, size_t cap, int64_t *nfr) {
    gr_state s;
    gr_bits b = {out, cap, 0, 0, 0};
    gr_init(&s, c, T, w0, nw0, nbits, R, rl);
    for (int64_t i = 0; i < n; i++) {           /* single pass: no look-ahead */
        int64_t xi = x[i];
        gr_sample(&s, &b, 0, 0, &xi, refd ? refd + (size_t)i * R : NULL);
    }
    size_t nbytes = b.pos + (b.nacc > 0 ? 1 : 0);
    if (b.nacc > 0) put(&b, 0, 8 - b.nacc);
    *nfr = s.nfr;
    gr_free(&s);
    return nbytes;
}

void gr_decode(const gr_cfg *c, int T, const double *w0, int nw0, int nbits, const uint8_t *in, size_t len,
               int64_t n, const double *refd, int R, int rl, int64_t *x) {
    gr_state s;
    gr_bits b = {(uint8_t *)in, len, 0, 0, 0};
    gr_init(&s, c, T, w0, nw0, nbits, R, rl);
    for (int64_t i = 0; i < n; i++) {
        int64_t xi = 0;
        gr_sample(&s, &b, 1, 0, &xi, refd ? refd + (size_t)i * R : NULL);
        x[i] = xi;
    }
    gr_free(&s);
}
