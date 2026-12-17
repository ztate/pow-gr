/* SPDX-License-Identifier: MIT */
/* gr.h -- C implementation of the GR synchrowaveform coder (powgr/coder.py), bit-exact with the Python coder.
 *
 * One channel, sample by sample: RLS over short-term, cycle-lag and inter-channel taps on first
 * differences, NLMS on the RLS residual, adaptive Golomb-Rice with escape; frames with keyframes.
 * History is kept in ring buffers, so memory does not grow with the stream length.
 *
 * Bit-exactness with the Python coder needs IEEE double arithmetic in the same order: compile with
 * -ffp-contract=off (no fused multiply-add) and without -ffast-math.
 */
#ifndef GR_H
#define GR_H
#include <stddef.h>
#include <stdint.h>

#define GR_QMAX 24
#define GR_K0_OFFSET 1   /* keyframe Rice start: k0 = max(floor(log2 u1) - GR_K0_OFFSET, GR_K0_MIN) from the raw first difference */
#define GR_K0_MIN 3

typedef struct {
    int p, h, ncyc;      /* short-term taps; half-width of cycle tap groups; cycle lags */
    double lam, delta;   /* RLS forgetting factor; P init = I/delta */
    int q;               /* NLMS taps (0 = off) */
    double mu;           /* NLMS step */
    int64_t frame;       /* samples per frame */
    int key;             /* keyframe interval in frames (0 = first frame only) */
    int prior;           /* 0 cold, 1 sinusoid, 2 sinusoid then cycle, 3 full w0 */
    int reset;           /* Rice statistics halving period */
    int adapt;           /* 0 = frozen predictor */
    int kavg;            /* >0: extra tap group fed by the average over kavg cycles */
    int xcyc;            /* cycle taps on levels instead of differences */
    double lam0, lgrow;  /* growing forgetting factor: after each keyframe the RLS memory starts at
                            1/(1-lam0) samples and grows by lgrow per sample up to lam's (lam0 = 0: fixed lam) */
} gr_cfg;

typedef struct {
    uint8_t *buf; size_t cap;    /* stream buffer */
    int64_t acc; int nacc;       /* bit accumulator (MSB first) */
    size_t pos;
} gr_bits;

typedef struct {
    gr_cfg c;
    int T, M, R, rl, nbits;
    int64_t xmin, xmax;
    const double *w0; int nw0;   /* prior weights: [2cos(w), -1] or a full vector (prior 3) */
    /* running state */
    int64_t n, s0, nfr, A, Nc;
    int kidx;
    /* ring buffers, each of size mask+1 */
    int64_t mask_x, mask_d, mask_r1, mask_rf;
    size_t mem_bytes;
    int64_t *xr; double *dr, *r1r, *refr;   /* refr: R values per slot */
    /* predictor */
    double *w, *P, *u, *Pu, *v, *rh;
    void *mem;
} gr_state;

/* Allocate/initialise a state. R = number of reference channels, rl = inter-channel lags (0 = none). */
int  gr_init(gr_state *s, const gr_cfg *c, int T, const double *w0, int nw0, int nbits, int R, int rl);
void gr_free(gr_state *s);

/* Code one sample. decode=0: *x is the input sample; decode=1: *x receives the decoded sample.
 * refd: first differences of the R reference channels at this instant (NULL if R == 0).
 * dry=1: prediction only (no bits written or read).
 * Returns the residual e. */
int64_t gr_sample(gr_state *s, gr_bits *b, int decode, int dry, int64_t *x, const double *refd);

/* Whole-channel helpers matching powgr.coder.encode_channel / decode_channel.
 * x: n samples; refd: n x R (row-major) first differences of the references (or NULL).
 * Encoder: single pass, sample by sample. Returns stream bytes; *nfr = frames. */
size_t gr_encode(const gr_cfg *c, int T, const double *w0, int nw0, int nbits, const int64_t *x, int64_t n,
                 const double *refd, int R, int rl, uint8_t *out, size_t cap, int64_t *nfr);
void   gr_decode(const gr_cfg *c, int T, const double *w0, int nw0, int nbits, const uint8_t *in, size_t len,
                 int64_t n, const double *refd, int R, int rl, int64_t *x);
#endif
