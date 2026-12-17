# POW-GR in C

A plain C99 implementation of the GR coder (`powgr/coder.py`, configuration H of the paper). It is bit-exact
with the Python coder in every mode: stateful, keyframe, independent frames, the small short-frame
predictor, inter-channel references, and level-domain cycle taps. `tests/check_vectors.py` checks this. History is kept in ring buffers, so memory does not grow with the
stream length: a 34-tap channel at 12.8 kHz needs about 30 kB.

| File | Contents |
|---|---|
| `gr.h`, `gr.c` | the coder: per-sample `gr_sample`, whole-channel `gr_encode` / `gr_decode` |
| `grcli.c` | command-line driver: `enc`, `dec`, `bench`, `trace` (bits written so far, every N samples) |

## Build

```sh
make                      # gcc or clang; CFLAGS keep -ffp-contract=off
```

Bit-exactness with the Python coder requires IEEE double arithmetic in source order. Keep `-ffp-contract=off`:
GCC on Arm otherwise fuses multiply-adds. Do not use `-ffast-math`.

## Covariance update: exact symmetry is required

`make` builds the Python coder's update, `P[i][j] = (P[i][j] - Pu[i]*Pu[j]/den) / lam`. It uses two divisions per
element, keeps `P` exactly symmetric, and is bit-exact with `powgr/coder.py`.
`make CFLAGS='-O3 -std=c11 -ffp-contract=off -DGR_RECIP=2'` builds a faster form. It uses one division,
forms `Pu[i]*Pu[j]` before scaling (still exactly symmetric), and updates only the upper triangle. On a
one-hour continuous six-channel XLPE record it writes the same number of bits as the Python coder in every
10-minute window (3.64-3.76 bits/sample), at half the cost, but it is not guaranteed
bit-exact with the Python coder. `-DGR_RECIP=1` is the textbook gain-vector form (`(Pu[i]/den)*Pu[j]`). It
rounds `(i,j)` and `(j,i)` differently and diverges within seconds on continuous data (17.6 bits/sample
over the same hour). It is kept only to show that.
