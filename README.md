# POW-GR: lossless streaming compression of point-on-wave data

Reference implementation of the coder in

> J. E. Tate, "Sample-by-Sample Lossless Compression of Point-on-Wave Data by Cycle-Lag and Inter-Channel
> Adaptive Prediction," arXiv:XXXX.XXXXX, 2026.

Each channel is coded sample by sample, with no frame buffering. Recursive least squares predicts each
sample from short-term, cycle-lag and inter-channel taps; a normalized-LMS stage refines the prediction;
and the residual is coded with an adaptive Golomb–Rice code. Encoder and decoder adapt identically, so
no predictor coefficients are transmitted.

| Path | Contents |
|---|---|
| `powgr/coder.py` | the coder (NumPy + Numba): `encode` / `decode` for multichannel records in the paper's three modes, `encode_channel` / `decode_channel` for one channel |
| `powgr/reference.py` | a slow, readable pure-Python version that follows the paper's Algorithm 1 and produces the same bitstream |
| `c/` | a C99 implementation, bit-exact with `powgr/coder.py` (see `c/README.md`) |
| `tests/` | synthetic test vectors and the bit-exactness check for the C coder |
| `examples/roundtrip.py` | codes and decodes a synthetic three-phase record in every mode |
| `baselines/` | the published point-on-wave coders the paper compares with (CHDM-VB, Slipstream, DSL, MHC), reimplemented, with a check of the Slipstream port against its reference code and a fix for the MPEG-4 ALS reference encoder (see `baselines/README.md`) |
| `examples/compare.py` | codes a synthetic record with GR and every published coder, every frame independent |

## Quick start

```sh
pip install -r requirements.txt
python examples/roundtrip.py        # round trip in the stateful, keyframe and independent modes
python -m powgr.reference              # the readable reference matches the coder bit for bit
make -C c && python3 tests/check_vectors.py c/grcli   # the C coder matches the Python coder
python examples/compare.py          # GR and the published coders on the same record
```

```python
from powgr import coder
streams, bits = coder.encode(x, fs=7680.0, f0=60.0, bits=16, mode="stateful")   # x: int array, samples x channels
y = coder.decode(streams, len(x), fs=7680.0, f0=60.0, bits=16, mode="stateful")
```

`x` holds the recorder's integer ADC codes. Channels are coded in column order, each predicted also from
the up to three channels before it, so put the channels that the others explain last. Modes:

- `stateful`: state is kept across frames, for reliable transport and archives.
- `keyframe`: all state is reset about every `key_s` seconds (default 1 s), for datagram transport.
- `independent`: every frame of `frame_s` seconds decodes on its own.

`bits` returned by `encode` counts each frame of each channel as a byte-aligned segment (the padding is
counted, not written: the streams are bit-contiguous). The coder adds no header: keyframes, placed at
multiples of the keyframe interval in absolute time (any interval, if the timestamps resolve frame boundaries),
and lost frames are recognized from the transport's timestamps or sample counters. A stateful stream
stored whole needs only its byte streams.

## Limitations

The arithmetic is double precision. Encoder and decoder agree bit for bit on one platform; across
platforms, use the C coder built as shipped (`-ffp-contract=off`), which is checked on x86 and Arm. A
deployable coder would use fixed-point arithmetic. There is no error detection, and the stream has no
container format: the caller keeps the sampling rate, nominal frequency, resolution, mode and sample count.

## Changes

- **1.0.4** (2026-12-20): documentation only; the coder is unchanged. With independent frames, the paper now
  compares with MPEG-4 ALS using `-7` plus the two prediction tools that `-7` leaves off, long-term prediction
  (`-p`) and multi-channel correlation (`-t`); see `baselines/README.md`.
- **1.0.3** (2026-12-19): documentation only; the ALS build command in `baselines/README.md` keeps its line
  breaks.
- **1.0.2** (2026-12-19): documentation only; the coder is unchanged. `baselines/README.md` now gives the
  MPEG-4 ALS settings the paper compares with in each mode: with independent frames, the encoder's
  optimum-compression settings (`-7`, adaptive prediction order), and how to build RM23 with its
  adaptive-order module, which copies of the source without the official `lib/` folder lack.
- **1.0.1** (2026-12-18): when cycle-lag taps are used, the short-term taps are limited to `p <= T - h - 1`,
  so that no short-term tap coincides with a cycle-lag tap. With the default `p = 16`, `h = 1`, this changes the
  bitstream only at 17 or fewer samples per cycle (e.g., 16 samples per cycle uses 14 short-term taps); there,
  the duplicated regressor had made the RLS update unstable on long records. Two test vectors at 16 samples per
  cycle are added.
- **1.0.0** (2026-12-16): first release.

## Citation

If you use this code, please cite the paper above.

## Licence

MIT; see `LICENSE`. The Slipstream port in `baselines/` follows MIT-licensed upstream code, whose
licence texts are in `baselines/LICENSES/`.
