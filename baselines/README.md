# Published point-on-wave coders, reimplemented for comparison

`published.py` holds the baselines that the paper compares GR with. Every coder codes each frame
independently, as its paper does, and every output is decoded and compared with the input.

| Name | Paper | What is implemented |
|---|---|---|
| `chdm-vb` | C. Chen *et al.*, "Real-Time Lossless Compression for Ultrahigh-Density Synchrophasor and Point-on-Wave Data," *IEEE Trans. Ind. Electron.*, 2022, doi:10.1109/TIE.2021.3057034 | m-th order delta (m = 0..3, chosen per frame for the fewest bits) followed by a one-cycle difference; each residual is coded as a sign bit, a 5-bit length and its valid bits |
| `slipstream` | S. Blair and J. Costello, "Slipstream: High-Performance Lossless Compression for Streaming Synchronized Waveform Monitoring Data," SGSMA 2022, doi:10.1109/SGSMA51733.2022.9805997 | a port of the authors' reference code, v1.0.0, with its default options: three delta layers, zig-zag, Simple-8b (varints for messages of at most 16 samples), quality run-length, gzip of messages over 4096 samples; all channels of a frame in one message |
| `dsl` | W. Qiu *et al.*, "Lossless Compression of Synchro-Waveform Measurements for Smart Grid Monitoring," ISGT Middle East 2023, doi:10.1109/ISGTMiddleEast56437.2023.10078713 | second-order delta, one-cycle difference, Simple-8b, LZMA |
| `mhc` | W. Qiu *et al.*, "Synchro-waveform data compression using multi-stage hybrid coding algorithm," *Measurement*, 2024, doi:10.1016/j.measurement.2024.114709 | the lossless path only (no event-driven downsampling): best of first- to third-order delta per frame, one-cycle difference, Simple-9, LZMA |
| `lzma-raw` | -- | LZMA on the raw little-endian samples of each frame |

```python
from baselines import published
bits, lossless = published.run_record(x, "mhc", frame, T, 16)   # x: int array, samples x channels
```

`frame` is the frame length in samples and `T = round(fs / f0)` the nominal cycle length in samples. The
paper uses frames of 0.1 s rounded to a multiple of 64 samples (`powgr.coder.frame_samples`).
`examples/compare.py` codes a synthetic record with GR and every baseline.

## Choices the papers leave open

CHDM-VB, DSL and MHC are reconstructed from their papers' descriptions, not from the authors' code, which
is not public. Where the description leaves something open, the choice made here is:

- **One-cycle difference.** It is taken within the frame, `z[k] = y[k] - y[k - T]` for `k >= T`; the first
  cycle of a frame is left as it is, since independent frames have no earlier samples.
- **Side information.** CHDM-VB spends 2 bits per frame on the delta order and sends the first m samples raw at
  full resolution. MHC spends 2 bits on the delta order. Nothing else is counted: no timestamps, frame
  headers or container formats, for any coder.
- **LZMA.** LZMA2 at preset 9 with the extreme flag, a 1 MiB dictionary, in raw format with no container
  header. This favours the LZMA-based coders.
- **Word packing.** Simple-8b uses the standard 16 selectors (60-bit payload) and Simple-9 its 9 selectors
  (28-bit payload), with greedy packing; the packed words, not the residuals, are passed to LZMA.
- **MHC's delta order** is chosen per frame from 1 to 3 by the Simple-9 size before LZMA; the paper
  finally fixes it at 2. MHC's modified Simple-9 (two extra selectors for 16-bit values) is replaced by
  standard Simple-9.
- **CHDM-VB's codeword** is a sign bit, a 5-bit length and the valid bits. The paper's length code is only
  described as similar to its ITSSC step 3, and must be cheaper: this format cannot exceed a
  compression ratio of 16/6 = 2.67, below the 3.19-3.33 the paper reports on field data.
- **Slipstream's counted size** is the whole message except its 16-byte UUID and 8-byte timestamp, which
  play the role of the timestamps the other coders do not count.

If you have the authors' implementations or read a description differently, please open an issue.

## Checks against the papers

- **Slipstream.** On the reference code's own test signals (its test suite's 8-channel emulator), the port's
  messages are byte-identical to the reference encoder's in all 12 cases without gzip, and within 0.3% in
  the 3 gzip'd cases.
- **DSL.** The paper's simulated signals (a 60 Hz sine with white noise, 16-bit) have an unstated
  amplitude. With a full-scale sine and the noise level read as SNR, this DSL is 2-10% above the paper's
  compression ratios, with the same trends: 1.95-2.62 against 1.9-2.6 at 0.1 s windows across sampling rates
  of 1.44-10.2 kHz.
- **MHC.** The paper's simulated event signal (eq. 10) also has an unstated amplitude. At 1,750-2,000 codes,
  this MHC gives 3.10 and 4.83 at 0.1 s against the paper's 3.17 (60 dB) and 4.74 (80 dB); at 1 s it
  exceeds the paper.
- **CHDM-VB.** The paper reports field data only. On the DSL paper's regenerated test signal, the same group's
  CHDM curve lies between this codeword with a 4-bit length field and an ideal entropy-coded length, so
  this baseline is pessimistic. Even with ideal entropy-coded lengths, CHDM-VB would be the best published
  coder on 4 of the paper's 15 datasets and lower GR's mean margin over the best published coder by only
  0.4 percentage points.

## Slipstream

The port reproduces the reference encoder exactly: messages that are not gzip'd are byte-identical, and
gzip'd messages are identical before compression. The reference code uses klauspost/compress for gzip and
the port uses zlib, so gzip'd sizes can differ slightly (by under 0.1% over the paper's datasets).
`slipstream_check/` holds a small Go harness around the reference code and a script that checks the port
against it:

```sh
(cd baselines/slipstream_check && go build -o slipstream_ref .)
python baselines/slipstream_check/verify.py baselines/slipstream_check/slipstream_ref
```

## MPEG-4 ALS

The paper compares GR with the MPEG-4 ALS reference encoder (RM23), in the mode matching each GR mode, with
joint-stereo coding on (the default) and off (`-i`), whichever codes the record smaller:

| GR mode | ALS settings (plus `-n<frame length>`) |
|---|---|
| stateful | RLS-LMS: `-z3 -r0` |
| keyframe every second | RLS-LMS with random access every second: `-z3 -r10` |
| every frame independent | LPC with the optimum-compression settings `-7` (adaptive prediction order, BGMC codes, block switching, LSB check), as `-b -g5 -l -a -o<P>` with each frame decodable on its own (`-r-1`); `P` is the largest of 10, 32, 64, ..., 512, 1023 below the frame length. Added to these are the two prediction tools that `-7` leaves off: long-term prediction (`-p`) and multi-channel correlation over all channels (`-t<channels>`, files of two or more channels; with `-i` it is off) |

**The adaptive prediction order needs the official package.** RM23 ships the order-selection algorithm
(`lpc_adapt`) only as object files, in the `lib/` folder of the official package from TU Berlin
(`mp4alsRM23.zip`, also in the Internet Archive). Copies of the source without `lib/` (for example the GitHub
mirror kojima-r/mp4alsRM23) build an encoder in which `-a` and `-7` silently fall back to a fixed order. The
Windows objects use MSVC name mangling, so they link only with the MSVC toolchain; on Linux,
`lib/linux/lpc_adapt_x86_64.o` links with g++:

```sh
g++ -O2 -DNDEBUG -DLPC_ADAPT -DWARN_BUFFERSIZEDB_OVER_24BIT -DPERMIT_SAMPLERATE_OVER_16BIT \
    -fno-strict-aliasing -std=gnu++98 -Isrc -Isrc/AlsImf -Isrc/AlsImf/Mp4 \
    src/*.cpp src/AlsImf/*.cpp src/AlsImf/Mp4/*.cpp lib/linux/lpc_adapt_x86_64.o -o mp4alsRM23
```

Built without `-DLPC_ADAPT`, the same source gives byte for byte the same streams as the Windows build at
fixed orders.

**RLS-LMS fix.** In RLS-LMS mode the reference encoder sometimes produces streams that the reference decoder
cannot decode. `als/` describes the defects and holds a patch for the encoder; decoding still uses the
unmodified reference decoder.

## Licences

The reimplementations are under the repository's MIT licence. The Slipstream port follows
github.com/synaptecltd/slipstream (Copyright (c) 2021 Synaptec Ltd) and its Simple-8b encoder,
github.com/synaptecltd/encoding (Copyright (c) 2015 Jason Wilder), both MIT; their licence texts are in
`LICENSES/`.
