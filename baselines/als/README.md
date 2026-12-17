# MPEG-4 ALS reference encoder (RM23): RLS-LMS failures and a fix

`rm23_rlslms_safe_mode.patch` changes `src/encoder.cpp` and `src/lms.cpp` of the RM23 reference software.
It changes only the encoder: the `lms.cpp` edit touches only `analyze_joint`, which only the encoder calls.
Apply it from the RM23 source folder with `patch -p1 --binary < rm23_rlslms_safe_mode.patch` (the sources
use CRLF line endings), build as usual, and decode with the unmodified reference decoder.

## Symptoms
- **Checksum failures:** "DECODING ERROR: CRC failed" from the reference decoder in RLS-LMS mode (`-z2`,
  `-z3`), deterministically.
- **Silent crashes:** the encoder exits with heap corruption and prints nothing.
- **Where:** multichannel records with large amplitudes, most often with short frames (20 ms) and random
  access (`-r10`). In the paper's comparisons, 23 of 2,616 RLS-LMS runs failed in one of these ways.

## Causes

### 1. The safe-mode redo desynchronises the encoder from the decoder (checksum failures)
In RLS-LMS mode the encoder checks the coded size of each channel block. If a block codes to more bytes
than raw PCM, it switches to `safe_mode_table` (`RLSLMS_ext = 7`, `RESET = 1`) and codes the channel pair
again. The decoder never runs the discarded first pass, which causes three mismatches:
- **(a) The filter table is restored without telling the decoder.** At the start of every frame the
  encoder calls `initCoefTable()` and restores the default table without signalling it. The decoder keeps
  the last table it was sent, the safe-mode table, so the next channel pair coded without safe mode is
  predicted with different filters on each side.
- **(b) The discarded first pass leaves the predictor state changed.** `predict_init()` reinitialises only
  the filter lengths of the safe-mode table; it cannot undo the first pass's updates to the default
  table's LMS weights and buffers.
- **(c) The P-matrices are shared across channel pairs.** `predict_joint()` indexes the RLS
  inverse-correlation matrices as `Pmatrix[k]`, k = 0 or 1, not `Pmatrix[ch+k]`, so a discarded first pass
  on any pair changes the RLS state of channels 0 and 1.

### 2. The per-channel output buffer overflows (silent crashes)
`tmpbuf1`/`tmpbuf2` hold 2·(IntRes/8+10)·N bytes. After a predictor reset the first residuals are almost
the full signal, and their Rice codes can exceed that size in short frames (N = 256). The overrun happens
inside `EncodeBlockCoding`, before the size check can trigger safe mode.

### 3. Frame lengths above 65,536 samples are silently replaced
`SetFrameLength()` turns `-n` values above 65,536 into 0, so the encoder picks its automatic frame length.
This is not a failure, but measurements at such frame lengths are not what was asked for.

## The fix
1. **Snapshot and restore.** Before each element's first pass, save its predictor state (weights, buffers,
   the P-matrices including the shared `Pmatrix[0..1]`, the joint-stereo mono flag) and the emulated
   decoder state, and restore them before the safe-mode redo, which then starts from the decoder's state.
2. **Signal table changes.** The encoder keeps a copy of the decoder's filter table and, when the table it
   uses differs, signals only the differing parts (`RLSLMS_ext` bits 1, 2 and 4).
3. **Reset after safe mode.** After a frame in which safe mode fired, the next frame resets the predictor
   (`RLSLMS_ext = 7`). Continuing from the safe table's state is conformant but predicts very poorly.
4. **Buffer headroom.** 4 MiB more in the per-channel block buffers.

## Verification
- Every failing run of the paper's comparisons decodes bit-exactly with the **unmodified** reference
  decoder.
- Wherever safe mode never fires, the bitstream is byte-identical to the stock encoder's.
