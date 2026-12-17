# SPDX-License-Identifier: MIT
"""Reimplementations of published lossless synchrowaveform (point-on-wave) coders, for comparison.

CHDM-VB, DSL and MHC are reconstructed from their papers' descriptions: they are faithful-in-spirit
baselines, not the authors' implementations (baselines/README.md lists the choices the papers leave open).
Slipstream is a port of the authors' public reference code, checked against it by baselines/slipstream_check.
All of them code every frame independently, as the papers do, and every output is decoded and compared
with the input (run_frames / run_record return a lossless flag).

  chdm-vb     Chen et al., IEEE TIE 2022: m-th order delta (m in 0..3, chosen per frame to minimise
              valid bits) followed by a one-cycle periodic difference on the m-th difference; each
              residual = 1 sign bit + 5-bit valid-bit length + the valid bits (|r| magnitude).
  slipstream  Blair & Costello, SGSMA 2022: reference code v1.0.0 with default options: three delta
              layers, zig-zag, Simple-8b (varint for messages of <= 16 samples), quality RLE, gzip of
              messages over 4096 samples; all channels of a frame in one message. Counted: the whole
              message except the 16-byte UUID and 8-byte timestamp.
  dsl         Qiu et al., ISGT-ME 2023: delta-delta, one-cycle periodic delta, Simple-8b, then LZMA.
  mhc         Qiu et al., Measurement 2024 (lossless path only, no event-driven downsampling):
              best of 1st/2nd/3rd-order delta + one-cycle periodic difference per frame, Simple-9
              word packing (standard selectors), then LZMA.
  lzma-raw    LZMA on the raw little-endian samples of each frame (strong in the MHC comparison).

LZMA is LZMA2 preset 9e in raw format (no container header), which favours the LZMA-based coders.

The Slipstream port follows github.com/synaptecltd/slipstream v1.0.0 (Copyright (c) 2021 Synaptec Ltd) and
its Simple-8b encoder, github.com/synaptecltd/encoding (Copyright (c) 2015 Jason Wilder), both under the MIT
licence; their licence texts are in baselines/LICENSES/.
"""
from __future__ import annotations

import gzip
import lzma

import numpy as np
from numba import njit

LZ_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 1 << 20}]  # frames << 1 MB, so identical output


def lz(b: bytes) -> int:
    return len(lzma.compress(b, format=lzma.FORMAT_RAW, filters=LZ_FILTERS))


def lz_rt(b: bytes) -> tuple[int, bytes]:
    c = lzma.compress(b, format=lzma.FORMAT_RAW, filters=LZ_FILTERS)
    return len(c), lzma.decompress(c, format=lzma.FORMAT_RAW, filters=LZ_FILTERS)


# ------------------------------------------------------------------ invertible transforms
def delta(x: np.ndarray, m: int) -> np.ndarray:
    """m-th order delta keeping the first m values as warm-up (invertible)."""
    y = x.astype(np.int64).copy()
    for _ in range(m):
        y[1:] = y[1:] - y[:-1].copy()
    return y


def undelta(y: np.ndarray, m: int) -> np.ndarray:
    x = y.astype(np.int64).copy()
    for _ in range(m):
        x = np.cumsum(x)
    return x


def cyc(y: np.ndarray, T: int) -> np.ndarray:
    """One-cycle periodic difference within the frame: z[k] = y[k] - y[k-T] for k >= T."""
    z = y.copy()
    if y.size > T:
        z[T:] = y[T:] - y[:-T]
    return z


@njit(cache=True)
def _uncyc(z, T):
    y = z.copy()
    for k in range(T, y.size):
        y[k] = z[k] + y[k - T]
    return y


def uncyc(z: np.ndarray, T: int) -> np.ndarray:
    return _uncyc(z.astype(np.int64), T)


def zz(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.int64)
    return np.where(v >= 0, 2 * v, -2 * v - 1).astype(np.uint64)


def unzz(u: np.ndarray) -> np.ndarray:
    u = u.astype(np.int64)
    return np.where(u & 1, -((u + 1) >> 1), u >> 1)


# ------------------------------------------------------------------ word packers (Simple-8b, Simple-9), varint
S8 = np.array([(240, 0), (120, 0), (60, 1), (30, 2), (20, 3), (15, 4), (12, 5), (10, 6), (8, 7), (7, 8),
               (6, 10), (5, 12), (4, 15), (3, 20), (2, 30), (1, 60)], dtype=np.int64)   # (count, bits)
S9 = np.array([(28, 1), (14, 2), (9, 3), (7, 4), (5, 5), (4, 7), (3, 9), (2, 14), (1, 28)], dtype=np.int64)


@njit(cache=True)
def _pack(u, table, payload):
    """Greedy word packing; returns number of words (raises via -1 if a value exceeds the payload)."""
    n = u.size
    i = 0
    words = 0
    while i < n:
        done = False
        for s in range(table.shape[0]):
            cnt, b = table[s, 0], table[s, 1]
            if b == 0:                       # Simple-8b run of zeros
                if i + cnt <= n:
                    ok = True
                    for j in range(i, i + cnt):
                        if u[j] != 0:
                            ok = False
                            break
                    if ok:
                        i += cnt
                        words += 1
                        done = True
                        break
                continue
            m = min(cnt, n - i)
            if m < cnt and s < table.shape[0] - 1:
                # partial words only allowed if no later selector fits exactly; keep greedy simple
                pass
            ok = True
            lim = (1 << b) - 1
            for j in range(i, i + m):
                if u[j] > lim:
                    ok = False
                    break
            if ok:
                i += m
                words += 1
                done = True
                break
        if not done:
            return -1
    return words


def simple8b_bytes(u: np.ndarray) -> int:
    w = _pack(u.astype(np.uint64), S8, 60)
    if w < 0:
        raise ValueError("value exceeds Simple-8b payload")
    return 8 * w


def simple9_bytes(u: np.ndarray) -> int:
    """Standard Simple-9 (28-bit payload); values > 2^28 would need an escape (never occurs for 16/24-bit data)."""
    w = _pack(u.astype(np.uint64), S9, 28)
    if w < 0:
        raise ValueError("value exceeds Simple-9 payload")
    return 4 * w


def varint_bytes(u: np.ndarray) -> int:
    u = u.astype(np.uint64)
    nb = np.ones(u.size, np.int64)
    v = u >> np.uint64(7)
    while (v > 0).any():
        nb += (v > 0)
        v = v >> np.uint64(7)
    return int(nb.sum())


@njit(cache=True)
def _serialise(u, table, payload, out):
    """Greedy packing identical to _pack, writing 64-bit words into out; returns word count."""
    n = u.size
    i = 0
    w_i = 0
    while i < n:
        for s in range(table.shape[0]):
            cnt, b = table[s, 0], table[s, 1]
            if b == 0:
                if i + cnt <= n:
                    ok = True
                    for j in range(i, i + cnt):
                        if u[j] != 0:
                            ok = False
                            break
                    if ok:
                        out[w_i] = np.uint64(s) << np.uint64(payload)
                        w_i += 1
                        i += cnt
                        break
                continue
            m = min(cnt, n - i)
            lim = (np.uint64(1) << np.uint64(b)) - np.uint64(1)
            ok = True
            for j in range(i, i + m):
                if u[j] > lim:
                    ok = False
                    break
            if ok:
                w = np.uint64(s) << np.uint64(payload)
                for j in range(m):
                    w |= u[i + j] << np.uint64(j * b)
                out[w_i] = w
                w_i += 1
                i += m
                break
    return w_i


@njit(cache=True)
def _deserialise(words, table, payload, n):
    vals = np.zeros(n, np.uint64)
    k = 0
    for w in words:
        s = int(w >> np.uint64(payload))
        cnt, b = table[s, 0], table[s, 1]
        if b == 0:
            k += cnt
        else:
            mask = (np.uint64(1) << np.uint64(b)) - np.uint64(1)
            for j in range(cnt):
                if k >= n:
                    break
                vals[k] = (w >> np.uint64(j * b)) & mask
                k += 1
        if k >= n:
            break
    return vals


def words_payload(u: np.ndarray, table) -> bytes:
    """Exact Simple-8b (8-byte words) / Simple-9 (4-byte words) bitstream, as fed to LZMA."""
    payload = 60 if table is S8 else 28
    out = np.zeros(u.size + 1, np.uint64)
    nw = _serialise(u.astype(np.uint64), table, payload, out)
    words = out[:nw]
    return (words.tobytes() if table is S8 else words.astype(np.uint32).tobytes())


def unpack_words(buf: bytes, table, n: int) -> np.ndarray:
    payload = 60 if table is S8 else 28
    words = np.frombuffer(buf, np.uint64 if table is S8 else np.uint32).astype(np.uint64)
    return _deserialise(words, table, payload, n)


# ------------------------------------------------------------------ coders (one frame of one channel)
def valid_bits(v: np.ndarray) -> np.ndarray:
    a = np.abs(v.astype(np.int64))
    out = np.zeros(a.size, np.int64)
    nz = a > 0
    out[nz] = np.floor(np.log2(a[nz])).astype(np.int64) + 1
    return out


def chdm_vb(x: np.ndarray, T: int, bits: int) -> tuple[int, np.ndarray]:
    """Returns (bits, decoded frame). Header: 2-bit order m; first m samples raw."""
    best = None
    for m in range(4):
        z = cyc(delta(x, m), T)
        body = z[m:]
        cost = 2 + m * bits + int((1 + 5 + valid_bits(body)).sum())
        if best is None or cost < best[0]:
            best = (cost, m, z)
    cost, m, z = best
    return cost, undelta(uncyc(z, T), m)


# ------------------------------------------------------------------ Slipstream, as published
# Port of github.com/synaptecltd/slipstream v1.0.0 (commit 88aadedd, 27 Jan 2022: the only release before
# SGSMA 2022) with its pinned dependency github.com/synaptecltd/encoding@323ace522625 (simple8b), default
# options (no spatial references, no XOR deltas). All channels of a frame form one message:
#   header   16-byte UUID, 8-byte timestamp, zig-zag varint sample count            (encoder.go Encode)
#   samples  per channel: sample 0 raw, sample 1 first difference, sample 2 second difference, later
#            samples third difference (DefaultDeltaEncodingLayers = HighDeltaEncodingLayers = 3),
#            zig-zag; Simple-8b (EncodeAllRef, big-endian words) if the configured message length
#            exceeds 16 samples (Simple8bThresholdSamples), else zig-zag varints sample by sample
#   quality  per channel RLE (value, count=0): two one-byte varints when quality never changes
#   gzip     everything after the header, BestCompression, if the message holds > 4096 samples
#            (UseGzipThresholdSamples). Go uses klauspost/compress v1.14.2; this port uses zlib's
#            deflate at level 9 inside the same gzip container, so gzip'd sizes can differ slightly.
# Verified against the reference Go code (baselines/slipstream_check): all non-gzip'd
# messages byte-identical; gzip'd messages identical before compression, sizes within 1.5% (0.04% over the paper's datasets).
SLIP_LAYERS = 3
SLIP_S8B_MIN = 16
SLIP_GZIP_MIN = 4096
SLIP_UNCOUNTED = 16 + 8          # UUID and timestamp: not counted, like the timestamps of the other coders
S8_SEL = np.array([(240, 0), (120, 0), (60, 1), (30, 2), (20, 3), (15, 4), (12, 5), (10, 6), (8, 7), (7, 8),
                   (6, 10), (5, 12), (4, 15), (3, 20), (2, 30), (1, 60)], dtype=np.int64)


@njit(cache=True)
def _s8b_encode_all_ref(u, sel, out):
    """simple8b.EncodeAllRef: greedy over the selector table; a selector needs at least N values left (no
    partial words); selectors 0/1 (runs of 240/120 ones) are taken only if *every* remaining value is 1
    (canPack checks the whole remainder). Value k of a word occupies bits [b*k, b*(k+1))."""
    n = u.size
    ones_to_end = np.zeros(n + 1, np.bool_)
    ones_to_end[n] = True
    for k in range(n - 1, -1, -1):
        ones_to_end[k] = ones_to_end[k + 1] and u[k] == 1
    i = 0
    words = 0
    while i < n:
        rem = n - i
        found = False
        for s in range(sel.shape[0]):
            cnt, b = sel[s, 0], sel[s, 1]
            if rem < cnt:
                continue
            if b == 0:
                if ones_to_end[i]:
                    out[words] = np.uint64(s) << np.uint64(60)
                    i += cnt
                    found = True
                    break
                continue
            lim = (np.uint64(1) << np.uint64(b)) - np.uint64(1)
            ok = True
            for j in range(i, i + cnt):
                if u[j] > lim:
                    ok = False
                    break
            if ok:
                w = np.uint64(s) << np.uint64(60)
                for k in range(cnt):
                    w |= u[i + k] << np.uint64(b * k)
                out[words] = w
                i += cnt
                found = True
                break
        if not found:
            return -1
        words += 1
    return words


@njit(cache=True)
def _s8b_decode(words, sel, n_total, out):
    """simple8b.ForEach over big-endian words until n_total values are read; returns words consumed."""
    j = 0
    w_i = 0
    while j < n_total:
        w = words[w_i]
        s = np.int64(w >> np.uint64(60))
        cnt, b = sel[s, 0], sel[s, 1]
        if b == 0:
            for k in range(cnt):
                if j < n_total:
                    out[j] = 1
                    j += 1
        else:
            mask = (np.uint64(1) << np.uint64(b)) - np.uint64(1)
            for k in range(cnt):
                if j < n_total:
                    out[j] = (w >> np.uint64(b * k)) & mask
                    j += 1
        w_i += 1
    return w_i


def _uvarint(v: int) -> bytes:
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _read_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    x = s = 0
    while True:
        b = buf[pos]
        pos += 1
        x |= (b & 0x7F) << s
        if b < 0x80:
            return x, pos
        s += 7


def _slip_values(x: np.ndarray) -> np.ndarray:
    """Values written for one channel of one message (encoder.go, 3 layers)."""
    v = x.astype(np.int64).copy()
    d1 = np.diff(x.astype(np.int64))
    d2 = np.diff(d1)
    d3 = np.diff(d2)
    if x.size > 1:
        v[1] = d1[0]
    if x.size > 2:
        v[2] = d2[0]
    if x.size > 3:
        v[3:] = d3
    return v


def _slip_unvalues(v: np.ndarray) -> np.ndarray:
    """Inverse of _slip_values (the decoder's three cumulative sums)."""
    n = v.size
    if n <= 1:
        return v.copy()
    d2 = np.empty(max(n - 2, 0), np.int64)
    if n > 2:
        d2[0] = v[2]
        d2[1:] = v[2] + np.cumsum(v[3:])
    d1 = np.empty(n - 1, np.int64)
    d1[0] = v[1]
    d1[1:] = v[1] + np.cumsum(d2)
    return np.concatenate([[v[0]], v[0] + np.cumsum(d1)])


def slipstream_encode(X: np.ndarray, spm: int) -> bytes:
    """One Slipstream message for the samples X (n x channels); spm = configured samples per message."""
    n, ch = X.shape
    hdr = bytes(16) + bytes(8) + _uvarint(2 * n)                 # UUID, timestamp, zig-zag varint count
    vals = [zz(_slip_values(X[:, c])).astype(np.uint64) for c in range(ch)]
    body = bytearray()
    if spm > SLIP_S8B_MIN:
        for u in vals:
            out = np.zeros(u.size, np.uint64)
            w = _s8b_encode_all_ref(u, S8_SEL, out)
            if w < 0:
                raise ValueError("value out of bounds")
            body += out[:w].astype(">u8").tobytes()
    else:
        for i in range(n):
            for c in range(ch):
                body += _uvarint(int(vals[c][i]))
    body += bytes(2 * ch)                                        # quality RLE: (0, 0) per channel
    if n > SLIP_GZIP_MIN:
        body = gzip.compress(bytes(body), compresslevel=9, mtime=0)
    return hdr + bytes(body)


def slipstream_decode(msg: bytes, ch: int, spm: int) -> np.ndarray:
    pos = 24
    zc, pos = _read_uvarint(msg, pos)
    n = (zc >> 1) ^ -(zc & 1)
    body = msg[pos:]
    if n > SLIP_GZIP_MIN:
        body = gzip.decompress(body)
    X = np.empty((n, ch), np.int64)
    if spm > SLIP_S8B_MIN:
        words = np.frombuffer(body[:len(body) // 8 * 8], ">u8").astype(np.uint64)   # quality bytes follow
        u = np.zeros(n * ch, np.uint64)
        used = _s8b_decode(words, S8_SEL, n * ch, u)
        if body[8 * used:] != bytes(2 * ch):
            raise ValueError("quality section mismatch")
        for c in range(ch):
            X[:, c] = _slip_unvalues(unzz(u[c * n:(c + 1) * n]))
    else:
        p = 0
        V = np.empty((n, ch), np.int64)
        for i in range(n):
            for c in range(ch):
                v, p = _read_uvarint(body, p)
                V[i, c] = v
        for c in range(ch):
            X[:, c] = _slip_unvalues(unzz(V[:, c].astype(np.uint64)))
    return X


def slipstream_frames(X: np.ndarray, frame: int) -> tuple[int, bool, list[int]]:
    """Code a multichannel record as independent Slipstream messages of `frame` samples.
    Returns (counted bits, lossless?, counted bits per message)."""
    X = X.astype(np.int64)
    per, ok = [], True
    for s in range(0, X.shape[0], frame):
        seg = X[s:s + frame]
        msg = slipstream_encode(seg, frame)
        ok &= bool(np.array_equal(slipstream_decode(msg, seg.shape[1], frame), seg))
        per.append(8 * (len(msg) - SLIP_UNCOUNTED))
    return sum(per), ok, per


def dsl(x: np.ndarray, T: int, bits: int) -> tuple[int, np.ndarray]:
    y = cyc(delta(x, 2), T)
    u = zz(y)
    nb, raw = lz_rt(words_payload(u, S8))
    dec = undelta(uncyc(unzz(unpack_words(raw, S8, u.size)), T), 2)
    return 8 * nb, dec


def mhc(x: np.ndarray, T: int, bits: int) -> tuple[int, np.ndarray]:
    best = None
    for m in (1, 2, 3):
        u = zz(cyc(delta(x, m), T))
        sz = simple9_bytes(u)
        if best is None or sz < best[0]:
            best = (sz, m, u)
    _, m, u = best
    nb, raw = lz_rt(words_payload(u, S9))
    dec = undelta(uncyc(unzz(unpack_words(raw, S9, u.size)), T), m)
    return 8 * nb + 2, dec


def lzma_raw(x: np.ndarray, T: int, bits: int) -> tuple[int, np.ndarray]:
    dt = np.int16 if bits <= 16 else np.int32
    nb, raw = lz_rt(x.astype(dt).tobytes())
    return 8 * nb, np.frombuffer(raw, dt).astype(np.int64)


CODERS = {"chdm-vb": chdm_vb, "dsl": dsl, "mhc": mhc, "lzma-raw": lzma_raw}   # per-channel coders
MULTI = {"slipstream"}                                                           # coded across channels
ALL = ["chdm-vb", "slipstream", "dsl", "mhc", "lzma-raw"]


def run_record(X: np.ndarray, coder: str, frame: int, T: int, bits: int) -> tuple[int, bool]:
    """Code a record (samples x channels) as independent frames with any coder; (total bits, lossless?)."""
    if coder == "slipstream":
        b, ok, _ = slipstream_frames(X, frame)
        return b, ok
    tot, ok = 0, True
    for c in range(X.shape[1]):
        b, o = run_frames(X[:, c], coder, frame, T, bits)
        tot += b
        ok &= o
    return tot, ok


def run_frames(x: np.ndarray, coder: str, frame: int, T: int, bits: int) -> tuple[int, bool]:
    """Code one channel as independent frames; returns (total bits, lossless?)."""
    fn = CODERS[coder]
    tot, ok = 0, True
    for s in range(0, x.size, frame):
        seg = x[s:s + frame].astype(np.int64)
        b, dec = fn(seg, T, bits)
        tot += b
        ok &= bool(np.array_equal(dec, seg))
    return tot, ok
