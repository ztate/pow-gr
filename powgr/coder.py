# SPDX-License-Identifier: MIT
"""GR coder: lossless point-on-wave compression by adaptive prediction and adaptive Golomb-Rice coding.

Per channel, sample by sample (no look-ahead):
  1. d[n] = x[n] - x[n-1]
  2. Stage 1 (RLS): predict d[n] from short-term taps d[n-1..n-p] and taps around the cycle lags
     c*T (T = round(fs/f0)), offsets -h..h, c = 1..ncyc. Optional inter-channel taps (xref > 0): lags
     0..xref-1 of the first differences of earlier-coded channels (lag 0 = same instant; causal because
     those channels are decoded first).
  3. Stage 2 (NLMS, q taps, step mu): predict the stage-1 residual from its own q past values.
  4. Residual e = x[n] - clip(x[n-1] + round(y1 + y2)), coded with an adaptive Rice code
     (k = floor(log2(A/N)) from running sums, halved every `reset` samples) and an escape code
     (QMAX zeros + nbits + 2 raw bits) for outliers.
Framing: frames of `frame` samples. Sizes count each frame of each channel as a byte-aligned segment
(framed_bits; counted, not written: the stream itself is bit-contiguous). The coder adds no header:
keyframes and lost frames are identified from the transport's timestamps or sample counters.
Every `key` frames (key=0: only the first) all state is reset and history before the frame is
unavailable, so each keyframe decodes independently. A keyframe carries its first sample verbatim
(nbits) and the first difference raw (nbits + 2 bits). The Rice statistics then start from the raw first
difference's mapped residual u1, which the decoder already has: k0 = max(floor(log2 u1) - K0_OFFSET,
K0_MIN), N = 1, A = 2^k0. No side information is sent.
On reset the stage-1 weights start from `prior`: 0 = zeros, 1 = sinusoid at f0 in the d-domain
(d[n] = 2cos(w) d[n-1] - d[n-2]), 2 = sinusoid, then the one-cycle predictor d[n] = d[n-T] once a cycle of
in-frame history exists, 3 = a given weight vector `w0`.
Encoder and decoder run the same routine, so floating-point operations match exactly on one platform.
The arithmetic is double precision; for bit-exactness across platforms use the C coder (c/), built
without fused multiply-add, or a fixed-point implementation. There is no error detection.

encode() / decode() below code a multichannel record in the configurations of the paper.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

QMAX = 24
K0_OFFSET = 1  # keyframe Rice start: k0 = max(floor(log2 u1) - K0_OFFSET, K0_MIN) from the raw first difference
K0_MIN = 3     # floor: a flat start (u1 = 0) would otherwise give k0 = 0


def framed_bits(bitpos: np.ndarray, n: int) -> tuple[int, int, int]:
    """One channel's stream cut into frames of n samples, each a byte-aligned segment: returns
    (stream bits, padding bits, segments). bitpos: bits written after each sample (encode_channel(bitpos=)).
    The coded size is stream bits + padding bits, a whole number of bytes."""
    N = bitpos.size
    ends = bitpos[np.minimum(np.arange(n, N + n, n), N) - 1]
    lens = np.diff(np.concatenate((np.zeros(1, np.int64), ends)))
    return int(bitpos[-1]), int(((-lens) % 8).sum()), int(lens.size)


@dataclass
class Cfg:
    p: int = 16          # short-term RLS taps
    h: int = 2           # half-width of long-term tap groups (2h+1 taps per cycle lag)
    ncyc: int = 2        # number of cycle lags used (0 = none)
    lam: float = 0.9995  # RLS forgetting factor (the cap of the growing factor below)
    delta: float = 10.0  # RLS start: P(0) = I/delta
    q: int = 16          # stage-2 NLMS taps (0 = off)
    mu: float = 0.032    # stage-2 NLMS step
    frame: int = 1280    # samples per frame
    key: int = 0         # keyframe interval in frames (0 = first frame only, 1 = every frame)
    prior: int = 1       # stage-1 start at keyframes: 0 zeros, 1 sinusoid, 2 sinusoid then one cycle
    reset: int = 32      # Rice statistics halving period
    adapt: bool = True   # False = fixed predictor (stage-1 weights frozen at prior)
    kavg: int = 0        # >0: extra tap group fed by the average of d over cycle lags 1..kavg
    w0: object = None    # prior=3: stage-1 start weights
    xref: int = 0        # inter-channel taps: lags 0..xref-1 of each reference channel's d (0 = off)
    xcyc: bool = False   # cycle-lag taps on levels x[n-cT+j] - x[n-1] instead of differences d[n-cT+j]
    lam0: float = 0.99   # >0: growing forgetting factor after each restart (keyframe): RLS memory starts at
                         # 1/(1-lam0) samples and grows by lgrow per sample until it reaches lam's (0: fixed lam)
    lgrow: float = 0.05


# ---------------------------------------------------------------------------- bit I/O

@njit(cache=True)
def _put(buf, st, val, nb):
    # st: [acc, nacc, pos]; MSB-first; nb <= 32
    acc = (st[0] << nb) | (val & ((1 << nb) - 1))
    nacc = st[1] + nb
    pos = st[2]
    while nacc >= 8:
        nacc -= 8
        buf[pos] = (acc >> nacc) & 0xFF
        pos += 1
    st[0] = acc & ((1 << nacc) - 1)
    st[1] = nacc
    st[2] = pos


@njit(cache=True)
def _get(buf, st, nb):
    # st: [acc, nacc, pos]
    acc = st[0]; nacc = st[1]; pos = st[2]
    while nacc < nb:
        b = buf[pos] if pos < buf.shape[0] else 0
        acc = (acc << 8) | b
        nacc += 8
        pos += 1
    v = (acc >> (nacc - nb)) & ((1 << nb) - 1)
    nacc -= nb
    st[0] = acc & ((1 << nacc) - 1); st[1] = nacc; st[2] = pos
    return v


# --------------------------------------------------------------------- core kernel

@njit(cache=True)
def _kernel(data, decode, buf, T, w0, p, h, ncyc, lam, delta, q, mu,
            frame, key, prior, reset, adapt, xmin, xmax, eout, kavg, wout, dry, k0arr, nbits, ref, rl, xcyc,
            lam0=0.0, lgrow=1.0, bpos=np.zeros(0, np.int64)):
    """Encode (decode=False: data = x, writes buf) or decode (data = out array, reads buf).
    Returns (bytes written/read, frames). bpos (encoding, optional): bits written after each sample."""
    # Keep the short-term taps d[n-1..n-p] clear of the cycle-lag taps (offsets from -h): at low sampling
    # rates (e.g., 16 samples per cycle with p = 16) d[n-T] would otherwise be both, and the duplicated
    # regressor makes RLS unstable on long records (bench/study_16spc.py). Same rule as nweights(..., T).
    if (ncyc > 0 or kavg > 0) and p > T - h - 1:
        p = max(T - h - 1, 0)
    n_tot = data.shape[0]
    x = np.zeros(n_tot, np.int64)
    d = np.zeros(n_tot, np.float64)
    r1 = np.zeros(n_tot, np.float64)
    R = ref.shape[1] if rl > 0 else 0
    M = p + ncyc * (2 * h + 1) + ((2 * h + 1) if kavg > 0 else 0) + R * rl
    w = np.zeros(M); P = np.zeros((M, M)); u = np.zeros(M); Pu = np.zeros(M)
    v = np.zeros(max(q, 1)); rh = np.zeros(max(q, 1))
    st = np.zeros(3, np.int64)
    A = 0; Nc = 0
    s0 = 0
    nfr = 0
    kidx = 0
    for n in range(n_tot):
        # ---- frame / keyframe handling
        if n % frame == 0:
            iskey = (n == 0) or (key > 0 and nfr % key == 0)
            nfr += 1
            if iskey:
                s0 = n
                for i in range(M):
                    w[i] = 0.0
                    for j in range(M):
                        P[i, j] = 0.0
                    P[i, i] = 1.0 / delta
                if prior == 3:
                    for i in range(M):
                        w[i] = w0[i]
                elif prior >= 1:
                    w[0] = w0[0]
                    if p > 1:
                        w[1] = w0[1]
                for i in range(v.shape[0]):
                    v[i] = 0.0
                # keyframe Rice init happens after the raw first difference (warm == 1, below)
                kidx += 1
                Nc = 1; A = 1
        # ---- build regression vector from available history (index >= s0+1 for d)
        for j in range(p):
            m = n - 1 - j
            u[j] = d[m] if m >= s0 + 1 else 0.0
        idx = p
        for c in range(1, ncyc + 1):
            for j in range(-h, h + 1):
                m = n - c * T + j
                if xcyc:
                    # level relative to the last sample: weight 1 gives x[n] ~ x[n-cT+j] (one-cycle difference)
                    u[idx] = float(x[m] - x[n - 1]) if (m >= s0 and m < n and n - 1 >= s0) else 0.0
                else:
                    u[idx] = d[m] if (m >= s0 + 1 and m < n) else 0.0
                idx += 1
        if kavg > 0:
            for j in range(-h, h + 1):
                sacc = 0.0
                for c in range(1, kavg + 1):
                    m = n - c * T + j
                    if m >= s0 + 1 and m < n:
                        sacc += d[m]
                u[idx] = sacc / kavg
                idx += 1
        # inter-channel taps: reference channels are decoded before this one within the frame,
        # so their d at lags 0..rl-1 (including time n) is available causally
        for r in range(R):
            for j in range(rl):
                m = n - j
                u[idx] = ref[m, r] if m >= s0 + 1 else 0.0
                idx += 1
        # prior 2: switch to cycle predictor when the first in-frame cycle becomes available
        if prior == 2 and ncyc > 0 and n - s0 == T + h + 1:
            for i in range(M):
                w[i] = 0.0
            w[p + h] = 1.0
        y1 = 0.0
        for i in range(M):
            y1 += w[i] * u[i]
        y2 = 0.0
        if q > 0:
            for j in range(q):
                m = n - 1 - j
                rh[j] = r1[m] if m >= s0 + 1 else 0.0
                y2 += v[j] * rh[j]
        xprev = x[n - 1] if n - 1 >= s0 else 0
        pred = xprev + int(round(y1 + y2)) if n > s0 else 0
        if pred < xmin:
            pred = xmin
        if pred > xmax:
            pred = xmax
        # ---- residual + Rice
        k = 0
        while (Nc << (k + 1)) <= A:
            k += 1
        warm = n - s0  # 0: verbatim sample, 1: raw first difference, >=2: Rice
        if warm == 0:
            if not decode:
                xn = data[n]
                if not dry:
                    _put(buf, st, xn - xmin, nbits)
            else:
                xn = _get(buf, st, nbits) + xmin
                data[n] = xn
            e = xn - pred
            uu = 0
        elif warm == 1:
            if not decode:
                e = data[n] - pred
                uu = 2 * e if e >= 0 else -2 * e - 1
                if not dry:
                    _put(buf, st, uu, nbits + 2)
                xn = data[n]
            else:
                uu = _get(buf, st, nbits + 2)
                e = uu >> 1 if (uu & 1) == 0 else -((uu + 1) >> 1)
                xn = pred + e
                data[n] = xn
            # Rice start from the first-difference residual, known to both sides:
            # k0 = max(floor(log2 uu) - K0_OFFSET, K0_MIN): bit length of (uu >> (K0_OFFSET + 1)), at least K0_MIN
            k0 = 0
            t = uu >> (K0_OFFSET + 1)
            while t > 0:
                k0 += 1
                t >>= 1
            if k0 < K0_MIN:
                k0 = K0_MIN
            Nc = 1; A = 1 << k0
        elif not decode:
            e = data[n] - pred
            uu = 2 * e if e >= 0 else -2 * e - 1
            qq = uu >> k
            if not dry:
                if qq < QMAX:
                    _put(buf, st, 1, qq + 1)
                    if k > 0:
                        _put(buf, st, uu & ((1 << k) - 1), k)
                else:
                    _put(buf, st, 0, QMAX)
                    _put(buf, st, uu, nbits + 2)
            xn = data[n]
        else:
            qq = 0
            while qq < QMAX and _get(buf, st, 1) == 0:
                qq += 1
            if qq < QMAX:
                uu = (qq << k) | (_get(buf, st, k) if k > 0 else 0)
            else:
                uu = _get(buf, st, nbits + 2)
            e = uu >> 1 if (uu & 1) == 0 else -((uu + 1) >> 1)
            xn = pred + e
            data[n] = xn
        x[n] = xn
        eout[n] = e
        if bpos.shape[0] > 0 and not decode:
            bpos[n] = 8 * st[2] + st[1]
        if warm >= 2:
            A += uu
            Nc += 1
            if Nc >= reset:
                A = (A + 1) >> 1
                Nc = Nc >> 1
        # ---- predictor updates (identical in enc/dec)
        if n > s0:
            d[n] = float(xn - x[n - 1])
            e1 = d[n] - y1
            r1[n] = e1
            if adapt:
                # RLS; growing forgetting factor: memory 1/(1-lam0) + lgrow*(n-s0) samples, capped at lam's
                ln = lam
                if lam0 > 0.0:
                    ln = 1.0 - 1.0 / (1.0 / (1.0 - lam0) + lgrow * (n - s0))
                    if ln > lam:
                        ln = lam
                den = ln
                for i in range(M):
                    s = 0.0
                    for j in range(M):
                        s += P[i, j] * u[j]
                    Pu[i] = s
                    den += u[i] * s
                for i in range(M):
                    w[i] += Pu[i] / den * e1
                for i in range(M):
                    for j in range(M):
                        P[i, j] = (P[i, j] - Pu[i] * Pu[j] / den) / ln
            if q > 0:
                e2 = e1 - y2
                nrm = 1e-3
                for j in range(q):
                    nrm += rh[j] * rh[j]
                g = mu * e2 / nrm
                for j in range(q):
                    v[j] += g * rh[j]
    for i in range(min(M, wout.shape[0])):
        wout[i] = w[i]
    nbytes = st[2] + (1 if st[1] > 0 else 0)
    if not decode and st[1] > 0:
        _put(buf, st, 0, 8 - st[1])
    return nbytes, nfr


def _args(cfg: Cfg, fs: float, f0: float):
    T = int(round(fs / f0))
    wv = 2 * math.pi * f0 / fs
    w0 = np.array([2 * math.cos(wv), -1.0]) if cfg.w0 is None else np.asarray(cfg.w0, float)
    return T, w0


def short_taps(cfg: Cfg, T: int | None = None) -> int:
    """Short-term taps actually used: cfg.p, limited to T - h - 1 when cycle-lag taps are on (see _kernel)."""
    if T is not None and (cfg.ncyc > 0 or cfg.kavg > 0) and cfg.p > T - cfg.h - 1:
        return max(T - cfg.h - 1, 0)
    return cfg.p


def nweights(cfg: Cfg, nref: int = 0, T: int | None = None) -> int:
    """Stage-1 weights; with T given, after the short-term tap limit of short_taps."""
    return short_taps(cfg, T) + cfg.ncyc * (2 * cfg.h + 1) + ((2 * cfg.h + 1) if cfg.kavg > 0 else 0) + nref * cfg.xref


def _refd(ref, n: int, xref: int) -> np.ndarray:
    """Reference channels (int array n x R, or None) -> first differences as float (n x R)."""
    if ref is None or xref <= 0:
        return np.zeros((n, 1), np.float64)
    r = np.asarray(ref, np.int64).reshape(n, -1)
    d = np.zeros(r.shape, np.float64)
    d[1:] = np.diff(r, axis=0)
    return np.ascontiguousarray(d)


def encode_channel(x: np.ndarray, fs: float, cfg: Cfg, f0: float = 50.0, bits: int = 16, resid=None, wfinal=None,
                   ref=None, bitpos=None):
    """ref: optional int array (n x R) of already-coded channels used for inter-channel prediction.
    bitpos: optional int64 array of x.size, filled with the bits written after each sample (framed_bits)."""
    T, w0 = _args(cfg, fs, f0)
    rd = _refd(ref, x.size, cfg.xref)
    rl = cfg.xref if ref is not None else 0
    xi = x.astype(np.int64)
    buf = np.zeros(x.size * 4 + 64, np.uint8)
    eout = np.zeros(x.size, np.int64) if resid is None else resid
    wout = np.zeros(nweights(cfg, rd.shape[1] if rl else 0, T)) if wfinal is None else wfinal
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    common = (T, w0, cfg.p, cfg.h, cfg.ncyc, cfg.lam, cfg.delta, cfg.q, cfg.mu, cfg.frame, cfg.key,
              cfg.prior, cfg.reset, cfg.adapt, lo, hi)
    # single pass: the coder needs no look-ahead
    nbytes, nfr = _kernel(xi, False, buf, *common, eout, cfg.kavg, wout, False, np.zeros(1, np.int64), bits, rd, rl,
                          cfg.xcyc, cfg.lam0, cfg.lgrow,
                          np.zeros(0, np.int64) if bitpos is None else bitpos)
    return buf[:nbytes].copy(), nfr


def decode_channel(stream: np.ndarray, n: int, fs: float, cfg: Cfg, f0: float = 50.0, bits: int = 16, ref=None):
    T, w0 = _args(cfg, fs, f0)
    rd = _refd(ref, n, cfg.xref)
    rl = cfg.xref if ref is not None else 0
    out = np.zeros(n, np.int64)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    _kernel(out, True, stream, T, w0, cfg.p, cfg.h, cfg.ncyc, cfg.lam, cfg.delta, cfg.q, cfg.mu,
            cfg.frame, cfg.key, cfg.prior, cfg.reset, cfg.adapt, lo, hi,
            np.zeros(n, np.int64), cfg.kavg, np.zeros(1), False, np.zeros(1, np.int64), bits, rd, rl, cfg.xcyc,
            cfg.lam0, cfg.lgrow, np.zeros(0, np.int64))
    return out


# ------------------------------------------------------------------ configurations and multichannel API

H = Cfg(p=16, ncyc=4, h=1, q=32, xref=2)       # configuration H of the paper (34 RLS taps with 3 references)
SMALL = Cfg(p=8, ncyc=0, h=2, q=16, xref=2)    # independent frames shorter than two cycles
MAXREF = 3                                      # references: the nearest earlier channels
MODES = ("stateful", "keyframe", "independent")


def frame_samples(fs: float, frame_s: float) -> int:
    """Frame length in samples: a multiple of 64, at least 64."""
    return max(64, 64 * int(round(fs * frame_s / 64)))


def mode_cfg(mode: str, fs: float, f0: float, frame_s: float = 0.1, key_s: float = 1.0) -> Cfg:
    """The paper's three streaming modes: state kept across frames; reset about every key_s seconds; or
    every frame independent (frames shorter than two cycles use SMALL from zero weights)."""
    n, T = frame_samples(fs, frame_s), int(round(fs / f0))
    if mode == "stateful":
        return dataclasses.replace(H, key=0, prior=1, frame=n)
    if mode == "keyframe":
        return dataclasses.replace(H, key=max(1, round(key_s / frame_s)), prior=2, frame=n)
    if mode == "independent":
        return (dataclasses.replace(SMALL, key=1, prior=0, frame=n) if n < 2 * T
                else dataclasses.replace(H, key=1, prior=2, frame=n))
    raise ValueError(f"mode must be one of {MODES}")


def _refs(c: int, cfg: Cfg) -> list[int]:
    return list(range(c - 1, max(c - 1 - MAXREF, -1), -1)) if cfg.xref > 0 else []


def encode(x: np.ndarray, fs: float, f0: float, bits: int = 16, mode: str = "stateful", frame_s: float = 0.1,
           key_s: float = 1.0) -> tuple[list[np.ndarray], int]:
    """Code an integer record x (samples x channels), channels in column order, each predicted also from
    the up to MAXREF channels before it. Returns one byte stream per channel and the total size in bits,
    with each frame of each channel counted as a byte-aligned segment (a stateful stream stored whole needs
    only the byte streams themselves)."""
    x = np.asarray(x, np.int64).reshape(len(x), -1)
    cfg = mode_cfg(mode, fs, f0, frame_s, key_s)
    streams, total = [], 0
    for c in range(x.shape[1]):
        rc = _refs(c, cfg)
        bp = np.zeros(len(x), np.int64)
        st, nfr = encode_channel(x[:, c], fs, cfg, f0, bits, ref=x[:, rc] if rc else None, bitpos=bp)
        streams.append(st)
        sb_, pad, _ = framed_bits(bp, min(cfg.frame, len(x)))
        total += sb_ + pad
    return streams, total


def decode(streams: list[np.ndarray], n: int, fs: float, f0: float, bits: int = 16, mode: str = "stateful",
           frame_s: float = 0.1, key_s: float = 1.0) -> np.ndarray:
    """Inverse of encode(): channels are decoded in order, so each channel's references are available."""
    cfg = mode_cfg(mode, fs, f0, frame_s, key_s)
    x = np.zeros((n, len(streams)), np.int64)
    for c, st in enumerate(streams):
        rc = _refs(c, cfg)
        x[:, c] = decode_channel(st, n, fs, cfg, f0, bits, ref=x[:, rc] if rc else None)
    return x
