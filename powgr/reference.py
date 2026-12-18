# SPDX-License-Identifier: MIT
"""Readable pure-Python reference of the GR coder for one channel (the algorithm of powgr/coder.py).

It follows the paper's pseudocode (Algorithm 1) line by line and produces the same bitstream as
coder.encode_channel bit for bit (checked by `python -m powgr.reference`). It is slow; use powgr.coder
for real data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

QMAX = 24          # unary length that triggers the escape code
K0_OFFSET = 1      # keyframe Rice start: k0 = max(floor(log2 u1) - K0_OFFSET, K0_MIN), u1 = first-difference residual
K0_MIN = 3


@dataclass
class Params:
    fs: float
    f0: float
    bits: int = 16
    p: int = 16            # short-term taps
    C: int = 4             # cycle lags
    h: int = 1             # half-width of each cycle tap group
    L: int = 0             # inter-channel lags per reference channel
    q: int = 32            # NLMS taps
    lam: float = 0.9995    # forgetting factor, the cap of the growing factor
    delta: float = 10.0
    mu: float = 0.032
    lam0: float = 0.99     # growing forgetting factor: memory 1/(1-lam0) samples after a keyframe ...
    lgrow: float = 0.05    # ... growing by lgrow per sample up to lam's (lam0 = 0: fixed lam)
    reset: int = 32        # halve Rice statistics when N reaches this
    frame: int = 1280
    key: int = 0           # keyframe every `key` frames (0: first frame only)
    prior: int = 2         # 1: sinusoid prior, 2: sinusoid then one-cycle predictor


class BitWriter:
    def __init__(self):
        self.bits: list[int] = []

    def put(self, val: int, nb: int):
        self.bits += [(val >> (nb - 1 - i)) & 1 for i in range(nb)]

    def bytes(self) -> bytes:
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))


def zigzag(e: int) -> int:
    return 2 * e if e >= 0 else -2 * e - 1


def rice_k(A: int, N: int) -> int:
    k = 0
    while (N << (k + 1)) <= A:     # largest k with N * 2^k <= A, i.e. floor(log2(A / N))
        k += 1
    return k


@dataclass
class State:
    w: np.ndarray
    P: np.ndarray
    v: np.ndarray
    A: int = 0
    N: int = 0
    s0: int = 0                       # first sample of the current keyframe interval
    trace: list = field(default_factory=list)


def encode(x: np.ndarray, prm: Params, ref: np.ndarray | None = None, trace: bool = False):
    """x: int samples of one channel; ref: (n x R) int samples of earlier-coded channels (or None).
    Single pass, sample by sample. Returns (bytes, residuals, trace rows)."""
    n_tot = len(x)
    T = int(round(prm.fs / prm.f0))
    om = 2 * math.pi * prm.f0 / prm.fs
    R = 0 if ref is None or prm.L == 0 else ref.shape[1]
    dref = np.zeros((n_tot, max(R, 1)))
    if R:
        dref[1:] = np.diff(ref.astype(np.int64), axis=0)
    # short-term taps kept clear of the cycle-lag taps (offsets from -h), as in the coder
    p = min(prm.p, max(T - prm.h - 1, 0)) if prm.C > 0 else prm.p
    M = p + prm.C * (2 * prm.h + 1) + R * prm.L
    lo, hi = -(1 << (prm.bits - 1)), (1 << (prm.bits - 1)) - 1
    bw = BitWriter()
    xs = np.zeros(n_tot, np.int64)       # decoded samples (= x)
    d = np.zeros(n_tot)                  # first differences
    r1 = np.zeros(n_tot)                 # stage-1 residuals (NLMS input)
    res = np.zeros(n_tot, np.int64)
    S = State(np.zeros(M), np.zeros((M, M)), np.zeros(max(prm.q, 1)))
    nfr = 0
    rows = []
    for n in range(n_tot):
        # --- keyframe: reset all state
        if n % prm.frame == 0:
            iskey = n == 0 or (prm.key > 0 and nfr % prm.key == 0)
            nfr += 1
            if iskey:
                S.s0 = n
                S.w[:] = 0.0
                S.P[:] = np.eye(M) / prm.delta
                S.w[0], S.w[1] = 2 * math.cos(om), -1.0   # sinusoid at f0: d[n] = 2cos(w) d[n-1] - d[n-2]
                S.v[:] = 0.0
                S.N, S.A = 1, 1                       # placeholder; Rice statistics start after d[1]
        s0 = S.s0
        # --- regression vector (zero where history lies before the keyframe)
        def D(m):
            return d[m] if m >= s0 + 1 else 0.0
        u = [D(n - 1 - j) for j in range(p)]
        u += [D(n - c * T + j) if n - c * T + j < n else 0.0 for c in range(1, prm.C + 1) for j in range(-prm.h, prm.h + 1)]
        u += [dref[n - l, r] if n - l >= s0 + 1 else 0.0 for r in range(R) for l in range(prm.L)]
        u = np.array(u)
        # --- prior 2: one cycle into the interval, switch to the one-cycle predictor d[n] = d[n-T]
        if prm.prior == 2 and prm.C > 0 and n - s0 == T + prm.h + 1:
            S.w[:] = 0.0
            S.w[p + prm.h] = 1.0
        y1 = float(S.w @ u)
        rh = np.array([r1[n - 1 - j] if n - 1 - j >= s0 + 1 else 0.0 for j in range(prm.q)]) if prm.q else np.zeros(1)
        y2 = float(S.v[:prm.q] @ rh) if prm.q else 0.0
        pred = 0 if n == s0 else int(xs[n - 1]) + int(round(y1 + y2))
        pred = min(max(pred, lo), hi)
        # --- residual coding
        k = rice_k(S.A, S.N)
        e = int(x[n]) - pred
        uu = zigzag(e)
        if n == s0:                                   # first sample verbatim
            code = format(int(x[n]) - lo, f"0{prm.bits}b"); bw.put(int(x[n]) - lo, prm.bits)
        elif n == s0 + 1:                             # first difference raw (zig-zag, bits+2)
            code = format(uu, f"0{prm.bits + 2}b"); bw.put(uu, prm.bits + 2)
            k0 = max(uu.bit_length() - 1 - K0_OFFSET, K0_MIN)              # max(floor(log2 u1) - 1, 3)
            S.N, S.A = 1, 1 << k0                    # Rice statistics start here, known to the decoder
        else:
            qq = uu >> k
            if qq < QMAX:                             # Rice: qq zeros, a one, k low bits
                code = "0" * qq + "1" + (format(uu & ((1 << k) - 1), f"0{k}b") if k else "")
                bw.put(1, qq + 1)
                if k:
                    bw.put(uu & ((1 << k) - 1), k)
            else:                                     # escape: QMAX zeros, raw value
                code = "0" * QMAX + format(uu, f"0{prm.bits + 2}b")
                bw.put(0, QMAX); bw.put(uu, prm.bits + 2)
        xs[n] = x[n]
        res[n] = e
        A0, N0 = S.A, S.N
        if n >= s0 + 2:
            S.A += uu; S.N += 1
            if S.N >= prm.reset:
                S.A = (S.A + 1) >> 1; S.N >>= 1
        # --- predictor updates (the decoder does the same with the decoded sample)
        e1 = e2 = 0.0
        if n > s0:
            d[n] = float(xs[n] - xs[n - 1])
            e1 = d[n] - y1
            r1[n] = e1
            ln = prm.lam
            if prm.lam0 > 0.0:
                ln = min(prm.lam, 1.0 - 1.0 / (1.0 / (1.0 - prm.lam0) + prm.lgrow * (n - s0)))
            Pu = S.P @ u
            den = ln + float(u @ Pu)
            S.w += Pu / den * e1
            S.P = (S.P - np.outer(Pu, Pu) / den) / ln
            if prm.q:
                e2 = e1 - y2
                S.v[:prm.q] += prm.mu * e2 / (1e-3 + float(rh @ rh)) * rh
        if trace:
            rows.append(dict(n=n, x=int(x[n]), d=d[n], u=u.copy(), y1=y1, y2=y2, pred=pred, e=e, uu=uu, k=k,
                             A=A0, N=N0, code=code, w=S.w.copy()))
    return bw.bytes(), res, rows


if __name__ == "__main__":   # bit-exactness check against powgr.coder
    from powgr import coder as g
    rng = np.random.default_rng(1)
    fs, f0 = 3200.0, 50.0
    t = np.arange(1600) / fs
    sig = np.round(3000 * np.sin(2 * np.pi * f0 * t) + 300 * np.sin(2 * np.pi * 3 * f0 * t + 0.4)
                   + rng.normal(0, 4, t.size)).astype(np.int64)
    sig[700:760] += 1500                                    # a step to exercise large residuals
    ref = np.round(2500 * np.sin(2 * np.pi * f0 * t - 2.1) + rng.normal(0, 4, t.size)).astype(np.int64)[:, None]
    for key, prior, L in [(0, 1, 0), (1, 2, 0), (2, 2, 2)]:
        cfg = g.Cfg(p=16, ncyc=4, h=1, q=32, frame=320, key=key, prior=prior, xref=L)
        prm = Params(fs, f0, 16, p=16, C=4, h=1, L=L, q=32, frame=320, key=key, prior=prior)
        a, _ = g.encode_channel(sig, fs, cfg, f0, 16, ref=ref if L else None)
        b, _, _ = encode(sig, prm, ref if L else None)
        print(f"key={key} prior={prior} L={L}: coder {a.size} B, reference {len(b)} B, identical: {bytes(a) == b}")
        assert bytes(a) == b
    # 16 samples per cycle (T = 16): the short-term taps are limited to T - h - 1 = 14
    fs = 800.0
    t = np.arange(800) / fs
    sig = np.round(3000 * np.sin(2 * np.pi * f0 * t) + 300 * np.sin(2 * np.pi * 3 * f0 * t + 0.4)
                   + rng.normal(0, 4, t.size)).astype(np.int64)
    for key, prior in [(0, 1), (2, 2)]:
        cfg = g.Cfg(p=16, ncyc=4, h=1, q=32, frame=80, key=key, prior=prior)
        prm = Params(fs, f0, 16, p=16, C=4, h=1, L=0, q=32, frame=80, key=key, prior=prior)
        a, _ = g.encode_channel(sig, fs, cfg, f0, 16)
        b, _, _ = encode(sig, prm)
        print(f"T=16 key={key} prior={prior}: coder {a.size} B, reference {len(b)} B, identical: {bytes(a) == b}")
        assert bytes(a) == b
