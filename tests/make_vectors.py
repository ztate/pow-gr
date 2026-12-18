# SPDX-License-Identifier: MIT
"""Generate synthetic test vectors for the C coder, with the Python coder's streams as the expected output.

Synthetic data only (no dataset excerpts), so the vectors can live in the repository and run in CI:
three phase voltages and three currents at 60 Hz, sampled at 7.68 kHz (T = 128), 6 s, with harmonics,
white noise, a 40% voltage sag, a 25-degree phase jump, and a current step; plus one 24-bit channel,
and Va subsampled to 16 samples per cycle (T = 16), where the short-term taps are limited to T - h - 1.
For every channel (with the sweeps' inter-channel references) and every mode, the expected stream is
coded by powgr/coder.py and stored as its SHA-256 and length in vectors.json.

Run from the repository root:  python tests/make_vectors.py
Check (any platform, stdlib only):  python3 tests/check_vectors.py c/grcli
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

from powgr import coder as g  # noqa: E402

BASE, SMALL, MAXREF = g.H, g.SMALL, g.MAXREF
XREF = g.H.xref


def params(cfg: g.Cfg, T: int, w0, bits: int, rl: int) -> list[str]:
    """grcli parameters; floats as hex so that C and Python start from identical values."""
    h = float.hex
    return [f"p={cfg.p}", f"h={cfg.h}", f"ncyc={cfg.ncyc}", f"lam={h(cfg.lam)}", f"delta={h(cfg.delta)}",
            f"q={cfg.q}", f"mu={h(cfg.mu)}", f"frame={cfg.frame}", f"key={cfg.key}", f"prior={cfg.prior}",
            f"reset={cfg.reset}", f"adapt={int(cfg.adapt)}", f"kavg={cfg.kavg}", f"xcyc={int(cfg.xcyc)}",
            f"nbits={bits}", f"T={T}", f"w0a={h(float(w0[0]))}", f"w0b={h(float(w0[1]))}", f"rl={rl}",
            f"lam0={h(cfg.lam0)}", f"lgrow={h(cfg.lgrow)}"]

FS, F0, DUR = 7680.0, 60.0, 6.0   # 46,080 samples: past the 38,000 at which the growing forgetting factor reaches lam


def signals() -> tuple[np.ndarray, list[int]]:
    rng = np.random.default_rng(20261203)
    n = int(FS * DUR)
    t = np.arange(n) / FS
    ph = np.where(t >= 1.2, np.deg2rad(25), 0.0)                       # phase jump at 1.2 s
    sag = np.where((t >= 0.6) & (t < 0.7), 0.6, 1.0)                    # 40% sag, 0.6-0.7 s
    chans, bits = [], []
    for k in range(3):                                                  # voltages, 16-bit
        a = -2 * np.pi * k / 3
        v = 20000 * sag * (np.sin(2 * np.pi * F0 * t + a + ph) + 0.03 * np.sin(3 * (2 * np.pi * F0 * t + a + ph))
                           + 0.02 * np.sin(5 * (2 * np.pi * F0 * t + a + ph)))
        chans.append(np.round(v + rng.normal(0, 2.0, n))); bits.append(16)
    step = np.where(t >= 1.5, 1.4, 1.0)                                 # load step at 1.5 s
    for k in range(3):                                                  # currents, 16-bit
        a = -2 * np.pi * k / 3 - np.deg2rad(30)
        i = 6000 * step * (np.sin(2 * np.pi * F0 * t + a) + 0.1 * np.sin(5 * (2 * np.pi * F0 * t + a)))
        chans.append(np.round(i + rng.normal(0, 3.0, n))); bits.append(16)
    x = np.stack(chans, axis=1).astype(np.int64)
    x24 = np.round(256 * x[:, 0] + rng.normal(0, 40.0, n)).astype(np.int64)   # 24-bit variant of Va
    return np.column_stack([x, x24]), bits + [24]


def configs(T: int):
    n01 = max(64, 64 * int(round(FS * 0.1 / 64)))
    n02 = max(64, 64 * int(round(FS * 0.02 / 64)))
    yield "stateful", dataclasses.replace(BASE, key=0, prior=1, frame=10 ** 9)
    yield "ind-0.1s", dataclasses.replace(BASE, key=1, prior=2, frame=n01)
    yield "ind-20ms", (dataclasses.replace(SMALL, key=1, prior=0, frame=n02) if n02 < 2 * T
                       else dataclasses.replace(BASE, key=1, prior=2, frame=n02))
    yield "key-1s", dataclasses.replace(BASE, key=10, prior=2, frame=n01)
    yield "stateful-xcyc", dataclasses.replace(BASE, key=0, prior=1, frame=10 ** 9, xcyc=True)


def main() -> None:
    X, bits = signals()
    T, w0 = g._args(g.Cfg(), FS, F0)
    n = X.shape[0]
    cases = []
    for c in range(X.shape[1]):
        # references: nearest earlier channels among the six 16-bit ones; the 24-bit channel has none
        rc = list(range(c - 1, max(c - 1 - MAXREF, -1), -1)) if c < 6 else []
        ref = X[:, rc] if rc else None
        rd = g._refd(ref, n, XREF) if ref is not None else np.zeros((n, 0))
        name = f"ch{c}.bin.gz"
        raw = np.array([n, rd.shape[1]], "<i8").tobytes() + X[:, c].astype("<i8").tobytes() \
            + np.ascontiguousarray(rd, "<f8").tobytes()
        (HERE / name).write_bytes(gzip.compress(raw, 9, mtime=0))
        for mode, cfg in configs(T):
            cfg = dataclasses.replace(cfg, xref=XREF)
            st, nfr = g.encode_channel(X[:, c], FS, cfg, F0, bits[c], ref=ref)
            assert np.array_equal(g.decode_channel(st, n, FS, cfg, F0, bits[c], ref=ref), X[:, c])
            cases.append({"input": name, "channel": c, "bits": bits[c], "mode": mode, "refs": len(rc),
                          "params": params(cfg, T, w0, bits[c], XREF if ref is not None else 0),
                          "bytes": int(st.size), "sha256": hashlib.sha256(st.tobytes()).hexdigest()})
    # 16 samples per cycle (Va subsampled by 8, T = 16): exercises the short-term tap limit p <= T - h - 1
    fs16 = FS / 8
    x16 = X[::8, 0]
    n16 = x16.size
    T16, w16 = g._args(g.Cfg(), fs16, F0)
    name = "ch_16spc.bin.gz"
    raw = np.array([n16, 0], "<i8").tobytes() + x16.astype("<i8").tobytes()
    (HERE / name).write_bytes(gzip.compress(raw, 9, mtime=0))
    for mode, cfg in (("stateful", dataclasses.replace(BASE, key=0, prior=1, frame=10 ** 9)),
                      ("key-1s", dataclasses.replace(BASE, key=10, prior=2, frame=96))):
        st, nfr = g.encode_channel(x16, fs16, cfg, F0, 16)
        assert np.array_equal(g.decode_channel(st, n16, fs16, cfg, F0, 16), x16)
        cases.append({"input": name, "channel": 0, "bits": 16, "mode": mode + "-16spc", "refs": 0,
                      "params": params(cfg, T16, w16, 16, 0),
                      "bytes": int(st.size), "sha256": hashlib.sha256(st.tobytes()).hexdigest()})
    (HERE / "vectors.json").write_text(json.dumps({"fs": FS, "f0": F0, "samples": n, "cases": cases}, indent=1),
                                       encoding="utf-8")
    print(len(cases), "cases;", sum(f.stat().st_size for f in HERE.glob("ch*.bin.gz")) // 1024, "kB of inputs")


if __name__ == "__main__":
    main()
