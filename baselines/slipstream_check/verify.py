# SPDX-License-Identifier: MIT
"""Check the Slipstream port (baselines/published.py) against the reference Go code, v1.0.0.

Synthetic three-channel records are coded by both encoders at message lengths that exercise every path
of the reference encoder (varint for <= 16 samples, Simple-8b above, gzip above 4096 samples):
  * messages that are not gzip'd must be byte-identical;
  * gzip'd messages must have identical headers and identical uncompressed payloads (the Go code uses
    klauspost/compress, the port zlib, so compressed sizes may differ slightly);
  * the reference decoder must reproduce the samples from its own messages and from the port's.

Build the harness (Go >= 1.17), then run from the repository root:
  (cd baselines/slipstream_check && go build -o slipstream_ref .)
  python baselines/slipstream_check/verify.py baselines/slipstream_check/slipstream_ref
"""
import gzip
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines import published as sc  # noqa: E402


def read_msgs(path: Path) -> list:
    b, out, p = path.read_bytes(), [], 0
    while p < len(b):
        (n,) = struct.unpack_from("<I", b, p)
        out.append(b[p + 4:p + 4 + n])
        p += 4 + n
    return out


def body_start(m: bytes) -> int:
    p = 24                       # after UUID and timestamp: the varint sample count
    while m[p] >= 0x80:
        p += 1
    return p + 1


def record(fs: int, f0: float, seconds: float, amp: float, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    return np.column_stack([np.round(amp * np.sin(2 * np.pi * f0 * t - 2 * np.pi * k / 3)
                                     + 0.05 * amp * np.sin(2 * np.pi * 5 * f0 * t) + rng.normal(0, sigma, t.size))
                            for k in range(3)]).astype(np.int64)


def check(harness: str, X: np.ndarray, fs: int, frame: int) -> list:
    n, ch = X.shape
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw = np.concatenate([np.array([n, ch, fs, frame], "<i4"), X.astype("<i4").ravel()])
        (td / "in.bin").write_bytes(raw.tobytes())
        r1 = subprocess.run([harness, "encode", str(td / "in.bin"), str(td / "go.msg")], capture_output=True, text=True)
        go = read_msgs(td / "go.msg")
        py = [sc.slipstream_encode(X[a:a + frame], frame) for a in range(0, n, frame)]
        (td / "py.msg").write_bytes(b"".join(struct.pack("<I", len(m)) + m for m in py))
        r2 = subprocess.run([harness, "decode", str(td / "in.bin"), str(td / "py.msg")], capture_output=True, text=True)
    errs = []
    if len(go) != len(py):
        errs.append(f"message count {len(go)} vs {len(py)}")
    for g, p, a in zip(go, py, range(0, n, frame)):
        if min(frame, n - a) > sc.SLIP_GZIP_MIN:
            h = body_start(g)
            if g[:h] != p[:h] or gzip.decompress(g[h:]) != gzip.decompress(p[h:]):
                errs.append(f"gzip'd message at sample {a} differs before compression")
        elif g != p:
            errs.append(f"message at sample {a} differs")
    for who, r in (("reference round trip", r1), ("reference decoding the port", r2)):
        if r.stdout.strip() != "ok mismatched_values=0":
            errs.append(f"{who}: {r.stdout.strip()} {r.stderr.strip()[:200]}")
    return errs


def main() -> None:
    harness = str(Path(sys.argv[1]).resolve())
    bad = 0
    for fs, f0, amp, sigma in ((7680, 60.0, 20000, 2.0), (12800, 50.0, 3_000_000, 40.0)):   # 16- and 24-bit-like
        X = record(fs, f0, 3.0, amp, sigma, seed=fs)
        for frame in (8, 16, 17, 64, 768, 4096, 4097, 10240):
            errs = check(harness, X, fs, frame)
            bad += bool(errs)
            print(f"fs {fs:5d} Hz, {frame:5d}-sample messages: " + ("ok" if not errs else "; ".join(errs[:3])))
    if bad:
        sys.exit(f"{bad} configurations differ from the reference")
    print("the port matches the reference code")


if __name__ == "__main__":
    main()
