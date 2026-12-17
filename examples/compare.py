# SPDX-License-Identifier: MIT
"""Code a synthetic three-phase record with GR and the published coders, every 0.1 s frame independent.

Run from the repository root: python examples/compare.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines import published  # noqa: E402
from powgr import coder  # noqa: E402

fs, f0, n = 7680.0, 60.0, 15360                     # 2 s, 128 samples per cycle
rng = np.random.default_rng(0)
t = np.arange(n) / fs
x = np.column_stack([np.round(20000 * np.sin(2 * np.pi * f0 * t - 2 * np.pi * k / 3)
                              + 600 * np.sin(2 * np.pi * 5 * f0 * t - 2 * np.pi * k / 3) + rng.normal(0, 2, n))
                     for k in range(3)]).astype(np.int64)
frame, T = coder.frame_samples(fs, 0.1), int(round(fs / f0))

streams, bits = coder.encode(x, fs, f0, 16, mode="independent", frame_s=0.1)
assert np.array_equal(coder.decode(streams, n, fs, f0, 16, mode="independent", frame_s=0.1), x)
print(f"{'gr (independent)':18s} {bits / x.size:5.2f} bits/sample, decoded exactly")
for name in published.ALL:
    b, ok = published.run_record(x, name, frame, T, 16)
    assert ok, name
    print(f"{name:18s} {b / x.size:5.2f} bits/sample, decoded exactly")
