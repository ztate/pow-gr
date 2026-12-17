# SPDX-License-Identifier: MIT
"""Round trip on a synthetic three-phase record in the paper's three streaming modes.

Run from the repository root: python examples/roundtrip.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from powgr import coder  # noqa: E402

fs, f0, n = 7680.0, 60.0, 15360                     # 2 s, 128 samples per cycle
rng = np.random.default_rng(0)
t = np.arange(n) / fs
x = np.column_stack([np.round(20000 * np.sin(2 * np.pi * f0 * t - 2 * np.pi * k / 3)
                              + 600 * np.sin(2 * np.pi * 5 * f0 * t - 2 * np.pi * k / 3) + rng.normal(0, 2, n))
                     for k in range(3)]).astype(np.int64)

for mode in coder.MODES:
    streams, bits = coder.encode(x, fs, f0, 16, mode=mode, frame_s=0.1)
    y = coder.decode(streams, n, fs, f0, 16, mode=mode, frame_s=0.1)
    assert np.array_equal(x, y)
    print(f"{mode:12s} {bits / x.size:5.2f} bits/sample (16 uncompressed), decoded exactly")
