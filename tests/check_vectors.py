# SPDX-License-Identifier: MIT
"""Check the C coder against the Python coder's streams (stdlib only; runs in CI on Arm and x86).

Usage: python3 tests/check_vectors.py <path to grcli>
Exit status 0 only if every stream matches the Python coder (SHA-256) and decodes back to its input.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    grcli = str(Path(sys.argv[1]).resolve())
    spec = json.loads((HERE / "vectors.json").read_text(encoding="utf-8"))
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in sorted({c["input"] for c in spec["cases"]}):
            (td / name[:-3]).write_bytes(gzip.decompress((HERE / name).read_bytes()))
        for c in spec["cases"]:
            inp, out = td / c["input"][:-3], td / "out.gr"
            enc = subprocess.run([grcli, "enc", str(inp), str(out)] + c["params"], capture_output=True, text=True)
            st = out.read_bytes() if out.exists() else b""
            dec = subprocess.run([grcli, "dec", str(inp), str(out)] + c["params"], capture_output=True, text=True)
            ok = (hashlib.sha256(st).hexdigest() == c["sha256"] and len(st) == c["bytes"]
                  and dec.stdout.strip() == "ok" and enc.returncode == 0)
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} ch{c['channel']} ({c['bits']}-bit, {c['refs']} refs) {c['mode']:14s} "
                  f"{len(st):7d} bytes (expected {c['bytes']})" + ("" if ok else f" {enc.stderr.strip()}"))
    print(f"{platform.machine()}: {len(spec['cases']) - bad}/{len(spec['cases'])} streams bit-exact with the Python coder")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
