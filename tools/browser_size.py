"""Size of each browser speech package. Only files needed at runtime, gzip -9 per file.
A browser downloads one of the two WASM builds. Count the larger one.

python tools/browser_size.py onnx=DIR v0.1.0=DIR v0.2.0=DIR
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

VOICES = ("francesca", "alessandro", "giorgio", "davide")


def measure(folder):
    groups = {
        "wasm": [max(folder.glob("*.wasm"), key=lambda f: f.stat().st_size)],
        "model": sorted([*folder.glob("*.onnx"), *folder.glob("*.tflite")]),
        "profiles": [folder / f"{voice}.bin" for voice in VOICES],
        "js_vocab": [*sorted(folder.glob("*.mjs")), folder / "vocab.json"],
    }
    files = {}
    totals = {}
    for group, items in groups.items():
        if not items:
            raise FileNotFoundError(f"{folder}: no {group}")
        for f in items:
            data = f.read_bytes()
            files[f.name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "gzip": len(gzip.compress(data, compresslevel=9, mtime=0)),
            }
        totals[group] = {
            k: sum(files[f.name][k] for f in items) for k in ("bytes", "gzip")
        }
    totals["total"] = {k: sum(x[k] for x in files.values()) for k in ("bytes", "gzip")}
    return {"totals": totals, "files": files}


if __name__ == "__main__":
    packages = dict(x.split("=", 1) for x in sys.argv[1:])
    print(json.dumps({k: measure(Path(v)) for k, v in packages.items()}, indent=2))
