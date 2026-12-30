"""Export the standalone model release. Use the same length cap as the encoder."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def package(source, run, dest):
    root = Path(__file__).resolve().parents[1]
    dest.mkdir(parents=True, exist_ok=True)
    for f in (
        source / "vocab.json",
        run / "kitten-it.tflite",
        root / "LICENSE",
        root / "NOTICE",
    ):
        shutil.copyfile(f, dest / f.name)
    scale = json.loads((run / "scales.json").read_text())["style"]
    with np.load(source / "voices_it.npz") as profiles:
        for name in ("francesca", "alessandro", "giorgio", "davide"):
            v = profiles[name]
            assert v.shape == (510, 256)
            np.rint(v[:153].astype("f") / scale).clip(-127, 127).astype("i1").tofile(
                dest / (name + ".bin")
            )
    files = [
        "kitten-it.tflite",
        "vocab.json",
        "francesca.bin",
        "alessandro.bin",
        "giorgio.bin",
        "davide.bin",
    ]
    checks = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in files}
    (dest / "sha256.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
