"""Export the standalone model release.

Usage: package.py UPSTREAM MODEL.tflite DESTINATION

A voice has one row of 256 values per token count. Each column is stored as
16-bit codes with its own offset and step, two float32 rows ahead of the table.
Eight bits are audible here and can change token durations.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from convert import MAX_TOKENS

VOICES = ("francesca", "alessandro", "giorgio", "davide")


def pack(rows):
    low = rows.min(0)
    step = np.maximum((rows.max(0) - low) / 65535, 1e-12)
    codes = np.rint((rows - low) / step).astype("<u2")
    return np.stack([low, step]).astype("<f4").tobytes() + codes.tobytes()


def package(source, model, dest):
    root = Path(__file__).resolve().parents[1]
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "vocab.json", dest / "vocab.json")
    shutil.copyfile(model, dest / "kitten-it.tflite")
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(root / name, dest / name)
    raw = (source / "voices_it.npz").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "314a0321a0764c0af60b59b71db4b2df276eb0013a797e51a03fabec6fcb9355"
    ):
        raise ValueError("Unsupported voice pack revision")
    with np.load(source / "voices_it.npz") as profiles:
        for name in VOICES:
            assert profiles[name].shape == (510, 256)
            rows = profiles[name][:MAX_TOKENS].astype("f8")
            (dest / (name + ".bin")).write_bytes(pack(rows))
    files = ["kitten-it.tflite", "vocab.json", *(v + ".bin" for v in VOICES)]
    checks = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in files}
    (dest / "sha256.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
