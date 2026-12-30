"""Only resources needed at runtime. Transfer sizes use per-file gzip -9."""

import gzip
import hashlib
import json
import sys
from pathlib import Path


def measure(onnx, lite):
    result = {}
    files = {}
    for key, path, wasm in [
        ("onnx", onnx, "ort-wasm-simd-threaded.wasm"),
        ("tflite", lite, "kitten.wasm"),
    ]:
        model = (
            [path / "kitten-it.tflite"]
            if key == "tflite"
            else [onnx / f"nano-it-{i}.onnx" for i in range(1, 5)]
        )
        assets = {"wasm": [path / wasm], "model": model}
        assets["profiles"] = [
            path / f"{voice}.bin"
            for voice in ["francesca", "alessandro", "giorgio", "davide"]
        ]
        assets["js_vocab"] = [*sorted(path.glob("*.mjs")), path / "vocab.json"]
        result[key] = {}
        files[key] = {}
        for group, items in assets.items():
            size = [0, 0]
            for f in items:
                b = f.read_bytes()
                zipped = len(gzip.compress(b, compresslevel=9, mtime=0))
                size[0] += len(b)
                size[1] += zipped
                files[key][f.name] = {
                    "sha256": hashlib.sha256(b).hexdigest(),
                    "bytes": len(b),
                    "gzip": zipped,
                }
            result[key][group] = size
        result[key]["total"] = [sum(x) for x in zip(*result[key].values(), strict=True)]
        result[key]["wasm_model"] = [
            sum(x) for x in zip(result[key]["wasm"], result[key]["model"], strict=True)
        ]
    print(json.dumps({"raw_and_gzip": result, "files": files}, indent=2))


if __name__ == "__main__":
    measure(*map(Path, sys.argv[1:]))
