"""Measure activation ranges with the original Italian ONNX and widget inputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt


def source(directory):
    raw = (directory / "kitten_tts_2_nano_it.onnx").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "eb62fe46239893884f0125eb5be738f11727136f861df5881013dbd2a3ff883b"
    ):
        raise ValueError("Unsupported source revision")
    return onnx.load_from_string(raw)


def calibrate(directory, out):
    out.mkdir(exist_ok=True, parents=True)
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    if (
        hashlib.sha256((directory / "voices_it.npz").read_bytes()).hexdigest()
        != "314a0321a0764c0af60b59b71db4b2df276eb0013a797e51a03fabec6fcb9355"
    ):
        raise ValueError("Unsupported voice pack revision")
    model = source(directory)
    g = model.graph
    # Keep real generator activations. Never expose the held-out phrases to calibration.
    selected = {
        i: n.output[0]
        for i, n in enumerate(g.node)
        if n.op_type
        in (
            "Conv",
            "ConvTranspose",
            "Add",
            "Gemm",
            "LayerNormalization",
            "MatMul",
            "LeakyRelu",
            "LSTM",
        )
        and not (2276 < i < 2350)
        and not (2353 < i < 2407)
        or i
        in (
            171,
            249,
            1316,
            1356,
            1396,
            1436,
            1907,
            1981,
            2054,
            2127,
            2200,
            2407,
            3134,
            3877,
        )
        or (i < 1300 and (i - 347) % 84 in (0, 19) and i >= 347)
        or (i > 1490 and n.op_type == "Mul" and g.node[i - 2].op_type == "Add")
    }
    for n in g.node:
        if n.op_type == "RandomNormalLike":
            n.attribute.append(onnx.helper.make_attribute("seed", 42.0))
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    for name in selected.values():
        v = g.output.add()
        v.name = name
    session = rt.InferenceSession(
        model.SerializeToString(), opt, providers=["CPUExecutionProvider"]
    )
    scales = {}
    peaks = {}
    voices = np.load(directory / "voices_it.npz")
    qstyle = max(float(abs(v).max()) for v in voices.values()) / 127
    tests = []
    for j, c in enumerate(cases):
        for voice in ("francesca", "alessandro", "giorgio", "davide"):
            ids = np.array(c["ids"], dtype=np.int64)[None, :]
            style = voices[voice][ids.size - 1 : ids.size].astype("f")
            feed = {
                "input_ids": ids,
                "style": style,
                "speed": np.array([c["speed"]], dtype="f"),
            }
            if not c["test"]:
                for i, x in zip(selected, session.run(list(selected.values()), feed)):
                    if x.dtype != np.float32:
                        continue
                    if i >= 2407 and x.ndim == 3 and x.shape[1] in (48, 96, 192):
                        # Preserve channel detail on the two residual paths of the generator.
                        a = np.abs(x)
                        pk = a.max(-1)[0]
                        peaks[i] = np.maximum(peaks.get(i, 0), pk)
                    a = np.abs(x.ravel())
                    peak = float(a.max())
                    if a.size > 5000:
                        k = int(a.size * 0.9999)
                        peak = float(np.partition(a, k)[k])
                    scales[i] = max(scales.get(i, 0), peak / 127)
            else:
                key = f"{j}-{voice}"
                with (out / (key + ".in")).open("wb") as f:
                    np.array([ids.size, *ids[0]], "<i4").tofile(f)
                    np.rint(style / qstyle).clip(-127, 127).astype("i1").tofile(f)
                tests.append(
                    {
                        "key": key,
                        "text": c["text"],
                        "tokens": ids.size,
                    }
                )
        print(j, c["text"], flush=True)
    np.savez(out / "peaks.npz", **{str(k): v for k, v in peaks.items()})
    (out / "scales.json").write_text(json.dumps({**scales, "style": qstyle}, indent=1))
    (out / "test.json").write_text(json.dumps(tests, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    calibrate(*map(Path, sys.argv[1:]))
