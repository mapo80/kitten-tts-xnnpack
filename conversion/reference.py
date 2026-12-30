"""Record what the original ONNX computes, for the parity tests.

Usage: reference.py UPSTREAM OUTPUT [WEIGHTS]
Give the same WEIGHTS as to convert.py. The ONNX graph then uses the same
integers and any difference comes from the runtime alone.

ONNX Runtime must not optimize the graph here. Its default level replaces three
DequantizeLinear + MatMul pairs with an approximate operator. The pitch changes
slightly, the phase drifts and samples no longer line up.
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
from convert import MAX_TOKENS, SPEED, Converter, source
from onnx import helper, numpy_helper
from onnx.utils import Extractor

VOICES = ("francesca", "alessandro", "giorgio", "davide")
TRACED = "11-francesca"


def noise(count):
    """The deterministic sequence of Kernel::Noise."""
    table = np.random.default_rng(42).standard_normal(4096)
    out = np.empty(count, "f4")
    state = 42
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = table[state >> 20]
    return out


def session(model, inputs, outputs):
    opt = rt.SessionOptions()
    opt.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = 4
    opt.log_severity_level = 3  # errors only
    raw = model.SerializeToString()
    run = rt.InferenceSession(raw, opt, providers=["CPUExecutionProvider"])
    return lambda *x: run.run(outputs, dict(zip(inputs, x, strict=True)))


def unfold(model):
    """DequantizeLinear takes one scale axis. Expand weights that use two."""
    g = model.graph
    tensors = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == "DequantizeLinear" and tensors[n.input[1]].ndim == 2:
            x = tensors[n.input[0]] * tensors[n.input[1]][..., None]
            g.initializer.append(numpy_helper.from_array(x.astype("f4"), n.output[0]))
            n.op_type = "Identity"  # keep the node numbers
            n.input[:] = [n.output[0]]
            n.output[:] = [n.output[0] + "_unused"]
            del n.attribute[:]


def layout(x, node, kind):
    """ONNX node output to [time, channels]."""
    if kind == "LSTM":  # [time, direction, 1, channels]
        return x[:, :, 0].reshape(len(x), -1)
    if x.ndim == 3 and (174 <= node <= 188 or 1495 <= node):
        return x[0].T
    return x.reshape(-1, x.shape[-1])


def main(directory, out, replacements=None):
    (out / "tensors").mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    voices = np.load(directory / "voices_it.npz")
    model = source(directory, replacements)
    unfold(model)
    encode = session(
        Extractor(model).extract_model(["input_ids", "style", "speed"], ["durations"]),
        ["input_ids", "style", "speed"],
        ["durations"],
    )
    # Replace the random node with an input. Trace every node the converter names.
    g = model.graph
    kinds = [n.op_type for n in g.node]
    names = [n.output[0] for n in g.node]
    converter = Converter(directory, replacements)
    converter.export()
    traced = sorted(
        {
            int(t.name)
            for graph in converter.model.subgraphs
            for t in graph.tensors
            if t.name and t.name.isdigit()
        }
        - {names.index("waveform") - 2}
    )
    random = next(n for n in g.node if n.op_type == "RandomNormalLike")
    projection = converter.wgt(2350).ravel()
    for n in g.node:
        for k, x in enumerate(n.input):
            if x == random.output[0]:
                n.input[k] = "noise"
    g.node.remove(random)
    shape = [1, None, len(projection)]
    g.input.append(
        helper.make_tensor_value_info("noise", onnx.TensorProto.FLOAT, shape)
    )
    inputs = ["input_ids", "style", "speed", "noise"]
    synthesize = session(model, inputs, ["waveform"])
    g.output.extend(onnx.ValueInfoProto(name=names[i]) for i in traced)
    trace = session(model, inputs, [names[i] for i in traced])

    records = []
    for number, case in enumerate(cases):
        ids = np.array([case["ids"]], "<i8")
        assert ids.size <= MAX_TOKENS and np.isclose(case["speed"], SPEED)
        for voice in VOICES:
            style = voices[voice][ids.size - 1 : ids.size].astype("f")
            feed = [ids, style, np.array([SPEED], "f")]
            durations = encode(*feed)[0]
            key = f"{number}-{voice}"
            record = {
                "key": key,
                "ids": case["ids"],
                "style": style[0].tolist(),
                "durations": durations.tolist(),
                "waveform": case["test"],
            }
            records.append(record)
            if not case["test"]:
                continue
            # One normal sample per channel has the same projection as nine.
            z = noise(int(durations.sum()) * 600)[:, None]
            feed.append((z * projection / np.linalg.norm(projection))[None].astype("f"))
            with (out / (key + ".in")).open("wb") as f:  # for the native runner
                np.array([ids.size, *ids[0]], "<i4").tofile(f)
                style.astype("<f4").tofile(f)
            wave = synthesize(*feed)[0]
            wave.astype("<f4").tofile(out / (key + ".f32"))
            if key == TRACED:
                record["tensors"] = {}
                for i, x in zip(traced, trace(*feed), strict=True):
                    x = layout(x, i, kinds[i])
                    step = 1 + len(x) // 2000  # thin out long signals
                    x[::step].astype("<f4").tofile(out / "tensors" / f"{i}.f32")
                    record["tensors"][i] = [*x.shape, step]
        print(number, case["text"], flush=True)
    (out / "cases.json").write_text(json.dumps(records))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
