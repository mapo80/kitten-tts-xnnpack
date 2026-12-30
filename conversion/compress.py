"""Re-quantize the pinned Italian checkpoint with coarser integer steps for entropy coding.

    compress.py <upstream directory> <steps.json> <output directory>

The upstream weights are signed bytes with one step per output channel. A layer listed in steps.json
gets a step that many times larger. The rounding is chosen on calibration activations so that the
errors of a filter cancel in its output, and prefers integers that cost fewer bits. Layers that are
not listed keep the upstream integers exactly. Nothing is clipped.

Writes weights.npz (<name>/q integers in upstream layout, <name>/scale float32) and weights.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent
VOICES = ("francesca", "alessandro", "giorgio", "davide")
LONGEST = 153  # tokens accepted by the encoder
CLASSES = 32  # spread classes sharing one probability table


# --- source graph -----------------------------------------------------------------------------


def layers(graph):
    """Upstream integer weights with their step, consumers and channel axis."""
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    users = defaultdict(list)
    for i, n in enumerate(graph.node):
        for slot, x in enumerate(n.input):
            users[x].append((i, n.op_type, slot))
    out = {}
    for n in graph.node:
        if n.op_type == "DequantizeLinear":
            q, scale = init[n.input[0]], init[n.input[1]]
            axis = n.attribute[0].i
            out[n.input[0].removesuffix("_q")] = {
                "q": q,
                "scale": scale,
                "axis": axis,
                "users": users[n.output[0]],
            }
    return out


def expand(q, scale, axis):
    shape = [1] * q.ndim
    shape[axis] = -1
    return q.astype("f4") * scale.reshape(shape)


# --- calibration ------------------------------------------------------------------------------


class Moments:
    """Second moments of the inputs of every selected filter."""

    def __init__(self, seed=0):
        self.sums = {}
        self.rng = np.random.default_rng(seed)

    def add(self, key, rows, weight):
        rows = rows.astype("f4")
        if len(rows) > 3000:
            rows = rows[self.rng.choice(len(rows), 3000, False)]
        total, count = self.sums.get(key, (0, 0))
        self.sums[key] = total + weight * (rows.T @ rows), count + weight * len(rows)

    def windows(self, x, kernel, dilation, pad, stride):
        """Every input window of a 1-D convolution, flattened like its weights."""
        x = np.pad(x, ((0, 0), (pad, pad)))
        t = np.arange(0, x.shape[1] - dilation * (kernel - 1), stride)
        if len(t) > 3000:
            t = np.sort(self.rng.choice(t, 3000, False))
        w = x[:, t[:, None] + dilation * np.arange(kernel)]
        return w.transpose(1, 0, 2).reshape(len(t), -1)

    def matrix(self, key):
        total, count = self.sums[key]
        return total / count


def calibrate(model, chosen, voices, sentences):
    graph = model.graph
    nodes = list(graph.node)
    wanted = set()
    for layer in chosen.values():
        for i, op, _ in layer["users"]:
            if op != "Gemm":
                wanted.add(nodes[i].input[0])
            if op == "LSTM":
                wanted.add(nodes[i].output[0])
    for n in nodes:
        if n.op_type == "RandomNormalLike":
            n.attribute.append(helper.make_attribute("seed", 42.0))
    wanted = sorted(wanted)
    for name in wanted:
        graph.output.append(onnx.ValueInfoProto(name=name))
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    # The default optimizer replaces some products with approximate kernels.
    options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = rt.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    moments = Moments()
    for j, sentence in enumerate(sentences):
        ids = np.array(sentence["ids"], "i8")
        style = voices[VOICES[j % 4]][ids.size - 1].astype("f4")
        feed = {
            "input_ids": ids[None],
            "style": style[None],
            "speed": np.array([1.06], "f4"),
        }
        x = dict(zip(wanted, session.run(wanted, feed)))
        # Very short replies are the hardest case and hold few samples.
        weight = 5.0 if ids.size < 22 else 1.0
        for name, layer in chosen.items():
            for i, op, slot in layer["users"]:
                n = nodes[i]
                a = {v.name: helper.get_attribute_value(v) for v in n.attribute}
                if op == "MatMul":
                    v = x[n.input[0]]
                    moments.add(name, v.reshape(-1, v.shape[-1]), weight)
                elif op == "Conv":
                    shape = layer["q"].shape[2], a["dilations"][0], a["pads"][0]
                    v = moments.windows(x[n.input[0]][0], *shape, a["strides"][0])
                    moments.add(name, v, weight)
                elif op == "ConvTranspose":
                    # Each output phase sees the current and the previous frame.
                    v = np.pad(x[n.input[0]][0], ((0, 0), (1, 1)))
                    moments.add(name, np.concatenate([v[:, 1:], v[:, :-1]]).T, weight)
                elif op == "LSTM" and slot == 1:
                    moments.add(name, x[n.input[0]][:, 0], weight)
                elif op == "LSTM":
                    h = x[n.output[0]][:, :, 0]
                    zero = np.zeros((1, h.shape[2]), "f4")
                    moments.add(name + "|0", np.concatenate([zero, h[:-1, 0]]), weight)
                    moments.add(name + "|1", np.concatenate([h[1:, 1], zero]), weight)
        if j % 40 == 0:
            print(f"calibration {j}/{len(sentences)}", flush=True)
    return moments


# --- rounding ---------------------------------------------------------------------------------


def spread_class(q):
    rms = np.sqrt((q.astype("f4") ** 2).mean(1) + 1e-3)
    return np.clip(np.rint(np.log2(rms) * 2) + 8, 0, CLASSES - 1).astype(int)


def round_rows(w, h, step, damp=0.01, sweeps=3):
    """Integers q (rows x inputs) minimising (w-q*step) h (w-q*step)' + lambda * bits."""
    w, step = w.astype("f4"), np.asarray(step, "f4")[:, None]
    h = h.astype("f4").copy()
    d = len(h)
    h[np.diag_indices(d)] += damp * float(np.mean(np.diag(h))) + 1e-12
    diagonal = np.diag(h).copy()
    # First pass: round one input at a time and move its error to the inputs still open.
    order = np.argsort(-diagonal)
    inverse = np.linalg.inv(h[np.ix_(order, order)].astype("f8"))
    u = np.linalg.cholesky((inverse + inverse.T) / 2).T.astype("f4")
    rest, q = w[:, order].copy(), np.empty_like(w)
    for a in range(0, d, 64):
        b = min(a + 64, d)
        errors = np.empty((len(w), b - a), "f4")
        for j in range(a, b):
            q[:, j : j + 1] = np.rint(rest[:, j : j + 1] / step)
            e = (rest[:, j : j + 1] - q[:, j : j + 1] * step) / u[j, j]
            errors[:, j - a : j - a + 1] = e
            rest[:, j:b] -= e * u[j : j + 1, j:b]
        rest[:, b:] -= errors @ u[a:b, b:]
    q = q[:, np.argsort(order)]
    # Then revisit every integer, charging the measured cost of its value. The exchange rate is
    # the slope of the rate-distortion curve at this step, with the variance left after compensation.
    variance = float(np.exp(np.mean(-2 * np.log(np.diag(u)))))
    price = 2 * np.log(2) / 12 * variance * step[:, 0] ** 2
    gradient = (w - q * step) @ h
    row = np.arange(len(w))
    for _ in range(sweeps):
        group = spread_class(q)
        top = int(abs(q).max()) + 2
        table = np.full((CLASSES, 2 * top + 1), 0.02)
        for g in set(group):
            values = (q[group == g] + top).astype(int).ravel()
            table[g] += np.bincount(values, minlength=2 * top + 1)
        bits = -np.log2(table / table.sum(1, keepdims=True))[group]
        changed = 0
        for j in range(d):
            now = np.clip(q[:, j].astype(int), 1 - top, top - 1) + top
            g = gradient[:, j] * step[:, 0]
            curve = diagonal[j] * step[:, 0] ** 2
            up = curve - 2 * g + price * (bits[row, now + 1] - bits[row, now])
            down = curve + 2 * g + price * (bits[row, now - 1] - bits[row, now])
            move = np.where((up < down) & (up < 0), 1, np.where(down < 0, -1, 0))
            k = np.flatnonzero(move)
            if len(k):
                q[k, j] += move[k]
                gradient[k] -= (move[k] * step[k, 0])[:, None] * h[j : j + 1]
                changed += len(k)
        if changed < 2e-3 * q.size:
            break
    return q.astype("i2")


def requantize(name, layer, factor, moments, styles):
    w = expand(layer["q"], layer["scale"], layer["axis"])
    step = layer["scale"] * factor
    node, op, slot = layer["users"][0]
    if op == "Gemm":
        # Style projections only ever see the rows of the four voice profiles, so the
        # calibration covers their whole domain. New profiles need a new conversion.
        x = styles[:, :128] if node >= 1908 else styles[:, 128:]
        return round_rows(w, x.T @ x / len(x), step, 1e-4, 6)
    if op == "MatMul":
        return round_rows(w.T, moments.matrix(name), step).T
    if op == "Conv":
        return round_rows(w.reshape(len(w), -1), moments.matrix(name), step).reshape(
            w.shape
        )
    if op == "LSTM":
        keys = [name, name] if slot == 1 else [name + "|0", name + "|1"]
        return np.stack(
            [round_rows(w[d], moments.matrix(keys[d]), step) for d in (0, 1)]
        )
    assert op == "ConvTranspose"
    inputs, channels, kernel = w.shape
    stride = kernel // 2
    taps = np.concatenate([w[:, :, :stride], w[:, :, stride:]]).transpose(1, 2, 0)
    q = round_rows(
        taps.reshape(channels * stride, -1),
        moments.matrix(name),
        np.repeat(step, stride),
    )
    q = q.reshape(channels, stride, 2, inputs)
    return np.concatenate([q[:, :, 0], q[:, :, 1]], 1).transpose(2, 0, 1)


# --- size -------------------------------------------------------------------------------------


def entropy_bytes(found, codes):
    """Ideal static entropy code: one table per spread class, one class byte per channel."""
    histogram = defaultdict(lambda: defaultdict(int))
    size = 0
    for name, layer in found.items():
        q = np.moveaxis(codes.get(name, layer["q"]), layer["axis"], 0)
        if layer["users"][0][1] == "LSTM":
            q = codes.get(name, layer["q"])
            q = q.reshape(-1, 1, q.shape[-1])
        q = q.reshape(len(q), -1)
        group = spread_class(q)
        size += len(q)
        for g in set(group):
            for v, n in zip(*np.unique(q[group == g], return_counts=True)):
                histogram[g][v] += int(n)
    for table in histogram.values():
        n = np.array(list(table.values()), "f8")
        size += -(n * np.log2(n / n.sum())).sum() / 8 + 2.5 * len(n)
    return size


def main(source, steps, out):
    sys.path.insert(0, str(HERE))
    raw = (source / "kitten_tts_2_nano_it.onnx").read_bytes()
    model = onnx.load_from_string(raw)
    found = layers(model.graph)
    steps = json.loads(steps.read_text())
    chosen = {name: found[name] for name in steps}
    voices = np.load(source / "voices_it.npz")
    styles = np.concatenate([voices[v][2:LONGEST] for v in VOICES]).astype("f8")
    sentences = json.loads((HERE / "calibration.json").read_text())
    moments = calibrate(model, chosen, voices, sentences)
    codes, arrays, manifest = {}, {}, {}
    for name, factor in steps.items():
        layer = chosen[name]
        q = codes[name] = requantize(name, layer, factor, moments, styles)
        assert abs(q).max() <= 127, name
        arrays[name + "/q"] = q.astype("i1")
        arrays[name + "/scale"] = (layer["scale"] * factor).astype("f4")
        manifest[name] = {
            "coding": "rans",
            "step": factor,
            "axis": layer["axis"],
            "shape": list(q.shape),
        }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "weights.npz", **arrays)
    (out / "weights.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"weights {entropy_bytes(found, codes) / 1e6:.3f} MB after entropy coding")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
