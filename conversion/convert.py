"""Lower the pinned Italian KittenTTS ONNX graph to a mixed-precision TFLite.

Weights keep the integers and the per-channel scales of the ONNX checkpoint,
stored without loss by entropy.py. Activations, biases and signal-processing constants are float32.

Index references below are ONNX node numbers, guarded by source()'s SHA-256.
Sequence layout is [1,1,time,channels], so even a linear layer is a static
1x1 conv. Only lengths vary. The two signatures meet at the duration regulator.

Usage: convert.py UPSTREAM OUTPUT.tflite [WEIGHTS]
WEIGHTS is an optional directory with weights.npz and weights.json holding
replacements for some upstream tensors: signed bytes of any spread with their
scales, and float biases or normalization constants under "_init".
"""

import hashlib
import json
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import onnx
from ai_edge_litert import schema_py_generated as fb
from entropy import Library
from onnx import helper, numpy_helper

F32, I32, U8 = fb.TensorType.FLOAT32, fb.TensorType.INT32, fb.TensorType.UINT8
SPEED = 1.06
MAX_TOKENS = 153


def source(directory, replacements=None):
    """The pinned ONNX model, after optional weight replacements."""
    raw = (Path(directory) / "kitten_tts_2_nano_it.onnx").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "eb62fe46239893884f0125eb5be738f11727136f861df5881013dbd2a3ff883b"
    ):
        raise ValueError("Unsupported source revision")
    model = onnx.load_from_string(raw)
    if replacements:
        info = json.loads((replacements / "weights.json").read_text())
        tensors = {t.name: t for t in model.graph.initializer}
        with np.load(replacements / "weights.npz") as new:

            def replace(name, x):
                old = numpy_helper.to_array(tensors[name])
                assert x.dtype.kind == old.dtype.kind, name
                assert np.array_equal(x.astype(old.dtype), x), name  # integers fit
                x = x.astype(old.dtype)
                # An LSTM may have one scale per direction and gate.
                assert x.shape in (old.shape, (2, *old.shape)), name
                tensors[name].CopyFrom(numpy_helper.from_array(x, name))

            for name in info.pop("_init", []):  # biases and normalization
                replace(name, new["init/" + name])
            for name in info:
                replace(name + "_q", new[name + "/q"])
                replace(name + "_scale", new[name + "/scale"])
    return model


def obj(cls, **kw):
    o = cls()
    for k, v in kw.items():
        assert hasattr(o, k), k
        setattr(o, k, v)
    return o


class Weight:
    """Signed integers, output axis first. Row k is scaled by scale[k % len(scale)]."""

    def __init__(self, q, scale):
        assert q.dtype == np.int8 and scale.ndim == 1 and len(q) % len(scale) == 0
        assert np.all(scale > 0)
        self.q, self.scale = q, scale.astype("<f4")


class SharedBuilder(flatbuffers.Builder):
    """Reuse identical shape vectors. Align tensor data to 16 bytes."""

    def __init__(self):
        super().__init__(1 << 24)
        self.offsets = {}

    def CreateNumpyVector(self, x):
        if x.dtype == np.uint8:
            self.StartVector(1, x.size, 16)
            self.head -= x.size
            self.Bytes[self.head : self.head + x.size] = x.tobytes()
            return self.EndVector()
        key = (x.dtype, x.tobytes())
        if key not in self.offsets:
            self.offsets[key] = super().CreateNumpyVector(x)
        return self.offsets[key]


class Converter:
    def __init__(self, directory, replacements=None):
        g = source(directory, replacements).graph
        self.nodes = g.node
        self.w = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        for n in self.nodes:
            if n.op_type == "Constant":
                self.w[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
            elif n.op_type == "DequantizeLinear":
                q, scale, zero = [self.w[k] for k in n.input]
                axis = n.attribute[0].i
                assert not zero.any()
                q = np.moveaxis(q, axis, 0)
                if q.ndim == 3 and self.used_by(n) == "LSTM":
                    # [gates, direction, inputs] to one row per direction and gate.
                    q = np.moveaxis(q, 1, 0).reshape(1024, -1)
                    scale = scale.ravel()  # shared by the directions, or not
                self.w[n.output[0]] = Weight(np.ascontiguousarray(q), scale)
        self.library = Library(
            [
                w.q.reshape(len(w.q), -1)
                for w in self.w.values()
                if isinstance(w, Weight)
            ]
        )
        self.model = obj(
            fb.ModelT,
            version=3,
            description="KittenML KittenTTS 2 Nano IT, integer weights. Apache-2.0",
            buffers=[fb.BufferT()],
            operatorCodes=[],
            signatureDefs=[],
            subgraphs=[],
        )
        self.buffers = {}
        self.codes = {}

    # ONNX lookups

    def used_by(self, node):
        return next(n.op_type for n in self.nodes if node.output[0] in n.input)

    def wgt(self, i, k=1):
        return self.w[self.nodes[i].input[k]]

    def after(self, i, kind):
        return next(k for k in range(i + 1, i + 60) if self.nodes[k].op_type == kind)

    # TFLite construction

    def start(self, name):
        self.g = obj(
            fb.SubGraphT, name=name, tensors=[], operators=[], inputs=[], outputs=[]
        )
        self.model.subgraphs.append(self.g)
        self.constants = {}
        self.tables = None

    def finish(self, inputs, outputs):
        self.g.inputs = list(inputs.values())
        self.g.outputs = list(outputs.values())

        def maps(d):
            return [obj(fb.TensorMapT, name=k, tensorIndex=v) for k, v in d.items()]

        self.model.signatureDefs.append(
            obj(
                fb.SignatureDefT,
                inputs=maps(inputs),
                outputs=maps(outputs),
                signatureKey=self.g.name,
                subgraphIndex=len(self.model.subgraphs) - 1,
            )
        )

    def add(self, name, shape, dtype, buffer=0):
        t = obj(
            fb.TensorT,
            name=str(name),
            type=dtype,
            shape=list(shape),
            buffer=buffer,
            hasRank=True,
        )
        self.g.tensors.append(t)
        return len(self.g.tensors) - 1

    def tensor(self, name, c, t=1, dtype=F32):
        """An activation. Its name is the ONNX node with the same values."""
        i = self.add(name, [1, 1, t, c], dtype)
        if t != 1:
            self.g.tensors[i].shapeSignature = [1, 1, -1, c]
        return i

    def buffer(self, raw):
        if raw not in self.buffers:
            self.buffers[raw] = len(self.model.buffers)
            self.model.buffers.append(obj(fb.BufferT, data=np.frombuffer(raw, "u1")))
        return self.buffers[raw]

    def bytes(self, x):
        return self.add("", [len(x)], U8, self.buffer(x.tobytes()))

    def const(self, x):
        """A float constant, or integer weights behind KittenUnpack."""
        if isinstance(x, Weight):
            key = (x.q.tobytes(), x.scale.tobytes(), x.q.shape)
            if key not in self.constants:
                self.tables = self.tables or self.bytes(self.library.data)
                stream = self.library.encode(x.q.reshape(len(x.q), -1))
                ins = [self.bytes(stream), self.tables, self.const(x.scale)]
                self.constants[key] = self.op(
                    "Unpack", ins, self.add("", x.q.shape, F32)
                )
            return self.constants[key]
        x = np.ascontiguousarray(x, "<f4")
        key = (x.tobytes(), x.shape)
        if key not in self.constants:
            self.constants[key] = self.add("", x.shape, F32, self.buffer(x.tobytes()))
        return self.constants[key]

    def dim(self, x, i=-1):
        return self.g.tensors[x].shape[i]

    def op(self, kind, ins, out, **kw):
        if kind not in self.codes:
            self.codes[kind] = len(self.codes)
            custom = kind != "CONV_2D"
            code = getattr(fb.BuiltinOperator, "CUSTOM" if custom else kind)
            self.model.operatorCodes.append(
                obj(
                    fb.OperatorCodeT,
                    builtinCode=code,
                    deprecatedBuiltinCode=code,
                    customCode="Kitten" + kind if custom else None,
                    version=1,
                )
            )
        self.g.operators.append(
            obj(
                fb.OperatorT,
                opcodeIndex=self.codes[kind],
                inputs=ins,
                outputs=[out],
                **kw,
            )
        )
        return out

    def custom(self, kind, name, ins, c, params=(), factor=1, extra=0, dtype=F32):
        """params may mix int and float. Both are stored in 32 bits."""
        out = self.tensor(name, c, self.dim(ins[0], 2) * factor + extra, dtype)
        raw = np.asarray([factor, extra, c], "<i4").tobytes() + b"".join(
            np.asarray(p, "<f4" if isinstance(p, float) else "<i4").tobytes()
            for p in params
        )
        return self.op(kind, ins, out, customOptions=np.frombuffer(raw, "u1"))

    def conv(self, name, x, w, b=None, dilation=1, stride=1, valid=False):
        """w is OIW or OI. TFLite wants OHWI."""
        if isinstance(w, Weight):
            q = w.q.reshape(*w.q.shape[:2], -1).transpose(0, 2, 1)
            w = Weight(np.ascontiguousarray(q[:, None]), w.scale)
            shape = w.q.shape
        else:
            w = w.reshape(*w.shape[:2], -1).transpose(0, 2, 1)[:, None]
            shape = w.shape
        assert shape[3] == self.dim(x)
        t = (self.dim(x, 2) - (shape[2] - 1 if valid else 0) + stride - 1) // stride
        opts = obj(
            fb.Conv2DOptionsT,
            padding=fb.Padding.VALID if valid else fb.Padding.SAME,
            strideH=1,
            strideW=stride,
            dilationHFactor=1,
            dilationWFactor=dilation,
        )
        return self.op(
            "CONV_2D",
            # The XNNPACK delegate of TFLite only accepts convolutions with a bias.
            [x, self.const(w), self.const(np.zeros(shape[0]) if b is None else b)],
            self.tensor(name, shape[0], t),
            builtinOptionsType=fb.BuiltinOptions.Conv2DOptions,
            builtinOptions=opts,
        )

    # Lowering of repeated patterns

    def cnn(self, i, x):
        n = self.nodes[i]
        a = {v.name: helper.get_attribute_value(v) for v in n.attribute}
        stride, pad = a["strides"][0], a["pads"][0]
        if stride > 1:
            # ONNX uses symmetric padding, unlike TFLite SAME at even widths.
            x = self.custom("Pad", "", [x], self.dim(x), [pad], extra=pad * 2)
        b = self.wgt(i, 2) if len(n.input) > 2 else None
        return self.conv(i, x, self.wgt(i), b, a["dilations"][0], stride, stride > 1)

    def linear(self, i, x):
        """MatMul i and the Add after it. The bias can be either operand."""
        add = self.nodes[i + 1]
        assert add.op_type == "Add"
        b = next(k for k in add.input if k not in self.nodes[i].output)
        return self.conv(i + 1, x, self.wgt(i), self.w[b])

    def sum(self, name, a, b, gain=1.0):
        assert self.dim(a) == self.dim(b)
        return self.custom("Add", name, [a, b], self.dim(a), [float(gain)])

    def concat(self, name, ins):
        return self.custom("Concat", name, ins, sum(map(self.dim, ins)))

    def leaky(self, i, x):
        return self.custom("Leaky", i, [x], self.dim(x), [self.slope(i)])

    def slope(self, i):
        assert self.nodes[i].op_type == "LeakyRelu"
        return float(self.nodes[i].attribute[0].f)

    def norm(self, i, x, leaky=None):
        eps = next(a.f for a in self.nodes[i].attribute if a.name == "epsilon")
        ins = [x, self.const(self.wgt(i)), self.const(self.wgt(i, 2))]
        params = [float(eps), self.slope(leaky) if leaky else 1.0]
        return self.custom("Norm", leaky or i, ins, self.dim(x), params)

    def recurrent(self, i, x):
        # Input projections of both directions in one convolution.
        b = self.wgt(i, 3).reshape(2, 2, 512).sum(1).ravel()
        z = self.conv("", x, self.wgt(i), b)
        return self.custom("LSTM", i, [z, self.const(self.wgt(i, 2))], 256)

    def style_norm(self, i, x, style):
        z = self.conv(i, style, self.wgt(i), self.wgt(i, 2))
        return self.custom("StyleNorm", i + 23, [x, z], self.dim(x), [1e-5, 1.0])

    def adaptive(self, i, x, style, out, slope=1.0, affine=None, alpha=None):
        """AdaIN with style projection i, up to the activation at node out."""
        z = self.conv(i, style, self.wgt(i), self.wgt(i, 2))
        ins = [x, z]
        if affine:
            assert self.nodes[affine[0]].op_type == "Mul"
            assert self.nodes[affine[1]].op_type == "Add"
            ins.extend(self.const(self.wgt(k).ravel()) for k in affine)
        if alpha is not None:
            ins.append(self.const(alpha.ravel()))
        params = [1e-5, slope, int(alpha is not None), int(affine is not None)]
        return self.custom("Adaptive", out, ins, self.dim(x), params)

    def double(self, x, i):
        ins = [x, self.const(self.wgt(i)[:, 0, :]), self.const(self.wgt(i, 2))]
        return self.custom("Double", i, ins, self.dim(x), factor=2)

    def block(self, x, start, style, end, skip=None, up=None):
        """Two AdaIN convolutions with a residual path. up doubles the rate."""
        y = x
        for i in start:
            j = self.after(i, "LeakyRelu")
            affine = (j - 6, j - 5) if i >= 1908 else None
            y = self.adaptive(i, y, style, j, self.slope(j), affine)
            if j + 1 == up:
                y = self.double(y, up)
                j += 1
            y = self.cnn(j + 1, y)
        if up:
            x = self.custom("Repeat", "", [x], self.dim(x), factor=2)
        if skip:
            x = self.cnn(skip, x)
        return self.sum(end, x, y, self.w[self.nodes[end].input[1]])

    def res(self, x, i, style):
        """Three residual pairs of AdaIN, Snake and convolution."""
        conv = [j for j in range(i, i + 244) if self.nodes[j].op_type == "Conv"][:6]
        for a, b in zip(conv[::2], conv[1::2], strict=True):
            y = x
            for j in [a, b]:
                g = max(k for k in range(j - 41, j) if self.nodes[k].op_type == "Gemm")
                snake = self.wgt(j - 6, 0)
                y = self.adaptive(
                    g, y, style, j - 1, affine=(j - 13, j - 12), alpha=snake
                )
                y = self.cnn(j, y)
            x = self.sum(b + 1, x, y)
        return x

    def up(self, i, x, step, out):
        # Each input frame emits two overlapping blocks. Fold the stride into
        # the output channels then overlap-add, avoiding sparse zero insertion.
        w = self.wgt(i)  # [out, in, 2 * step] after moving the scaled axis first
        c, _, k = w.q.shape
        assert k == 2 * step
        q = np.ascontiguousarray(w.q.transpose(2, 0, 1).reshape(k * c, -1))
        z = self.conv("", x, Weight(q, w.scale))
        b = self.const(self.wgt(i, 2))
        # The second stage ends with one reflected frame on the left.
        extra = int(out != i)
        return self.custom("Overlap", out, [z, b], c, [step], factor=step, extra=extra)

    # The two graphs

    def encoder(self):
        self.start("encoder")
        ids = self.tensor("ids", 1, 32, I32)
        style = self.tensor("prosody", 128)
        x = self.custom("Embed", 171, [ids, self.const(self.wgt(171, 0))], 256)
        for i in [174, 179, 184]:
            x = self.norm(i + 2, self.cnn(i, x), i + 4)
        text = self.recurrent(200, x)
        table = self.wgt(248, 0)
        positions = Weight(table.q[:MAX_TOKENS], table.scale[:MAX_TOKENS])
        embeddings = [self.wgt(245, 0), positions, self.wgt(246, 0)[:1]]
        x = self.custom("Embed", 249, [ids, *map(self.const, embeddings)], 128)
        x = self.linear(285, self.norm(250, x))
        for i in range(293, 293 + 12 * 84, 84):
            q, k, v = [self.linear(i + a, x) for a in [0, 22, 25]]
            y = self.custom("Attention", i + 54, [q, k, v], 768)
            y = self.sum(i + 57, x, self.linear(i + 55, y))
            x = self.norm(i + 58, y)
            y = self.custom("Gelu", i + 73, [self.linear(i + 59, x)], 2048)
            y = self.sum(i + 76, x, self.linear(i + 74, y))
            x = self.norm(i + 77, y)
        x = self.concat(1316, [self.linear(1295, x), style])
        for i in [1327, 1367, 1407]:
            x = self.style_norm(i + 5, self.recurrent(i, x), style)
            x = self.concat(i + 29, [x, style])
        z = self.linear(1452, self.recurrent(1447, x))
        d = self.custom("Duration", "durations", [z], 1, [SPEED], dtype=I32)
        self.finish(
            {"ids": ids, "prosody": style},
            {"durations": d, "text": text, "features": x},
        )

    def decoder(self):
        self.start("decoder")
        text = self.tensor("text", 256, 64)
        features = self.tensor("features", 384, 64)
        style = self.tensor("style", 128)
        pro = self.tensor("prosody", 128)
        x = self.recurrent(1490, features)
        pitch = self.block(x, [1495, 1527], pro, 1561)
        pitch = self.block(pitch, [1562, 1595], pro, 1632, 1629, 1593)
        f = self.cnn(1896, self.block(pitch, [1633, 1665], pro, 1699))
        noise = self.block(x, [1700, 1723], pro, 1757)
        noise = self.block(noise, [1758, 1791], pro, 1828, 1825, 1789)
        n = self.cnn(1898, self.block(noise, [1829, 1861], pro, 1895))
        p, r = self.cnn(1903, f), self.cnn(1906, n)
        x = self.concat(1907, [text, p, r])
        residual = self.cnn(1980, text)
        for start, end, skip, out in [
            ([1908, 1942], 1979, 1976, 1981),
            ([1982, 2016], 2053, 2050, 2054),
            ([2055, 2089], 2126, 2123, 2127),
            ([2128, 2162], 2199, 2196, 2200),
        ]:
            assert self.nodes[out].op_type == "Concat"
            x = self.block(x, start, style, end, skip)
            x = self.concat(out, [x, residual, p, r])
        x = self.block(x, [2201, 2236], style, 2275, 2272, 2234)
        spectrum = self.excitation(f)
        y = self.res(self.cnn(2409, spectrum), 2410, style)
        x = self.sum(2654, self.up(2653, self.leaky(2408, x), 10, 2653), y)
        x = self.sum(3134, *[self.res(x, j, style) for j in (2655, 2898)], 0.5)
        y = self.res(self.cnn(3136, spectrum), 3137, style)
        x = self.sum(3397, self.up(3380, self.leaky(3135, x), 6, 3396), y)
        x = self.sum(3877, *[self.res(x, j, style) for j in (3398, 3641)], 0.5)
        x = self.cnn(3879, self.leaky(3878, x))
        # exp(magnitude) and the inverse transform stay in float, basis included.
        basis = [self.wgt(3897).reshape(22, 20), self.wgt(3905).ravel()]
        out = self.custom(
            "Inverse", 3916, [x, *map(self.const, basis)], 1, factor=5, extra=-5
        )
        self.finish(
            {"text": text, "features": features, "style": style, "prosody": pro},
            {"waveform": out},
        )

    def excitation(self, f):
        """Harmonics of f0 with seeded noise, then magnitude and phase."""
        weights = self.wgt(2350).ravel()
        # The projection of nine independent normal samples is one normal sample.
        normal = np.random.default_rng(42).standard_normal(4096)
        data = [
            self.wgt(2281).ravel(),
            weights,
            normal * np.linalg.norm(weights),
            self.wgt(2351, 0),
        ]
        x = self.custom(
            "Source", "", [f, *map(self.const, data)], 1, factor=300, extra=20
        )
        x = self.conv(2372, x, self.wgt(2372), stride=5, valid=True)
        return self.custom("Polar", 2407, [x], 22)

    def export(self):
        self.encoder()
        self.decoder()
        for graph in self.model.subgraphs:
            for t in graph.tensors:
                t.name = t.name or None
                t.shape = np.asarray(t.shape, "<i4")
                if t.shapeSignature:
                    t.shapeSignature = np.asarray(t.shapeSignature, "<i4")
        builder = SharedBuilder()
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())


if __name__ == "__main__":
    upstream, output, *weights = map(Path, sys.argv[1:])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(Converter(upstream, *weights).export())
