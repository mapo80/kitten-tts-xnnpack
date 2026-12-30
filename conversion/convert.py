"""Lower the pinned Italian KittenTTS ONNX graph to integer TFLite.

Index references below are ONNX node numbers, guarded by source()'s SHA-256.
Sequence layout is [1,1,time,channels], so even a linear layer is a static
1x1 conv. Only lengths vary. The two signatures meet at the duration regulator.
"""

import json
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from calibrate import source
from onnx import helper, numpy_helper

I8, I32 = fb.TensorType.INT8, fb.TensorType.INT32


def obj(cls, **kw):
    o = cls()
    for k, v in kw.items():
        assert hasattr(o, k), k
        setattr(o, k, v)
    return o


def quant(x, s):
    return np.rint(x / s).clip(-127, 127).astype("i1")


def fixed(v, bits=16):
    x = np.rint(np.asarray(v) * 2**bits)
    if not np.all(np.abs(x) < 2**31):
        raise OverflowError((bits, x))
    return x.astype("<i4")


class SharedBuilder(flatbuffers.Builder):
    """Reuse identical immutable scale and zero-point vectors in the flatbuffer."""

    def __init__(self):
        super().__init__(1 << 24)
        self.offsets = {}

    def CreateNumpyVector(self, x):
        if x.dtype not in (np.float32, np.int64, np.int32):
            return super().CreateNumpyVector(x)
        key = (x.dtype, x.tobytes())
        if key not in self.offsets:
            self.offsets[key] = super().CreateNumpyVector(x)
        return self.offsets[key]


class Converter:
    def __init__(self, directory, out):
        g = source(directory).graph
        self.nodes = g.node
        self.id = {o: i for i, n in enumerate(g.node) for o in n.output}
        self.w = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        for n in self.nodes:
            if n.op_type == "Constant":
                self.w[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
            elif n.op_type == "DequantizeLinear":
                a, s, z = [self.w[k] for k in n.input]
                shape = [1] * a.ndim
                shape[n.attribute[0].i] = s.size
                self.w[n.output[0]] = (a.astype("f") - z.reshape(shape)) * s.reshape(
                    shape
                )
        self.ranges = json.loads((out / "scales.json").read_text())
        # First and last pass have different ranges. The ten middle passes
        # can reuse their packed matrices if input/output scales also match.
        for first in (286, 294, 316, 319, 347, 349, 351, 353, 366, 368):
            keys = [str(first + 84 * j) for j in range(1, 11)]
            shared = max(self.ranges[k] for k in keys)
            for k in keys:
                self.ranges[k] = shared
        # Very negative log magnitudes are already inaudible after exp.
        self.ranges["3879"] = 12 / 127
        self.gain = {}
        peaks = np.load(out / "peaks.npz")
        # Equalise the outlier channels before addition. The next instance
        # normalization cancels the scale. Undo it in non-normalized branches.
        for key in peaks.files:
            i = int(key)
            if i >= 2409 and self.nodes[i].op_type in (
                "Conv",
                "ConvTranspose",
                "Add",
                "Div",
                "LeakyRelu",
            ):
                a = peaks[key]
                if i in (3135, 3878):
                    continue
                target = self.s(i) * 127
                self.gain[i] = np.clip(
                    target / np.maximum(a * 0.75, 0.01), 1, 16
                ).astype("f")
        for src, dst in [(3134, 3135), (3877, 3878)]:
            self.gain[dst] = self.gain[src]
        self.model = obj(
            fb.ModelT,
            version=3,
            description="KittenML KittenTTS 2 Nano IT, integer conversion. Apache-2.0",
            buffers=[fb.BufferT()],
            operatorCodes=[],
            signatureDefs=[],
            subgraphs=[],
        )
        self.buffers = {}
        self.codes = {}
        self.out = out

    def wgt(self, i, k=1):
        return self.w[self.nodes[i].input[k]]

    def ref(self, i, k=0):
        return self.id[self.nodes[i].input[k]]

    def s(self, i):
        return self.ranges[str(i)]

    def start(self, name):
        self.g = obj(
            fb.SubGraphT, name=name, tensors=[], operators=[], inputs=[], outputs=[]
        )
        self.model.subgraphs.append(self.g)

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

    def tensor(self, name, c, s=None, data=None, t=1, dtype=I8):
        buf = 0
        shape = [1, 1, t, c]
        if data is not None:
            raw = data.tobytes()
            if raw not in self.buffers:
                self.buffers[raw] = len(self.model.buffers)
                self.model.buffers.append(
                    obj(fb.BufferT, data=np.frombuffer(raw, "u1"))
                )
            buf = self.buffers[raw]
            shape = list(data.shape)
            dtype = I8 if data.dtype == np.int8 else I32
            assert data.dtype in (np.int8, np.int32)
        q = None
        if s is not None:
            scale = np.atleast_1d(s).astype("f")
            q = obj(
                fb.QuantizationParametersT,
                scale=scale,
                zeroPoint=np.zeros(len(scale), "i8"),
            )
        a = obj(
            fb.TensorT,
            name=str(name),
            type=dtype,
            shape=shape,
            buffer=buf,
            quantization=q,
            hasRank=True,
        )
        if data is None and t != 1:
            a.shapeSignature = [1, 1, -1, c]
        self.g.tensors.append(a)
        return len(self.g.tensors) - 1

    def const(self, x, s=None):
        return self.tensor(
            "k" + str(len(self.g.tensors)), 0, s, np.ascontiguousarray(x)
        )

    def weight(self, x):
        scale = max(np.max(abs(x)) / 127, 1e-10)
        return self.const(quant(x, scale), scale)

    def scale(self, x):
        return float(self.g.tensors[x].quantization.scale[0])

    def dim(self, x, i=-1):
        return self.g.tensors[x].shape[i]

    def op(self, kind, ins, out, **kw):
        if kind not in self.codes:
            self.codes[kind] = len(self.codes)
            code = fb.BuiltinOperator.CUSTOM if kind else fb.BuiltinOperator.CONV_2D
            self.model.operatorCodes.append(
                obj(
                    fb.OperatorCodeT,
                    builtinCode=code,
                    deprecatedBuiltinCode=code,
                    customCode="Kitten" + kind if kind else None,
                    version=1 if kind else 3,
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

    def custom(self, kind, name, ins, c, s, params=(), factor=1, extra=0, dtype=I8):
        t = self.dim(ins[0], 2) * factor + extra
        out = self.tensor(name, c, s, t=t, dtype=dtype)
        if kind == "Embed":
            params = [fixed(self.scale(x) / s) for x in ins[1:]]
        if kind in ("Norm", "Adaptive"):
            eps = 1e-12 if kind == "Norm" and not params[0] else 1e-5
            params = [
                *params,
                *[
                    fixed(self.scale(x), 20) if self.g.tensors[x].quantization else 0
                    for x in ins
                ],
                fixed(1 / s, 12),
                fixed(eps / self.scale(ins[0]) ** 2, 16),
            ]
        p = np.asarray([factor, extra, c, *params], "<i4").view("u1")
        return self.op(kind, ins, out, customOptions=p)

    def conv(self, name, x, w, b, s, dilation=1, stride=1, valid=False):
        if name in self.gain:
            gain = self.gain[name]
            b = b * gain
            w = w * gain[:, None, None]
        if w.ndim == 2:
            w = w[:, :, None]
        # OIW -> OHWI. Per output channel scale and INT32 bias.
        w = w.transpose(0, 2, 1)[:, None, :, :]
        ws = np.maximum(np.max(abs(w), axis=(1, 2, 3)) / 127, 1.0e-10)
        bs = ws * self.scale(x)
        wi = self.const(quant(w, ws[:, None, None, None]), ws)
        bi = self.const(fixed(b / bs, 0), bs)
        t = (self.dim(x, 2) - (w.shape[2] - 1 if valid else 0) + stride - 1) // stride
        y = self.tensor(name, len(b), s, t=t)
        opts = obj(
            fb.Conv2DOptionsT,
            padding=int(valid),
            strideH=1,
            strideW=stride,
            dilationHFactor=1,
            dilationWFactor=dilation,
        )
        return self.op(
            "",
            [x, wi, bi],
            y,
            builtinOptionsType=fb.BuiltinOptions.Conv2DOptions,
            builtinOptions=opts,
        )

    def cnn(self, i, x):
        a = {v.name: helper.get_attribute_value(v) for v in self.nodes[i].attribute}
        w = self.wgt(i)
        if i > 2409 and i not in (3136, 3879):
            w = w / self.gain[i - 1][None, :, None]
        if i == 3879:
            w = w / self.gain[3878][None, :, None]
        b = self.wgt(i, 2) if len(self.nodes[i].input) > 2 else np.zeros(len(w))
        if a["strides"][0] > 1:
            # ONNX uses symmetric padding, unlike TFLite SAME at even widths.
            pad = a["pads"][0]
            x = self.custom(
                "Pad",
                "pad" + str(i),
                [x],
                self.dim(x),
                self.scale(x),
                [pad],
                extra=pad * 2,
            )
        return self.conv(
            i,
            x,
            w,
            b,
            self.s(i),
            a["dilations"][0],
            a["strides"][0],
            a["strides"][0] > 1,
        )

    def linear(self, i, x):
        b = 1 if self.ref_input(i + 1, 0) == i else 0
        return self.conv(i + 1, x, self.wgt(i).T, self.wgt(i + 1, b), self.s(i + 1))

    def ref_input(self, i, k):
        return self.id.get(self.nodes[i].input[k])

    def join(self, name, ins, s, add=False, gain=1):
        channels = [self.dim(x) for x in ins]
        if add:
            assert len(set(channels)) == 1
        if name in self.gain:
            assert add and len(ins) == 2
            mult = []
            for x in ins:
                before = self.gain.get(int(self.g.tensors[x].name), 1)
                mult.append(fixed(self.scale(x) * gain / s * self.gain[name] / before))
            return self.custom(
                "Join", name, [*ins, self.const(np.stack(mult))], channels[0], s, [2]
            )
        return self.custom(
            "Join",
            name,
            ins,
            channels[0] if add else sum(channels),
            s,
            [int(add), *[fixed(self.scale(x) * gain / s) for x in ins]],
        )

    def lookup(self, name, x, s, fn):
        lut = quant(fn(np.arange(-128, 128) * self.scale(x)), s)
        return self.custom("Lookup", name, [x, self.const(lut, s)], self.dim(x), s)

    def norm(self, i, x, leaky=False):
        s = self.s(i + 2 if leaky else i)
        a, b = self.weight(self.wgt(i)), self.weight(self.wgt(i, 2))
        return self.custom("Norm", i, [x, a, b], self.dim(x), s, [int(leaky)])

    def recurrent(self, i, x):
        # Input projections of both directions in one XNNPACK partition.
        w = self.wgt(i).reshape(1024, -1)
        b = self.wgt(i, 3).reshape(2, 2, 512).sum(1).ravel()
        z = self.conv(str(i) + "_iofc", x, w, b, 12 / 127)
        r = self.wgt(i, 2).reshape(1024, 128)
        scale = np.maximum(abs(r).max(axis=1) / 127, 1.0e-9)
        rw = self.const(quant(r, scale[:, None]), scale)
        mult = self.const(fixed(scale / 127 * 256, 20))
        tanh = self.const(fixed(np.tanh(np.arange(2049) / 256), 15))
        return self.custom(
            "LSTM", i, [z, rw, mult, tanh], 256, 1 / 127, [fixed(self.scale(z) * 256)]
        )

    def adaptive(self, i, x, style, s, mode, affine=None, snake=None):
        # mode 0 = token-wise AdaLN, 1 = leaky AdaIN, 2 = Snake AdaIN.
        z = self.conv(i, style, self.wgt(i), self.wgt(i, 2), self.s(i))
        ins = [x, z]
        if affine:
            ins.extend(self.weight(self.wgt(k).ravel()) for k in affine)
        if snake:
            # Equalize the input of Snake and absorb the inverse in the next filter.
            channel = self.gain[snake + 5] ** 0.65
            self.gain[snake + 5] = channel
            ins.append(self.const(fixed(channel, 12)))
            alpha = self.wgt(snake, 0).reshape(-1, 1)
            u = np.arange(-128, 128) * s / channel[:, None]
            lut = quant((u + np.sin(alpha * u) ** 2 / alpha) * channel[:, None], s)
            # Snake(x) - x is even. The negative half never clips except
            # at -128, which the saturating input cannot reach. Differences
            # are ternary. Store five per byte and recover both halves exactly.
            d = -np.diff(lut[:, 128:0:-1].astype(int), axis=1)
            assert d.min() >= 0 and d.max() <= 2 and np.all(lut[:, 128] == 0)
            assert np.array_equal(
                lut[:, 129:], np.minimum(127, lut[:, 127:0:-1] + 2 * np.arange(1, 128))
            )
            packed = np.pad(d, ((0, 0), (0, 3))).reshape(len(d), 26, 5) @ (
                3 ** np.arange(5)
            )
            ins.append(self.const(packed.astype("u1").view("i1"), 1.0))
        return self.custom("Adaptive", "norm" + str(i), ins, self.dim(x), s, [mode])

    def encoder(self):
        self.start("encoder")
        ids = self.tensor("ids", 1, t=32, dtype=I32)
        style = self.tensor("prosody", 128, self.s("style"))
        x = self.custom(
            "Embed", 171, [ids, self.weight(self.wgt(171, 0))], 256, self.s(171)
        )
        for i in [174, 179, 184]:
            x = self.norm(i + 2, self.cnn(i, x), True)
        text = self.recurrent(200, x)
        w = self.wgt(245, 0) + self.wgt(246, 0)[0]
        x = self.custom(
            "Embed",
            249,
            [
                ids,
                self.weight(w),
                self.const(
                    quant(self.wgt(248, 0)[:153], np.max(abs(self.wgt(248, 0))) / 127),
                    np.max(abs(self.wgt(248, 0))) / 127,
                ),
            ],
            128,
            self.s(249),
        )
        x = self.linear(285, self.norm(250, x))
        for j in range(12):
            i = 293 + 84 * j
            q, k, v = [self.linear(i + a, x) for a in [0, 22, 25]]
            s = self.s(i + 54)
            e = self.const(fixed(np.exp(-np.arange(1025) / 64), 16))
            att = self.custom(
                "Attention",
                i + 54,
                [q, k, v, e],
                768,
                s,
                [
                    fixed(self.scale(q) * self.scale(k) * 8, 20),
                    fixed(self.scale(v) / s),
                ],
            )
            y = self.linear(i + 55, att)
            x = self.norm(i + 58, self.join(i + 57, [x, y], self.s(i + 57), True))
            y = self.linear(i + 59, x)
            y = self.lookup(
                i + 73,
                y,
                self.s(i + 73),
                lambda u: 0.5 * u * (1 + np.tanh(0.79788458 * (u + 0.044715 * u**3))),
            )
            y = self.linear(i + 74, y)
            x = self.norm(i + 77, self.join(i + 76, [x, y], self.s(i + 76), True))
        x = self.join(1316, [self.linear(1295, x), style], self.s(1316))
        for i in [1327, 1367, 1407]:
            x = self.adaptive(i + 5, self.recurrent(i, x), style, self.s(i + 28), 0)
            x = self.join(i + 29, [x, style], self.s(i + 29))
        z = self.linear(1452, self.recurrent(1447, x))
        table = fixed(
            1 / (1 + np.exp(-np.arange(-128, 128) * self.scale(z))) / 1.06, 16
        )
        d = self.custom(
            "Duration", "durations", [z, self.const(table)], 1, None, dtype=I32
        )
        self.finish(
            {"ids": ids, "prosody": style},
            {"durations": d, "text": text, "features": x},
        )
        return self.scale(x)

    def double(self, x, i):
        if i is None:
            return self.custom(
                "Repeat", "repeat" + str(x), [x], self.dim(x), self.scale(x), factor=2
            )
        w = self.wgt(i)[:, 0, :]
        scale = np.maximum(abs(w).max(1) / 127, 1.0e-9)
        s = self.s(i)
        args = [
            x,
            self.const(quant(w, scale[:, None]), scale),
            self.const(fixed(self.scale(x) * scale / s, 22)),
            self.const(fixed(self.wgt(i, 2) / s, 12)),
        ]
        return self.custom("Double", i, args, len(w), s, factor=2)

    def block(self, x, start, style, end, skip=None, up=None):
        y = x
        for i in start:
            j = next(
                k for k in range(i + 1, i + 38) if self.nodes[k].op_type == "LeakyRelu"
            )
            affine = (j - 6, j - 5) if i >= 1908 else None
            y = self.adaptive(i, y, style, self.s(j), 1, affine)
            if j + 1 == up:
                y = self.double(y, up)
                j += 1
            y = self.cnn(j + 1, y)
        if up:
            x = self.double(x, None)
        if skip:
            x = self.cnn(skip, x)
        return self.join(end, [x, y], self.s(end), True, 2**-0.5)

    def res(self, x, i, style):
        conv = [j for j in range(i, i + 244) if self.nodes[j].op_type == "Conv"][:6]
        assert len(conv) == 6
        for a, b in zip(conv[::2], conv[1::2]):
            y = x
            for j in [a, b]:
                g = next(
                    k
                    for k in range(j - 1, j - 42, -1)
                    if self.nodes[k].op_type == "Gemm"
                )
                y = self.adaptive(
                    g, y, style, self.s(j - 1), 2, (j - 13, j - 12), j - 6
                )
                y = self.cnn(j, y)
            x = self.join(b + 1, [x, y], self.s(b + 1), True)
        return x

    def up(self, i, x, step):
        # Each input frame emits two overlapping blocks. Fold the stride into
        # the output channels then overlap-add, avoiding sparse zero insertion.
        w = self.wgt(i).transpose(2, 1, 0)
        if i == 3380:
            w = w / self.gain[3135][None, None, :]
        w = w * self.gain[i][None, :, None]
        s = self.s(i)
        z = self.conv(
            str(i) + "_poly",
            x,
            w.reshape(-1, w.shape[-1]),
            np.zeros(len(w) * w.shape[1]),
            s,
        )
        return self.custom(
            "Overlap",
            i,
            [z, self.const(fixed(self.wgt(i, 2) * self.gain[i] / s, 12))],
            w.shape[1],
            s,
            [step],
            factor=step,
            extra=int(step == 6),
        )

    def decoder(self, feature_scale):
        self.start("decoder")
        text = self.tensor("text", 256, 1 / 127, t=64)
        features = self.tensor("features", 384, feature_scale, t=64)
        style = self.tensor("style", 128, self.s("style"))
        pro = self.tensor("prosody", 128, self.s("style"))
        x = self.recurrent(1490, features)
        pitch = self.block(x, [1495, 1527], pro, 1561)
        pitch = self.block(pitch, [1562, 1595], pro, 1632, 1629, 1593)
        f = self.cnn(1896, self.block(pitch, [1633, 1665], pro, 1699))
        noise = self.block(x, [1700, 1723], pro, 1757)
        noise = self.block(noise, [1758, 1791], pro, 1828, 1825, 1789)
        n = self.cnn(1898, self.block(noise, [1829, 1861], pro, 1895))
        p, r = self.cnn(1903, f), self.cnn(1906, n)
        x = self.join(1907, [text, p, r], self.s(1907))
        residual = self.cnn(1980, text)
        for start, end, skip in [
            ([1908, 1942], 1979, 1976),
            ([1982, 2016], 2053, 2050),
            ([2055, 2089], 2126, 2123),
            ([2128, 2162], 2199, 2196),
        ]:
            x = self.block(x, start, style, end, skip)
            x = self.join(end + 1, [x, residual, p, r], self.s(end + 1))
        x = self.block(x, [2201, 2236], style, 2275, 2272, 2234)
        src = self.harmonics(f)
        y = self.res(self.cnn(2409, src), 2410, style)
        x = self.lookup(2408, x, self.s(2408), lambda a: np.maximum(a, 0.1 * a))
        x = self.join(2654, [self.up(2653, x, 10), y], self.s(2654), True)
        x = self.join(
            3134, [self.res(x, j, style) for j in (2655, 2898)], self.s(3134), True, 0.5
        )
        x = self.lookup(3135, x, self.s(3135), lambda a: np.maximum(a, 0.1 * a))
        y = self.res(self.cnn(3136, src), 3137, style)
        x = self.join(3397, [self.up(3380, x, 6), y], self.s(3397), True)
        x = self.join(
            3877, [self.res(x, j, style) for j in (3398, 3641)], self.s(3877), True, 0.5
        )
        x = self.lookup(3878, x, self.s(3878), lambda a: np.maximum(a, 0.01 * a))
        out = self.inverse(self.cnn(3879, x))
        self.finish(
            {"text": text, "features": features, "style": style, "prosody": pro},
            {"waveform": out},
        )

    def harmonics(self, f):
        # Fold the nine integer harmonics and their projection into one period.
        phase = np.arange(4096)[:, None] * (2 * np.pi / 4096)
        weights = self.wgt(2350).ravel()
        harmonic = 0.1 * np.sin(phase * self.wgt(2281).ravel()) @ weights
        rng = np.random.default_rng(42)
        normal = rng.standard_normal(4096) * np.linalg.norm(weights)
        bias = float(self.wgt(2351, 0)[0])
        # Remove DC before rounding. Restore the exact offset in the
        # transform bias, preserving the quiet high-frequency bins.
        dc = np.tanh(bias)
        lut = self.const(
            quant((np.tanh(np.arange(-4096, 4097) / 4096) - dc) * 800, 1), 1.0
        )

        def narrow(x):
            v = fixed(x, 12)
            assert np.array_equal(v, v.astype("<i2"))
            return self.const(v.astype("<i2").view("i1"), 1.0)

        data = [
            f,
            narrow(harmonic + bias),
            self.const(quant(normal * 0.003 * 4096, 1), 1.0),
            narrow(normal / 30 + bias),
            lut,
        ]
        x = self.custom(
            "Source",
            "excitation",
            data,
            1,
            1 / 800,
            [fixed(self.scale(f) / 24000, 30), int(10 / self.scale(f))],
            factor=300,
            extra=20,
        )
        # Reflect padding is included in Source. STFT with 20 samples and hop 5.
        # Remove DC and use a separate gain per Fourier bin to retain phase.
        gain = np.array(
            [
                1.0,
                1.8,
                9.0,
                17.0,
                20.0,
                20.0,
                20.0,
                20.0,
                20.0,
                20.0,
                12.0,
                1.0,
                1.8,
                9.0,
                17.0,
                20.0,
                20.0,
                20.0,
                20.0,
                20.0,
                20.0,
                12.0,
            ],
            dtype="f",
        )
        filters = self.wgt(2372) * gain[:, None, None]
        spec = self.conv(
            2372, x, filters, filters.sum((1, 2)) * dc, 3 / 127, stride=5, valid=True
        )
        a = np.arange(-128, 128)
        z = a[None, :] + 1j * a[:, None]
        s = self.s(2407)
        mag = quant(abs(z) * self.scale(spec), s)
        angle = quant(np.angle(z), s)
        # Store integer decision boundaries instead of two 256x256 maps.
        # Prove exact reconstruction on every signed-byte input pair.
        radii = np.ceil(((np.arange(127) + 0.5) * s / self.scale(spec)) ** 2).astype(
            "<i4"
        )
        slopes = fixed(np.tan((np.arange(63) + 0.5) * s), 18)
        x, y = a[None, :], a[:, None]
        assert np.array_equal(mag, np.searchsorted(radii, x * x + y * y, side="right"))
        quadrant = sum((abs(y) << 18) > abs(x) * int(v) for v in slopes)
        signed = np.where(x < 0, 127 - quadrant, quadrant)
        assert np.array_equal(angle, np.where(y < 0, -signed, signed))
        return self.custom(
            "Polar",
            2407,
            [
                spec,
                self.const(radii),
                self.const(slopes),
                self.const(fixed(1 / gain[:11])),
            ],
            22,
            s,
        )

    def inverse(self, x):
        a = np.arange(-128, 128) * self.scale(x)
        mag = fixed(np.exp(np.minimum(a, 2)), 20)
        phase = fixed(np.stack([np.cos(np.sin(a)), np.sin(np.sin(a))]), 14)
        w = self.weight(self.wgt(3897).reshape(22, 20))
        env = self.const(fixed(self.wgt(3905).ravel(), 16))
        s = 1 / 127
        # Signed square-root coding keeps low-level consonants audible
        # with just one byte per sample. Expand at the PCM boundary.

        return self.custom(
            "Inverse",
            "sqrt_waveform",
            [x, self.const(mag), self.const(phase), w, env],
            1,
            s,
            [fixed(self.scale(w), 20)],
            factor=5,
            extra=-5,
        )

    def export(self):
        self.decoder(self.encoder())
        # Preserve interface names. Internal node names serve only the lowering pass.
        for graph in self.model.subgraphs:
            for i, t in enumerate(graph.tensors):
                if i not in graph.inputs and i not in graph.outputs:
                    t.name = None
                t.shape = np.asarray(t.shape, "<i4")
                if t.shapeSignature:
                    t.shapeSignature = np.asarray(t.shapeSignature, "<i4")
        builder = SharedBuilder()
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        (self.out / "kitten-it.tflite").write_bytes(builder.Output())


if __name__ == "__main__":
    Converter(*map(Path, sys.argv[1:])).export()
