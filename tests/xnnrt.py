"""Generate and execute a minimal integer convolution with the extracted runtime."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
from convert import Converter, obj


def fixture():
    """y = x0 - x1 with INT8 activations and unit scales."""
    # Build with the same serializer without requiring the source checkpoint.
    c = Converter.__new__(Converter)
    c.model = obj(
        fb.ModelT,
        version=3,
        buffers=[fb.BufferT()],
        operatorCodes=[],
        signatureDefs=[],
        subgraphs=[],
    )
    c.codes, c.buffers = {}, {}
    c.start("test")

    def tensor(name, shape, dtype, data=None):
        q = obj(
            fb.QuantizationParametersT,
            scale=np.ones(1, "<f4"),
            zeroPoint=np.zeros(1, "<i8"),
        )
        buffer = 0 if data is None else c.buffer(data.tobytes())
        i = c.add(name, np.array(shape, "<i4"), dtype, buffer)
        c.g.tensors[i].quantization = q
        return i

    x = tensor("input", [1, 1, 1, 2], fb.TensorType.INT8)
    w = tensor("w", [1, 1, 1, 2], fb.TensorType.INT8, np.array([1, -1], "i1"))
    b = tensor("b", [1], fb.TensorType.INT32, np.zeros(1, "<i4"))
    y = tensor("output", [1, 1, 1, 1], fb.TensorType.INT8)
    opts = obj(
        fb.Conv2DOptionsT, strideH=1, strideW=1, dilationHFactor=1, dilationWFactor=1
    )
    kind = fb.BuiltinOptions.Conv2DOptions
    c.op("CONV_2D", [x, w, b], y, builtinOptionsType=kind, builtinOptions=opts)
    c.model.operatorCodes[0].version = 3  # per-channel INT8
    c.finish({"input": x}, {"output": y})
    builder = flatbuffers.Builder(2048)
    builder.Finish(c.model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


class Runtime(unittest.TestCase):
    def test_xnnrt_int8(self):
        with tempfile.TemporaryDirectory() as d:
            model, src, dst = [
                Path(d) / n for n in ("conv.tflite", "test.in", "test.out")
            ]
            model.write_bytes(fixture())
            cmd = ["node", "dist/xnnrt-run.cjs", model, src, dst]
            src.write_bytes(bytes([7, 3]))
            result = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            self.assertIn("XNNPACK partitions 1", result.stdout)
            self.assertEqual(dst.read_bytes(), bytes([4]))
            src.write_bytes(bytes([7]))
            self.assertNotEqual(
                subprocess.run(cmd, check=False, capture_output=True).returncode, 0
            )
            model.write_bytes(b"bad")
            self.assertNotEqual(
                subprocess.run(cmd, check=False, capture_output=True).returncode, 0
            )


if __name__ == "__main__":
    unittest.main()
