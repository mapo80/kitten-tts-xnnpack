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
    c.codes, c.buffers, c.gain = {}, {}, {}
    c.start("test")
    x = c.tensor("input", 2, 1.0)
    y = c.conv("output", x, np.array([[1.0, -1.0]], "f"), np.array([0.0], "f"), 1.0)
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
