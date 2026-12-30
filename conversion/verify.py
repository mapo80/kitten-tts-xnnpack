"""Structural gate. Execution plan checked separately by the native runner.

Decodes every weight and compares integers and scales with the source tensor
of the ONNX node it stands for.

Usage: verify.py MODEL.tflite UPSTREAM [WEIGHTS]
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from convert import MAX_TOKENS, source
from entropy import decode
from onnx import numpy_helper

# Source layout to TFLite order, output channel first.
LAYOUT = {
    "Conv": lambda q: q.transpose(0, 2, 1),
    "ConvTranspose": lambda q: q.transpose(2, 1, 0),
    "MatMul": lambda q: q.T,
    "Gemm": lambda q: q,
    "LSTM": lambda q: q,
    "Gather": lambda q: q[:MAX_TOKENS] if len(q) == 512 else q,
}


class Source:
    def __init__(self, upstream, replacements):
        g = source(upstream, replacements).graph
        self.nodes = g.node
        self.id = {o: i for i, n in enumerate(g.node) for o in n.output}
        self.values = {t.name: numpy_helper.to_array(t) for t in g.initializer}

    def weight(self, node, kind, position):
        """Integers and scales behind the converted operator named after a node."""
        n = self.nodes[node]
        if kind == "KittenEmbed":
            n = self.nodes[{171: 171, 249: {1: 245, 2: 248}.get(position)}[node]]
        elif kind == "KittenOverlap":  # a transposed convolution, maybe padded
            while n.op_type != "ConvTranspose":
                n = self.nodes[self.id[n.input[0]]]
        elif n.op_type == "Add":  # MatMul and bias
            inputs = [self.nodes[self.id[x]] for x in n.input if x in self.id]
            n = next(x for x in inputs if x.op_type == "MatMul")
        # ONNX keeps the recurrent weights of an LSTM after the input weights.
        inputs = n.input[position + 1 :] if n.op_type == "LSTM" else n.input
        name = next(
            x
            for x in inputs
            if x in self.id and self.nodes[self.id[x]].op_type == "DequantizeLinear"
        )
        q, scale, _ = [self.values[x] for x in self.nodes[self.id[name]].input]
        return name, LAYOUT[n.op_type](q), scale.ravel()


def check(file, upstream, replacements=None):
    data = file.read_bytes()
    assert data[4:8] == b"TFL3"
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(data, 0))
    assert len(model.subgraphs) == 2
    assert len(model.signatureDefs) == 2
    onnx = Source(upstream, replacements)
    ops = Counter()
    seen = set()
    count = 0
    for graph in model.subgraphs:
        tensors = graph.tensors

        def kind(op):
            code = model.operatorCodes[op.opcodeIndex]
            if code.builtinCode == fb.BuiltinOperator.CUSTOM:
                return code.customCode.decode()
            assert code.builtinCode == fb.BuiltinOperator.CONV_2D
            return "CONV_2D"

        def constant(i, dtype, tensors=tensors):
            return np.asarray(model.buffers[tensors[i].buffer].data, "u1").view(dtype)

        readers = {i: op for op in reversed(graph.operators) for i in op.inputs}
        for op in graph.operators:
            ops[kind(op)] += 1
            assert kind(op) == "CONV_2D" or kind(op).startswith("Kitten")
            if kind(op) != "KittenUnpack":
                # Everything that computes does so in float.
                types = [tensors[i].type for i in op.inputs[1:]]
                assert all(t == fb.TensorType.FLOAT32 for t in types)
                continue
            weight = op.outputs[0]
            assert tensors[weight].type == fb.TensorType.FLOAT32
            reader = readers[weight]
            position = list(reader.inputs).index(weight)
            if not tensors[reader.outputs[0]].name:  # folded into the next operator
                reader = readers[reader.outputs[0]]
                position = 0
            node = int(tensors[reader.outputs[0]].name)
            name, q, scale = onnx.weight(node, kind(reader), position)
            stream, tables, scales = op.inputs
            rows = tensors[weight].shape[0]
            decoded = decode(
                constant(stream, "u1"), constant(tables, "u1"), rows, q.size // rows
            )
            assert np.array_equal(decoded.ravel(), q.ravel()), name
            assert np.array_equal(constant(scales, "<f4"), scale[:rows]), name
            seen.add(name)
            count += decoded.size
    assert ops["CONV_2D"] == 221
    assert ops["KittenLSTM"] == 6 and ops["KittenAttention"] == 12
    expected = {n.output[0] for n in onnx.nodes if n.op_type == "DequantizeLinear"}
    assert seen == expected, expected - seen
    print(
        json.dumps({"bytes": len(data), "exact weights": count, "ops": ops}, indent=2)
    )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
