"""Structural gate. Execution plan checked separately by the native runner."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as fb


def check(file):
    data = file.read_bytes()
    assert data[4:8] == b"TFL3"
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(data, 0))
    assert len(model.subgraphs) == 2
    assert len(model.signatureDefs) == 2
    types = Counter()
    ops = Counter()
    for graph in model.subgraphs:
        for t in graph.tensors:
            types[t.type] += 1
            assert t.type in (fb.TensorType.INT8, fb.TensorType.INT32)
            if t.type == fb.TensorType.INT8:
                assert t.quantization and np.all(t.quantization.scale > 0)
                assert np.all(t.quantization.zeroPoint == 0)
        for op in graph.operators:
            code = model.operatorCodes[op.opcodeIndex]
            if code.builtinCode == fb.BuiltinOperator.CUSTOM:
                assert code.customCode.startswith(b"Kitten")
                ops[code.customCode.decode()] += 1
            else:
                assert code.builtinCode == fb.BuiltinOperator.CONV_2D
                x, w, b, y = [graph.tensors[i] for i in [*op.inputs, *op.outputs]]
                assert (
                    x.type == w.type == y.type == fb.TensorType.INT8
                    and b.type == fb.TensorType.INT32
                )
                assert np.allclose(
                    x.quantization.scale * w.quantization.scale,
                    b.quantization.scale,
                    atol=0,
                )
                ops["CONV_2D"] += 1
    assert ops["CONV_2D"] == 221 and sum(ops.values()) == 426
    assert ops["KittenLSTM"] == 6 and ops["KittenAttention"] == 12
    print(
        json.dumps(
            {"bytes": len(data), "int8": types[9], "int32": types[2], "ops": ops},
            indent=2,
        )
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
