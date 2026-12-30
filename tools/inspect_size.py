"""Count each stored constant only once. Report all remaining bytes as graph overhead."""

import json
import sys
from collections import Counter
from pathlib import Path

from ai_edge_litert import schema_py_generated as fb


def report(path):
    data = path.read_bytes()
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(data, 0))
    totals = Counter()
    seen = set()
    for graph in model.subgraphs:
        for op in graph.operators:
            code = model.operatorCodes[op.opcodeIndex]
            for index, tensor in enumerate(op.inputs):
                buf = graph.tensors[tensor].buffer
                if buf == 0 or buf in seen:
                    continue
                seen.add(buf)
                if code.customCode == b"KittenUnpack":
                    group = ("packed_weights", "frequency_tables", "weight_scales")[
                        index
                    ]
                elif code.builtinCode == fb.BuiltinOperator.CONV_2D and index == 2:
                    group = "convolution_biases"
                elif code.customCode in (b"KittenNorm", b"KittenAdaptive"):
                    group = "normalization"
                elif code.customCode == b"KittenSource" and index == 3:
                    group = "noise_table"
                else:
                    group = "other_constants"
                totals[group] += len(model.buffers[buf].data)
    assert len(seen) == len(model.buffers) - 1
    return dict(total=len(data), graph=len(data) - sum(totals.values()), **totals)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
