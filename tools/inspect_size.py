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
            name = model.operatorCodes[op.opcodeIndex].customCode
            for index, tensor in enumerate(op.inputs):
                buf = graph.tensors[tensor].buffer
                if buf == 0 or buf in seen:
                    continue
                seen.add(buf)
                group = {
                    (None, 1): "convolution_weights",
                    (None, 2): "convolution_biases",
                    (b"KittenLSTM", 1): "recurrent_weights",
                    (b"KittenAdaptive", 5): "snake",
                    (b"KittenInverse", 5): "companding",
                    (b"KittenPolar", 1): "polar",
                    (b"KittenPolar", 2): "polar",
                    (b"KittenEmbed", 2): "positions",
                }.get(
                    (name, index),
                    "excitation" if name == b"KittenSource" else "other_constants",
                )
                totals[group] += len(model.buffers[buf].data)
    assert len(seen) == len(model.buffers) - 1
    return dict(total=len(data), graph=len(data) - sum(totals.values()), **totals)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
