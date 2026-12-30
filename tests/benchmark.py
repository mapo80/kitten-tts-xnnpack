"""Recompute the tablet results from the per-request record without the original host."""

import json
import unittest
from pathlib import Path

import numpy as np


def data(name):
    return json.loads((Path("benchmark") / (name + ".json")).read_text())


class Report(unittest.TestCase):
    def test_paired_runs(self):
        runs = data("tablet")
        summary = data("summary")
        self.assertEqual(
            [x["runtime"] for x in runs], ["onnx", "tflite", "tflite", "onnx"]
        )
        for engine in ("onnx", "tflite"):
            group = [r for r in runs if r["runtime"] == engine]
            cold = []
            for g in group:
                first, *warm = g["requests"]
                self.assertTrue(first["first"])
                cold.append(g["init_ms"] + first["profile_ms"] + first["ms"])
                self.assertEqual(
                    [x["key"] for x in warm], [x["key"] for x in summary["cases"]]
                )
            rows = [r for g in group for r in g["requests"] if not r["first"]]
            ms = [r["ms"] for r in rows]
            seconds = sum(r["audio_seconds"] for r in rows)
            agg = summary[engine]
            self.assertEqual(len(ms), 32)
            for name, value in {
                "median_ms": np.median(ms),
                "p95_ms": np.percentile(ms, 95),
                "mean_ms": np.mean(ms),
                "init_ms": np.median([g["init_ms"] for g in group]),
                "cold_ms": np.median(cold),
                "audio_s": seconds,
                "fps": np.median([r["fps"] for r in rows]),
            }.items():
                self.assertAlmostEqual(agg[name], value, delta=0.0051)
            self.assertAlmostEqual(agg["rtf"], sum(ms) / seconds / 1000, delta=0.000051)
            for case in summary["cases"]:
                samples = [r for r in rows if r["key"] == case["key"]]
                self.assertAlmostEqual(
                    case[engine]["ms"],
                    np.mean([s["ms"] for s in samples]),
                    delta=0.00051,
                )
                self.assertEqual(case[engine]["seconds"], samples[0]["audio_seconds"])
        a, b = [r["requests"][1:] for r in runs[:2]]
        diffs = []
        for x, y in zip(a, b, strict=True):
            for i, j in zip(x["words"], y["words"], strict=True):
                self.assertEqual(i[0], j[0])
                diffs.append(abs(i[1] - j[1]) * 1000)
        self.assertAlmostEqual(
            np.mean(diffs), summary["paired"]["word_start_mae_ms"], delta=0.0051
        )
        self.assertEqual(
            sum(r["onnx"]["ms"] > r["tflite"]["ms"] for r in summary["cases"]), 16
        )

    def test_byte_totals(self):
        sizes = data("sizes")
        for engine, items in sizes["files"].items():
            for i, k in enumerate(["bytes", "gzip"]):
                self.assertEqual(
                    sum(x[k] for x in items.values()),
                    sizes["raw_and_gzip"][engine]["total"][i],
                )
        for record in data("layout").values():
            self.assertEqual(
                sum(v for k, v in record.items() if k != "total"), record["total"]
            )


if __name__ == "__main__":
    unittest.main()
