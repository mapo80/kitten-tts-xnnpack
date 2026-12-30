"""Recompute every published figure from the per-clip and per-request records."""

import json
import unittest
from pathlib import Path

import numpy as np

ENGINES = ["onnx", "v0.1.0", "v0.2.0"]


def data(name):
    return json.loads((Path("benchmark") / (name + ".json")).read_text())


class Report(unittest.TestCase):
    def test_device_runs(self):
        record = data("tablet")
        self.assertEqual(
            [p["engine"] for p in record["passes"]], [*ENGINES, *ENGINES[::-1]]
        )
        for engine in ENGINES:
            group = [p for p in record["passes"] if p["engine"] == engine]
            cold = []
            rows = []
            for p in group:
                first, *warm = p["requests"]
                self.assertTrue(first["first"])
                self.assertEqual(len(warm), 16)
                cold.append(p["init_ms"] + first["profile_ms"] + first["ms"])
                rows.extend(warm)
            ms = [r["ms"] for r in rows]
            seconds = sum(r["audio_seconds"] for r in rows)
            for key, value in {
                "init_ms": np.median([p["init_ms"] for p in group]),
                "cold_ms": np.median(cold),
                "median_ms": np.median(ms),
                "mean_ms": np.mean(ms),
                "p95_ms": np.percentile(ms, 95),
                "fps": np.median([r["fps"] for r in rows]),
                "rtf": sum(ms) / seconds / 1000,
            }.items():
                self.assertAlmostEqual(
                    record["summary"][engine][key], value, delta=1e-3
                )

    def test_audio_quality(self):
        record = data("quality")
        for system in record["systems"].values():
            clips = system["clips"]
            self.assertEqual(len(clips), 4 * len(record["prompts"]))
            for key, value in system["mean"].items():
                self.assertAlmostEqual(
                    value, np.mean([c[key] for c in clips]), delta=1e-3
                )
            self.assertEqual(system["worst_pesq"], min(c["pesq"] for c in clips))
        new = record["systems"]["v0.2.0"]
        self.assertGreaterEqual(new["mean"]["pesq"], 4.55)
        self.assertEqual(max(c["word_start_diff_ms"] for c in new["clips"]), 0)

    def test_byte_totals(self):
        for package in data("sizes").values():
            for key in ("bytes", "gzip"):
                self.assertEqual(
                    sum(f[key] for f in package["files"].values()),
                    package["totals"]["total"][key],
                )
        for record in data("layout").values():
            self.assertEqual(
                sum(v for k, v in record.items() if k != "total"), record["total"]
            )


if __name__ == "__main__":
    unittest.main()
