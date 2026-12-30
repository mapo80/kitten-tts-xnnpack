"""Regression budget for the Italian model, measured without compression."""

import sys
import unittest
from pathlib import Path


class Size(unittest.TestCase):
    def test_model(self):
        self.assertLessEqual(Path(sys.argv[1]).stat().st_size, 12_024_752)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
