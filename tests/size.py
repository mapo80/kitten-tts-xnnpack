"""Regression budget for the Italian model, measured without compression."""

import sys
import unittest
from pathlib import Path


class Size(unittest.TestCase):
    def test_smaller_than_deployed_weights(self):
        self.assertLess(Path(sys.argv[1]).stat().st_size, 17_210_390)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
