import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from compare_pfm import compare


class Comparison(unittest.TestCase):
    def check(self, a, b):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ('a.pfm', 'b.pfm')]
            for path, values in zip(paths, (a, b)):
                path.write_bytes(b'PF\n1 1\n-1.0\n' + np.array(values, dtype='<f4').tobytes())
            return compare(*paths)

    def test_fixed_bounds(self):
        self.assertTrue(self.check([0, 1, -1], [1e-6, 1.000005, -1.000005]))
        self.assertFalse(self.check([0, 1, -1], [1.01e-6, 1, -1]))
        self.assertFalse(self.check([0, 1, -1], [0, 1.00002, -1]))

    def test_nonfinite(self):
        self.assertTrue(self.check([np.nan, np.inf, -np.inf], [np.nan, np.inf, -np.inf]))
        self.assertFalse(self.check([np.nan, np.inf, -np.inf], [0, np.inf, -np.inf]))
        self.assertFalse(self.check([np.nan, np.inf, -np.inf], [np.nan, -np.inf, -np.inf]))


if __name__ == '__main__':
    unittest.main()
