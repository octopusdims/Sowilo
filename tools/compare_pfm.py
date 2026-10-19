"""Fixed, componentwise FP32 image acceptance for paired performance runs."""
from pathlib import Path
import numpy as np


def read_pfm(path):
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'PF':
            raise ValueError('expected RGB PFM')
        width, height = map(int, stream.readline().split())
        scale = float(stream.readline())
        if width <= 0 or height <= 0 or abs(scale) != 1:
            raise ValueError('invalid PFM dimensions or scale')
        data = np.frombuffer(stream.read(), dtype='<f4' if scale < 0 else '>f4')
        return data.reshape(height, width, 3)


def compare(reference, candidate):
    a, b = read_pfm(reference), read_pfm(candidate)
    if a.shape != b.shape:
        return False
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return False
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    infinite = np.isinf(a)
    if not np.array_equal(a[infinite], b[infinite]):
        return False
    finite = np.isfinite(a)
    x, y = a[finite].astype(np.float64), b[finite].astype(np.float64)
    return bool(np.all(np.abs(y - x) <= 1e-6 + 1e-5 * np.abs(x)))
