"""Check the actual checked-in threshold tile, including its noise spectrum."""

import re
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
source = (root / "src/film/blue_noise_ranks.inl").read_text(encoding="utf-8")
ranks = np.array([int(x) for x in re.findall(r"\d+", source.split("\n", 1)[1])]).reshape(64, 64)
assert np.array_equal(np.sort(ranks.ravel()), np.arange(4096)), "rank tile must be a complete permutation"
thresholds = (ranks + .5) / 4096 - .5
assert thresholds.mean() == 0 and abs(thresholds).max() < .5
frequency = np.fft.fftfreq(64) * 64
radius = np.hypot(frequency[:, None], frequency[None, :])
for fraction in (.25, .5, .75):
    mask = (ranks < fraction * 4096).astype(float) - fraction
    power = abs(np.fft.fft2(mask)) ** 2
    ratio = power[(radius > 0) & (radius < 5)].mean() / power[radius > 10].mean()
    assert ratio < .15, f"low-frequency noise is not suppressed at {fraction}: {ratio}"
    print(f"blue-noise occupancy={fraction}: low/high spectral power={ratio:.6f}")
