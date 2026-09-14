# HDR environment sampling

The latitude/longitude image uses +Y at the north pole and atan2(z,x) for
azimuth. Radiance is nearest-texel RGB, with the inherited orthonormal transform
(either handedness) applied between local and world directions. Evaluation,
sampling and the solid-angle PDF use the same mapping.

An alias table samples luminance times each cell's exact spherical area.
Within the chosen cell, azimuth and cosine of elevation are uniform. A black
map falls back to a uniform sphere PDF with zero radiance. PDF values are
reconstructed from the stored FP32 table to account for threshold rounding.

Three independent 24-bit uniforms choose the alias bucket, alias branch and
azimuth residual, and row cosine. Splitting the bucket draw's fractional part
loses too much precision for large maps: the 2048×1024 regression would change
an expected 0.3 column probability to about 0.333.

The alias table is padded to a power of two, with zero-weight padding that
aliases actual pixels. Every bucket therefore has the same number of possible
24-bit inputs, including for non-power-of-two image sizes. Tests exhaust all
2^24 bucket inputs for a 3000×2000 map and compare CPU/GPU sampling probabilities.
Maps are limited to 2^24 actual pixels; extra table storage is less than 2×.

The shared environment suite checks normalization, rotations, black and disabled
maps, boundary draws, radiance/PDF agreement, and both large-map precision cases.
Run `sowilo.environment.interpreter` and the corresponding `.vulkan` or `.metal`
CTest entries for enabled native backends. Record the actual device and revision
with each result; Linux GPU execution remains unverified.
