# HDR environment sampling

The latitude/longitude image uses +Y at the north pole and atan2(z,x) for
azimuth. Radiance is bilinear RGB, with wrapping across the azimuth seam and
clamping at the polar rows. The inherited orthonormal transform
(either handedness) is applied between local and world directions. Evaluation,
sampling and the solid-angle PDF use the same mapping.

`projection: "equal_area"` reads the PBRT/Clarberg square map directly from
linear EXR or PFM. Local +Z is the center, -Z the corners, and image rows run
top to bottom without a UV flip. Each cell covers `4*pi/(width*height)`
steradians; uniform UV samples inside a cell are uniform in solid angle.
Radiance is bilinear, with edge reflections that join adjacent regions of the
sphere. Alias weights integrate this filtered radiance over each cell with a
separable `[1/8, 3/4, 1/8]` tent kernel, so light samples also cover radiance
spilling into otherwise black cells. The proposal PDF remains constant inside
each cell. The same orthonormal transform applies to both projections.

An alias table samples the integral of reconstructed luminance over each cell.
Latitude/longitude weights integrate the bilinear tent against `sin(theta)`;
horizontal tent weights are `[1/8, 3/4, 1/8]`. This includes support in dark
neighbor cells and gives the light's power the same spherical integral as its
reconstructed radiance. The proposal PDF stays constant inside each cell.
Within a latitude/longitude cell, azimuth and cosine of elevation are uniform. A black
map falls back to a uniform sphere PDF with zero radiance. PDF values are
reconstructed from the stored FP32 table to account for threshold rounding.

Three independent 24-bit uniforms choose the alias bucket, alias branch and
azimuth residual, and row cosine. Splitting the bucket draw's fractional part
loses too much precision for large maps: the 2048×1024 regression would change
an expected 0.4 column probability to about 0.413.

The alias table is padded to a power of two, with zero-weight padding that
aliases actual proposal cells. Every bucket therefore has the same number of possible
24-bit inputs, including for non-power-of-two image sizes. Tests exhaust all
2^24 bucket inputs for a 3000×2000 map and compare host/device sampling probabilities.
When the number of pixels exceeds 2^24, the proposal cell stride doubles
along both axes until the alias table fits a 24-bit draw. Each cell sums the
integrated texel weights over its actual extent. Partial rows and columns
use their exact solid angle. The image and bilinear lookup keep their full
resolution. Each dimension must be below 2^24 and the product must fit a
uint32 index. Available memory and backend buffer limits still apply.

The shared environment suite checks normalization, rotations, black and disabled
maps, boundary draws, radiance/PDF agreement, and both large-map precision cases.
Latitude/longitude tests cover interpolated texels, wrapped seams, polar clamps,
sparse-map support, and independent spherical quadrature of the filtered energy.
Equal-area tests also check axes, inverse mapping, the spherical Jacobian, seam
filtering, importance-sampled energy recovery and an analytic Lambert path
integral with both MIS strategies.
Run `sowilo.environment.interpreter` and the corresponding `.vulkan` or `.metal`
CTest entries for enabled native backends. Record the actual device and revision
with each result; Linux GPU execution remains unverified.
