# Transport, sampling, and film

[README](../README.md) · [Architecture](architecture.md) · [Scene format](scenes.md)

Algorithmic notes for Sowilo's RNG/Sobol sequences, HDR environment sampling, finite-precision ray offsets, layered materials, and compensated Film/Display pipeline.

## Samplers and light selection

### Independent PCG & 128-D Sobol

- **Independent (default):** 32-bit PCG RXS-M-XS (LCG multiplier `747796405`, increment `2891336453`, output multiplier `277803737`), mixing all 64 bits of `--seed`, linear pixel index, and global sample index. Top 24 bits map to exact FP32 values in `[0, 1)`.
- **Sobol (`--sampler sobol`):** 128-dimensional Joe–Kuo direction numbers with per-pixel/dimension/seed XOR scrambling and a hashed fallback for dimensions ≥128.
- **Dimension layout:** 2 pixel-jitter draws (+ 2 concentric-disk aperture draws only when `lens_radius > 0`), then 8 fixed draws per bounce (*light select, light index, light u/v, BSDF component, BSDF u/v, Russian roulette*) drawn before material/visibility branches. Volume null-collision retries and uniform light rejection sampling use local PCG streams so they never shift the main bounce dimensions.
- **Path Russian roulette:** starts after 3 real scattering events; paths with `max(|throughput|) * eta² >= 0.5` always survive, otherwise survive with `max(0.05, q)`.

### Light samplers

`light/light_set` assigns stable light IDs once. `sampler/light/` implements three selection policies behind one sample/PMF interface:
- **`power` (default):** binary distribution tree + direct PMF lookup table.
- **`uniform`:** no distribution buffer; uses multiply-high rejection so non-power-of-two counts stay unbiased.
- **`bvh`:** spatial light BVH weighting node power by inverse squared distance to bounds, with an outer power split for the environment.

## HDR environment sampling

Both `latlong` and `equal_area` projections apply the same row-major orthonormal `rotation` matrix (supporting determinant `+1` or `-1`) between local and world directions:

- **Latitude–longitude (`"latlong"`):** `+Y` is the north pole, azimuth `atan2(z, x)`, bilinear RGB wrapping across the azimuth seam and clamping at poles. Alias weights integrate the separable `[1/8, 3/4, 1/8]` bilinear tent against `sin(theta)` so radiance spilling into black neighbor texels keeps positive PDF.
- **Equal-area (`"equal_area"`):** PBRT/Clarberg square map (`+Z` center, `-Z` corners, rows top-to-bottom), `4π / (W * H)` steradians per cell, reflected seam filtering, and `[1/8, 3/4, 1/8]` tent integration.
- **Large-map precision:** the alias table pads to a power of two and uses three separate 24-bit uniform draws (bucket, alias branch + u residual, v/cosine residual). When `W * H > 2²⁴`, proposal cell stride doubles along both axes until the table fits a 24-bit draw while keeping full-resolution bilinear lookup.

## Finite-precision ray origins

Because native acceleration structures intersect object-space triangles through instance matrices while shading reconstructs hits in world space, a fixed position epsilon fails on large or sheared triangles.

`geometry/triangle.hpp` offsets ray origins outward along the geometric normal using two conservative FP32 error terms (`gamma(n) = n·u / (1 - n·u)`, `u = 2⁻²⁴`):
1. A base triangle/instance bound covering vertex transformation, barycentric reconstruction, intersection (using `2 × max object edge extent`), and transform translation error.
2. A per-instance `traversal_error` multiplier applied to `max(|world_pos|)` for remaining world-to-object rounding.

After displacing along `ng`, coordinates step by one `next_float_up`/`next_float_down` in the offset direction. Shadow/connection rays apply the same construction at both endpoints and keep `t_max = next_float_down(1)` on the unnormalized segment; MIS distances always use the original un-offset positions.

## Layered materials

`layered`, `coateddiffuse`, and `coatedconductor` all run through `surface/layered_walk.hpp`, implementing an unbiased path-space random walk over an arbitrary finite stack of interfaces and optical slabs (following Guo et al. 2018 and Gamboa et al. 2020 §4.1):

- **Data-driven stack:** `MaterialResources` uploads immutable `stack_nodes`, `stack_interfaces`, and `stack_media` buffers. Stack depth sizes a private composition stack (not internal bounce count), so deeper layer stacks change buffer rows rather than generated shader code.
- **Sampling (analog walk):** bounces between interfaces and HG free flights inside slabs (`extinction = 1`, `albedo` = scattering fraction). After 4 non-identity events, Russian roulette uses `clamp(max(beta) * eta², 0.05, 0.95)` in radiance mode (`clamp(max(beta), 0.05, 0.95)` in importance mode) with no fixed bounce cutoff.
- **Evaluation:**
  - All-continuous stacks use Gamboa's transmission-only reverse suffix connecting at the final reflection, final volume collision, or first interface.
  - Stacks with any potentially smooth/delta interface use a Guo-style split at the **last continuous event**, replaying a delta-only reverse suffix from an independent seed.
- **MIS proxy:** `Scatter::weight` holds the complete path throughput multiplier while `Scatter::pdf` stays empty; continuous light MIS uses the deterministic proxy `q(wi) = |dot(ng, wi)| / (2π)` exclusively inside power-heuristic weights (`p² / (p² + q²)` and `q² / (p² + q²)`)—never dividing throughput by `q`. Delta events never compete with continuous light samplers.
- External scene media update only when a path exits the opposite side of the entire stack.

## Film, display, and statistics

### Sensor response and TwoSum accumulation

1. Optional `film` sensor response runs **per completed sample** before accumulation: `iso / 100` scaling → optional CIE XYZ `max_component` uniform clamp → optional Bradford daylight `white_balance` to D65. (In spectral mode, wavelength radiance projects through CIE 1931 to linear sRGB first; AOVs bypass sensor response.)
2. Every pixel stores two aligned `float3` planes—a leading FP32 sum and a **TwoSum** error residual—updated in increasing global sample order across batches (adding 16 bytes/pixel per active plane). This prevents dim paths from vanishing after bright samples and preserves negative Mitchell filter lobes without requiring native FP64.
3. CPU resolve (`Film::average()`) sums both components in FP64 and divides once by the exact integer SPP.

### Device display and blue-noise dithering

`Display` converts `PathRenderer::film_view()` directly on the device into a reusable RGBA32F swapchain texture with zero image download for exposures ≤100 EV (above 100 EV, it falls back to the CPU `ToneMapper` to avoid GPU subnormal flushing).

PNG, PPM, and `--preview` apply exposure, `--tone` (`standard` or `reinhard`), sRGB transfer, and a fixed **64×64 void-and-cluster blue-noise rank tile** (`film/blue_noise.hpp`, single shared threshold per RGB pixel in `(-0.5, 0.5)` 8-bit code values anchored to pixel coordinates so progressive previews don't flicker). Regenerate the tile with `python tools/generate_blue_noise.py` if needed.

### `FilmStatistics`

`film/statistics.hpp` uses `Runes::Algorithms` to compute total luminance and invalid-pixel count directly on a `DeviceFilmView` without downloading pixels to the host.
