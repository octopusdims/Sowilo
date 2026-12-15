# Volume rendering

[README](../README.md) · [Scene format](scenes.md) · [Volume internals](volume-internals.md)

Sowilo renders homogeneous media and OpenVDB (`.vdb`) / NanoVDB (`.nvdb`) grids in both RGB and spectral modes—supporting spatial extinction/albedo/phase fields, single/dual Henyey–Greenstein and Rayleigh scattering, mesh medium boundaries, volume emission (constant, grid, and blackbody temperature), additive overlapping regions, and multiple scattering.

Surface and volume scattering events share `--depth`; null collisions and region/null-interface crossings do not consume depth. Set `integrator.volume_multiple_scattering: false` to evaluate direct lighting at the first volume scatter and terminate the path there.

## Minimal example

```json
{
  "media": [
    {"id": "air", "type": "vacuum"},
    {"id": "fog", "type": "homogeneous", "sigma_a": [0.1, 0.2, 0.3], "sigma_s": [0.8, 0.8, 0.8], "g": 0.2},
    {"id": "smoke", "type": "grid", "filename": "smoke.vdb", "grid": "density",
     "density_scale": 1.0, "sigma_a": [0.1, 0.1, 0.1], "sigma_s": [2.0, 2.0, 2.0]}
  ],
  "volumes": [
    {"id": "fog-box", "medium": "fog", "min": [-1, -1, -1], "max": [1, 1, 1]},
    {"id": "smoke-inst", "medium": "smoke", "translate": [0, 0, 2], "scale": [1, 2, 1]}
  ]
}
```

Try the included scenes right away (`sowilo_volume_fixture` generates deterministic procedural `.vdb` files when OpenVDB is enabled):

```sh
./build/linux/sowilo scenes/volumes/homogeneous.json --spp 256 --depth 8 --film png --path out/fog
./build/linux/sowilo_volume_fixture out/volume-example/density.vdb out/volume-example/attributes.vdb
./build/linux/sowilo scenes/volumes/spatial-smoke.json --spp 64 --depth 8 --film exr --path out/volume-example --out spatial-smoke
```

## Media and volumes

- **Units:** `sigma_a`, `sigma_s`, and `extinction` are in **inverse world metres** and are never scaled by `meters_per_unit` or instance scale. Scaling a volume changes its physical extent (and optical thickness), not its material coefficients.
- **Homogeneous media (`type: "homogeneous"`):** require explicit local `min` / `max` bounds when placed in `volumes` (or extend to surface crossings when bound to a mesh boundary).
- **Grid media (`type: "grid"`):** read a nonnegative, zero-background affine `FloatGrid` from `.vdb` or `.nvdb` (`grid` defaults to `"density"`, `density_scale` defaults to `1`). Bounds come automatically from nonzero voxel support plus the 1-voxel trilinear halo; explicit `min`/`max` are rejected.
- **Transforms:** `volumes` entries accept the same TRS or row-major `matrix` as mesh instances; `meters_per_unit` applies on the world side, and the VDB's index-to-world transform composes inside it.
- **Additive overlaps:** overlapping entries in `volumes` sum their extinction, scattering, and emission coefficients and weight their phase functions by local scattering.

## Spatial fields, volume materials, and phase functions

Instead of fixed `sigma_a`/`sigma_s`/`g`, a medium can reference a named `volume_materials` entry driven by `volume_fields` (`sigma_t = density * extinction`, `sigma_s = sigma_t * albedo`, `sigma_a = sigma_t * (1 - albedo)`—for `type: "homogeneous"`, `density = 1`):

```json
{
  "volume_fields": [
    {"id": "height", "type": "grid", "filename": "attributes.vdb", "grid": "height", "translate": [0, 0.2, 0]},
    {"id": "color", "type": "color_ramp", "input": "height", "points": [
      {"position": 0, "value": [0.9, 0.2, 0.1]},
      {"position": 1, "value": [0.1, 0.4, 0.95]}
    ]},
    {"id": "g", "type": "remap", "input": "height", "scale": 1.2, "offset": -0.6}
  ],
  "volume_materials": [
    {"id": "smoke-mat", "extinction": [2.1, 2.1, 2.1], "albedo": "color", "anisotropy": "g"}
  ],
  "media": [
    {"id": "smoke", "type": "grid", "filename": "density.vdb", "material": "smoke-mat"}
  ],
  "volumes": [{"id": "smoke-region", "medium": "smoke"}]
}
```

### Supported `volume_fields` nodes (max 64 reachable nodes, acyclic)

| `type` | Parameters | Result |
| --- | --- | --- |
| `constant` | `value` (scalar or RGB) | scalar or color |
| `grid` | `filename`, `grid` (default `"density"`), matrix/TRS (signed values & nonzero background allowed) | FP32 scalar |
| `remap` | `input`, `scale`, `offset` | scalar affine remap |
| `scalar_ramp` | `input`, sorted `points: [{position, value}]` | piecewise-linear scalar (clamped outside knots) |
| `color_ramp` | `input`, sorted `points: [{position, value}]` | piecewise-linear RGB |
| `rgb` | scalar `r`, `g`, `b` | RGB color |

Parameter ranges are verified up front across all stored voxels, inactive tiles, and background (`extinction >= 0`, `albedo` in `[0, 1]`, HG `g` in `(-1, 1)`). Coordinate mapping is `world = region_placement * field_placement * grid_transform * index`.

### Phase models (`phase` on `volume_materials`)

- **Henyey–Greenstein (default):** `{"type": "hg", "g": ...}` (or shorthand `anisotropy` on the material, cannot combine both).
- **Dual HG:** `{"type": "dual_hg", "g1": ..., "g2": ..., "weight": ...}` (`weight * HG(g1) + (1 - weight) * HG(g2)`, each parameter constant or scalar field).
- **Rayleigh:** `{"type": "rayleigh"}` — unpolarized `3 * (1 + cos²θ) / (16π)` (see `scenes/volumes/rayleigh.json`).

## Mesh medium boundaries

Bind media to closed meshes via `interior` (negative geometric-normal side) and `exterior` (positive geometric-normal side; `null` = vacuum) on `instances`:

```json
{
  "media": [
    {"id": "water", "type": "homogeneous", "ior": 1.33, "sigma_a": [0.45, 0.08, 0.015], "sigma_s": [0, 0, 0]},
    {"id": "glass", "type": "vacuum", "ior": 1.5}
  ],
  "surfaces": [{"id": "smooth", "type": "dielectric", "roughness": 0}],
  "instances": [
    {"id": "water-top", "geometry": "water-mesh", "surface": "smooth", "interior": "water", "exterior": null},
    {"id": "inner-glass", "geometry": "glass-mesh", "surface": "smooth", "interior": "glass", "exterior": "water"}
  ]
}
```

- At an explicit boundary, dielectric Fresnel/refraction uses the ratio of the two medium `ior` values (default `1`). Set `camera.medium` if the camera starts inside a medium.
- Use a surface with `"type": "interface"` for a scattering-free medium boundary (requires equal interior/exterior IORs; consumes no depth; transparent to shadow rays).
- Boundary instances must be camera-visible and cannot use `alpha_texture`. Do not list the same physical medium in both `volumes` and a mesh boundary (its coefficients would be counted twice).

## Volume emission

- **Constant / density-modulated emission:** `emission: [r, g, b]` (linear RGB radiance per world metre; valid even with zero extinction). On grid media, multiplies by `density * density_scale` unless an `emission_grid` from the same file replaces that density factor over its own support.
- **Blackbody thermal emission:** set `temperature_grid`, `temperature_scale` (default `1`), `temperature_offset` (default `0`), and `emission_scale` (default `1`). Computes `T = (field - temperature_offset) * temperature_scale` in kelvin (`≤100 K` emits zero; `>50,000 K` is rejected) and adds `sigma_a * density * density_scale * emission_scale * B(T)` using a peak-normalized Planck spectrum.
- Emissive volumes are importance-sampled with octree power proposals and combined with BSDF/phase sampling via power-heuristic MIS.

## Spectral volumes

In `"color_mode": "spectral"`, volume absorption, scattering, transmittance, and emission evaluate at the path's sampled wavelength (360–830 nm):
- `sigma_a`, `sigma_s`, `emission`, `extinction`, and `albedo` accept piecewise-linear `{"samples": [[nm, val], ...]}` curves (existing RGB optical coefficients interpolate across 450/550/650 nm anchors).
- `temperature_grid` evaluates the peak-normalized Planck spectrum directly at the path wavelength.
- Spatial RGB material fields evaluate first and then convert at the sampled wavelength.

## Transmittance estimators and `--volume-statistics`

`--transmittance rrt|rt|dt` (default `rrt`) selects the shadow and pure-absorption transmittance estimator:
- **`rrt`** (residual ratio tracking) — integrates a constant control analytically in each octree cell and samples the signed residual. Equal lower and upper bounds require no residual samples.
- **`rt`** (ratio tracking) — multiplies fractional survival weights.
- **`dt`** (delta tracking) — coupled binary survival across RGB.

RT and RRT check for Russian roulette after sampled events and when leaving a heterogeneous interval if more of the ray remains. This includes intervals where analytic attenuation alone reduced transmittance. When the largest RGB channel is positive and below `0.05`, 75% of paths terminate and survivors receive 4× weight. Purely homogeneous intervals skip roulette.

Passing `--volume-statistics` writes counters into the `sowilo.render` JSON:
- `coefficient_queries`, `emission_queries`, `intervals`, `direct_tracking_events`, `direct_connections`
- In spectral mode, also `cell_fallbacks` and `candidate_events`.
