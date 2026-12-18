# Scene format (`sowilo.scene`)

[README](../README.md) · [Rendering & CLI](rendering.md) · [Volume rendering](volumes.md)

Sowilo scenes are standard JSON files with `"format": "sowilo.scene"`. Asset paths are resolved relative to the scene file. Unknown properties, duplicate IDs, and dangling references fail validation explicitly (`sowilo --validate scene.json`).

## Top-level structure

| Section | Required | Purpose |
| --- | :---: | --- |
| `format` | Yes | Must be `"sowilo.scene"` |
| `meters_per_unit` | No | World scale applied once to cameras, instances, and volume placements (default `1`) |
| `integrator` | Yes | Requires `"type": "path"` or [`"type": "sppm"`](sppm.md). The type controls which sampling and transport settings are available |
| `camera` | Yes | Perspective, orthographic, or panorama camera + shutter/motion/clipping |
| `film` | No | Resolution, reconstruction filter, CIE sensor response, and default output/display settings |
| `textures` | No | Typed color/float texture graphs (image, checker, constant, scale, add, mix, power, sqrt, channel, linearize) |
| `surfaces` | No | Material definitions (13 types, acyclic graph for `mix`/`layered`) |
| `geometry` | No | Triangle meshes (`obj`, `ply`), generated `quad`/`box`, and `bspline_curves` (`.sowcv`) |
| `instances` | No | Placed geometry instances (transform, surface, emission, visibility, light links, medium boundaries) |
| `point_instance_batches` | No | Bulk shared-geometry placements from `.sowpt` files |
| `lights` / `area_emitters` / `light_link_groups` | No | Analytic delta lights, mesh emitters, and up to 32 light-linking groups |
| `environment` / `camera_environment` | No | HDR lighting sky and optional separate primary-ray background |
| `media`, `volumes`, `volume_fields`, `volume_materials` | No | Homogeneous and VDB/NanoVDB media—see [Volume rendering](volumes.md) |

A pure volume scene can omit `geometry`, `surfaces`, and `instances`.

## Integrator and spectral inputs

`integrator.type` selects `path` or `sppm`. The path tracer accepts optional `spp`, `depth`, `seed`, `sampler`, `light_sampler`, `color_mode` (`"rgb"` or `"spectral"`), `transmittance` (`"rrt"`, `"rt"`, `"dt"`), `volume_multiple_scattering` (default `true`; `false` ends paths after the first volume scatter), `volume_statistics`, and [`mnee`](manifold.md) (default `false`). Any matching CLI flag overrides the scene value.

With `"type": "sppm"`, `spp` counts complete iterations. Optional `photons_per_iteration` is a positive integer, `initial_radius` is a positive length in scene units converted by `meters_per_unit`, and `sppm_alpha` must be strictly between zero and one. These three fields are only valid on an SPPM integrator. See [integrator selection](rendering.md#integrator-selection) for supported scenes and defaults.

```json
{"integrator": {"type": "sppm", "spp": 32, "depth": 6, "photons_per_iteration": 262144, "sppm_alpha": 0.6666667}}
```

### Spectral mode (`"color_mode": "spectral"`)

Traces one sampled wavelength per camera sample over **360–830 nm** and projects through the CIE 1931 observer into linear sRGB before Film accumulation. Existing RGB inputs are reconstructed automatically, or you can author sampled curves directly:

```json
{"id": "paint", "type": "matte", "color": {"samples": [[420, 0.1], [520, 0.75], [720, 0.2]]}}
{"id": "lamp",  "type": "area",  "radiance": {"samples": [[520, 0], [530, 3], [540, 0]]}}
{"id": "glass", "type": "dielectric", "ior": 1.5, "abbe_number": 50}
```

- Curves need ≥2 finite `[wavelength_nm, value]` pairs in strictly increasing wavelength order (linearly interpolated; zero outside their range).
- Surface `color`, `transmittance`, and coated-conductor `reflectance` curves stay in `[0, 1]` and replace the corresponding texture input.
- `conductor` and `coatedconductor` accept paired `eta` (>0) and `k` (≥0) curves covering the full 360–830 nm span.
- Light `radiance` / `intensity` / `irradiance` accept unbounded nonnegative curves.
- `abbe_number` (>0) adds dispersion to standalone `dielectric` surfaces (`ior` is the index at 587.56 nm; medium boundaries and `mix`/`layered` children use scalar IOR).
- Native spectral fields require spectral mode (`--color-mode spectral` or `integrator.color_mode`). See [Volume rendering](volumes.md#spectral-volumes) for spectral media.

## Camera and film

### Camera

| Type | Key parameters | Notes |
| --- | --- | --- |
| `"perspective"` (alias `"pinhole"`) | `origin`, `target`, `up`, `fov` (vertical degrees), optional `horizontal_flip`, `screen_window: [l, r, b, t]` (units of `tan(fov/2)`), `lens_radius` (`0`), `focal_distance`, `clipping_range: [near, far]` | `pinhole` requires `lens_radius == 0`; `screen_window` preserves framing independent of `--size` |
| `"orthographic"` | `origin`, `target`, `up`, `scale` (vertical span in scene units, default `2`), `screen_window`, `horizontal_flip`, `clipping_range` | Parallel rays with finite initial footprint |
| `"panorama"` (alias `"spherical"`) | `origin`, `target`, `up`, `horizontal_flip` | 360° × 180° lat-long (`target` at center); rejects `screen_window`, `lens_radius`, and `clipping_range` |

- **Motion blur:** add `shutter_open` / `shutter_close` (seconds, default `0`) on `camera` and `velocity: [vx, vy, vz]` (scene units/s) on `camera` and/or `instances`. Translation is continuous across each path's sampled shutter time (moving instances each add one native ray query; rotation/deformation and animated media are unsupported).
- **Camera medium:** set `camera.medium` to a medium ID if the camera starts inside a medium (defaults to vacuum). With `clipping_range`, medium boundaries crossed before the near plane update the starting medium, while the clipped segment contributes no absorption, scattering, or emission.

### Film

Optional `film` settings:
- `resolution: [width, height]` — default output size (overridden by `--size`; fallback `256×256`).
- `filter: {"type": "box|tent|gaussian|mitchell", "radius": r}` — pixel reconstruction filter (`radius` in `[0.001, 16]`, defaults: Box `0.5`, Tent `1`, Gaussian/Mitchell `2`; Gaussian `alpha` default `2`; Mitchell `b`, `c` default `1/3`).
- Sensor response (applied per path sample before accumulation): `iso` (default `100`), `max_component` (optional CIE XYZ clamp), `white_balance` (`0` = off, or `4000..25000` K Bradford daylight adaptation to D65).
- Default output/display: `file` (relative path ending in `.ppm`/`.pfm`/`.exr`/`.png`), `tone` (`standard`/`reinhard`), `exposure` (EV), `aovs` (`shadow`, `ng`, `ns`, `ns-raw`).

## Geometry and instances

### Geometry types

| `type` | Parameters & rules |
| --- | --- |
| `"obj"` | `filename`, optional `normal: "source"\|"source_weighted"` (`source_weighted` keeps inverse-transpose normal lengths until hit interpolation), `uv: "zero"\|"triangle"`. Triangles only; negative indices supported; smoothing groups / MTL rejected. |
| `"ply"` | `filename`, optional `normal`, `uv`, `degenerate: "reject"\|"discard"`. Binary little-endian indexed triangles (`float32`/`float64` positions, optional normals, UVs `u/v`/`s/t`/`texture_u/v`/`texture_s/t`, optional `face_indices`). |
| `"quad"` / `"box"` | Built-in procedural shapes (no explicit normals/UVs; note `box` faces inward for room scenes—set `reverse_orientation: true` when enclosing a medium). |
| `"bspline_curves"` | `filename` pointing to a `.sowcv` file (cubic uniform B-splines on CPU/Vulkan/Metal; round tubes without normals, oriented ribbons with per-control normals; cannot be emitters or medium boundaries). |

**Binary `.sowcv` layout (little-endian):** 8-byte magic `SOWCV001`, three `uint32`s (`strand_count`, `total_controls`, `has_normals` 0/1), `strand_count` `uint32` per-strand control counts (each ≥4), `total_controls` `float32[4]` `(x, y, z, diameter)` records, plus optional `total_controls` `float32[3]` nonzero normals.

### Instances and point batches

Each entry in `instances` references `geometry` and `surface`, plus optional:
- **Smooth caustics** — Set `mnee_caster: true` on each static, uncut triangle mesh with a smooth dielectric or conductor surface that should participate in [manifold connections](manifold.md). This defaults to false. The same field works on point-batch prototype parts. Tangent-space normal maps are supported. Height bump and coverage maps are excluded. The marker is validated even with the estimator disabled.
- **Transform:** either row-major 16-element `matrix` OR TRS (`translate`, `rotate` degrees as `Rz*Ry*Rx`, `scale`)—mutually exclusive; must be finite and invertible.
- **Orientation:** `orientation: "winding"` (default; flips shading normals to world winding) or `"source"` (orients geometric normals to authored normals), plus `reverse_orientation: true`.
- **Visibility & lighting:** `camera_visible` (default `true`; `false` hides from primary rays while keeping shadows/indirect; medium boundaries must stay camera-visible), `light_links` (receiver group names), `alpha_texture` (overrides material cutout), `velocity` (translation motion blur), and `interior` / `exterior` medium IDs.

For large instanced sets, `point_instance_batches` reads binary `.sowpt` files (`SOWPT001` magic + 100-byte little-endian records: `uint32 prototype_index` where `0xffffffff` is inactive + 12 `float64` values for the top three rows of an affine transform):

```json
{
  "point_instance_batches": [
    {
      "filename": "field.sowpt",
      "prototypes": [[{"geometry": "blade", "surface": "grass"}]]
    }
  ]
}
```

Batch, point, and prototype-part matrices compose in `batch * point * part` order, and `meters_per_unit` applies once.

## Surfaces (materials)

Every surface entry has an `id` and `type`. Unless noted otherwise, colors/reflectances stay in `[0, 1]`, and any surface except `mix` and `interface` can take either `normal_texture` (color; use `encoding: "linear"` on PNGs) or `bump_texture` (float; default world-space height, or `"bump_space": "object"` for object-space offsets). Any outer surface (or instance) can take float `alpha_texture` for stochastic alpha cutouts.

| `type` | Key parameters & defaults | Notes |
| --- | --- | --- |
| `matte` | `color` / `color_texture` | Lambertian diffuse |
| `plastic` | `color`, `roughness`, `u_roughness`/`v_roughness`, `remap_roughness`, `ior`, `absorption`, `thickness` | Dielectric-coated diffuse; supports anisotropic GGX |
| `conductor` | `eta`, `k` (RGB or spectral curves), `roughness` (`0`), `u_roughness`/`v_roughness`, `remap_roughness` | Smooth delta or anisotropic GGX metal. Optional `film_ior` and `film_thickness_nm` |
| `dielectric` | `ior` (`1.5`), `roughness` (`0`), `u_roughness`/`v_roughness`, `remap_roughness`, optional `abbe_number` | Smooth delta or anisotropic GGX glass; uses medium IOR ratio at explicit boundaries |
| `thindielectric` | `ior` (`1.5`) | Infinitesimally thin lossless glass sheet (internal reflections, straight-through transmission, no IOR change) |
| `diffusetransmission` | `color` (`0.25`), `transmittance` (`0.25`), `scale` (`1`), `_texture` variants | Two-sided Lambertian reflection + transmission (no IOR change) |
| `dielectricdiffusetransmission` | `ior` (`1.5`), `roughness` (`0`), `remap_roughness` (`true`), `transmittance` (`[0,0,0]`), `scale` (`1`), `roughness_texture`, `transmittance_texture` | Dielectric interface combined with diffuse transmission |
| `principled` | `color`, `roughness`, `ior` (≥1), `metallic`, `specular_tint`, `anisotropy`, `clearcoat`, `clearcoat_gloss` (`1`), `sheen`, `sheen_tint` (`0.5`), `specular_transmission`, `diffuse_transmission` (`[0,2]`), `flatness`, `thin` (`false`) | **RGB mode only.** All 10 scalar controls accept `<name>_texture`; `diffuse_transmission` and `flatness` require `"thin": true` |
| `coateddiffuse` | `color`, `roughness` (`0.1`), `ior` (`1.5`), `remap_roughness`, `thickness` (`0.01`), `albedo` (`0`), `g` (`0`) | Lowered to unbiased `layered` random walk |
| `coatedconductor` | `roughness` (`0`), `substrate_roughness` (>0), `eta`/`k` or `reflectance`, `ior`, `thickness`, `albedo`, `g` | Lowered to unbiased `layered` random walk |
| `layered` | `interfaces: [id, ...]`, `slabs: [{thickness, albedo, g}, ...]` (`len(interfaces) - 1`) | Arbitrary finite parallel stack ordered `+ng → -ng`; see [Transport & film](transport-and-film.md#layered-materials) |
| `mix` | `first`, `second`, `amount` (`0.5`) / `amount_texture` | Unbiased stochastic mixture `(1 - a) * first + a * second`; acyclic graph; no child alpha or `interface` |
| `interface` | *(none)* | Null medium boundary (requires equal-IOR interior/exterior media; no scattering or emission) |

- `roughness_texture` is supported on `plastic`, `conductor`, `dielectric`, `dielectricdiffusetransmission`, `coateddiffuse`, `coatedconductor`, and `principled`. `u_roughness_texture` / `v_roughness_texture` work on `plastic`, `conductor`, and `dielectric`.
- For PBRT v4 imports, set `remap_roughness: false` (or insert a `sqrt` texture node) so roughness isn't remapped twice.

### Thin-film interference

An optional single transparent film on a `conductor` changes its Fresnel reflectance. Specify the **bare** substrate's optical constants. The film index is relative to the incident medium (default 1.5, minimum 1). Thickness is in nanometers (default 0, disabled), independent of scene units. Both smooth and rough conductors use the same polarized Airy calculation, with the local microfacet incidence angle for rough reflection. RGB uses representative wavelengths of 610, 550 and 460 nm. Spectral mode uses the path wavelength. The coating is lossless and has a constant index. Thick films can alias under three-wavelength RGB sampling.

```json
{"id":"oxide","type":"conductor","eta":[1,1,1],"k":[2.21,2,1.81],
 "roughness":0.2,"film_ior":1.13,"film_thickness_nm":300}
```

## Textures

Image nodes accept `max_anisotropy`, an integer from 1 to 16. The default 1 keeps the original trilinear filter. Try 8 on oblique surfaces. Each image view has its own limit, even when it shares pixels. For triangles the renderer projects the ray cone onto the tangent plane and transforms the resulting ellipse into texel space. It averages trilinear samples along the major axis, increasing the mip width if the tap limit would otherwise undersample the footprint. Curves and standalone queries fall back to axis-aligned UV widths. The setting applies to data maps, normals and alpha as well as color. This is independent of GGX roughness anisotropy.

Nodes in `textures` have `value_type: "color"` (default) or `"float"` and form an acyclic graph (max 64 reachable nodes per root, forward references allowed):

| `type` | Parameters | Notes |
| --- | --- | --- |
| `constant` | `value` (scalar or RGB) | Signed intermediates allowed; reflectance/roughness roots must stay in `[0, 1]` |
| `image` | `filename` (`.pfm`, `.png`, `.exr`), optional `coordinates: {type: "uv_mapping", scale, offset}`, `encoding: "srgb"\|"linear"`, `channel: "r"\|"g"\|"b"\|"luminance"\|"alpha"\|"average"` (float nodes) | Repeat addressing, trilinear mipmaps via ray-cone footprints, UV `(0, 0)` bottom-left. Color PNG defaults to `srgb`, scalar PNG to `linear`; alpha is always linear. |
| `checker` | `even`, `odd`, `coordinates` | Analytically filtered procedural checker using ray/UV footprints |
| `scale` / `add` | `a`, `b` | Color ×/± color, color ×/± float, or float ×/± float |
| `mix` | `a`, `b`, `weight` (scalar in `[0, 1]`) | Linear interpolation between matching types |
| `power` | `input` (≥0), `exponent` (positive, matching type) | Componentwise power |
| `sqrt` | `input` (float, ≥0) | Useful for PBRT roughness conversion with `remap_roughness: false` |
| `channel` | `input` (color), `channel: "r"\|"g"\|"b"` | Extracts one channel as `float` |
| `linearize` | `input` (color) | Applies sRGB-to-linear transfer (do not double-apply on sRGB-decoded PNGs) |

## Lights, light linking, and environments

### Analytic lights (`lights`) and area emitters (`area_emitters`)

```json
{"id": "bulb", "type": "point", "position": [0, 2, 0], "intensity": [10, 10, 10]}
{"id": "spot", "type": "spot", "position": [0, 2, 0], "direction": [0, -1, 0], "intensity": [10, 10, 10], "inner_angle": 20, "outer_angle": 30}
{"id": "sun",  "type": "directional", "direction": [0, -1, 0], "irradiance": [1, 1, 1]}
```

`distant` aliases `directional`; `direction` points from light into the scene; spot angles are half-angles in degrees with quartic falloff. Attach mesh emission via `area_emitters` (with `radiance`, single-sided following instance orientation).

**Light linking:** list up to 32 group names in top-level `light_link_groups`. A light or area emitter with `"light_link": "key"` illuminates only surfaces whose `light_links` array includes `"key"`; ungrouped emitters and the environment illuminate everything. Volumes receive only ungrouped emitters and the environment, and camera rays still see linked emitters directly.

### Environments (`environment` & `camera_environment`)

Both take a linear `.exr` or `.pfm` image, optional `scale`, `projection: "latlong"` (default) or `"equal_area"` (PBRT/Clarberg square map, `+Z` center, `-Z` corners), and row-major orthonormal `rotation` (determinant `+1` or `-1`).
- `environment` illuminates the scene and acts as default background on missed rays.
- `camera_environment` replaces only primary-ray misses without adding illumination or changing lighting PDFs.

## Asset helper tools

- **Color-space conversion (`tools/exr_color.py`):** Sowilo assumes linear sRGB primaries and does not auto-convert EXR chromaticities. Convert wide-gamut EXRs first:
  ```sh
  python tools/exr_color.py sky.exr out/sky-srgb.pfm --reader build/linux/sowilo_exr_read
  ```
- **OBJ repair (`tools/repair_obj.py`):** repairs and validates triangle OBJ meshes before rendering.
