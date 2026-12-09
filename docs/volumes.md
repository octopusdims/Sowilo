# Volume rendering

The integrator setting `volume_multiple_scattering` defaults to `true`.
Set it to `false` to include direct lighting at the first volume scatter
and end that path there. Surface interactions can still precede the scatter.
This option applies to the shared volume integrator across native backends.

The volume pipeline reads `.nvdb` directly, or imports `.vdb` on the CPU and
converts it with the official `createNanoGrid` interface. Both paths upload the
prepared NanoVDB buffer without resampling or quantization. A cached
device reader and separate majorant octree serve density lookup and traversal.
The Runes implementation supports spatial RGB extinction/albedo, single or dual
HG and Rayleigh phase functions, multiple
scattering, volume shadows and additive overlapping regions. Surface and volume
events share the path depth; null collisions and region boundaries do not consume it.
Both RGB and [spectral transport](#spectral-homogeneous-media) support homogeneous
media, density grids, and spatial volume material fields.

## Module boundaries

`assets/` owns immutable scalar storage and the `assets/vdb/` importers.
`field/` owns expressions and field evaluation; `medium/` owns physical material
properties, density/control hierarchies and local encoding. `scene/` owns world
placement, final table validation, upload and spatial queries. `transport/`
owns collision and transmission estimators; `phasefunction/` owns phase models.
`assets/vdb/loaders.hpp` is the import interface. `sowilo_volume_io` provides
both loaders without scene parsing; OpenVDB and compression stay private.
The independent `tests/cpu_consumer` CMake entry point requires none of them.

`field_asset.cpp` validates scalar storage, transforms, background and all stored
values without constructing a density hierarchy. `FieldAsset` is immutable through
shared const references; `FieldBinding` adds placement in material coordinates.
`field.hpp` describes the bounded field expressions and their verified ranges;
`field/field_table.hpp` encodes shared programs and `field/field_runtime.hpp` evaluates them.
`density_grid.cpp` adds nonnegative, zero-background support and acceleration.
`DensityGrid::bounds()` and `maximum()` expose
field queries without requiring callers to know the hierarchy's root layout.
The hierarchy remains available to algorithms that traverse it. Rebuilding it
uses `rebuild_density_hierarchy` directly and returns only `DensityHierarchy`,
leaving the original voxel storage and default hierarchy unchanged.

`scene/volume_resources.hpp` exposes an immutable shared runtime owner
and a span-based upload interface, with validation, shared asset uploads and
metrics implemented in `sowilo_volume_assembly`.
Renderer preparation uses `upload_compact_volumes`: `volume_arena.cpp` packs
shared scalar assets, field/material programs and placed regions as ordinary
registered records. Publication uploads eleven immutable resources directly;
Runes owns layout, conversion and bounded immutable facts. No packed shadow
table or split field columns remain. `volumes_runtime.cpp` adds separate
two-buffer physical and emitter BVHs. `runtime_*` queries read named records
through the existing transport entry points. Region count changes table rows rather than descriptor
count or recorded loops. The captured-region uploader and its field/phase/density
helpers live in `tests/reference/` and the test-only `sowilo_volume_reference`
library for independent HG/dual-HG comparisons. Production headers expose no
legacy resource descriptors. `region_plan.hpp` provides CPU-only region metadata for
arena cells, flags and the shared emission proposal planner. Representation, addressing and
overflow behavior are documented in [volume-aggregate.md](volume-aggregate.md).
The renderer passes only media and regions. Light bounds and upload share CPU
region queries while retaining their existing validation policies and transform
evaluation order.

Startup resource counts report the total volume allocation as
`volume_device_bytes`.

Device-side `scene/query/medium_ray_query.hpp` separates immutable local transforms
from cursor-owned active sets, density caches and numerical failure state. `transport/traversal.hpp` assembles estimator intervals over scene cursors and sums
overlapping coefficients without drawing random numbers. `delta_tracking.hpp`
samples collisions and updates path throughput; `residual_ratio_tracking.hpp`
estimates segment transmittance, including exact homogeneous attenuation.
`ratio_tracking.hpp` preserves the existing `transmittance` entry point. Tracking estimators share event weights and validation in
`tracking_common.hpp`, and control/rate preparation and checked residual
evaluation in `tracking_segment.hpp`. Host policy selection
still specializes the recorded kernel; it adds no per-ray estimator switch.
`phase_descriptor.hpp` describes single/dual HG fields and Rayleigh; arena tables
store their resources. `phasefunction/phase_closure.hpp` dispatches local angular
evaluation, sampling, PDF and first moments. Layered materials share the HG
phase evaluation and sampling in `phasefunction/phase.hpp`. `transport/phase_mixture.hpp` and
`transport/prepared_scattering_event.hpp` combine active-medium contributions
and own event weights and overflow handling. Integrators include the estimator
and event headers they use.

Keep separate files for independent algorithms, shared data contracts or
different dependency requirements. Single-use preparation steps stay with their
caller; forwarding functions do not need a second public entry point.

Traversal transforms directions without normalization so distances stay in
world metres. Ray activity uses half-open intervals, while phase point queries
include both bounds. Sampled scattering events pass a `RayPoint` to the phase
mixture: collision and event queries use the same canonical
`RuntimeMediumRayQuery` coordinates, preserving half-open support and coordinate
arithmetic. This avoids
losing a thin volume when a large world-space translation rounds the event
position onto a different voxel or outside its support. Standalone world-point
phase queries remain available. Density cache lifetimes, region accumulation
order and random draw order remain part of the transport contract. Every volume header
is compiled independently in test builds without upstream VDB include paths.

`Interval::extinction_majorant` bounds physical extinction only, whereas
`candidate_rate` also includes source-only emission proposals. Collision and
source estimators draw events at the latter rate and validate extinction against
the former. Heterogeneous RGB bounds and signed residual bounds remain separate;
RT/RRT rates exclude homogeneous extinction and emission proposals. Density means
and source bounds are importance/support proxies, not physical coefficients.

`Collision::distance` is meaningful only when `scattered` is true. Collision
sampling updates throughput to a weighted scattering/escape contribution.

With `SOWILO_ENABLE_NUMERICAL_CHECKS` enabled (Debug by default), numerical status accumulates reason bits across events and samples. Film export
reports the pixel and distinguishes interval progress, non-finite extinction,
extinction/residual bound violations, non-finite tracking weights or sources,
invalid proposals and missing phase support. Later arithmetic failures preserve
earlier causes. Checks-enabled builds reject failures at export; failed bounds
never trigger contribution clamping.

## Dependencies

`src/ext/openvdb` pins OpenVDB/NanoVDB **12.0.1** to
`f552aab85926ecd22abffdb0165815023c375447`. Initialize it with
`git submodule update --init src/ext/openvdb`. NanoVDB is header-only; Sowilo
links OpenVDB's CPU core and uses no OpenVDB tools, Python, AX or GPU runtime.
Dependency licenses are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).

Fresh builds compile the pinned core by default (`SOWILO_BUILD_OPENVDB=ON`).
Missing TBB, Blosc and zlib dependencies are downloaded automatically when
`SOWILO_FETCH_DEPENDENCIES=ON` (the default). Tools, tests, Python, AX, plugins,
Imath/OpenEXR integration and delayed loading are disabled in this mode.

To use an installed OpenVDB **12.0.1**, set `SOWILO_BUILD_OPENVDB=OFF` and supply
its prefix with `CMAKE_PREFIX_PATH`; its dependencies must match its build
configuration, including Boost iostreams if delayed loading was enabled.
See [build workflow](build.md) for offline operation and platform prerequisites.

`SOWILO_ENABLE_OPENVDB=OFF` disables `.vdb` loading; homogeneous
media, `.nvdb` loading, the NanoVDB reader and the interpreter transport tests
remain available. zlib is required for ZIP-compressed `.nvdb` input even when
OpenVDB is disabled. Uncompressed NanoVDB is also supported; Blosc-compressed
NanoVDB files are not supported by this build.

Windows libraries must match the configuration and CRT. The upstream FindOpenVDB
module accepts `OpenVDB_openvdb_LIBRARY` to select the appropriate import library.
For a vcpkg installation, Debug libraries live under `debug/lib`, and DLLs under
`debug/bin`; Release uses `lib` and `bin`. Windows builds copy the required DLLs,
including transitive dependencies, beside each executable. No dependency-specific
`PATH` setup is needed to run from the build directory. For a nonstandard library
layout, set `SOWILO_RUNTIME_DLL_DIRS` to a semicolon-separated list of DLL directories.
`Tbb_tbb_LIBRARY_DEBUG` and `Tbb_tbb_LIBRARY_RELEASE` can select TBB's two
variants when using the upstream module without the vcpkg toolchain.

CMake enables `/Zc:__cplusplus` for MSVC consumers of NanoVDB. It also generates
a build-directory copy of `CreateNanoGrid.h` with the three read-only reduction
ranges made `const`, following upstream 12.1.1, for oneTBB's C++20 constraints.
The pinned 12.0.1 submodule, grid layout and parallel conversion remain unchanged.
The generated compatibility headers also restore stream state after a short
named-grid raw probe in `GridHandle.h`. This lets the official reader fall back
to container input for small compressed grids instead of looping on a failed stream.

## Scene interface

```json
{
  "media": [
    {"id":"air", "type":"vacuum"},
    {"id":"fog", "type":"homogeneous", "sigma_a":[0.1,0.2,0.3], "sigma_s":[0.8,0.8,0.8], "g":0.2},
    {"id":"smoke", "type":"grid", "filename":"smoke.vdb", "grid":"density", "density_scale":1,
     "sigma_a":[0.1,0.1,0.1], "sigma_s":[2,2,2]}
  ],
  "volumes": [
    {"id":"fog-box", "medium":"fog", "min":[-1,-1,-1], "max":[1,1,1]},
    {"id":"smoke-instance", "medium":"smoke", "translate":[0,0,2], "scale":[1,2,1]}
  ]
}
```

`sigma_a` and `sigma_s` are explicit nonnegative linear RGB coefficients in
**inverse world metres**. They are never multiplied by `meters_per_unit` or
instance scale. `g` defaults to zero and must satisfy `-1 < g < 1`; positive
values scatter forward. `density_scale` defaults to one and must be nonnegative.
`filename` is relative to the JSON file and accepts `.vdb` or `.nvdb`;
`grid` defaults to `density` and selects a named grid from either format.

Volume transforms use the same affine matrix or TRS convention as mesh instances.
`meters_per_unit` applies to the world side of both transforms. A grid's VDB
index-to-world transform is composed inside the volume transform. Scaling a
volume changes its physical length and optical thickness, without changing the
coefficients. Homogeneous regions require local `min`/`max`. Grid bounds are
derived from the complete nonzero density support, including inactive values
and the one-voxel trilinear halo; grid regions reject explicit bounds.

Density inputs must be affine, finite, nonnegative, zero-background **FloatGrid**.
General material attributes may contain finite signed values and a nonzero
background. Quantized grids, motion and unbounded non-vacuum `environment_medium`
are deferred. A pure volume scene
can omit geometry, instances and surfaces; no triangle acceleration structure
is created, and the application does not require hardware ray tracing for them.
Empty and vacuum regions produce no physical transport records. The compact
runtime retains zero logical elements in its typed resources when no physical
records survive validation. Backend allocation requirements are handled by Runes.

## Spectral homogeneous media

With `integrator.color_mode` set to `"spectral"`, a camera path uses its sampled
wavelength for volume absorption, scattering, shadow transmittance and
emission. This applies to placed volumes, the camera medium and mesh medium
interfaces. Named volume materials support constant and spatial coefficients
and HG, dual HG or Rayleigh phase distributions. The scattering coefficients
at the sampled wavelength weight the phase mixture in overlapping media.

The legacy `sigma_a`, `sigma_s` and `emission` inputs and the named material
`extinction` and `albedo` inputs accept sampled curves in spectral mode.

```json
{"id":"mist","type":"homogeneous",
 "sigma_a":{"samples":[[360,0.05],[520,0.8],[830,0.05]]},
 "sigma_s":[0.2,0.2,0.2],
 "emission":{"samples":[[525,0],[535,3],[545,0]]}}
```

Curves are piecewise linear in nanometres and zero beyond their knots. Values
are nonnegative, and `albedo` stays within `[0,1]`. Existing RGB optical
coefficients and albedo interpolate between the blue, green and red anchors at
450, 550 and 650 nm, with constant extension to 360 and 830 nm. Ordinary RGB
emission uses the same illuminant reconstruction as surface lights. Extinction,
absorption and scattering retain their inverse-world-metre units.

### Spectral density grids

A `type:"grid"` medium multiplies its per-unit optical coefficients and ordinary
emission by NanoVDB density and `density_scale`. It accepts constant RGB inputs,
native curves and the existing spatial RGB material fields. The path evaluates
coefficients and density at each candidate point. For shadow
transmittance, `dt`, `rt` and `rrt` use bounds at the same sampled wavelength.
The existing density hierarchy supplies conservative bounds through the
trilinear support halo and under affine placement.

Spatial extinction and albedo are evaluated through the existing field program
before conversion at the sampled wavelength. This also works on a homogeneous
density. An independent `emission_grid` modulates ordinary RGB or native
spectral emission over its own support, including locations outside the
transport density grid.

Rayleigh describes the angular distribution. Use the scattering coefficient
to author any wavelength dependence.

### Spectral temperature emission

A `temperature_grid` uses its own transform and the same temperature controls
as RGB transport. Spectral mode evaluates the peak-normalized Planck spectrum
at the path wavelength, multiplies it by local absorption (including density)
and `emission_scale`, and preserves the existing relative blackbody brightness
scale through the Film's CIE normalization. It evaluates the spectrum directly
in the transport kernel. Temperatures at or below 100 K emit zero, and the
authored transformed temperature must stay at or below 50,000 K.

## Spatial volume materials

Named materials keep extinction independent of spatial scattering properties:
`sigma_t = density * extinction`, `sigma_s = sigma_t * albedo`, and
`sigma_a = sigma_t * (1 - albedo)`. `extinction` is a nonnegative RGB constant or
a named **color** field, in inverse world metres per unit density. A grid medium
multiplies this field by its density and `density_scale`. A bounded
`type:"homogeneous"` medium uses density one: a spatial extinction field then
directly specifies physical RGB coefficients without any density grid.
Here the medium type selects density/support, not coefficient constancy.
RGB `albedo` must stay in `[0,1]`; scalar `anisotropy` must
stay strictly between `-1` and `1`. Positive anisotropy scatters forward. A
material defaults to white albedo and isotropic HG. The legacy `sigma_a`,
`sigma_s` and `g` scene syntax retains its original coefficient arithmetic.
It cannot be combined with `material` on the same medium.

The optional `phase` descriptor selects `{"type":"hg","g":...}` or
`{"type":"dual_hg","g1":...,"g2":...,"weight":...}`. Every parameter may be
a scalar constant or named scalar field. Both `g1` and `g2` must stay strictly
inside `(-1,1)`; `weight` must stay in `[0,1]`. The phase is
`weight * HG(g1) + (1-weight) * HG(g2)` and has mean cosine
`weight*g1 + (1-weight)*g2` at a fixed point. Zero/one weights exactly select one
lobe. `phase` and the shorthand `anisotropy` cannot be combined. All transport
paths consume the same cached local lobes; direction MIS uses their full scalar
mixture PDF, including overlapping media.

`{"type":"rayleigh"}` selects the unpolarized Rayleigh distribution
`3 * (1 + cos(theta)^2) / (16*pi)`. It has no HG parameters: its first moment
is zero and its second cosine moment is `2/5`. The inverse-CDF polar sample and
uniform azimuth use the same direction random dimensions as HG. See
[`scenes/volumes/rayleigh.json`](../scenes/volumes/rayleigh.json) for a complete,
self-contained scene. HG, dual HG and Rayleigh can overlap; RGB physical weights
and scalar proposal weights remain distinct and all lobes enter the marginal PDF.
The prepared proposal also exposes its first-moment vector. The renderer uses
physical phase sampling.

```json
{
  "volume_fields": [
    {"id":"height", "type":"grid", "filename":"attributes.vdb", "grid":"height", "translate":[0,0.2,0]},
    {"id":"color", "type":"color_ramp", "input":"height", "points":[
      {"position":0, "value":[0.9,0.2,0.1]},
      {"position":1, "value":[0.1,0.4,0.95]}]},
    {"id":"g", "type":"remap", "input":"height", "scale":1.2, "offset":-0.6}
  ],
  "volume_materials": [
    {"id":"smoke-material", "extinction":[2.1,2.1,2.1], "albedo":"color", "anisotropy":"g"}
  ],
  "media": [
    {"id":"smoke", "type":"grid", "filename":"density.vdb", "material":"smoke-material"}
  ],
  "volumes": [{"id":"smoke-region", "medium":"smoke"}]
}
```

`volume_fields` supports the following operations. Inputs reference IDs, and
forward references are allowed. Cycles and more than 64 reachable nodes fail
before upload. Material parameters may also be literal scalar/RGB constants.

| Type | Parameters | Result |
|---|---|---|
| `constant` | `value`: scalar or RGB | scalar or color |
| `grid` | `filename`, `grid` (default `density`), matrix or TRS | FP32 scalar |
| `remap` | `input`, `scale`, `offset` | scalar affine remap |
| `scalar_ramp` | `input`, sorted `points` with `position` and scalar `value` | scalar |
| `color_ramp` | `input`, sorted `points` with `position` and RGB `value` | color |
| `rgb` | scalar inputs `r`, `g`, `b` | RGB color |

Ramps linearly interpolate between knots and hold the first/last endpoint
outside their domain. Parameter ranges include inactive tiles and background;
an invalid extinction, albedo or phase range is rejected without sampling representative
positions. Native vector grids and procedural shader graphs are not supported.

The coordinate convention is
`world = region_placement * field_placement * grid_original_transform * index`.
For mesh boundary media, the medium's placement supplies `region_placement`.
Field placement is in material-local units; `meters_per_unit` applies to the
region's world placement. Different attributes can use different files, grids,
original transforms and placements. Their extent and background do not activate
the medium or expand physical support. Independent homogeneous volumes require
finite local bounds; boundary media remain active only between their mesh crossings.
Field background is evaluated throughout that support even outside its stored
voxels. A grid medium additionally uses the density support, so an extinction
field never creates extinction where its density is zero. A homogeneous region
uses constant density one. Assets are shared by file/grid, independently of placement; ordinary
attributes build no density majorant/control hierarchy.

Transport queries distinguish constant extinction, scattering and source terms.
Changing albedo or phase does not change shadow transmittance or its control
field. Shadow point queries and their extinction-only interval traversal evaluate
only density and extinction, omitting albedo range metadata and scattering proxies. Scattering
queries omit phase; real event phase evaluation caches local lobes and RGB scattering weights. Both
distance sampling and phase use the same ray-local coordinate arithmetic.
Constant-field flags remain runtime data. Runes can prove their values from the
immutable metadata and remove unnecessary field evaluation and reads.

Composed extinction acceleration is derived from the verified field range.
With density, each hierarchy node conservatively combines density minimum/maximum
with the full RGB extinction minimum/maximum, including the field background and
arbitrary placement. Without density, the region uses the complete field range;
it is never pruned by a density hierarchy. Midrange coefficients supply a control
proxy rather than a physical approximation. Constant controls use the composed
range. Their signed residual interval includes the independent extinction
field's full variation and FP32 reconstruction headroom. The physical field is always
evaluated at the query. These conservative bounds favor correctness over spatial
tightness; a later material hierarchy may refine them. A constant extinction
subgraph collapses to the existing constant-coefficient path. Upload rejects a
scaled density exceeding FP32 headroom, including when a small coefficient could
make the final product finite in FP64.

Thermal emission multiplies the local absorption coefficient by the blackbody
source. White albedo therefore removes absorption-based thermal emission while
preserving independent emission. Source proposals use conservative ranges,
including spatial sources within homogeneous extinction. Independent emission
grids retain their own finite support, including when extinction is zero.

Generate the supplied examples with:

```powershell
build-release/sowilo_volume_fixture.exe out/volume-example/density.vdb out/volume-example/attributes.vdb
build-release/sowilo.exe --backend vulkan --validate scenes/volumes/spatial-smoke.json
build-release/sowilo.exe --backend vulkan scenes/volumes/spatial-smoke.json --spp 64 --film exr --path out/volume-example --out spatial-smoke
build-release/sowilo.exe --backend vulkan scenes/volumes/anisotropy-smoke.json --spp 64 --film exr --path out/volume-example --out anisotropy-smoke
build-release/sowilo.exe --backend vulkan scenes/volumes/spatial-extinction.json --spp 64 --film exr --path out/volume-example --out spatial-extinction
build-release/sowilo.exe --backend vulkan scenes/volumes/dual-hg-smoke.json --spp 64 --film exr --path out/volume-example --out dual-hg-smoke
```

The first scene varies RGB scattering and HG independently. The second keeps
albedo constant and varies HG. The attribute file uses signed values, nonzero
background and an original voxel transform different from density.
The third demonstrates physical coefficients in a finite region without a
density grid. The fourth combines independently placed extinction and phase
fields with density modulation and a dual HG mixture.

## Mesh medium boundaries

Each instance may name both `interior` and `exterior`; JSON `null` means vacuum.
Sides follow the oriented geometric normal: interior is the negative side,
exterior the positive side. Interpolated and mapped normals do not redefine
these sides. Mesh reversal and source-orientation mirrored transforms are
respected. Closed boundaries must be consistently wound. The built-in `box`
primitive faces inward for room scenes; use `reverse_orientation: true` for a
solid enclosing a medium.

```json
{
  "media": [
    {"id":"water", "type":"homogeneous", "ior":1.33,
     "sigma_a":[0.45,0.08,0.015], "sigma_s":[0,0,0]},
    {"id":"glass", "type":"vacuum", "ior":1.5}
  ],
  "surfaces": [{"id":"smooth", "type":"dielectric", "roughness":0}],
  "instances": [
    {"id":"water-surface", "geometry":"water-top", "surface":"smooth",
     "interior":"water", "exterior":null},
    {"id":"wet-glass", "geometry":"glass-inner-wall", "surface":"smooth",
     "interior":"glass", "exterior":"water"}
  ]
}
```

`ior` on a medium defaults to 1 and must be finite and positive. With an explicit
boundary, dielectric refraction and Fresnel use the ratio of the two medium IORs;
the surface's legacy `ior` is used for instances without a boundary binding.
Reflection and total internal reflection keep the current medium. Transmission
changes it to the side reached by the outgoing ray. Nested shells therefore name
their containing medium as `exterior`; ambiguous overlapping solids are not
resolved by an automatic priority or containment stack.

Set `camera.medium` to a medium ID when the camera starts inside one. It defaults
to vacuum and is not inferred from mesh containment. Homogeneous boundary media
extend until the next boundary hit. Grid boundary media are additionally clipped
to their field support. A grid medium's own matrix/TRS places that field in world
space, independently of the mesh instance transform; reuse an ID only when its
field placement is shared. `meters_per_unit` also applies to this field transform.

For a boundary with no surface scattering, use a surface with `type: "interface"`.
Its two media must have equal IORs. Such crossings consume no scattering depth,
preserve the preceding MIS event, and are traversed by shadow connections with
transmittance integrated on every segment. Refractive glass blocks a straight
shadow connection.
Other indirect and caustic paths continue through BSDF path sampling.
Boundary instances reject alpha cutouts; null interfaces reject area emission.

The existing `volumes` array continues to describe additive regions. A medium
definition alone does not create one. Only the current boundary medium is active,
in addition to any independent regions. Avoid adding the same physical volume
through both mechanisms, which would count its coefficients twice.

## Volume emission

`emission: [r,g,b]` is a nonnegative linear RGB source coefficient per world metre,
so a homogeneous segment contributes `integral(T(s) * emission ds)`. Absorption
and emission are independent: zero extinction with positive emission is valid.
Emissive grids also retain a finite source proposal when multiplication by
density underflows the extinction rate to zero. The fallback uses physical
region size and applies only to source-inclusive queries with a zero cell
extinction rate; ordinary extinction candidates and shadow rates are unchanged.
In a grid medium the default source is `emission * density * density_scale`.
An optional named `emission_grid` from the same file replaces that density factor;
its values and support are independent of the density grid and `density_scale`.
All fields retain their own affine VDB index-to-world transforms.

```json
{
  "id":"fire", "type":"grid", "filename":"fire.nvdb", "grid":"density",
  "sigma_a":[10,10,10], "sigma_s":[10,10,10],
  "temperature_grid":"temperature", "temperature_scale":100,
  "temperature_offset":1, "emission_scale":5
}
```

Temperature emission uses `T = (field - temperature_offset) * temperature_scale`
in kelvin and adds `sigma_a * density * density_scale * emission_scale * B(T)`.
The scales default to 1 and the offset to 0. This matches PBRT's temperature
offset/scale and `Lescale` convention. In RGB mode, `B(T)` integrates a peak-normalized Planck
spectrum against CIE 1931 XYZ functions in nanometres, then converts to linear
sRGB, without reflectance normalization. Peak normalization makes this a
relative source scale, not the absolute SI radiance of a physical blackbody. Values
at or below 100 K emit zero; transformed temperatures above 50,000 K are rejected.
Negative RGB components outside the sRGB gamut are clipped. A 5 nm spectral
quadrature and interpolated temperature table provide the RGB source value.

Homogeneous absorption/source segments use an analytic integral, including the
zero-extinction limit. Collision tracking accumulates heterogeneous emission up
to a real scatter. A fixed-direction volume light connection integrates all
reachable emission on its ray. Independent source fields retain their own spatial support.
Empty heterogeneous cells still integrate overlapping homogeneous emission.
Emitted radiance participates in the path and can illuminate surfaces and other
media. At each surface or medium scattering vertex, the integrator also samples
one direction toward the emissive volumes and combines it with BSDF/phase
sampling using MIS. Emission along the terminal ray is evaluated at depth zero,
just like directly visible surface emission.

### Volume light sampling and MIS

Finite homogeneous sources use uniform position proposals. Grid sources use an
octree distribution over their existing majorant cells, weighted by a proxy for
emitted power and world-space cell volume. Independent `emission_grid` fields
have their own support. Thermal proposals include density, absorption, emission
scale and a temperature proxy queried through the temperature field's affine
transform. These approximate weights only guide sampling: actual RGB emission
is always evaluated from the original fields. Density remains sparse FP32.

A sampled position proposes a direction. The light estimator integrates **all**
reachable source emission along that direction, including overlapping sources,
using analytic homogeneous integrals and heterogeneous source/ratio tracking.
It does not stop at the proposed source position. The directional PDF is the
full marginal over every proposal cell on the ray:

`q_omega(w) = integral_0^infinity q_V(x + t*w) * t^2 dt`.

The cell-wise cubic integral and the affine volume Jacobian convert the spatial
proposal to solid angle. Overlapping proposals add their PDFs. Power-heuristic
MIS then compares this density with the BSDF or phase PDF; the complementary
weight multiplies the existing path's entire emission integral up to the next
real scattering event. Camera and discrete specular paths retain full emission
weight. Null interfaces preserve the weight, and depth termination still
evaluates the terminal source integral. Area/environment light sampling retains
its separate MIS for surface/environment emission.

Homogeneous mesh media use bounds of their associated boundary geometry only
for the proposal; emission is still restricted by the ray's current medium.
Sources with no usable finite proposal, or negligible power rounded out of the
proposal CDF, remain covered by path sampling. This can reduce efficiency but
does not remove their energy. Additional emitter buffers are reported separately
as `volume_emitter_bytes` in startup metrics.

Straight source connections traverse equal-IOR null interfaces and alpha cutouts.
They stop at opaque or refracting surfaces. Sampling a volume light does not
solve glass caustics: specular transmission to volume emitters continues through
BSDF path sampling.

## Sampling and validation

The reader follows NanoVDB root tiles, upper/lower internal tiles and FP32 leaf
values. Three cached node addresses accelerate adjacent lookups. Eight software
reads use `floor`, including negative coordinates. The CPU uses official NanoVDB
iterators on the prepared grid, checking all stored densities and FP32 coordinate
capacity before upload. The `.nvdb` importer checks node buffer bounds and uses
upstream topology/checksum validation before preparing the grid. Empty and
tile-only grids use upstream header checks plus full checksums and the importer's
bounds traversal, avoiding null-node ranges in the pinned full validator.
It accepts FP32 grids compatible with the pinned NanoVDB version. The device layout is checked against
NanoVDB at compile time. Buffers must fit 32-bit byte addressing
and the device's smaller storage-buffer limit. Nonzero support must stay strictly
within approximately ±2²³ index coordinates so voxel neighbours remain representable.

Majorants are built independently from stored values into at most 128³ coarse
cells, with at most seven octree subdivisions. Each nonzero voxel or constant
tile contributes its full interpolation support. Uniform cells collapse; sparse
density itself is never expanded into a dense source grid. Two streaming passes
compute support and populate the coarse cells without retaining per-voxel
records, and the OpenVDB tree is released before majorant construction. Bounds
include FP32 rounding headroom. A measured density exceeding its extinction majorant fails
the render through numerical status in checks-enabled builds.

Collision tracking samples volume continuation and emitted radiance.
Shadow connections use an independent tracking stream; homogeneous intervals
use exact exponential transmittance.
Overlapping regions sum extinction and scattering. Their RGB phase functions are weighted
by scattering coefficients; direction sampling evaluates the full scalar
mixture PDF for MIS. Phase connections have no surface cosine. Shadow rays are
converted from their original parameterization to world metres, including area
light segments whose direction is not normalized.

Residual ratio tracking splits extinction into a constant control and a signed
residual in each traversal interval, following
[Novák, Selle and Jarosz (2014)](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html).
Loading builds a sparse octree of local minimum, maximum and mean-density
proxies, targeting about eight source voxels per cell (4 to 128 cells per axis).
The conservative bounds include every trilinear corner, inactive values and
unstored zero background. Constant tiles are counted without voxel expansion.
The independent test reference retains its legacy hierarchy representation.
Production publishes typed control-cell records with composed upper/lower/mean
bounds and constant control. Runes determines field offsets and record stride.
Cells share when their material and placement-dependent control inputs match.
The mean is an average over stencil samples, not an exact ray integral.

Section 5.1's control is precomputed per RGB channel and octree cell:
`range = upper - lower`,
`control = clamp(lower + range * expm1(ln(2)/(D*range)), lower, average)`.
Here `D` is the longest world-space body diagonal of the cell, including affine
scale/shear, and `range` is the full extinction range before choosing the
control. Constant cells use their constant extinction. The formula's asymptotic
cases avoid overflowing the exponential. Controls are independent of ray length.
The test reference stores this control in a shared 16-byte-per-node RGB buffer
(including vector alignment padding). Production stores control in the named
control-cell record described above. Matching grid, material,
extinction/density factors and world diagonal share those cells.
This implements the paper's approximate compensation heuristic with gamma 2,
not a strict bound on individual stochastic weights. Homogeneous extinction is integrated
analytically and does not contribute to the residual sampling rate. The common
Poisson rate uses the maximum over all channels of `control - lower` and
`upper - control`, with rounding headroom.
Each event multiplies the estimate by `1 - residual / rate`. Negative residuals
and estimates above one are valid and are not clamped. Analytic attenuation is
applied between events to avoid premature underflow of the control factor.
Event lookups validate both bounds. Constant grid interiors with constant
extinction coefficients have zero residual
up to floating-point rounding; heterogeneous intervals still use an unbiased
Monte Carlo estimate. Preprocessing and traversal costs remain scene dependent.

`--transmittance rrt|rt|dt` selects transmittance estimation for shadows and pure
absorption; the default is `rrt`. `dt` couples three binary RGB survival
estimators using shared candidate events, while `rt` multiplies fractional
survival weights. The option specializes the kernel at recording time and is
saved in render JSON.

Collision distance sampling, collision direct lighting, physical phase sampling,
constant residual control and bounds-fitted cells are fixed algorithms. The
five former CLI selectors and matching integrator JSON properties have been
removed; delete them from saved commands/scenes. They no longer appear as
configuration or requested/effective choices in render records.
Volume continuation uses weighted delta collisions and physical phase sampling;
`--transmittance` affects shadows and pure absorption.

`--volume-statistics` records combined RGB coefficient queries (including
transmittance, scattering and phase lookups),
separate source queries and traversal intervals in render JSON. Each combined
query may read several overlapping grids; these are not voxel-read counts.
Preprocessing, cell metadata, light sampling and geometry traversal are not
included in coefficient-query cost. Counters are disabled by default.

After stochastic events, RT and RRT apply Russian roulette when every RGB
weight is below 0.05: terminate with probability 0.75, otherwise multiply the
weights by four. This preserves the conditional expectation while avoiding
continued tracking of nearly opaque connections. No roulette is applied to
analytic-only intervals. The fixed-probability strategy follows the approach
in [PBRT's volume integrator](https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators).
This is an additional engineering policy, distinct from the paper's RT-to-DT
switch. `TransmittanceOptions` can disable it for isolated algorithm experiments,
select paper/minimum/average controls, and count actual extinction evaluations
and traversal intervals. One query evaluates the combined RGB extinction; it
is not a count of individual voxel reads or overlapping grid lookups.

Scenes with no effective regions keep the surface specialization and original
sampler draws. Film, batching and preview consume the same sequential sample sums.

## Examples and tests

```sh
sowilo scenes/volumes/homogeneous.json --spp 256 --depth 8 --film png --path out/fog
sowilo_volume_fixture out/volume-example/density.vdb
sowilo scenes/volumes/smoke.json --spp 256 --depth 8 --film png --path out/smoke
ctest --test-dir build-release -R volume --output-on-failure
```

`sowilo_volume_fixture` creates a deterministic procedural FloatGrid when OpenVDB
is enabled. Both example scenes and that generated density are original project
fixtures. Generated VDBs and renders belong under ignored `out/`.

`volume_data_tests` compares cached reads and interpolation to native NanoVDB,
including negative coordinates and relative offsets, all tile levels, inactive
values, cache changes, compact root tiles, invalid density values and OpenVDB file
round trips. `volume_transport_tests` checks
Beer–Lambert transmission, weighted tracking, HG and mixed phase distributions,
constant-grid interpolation support, sample-wise residual attenuation and its
variance, signed residuals against analytic linear-density integrals in both
directions, additive overlap, camera placement and scale, pure-volume rendering,
surface clipping, multiple-scattering energy,
majorant failure propagation and batch/Film consistency. Boundary tests cover
nested shells, camera media, mirrored winding, geometric/shading-normal
disagreement, null-interface shadow segments, relative Fresnel IOR, total
internal reflection and mesh-clipped grids. Source tests cover analytic
absorption/emission, zero extinction, sparse empty-cell overlap, independent
field support, temperature emission and blackbody source scale against
independent 1 nm spectral integration. `volume_cli_tests.py`
checks real VDB smoke through Film export, AOVs and preview, including exact
preview/headless image equality. Run the native Vulkan/Metal variants and the
complete existing regression suite as described in [validation.md](validation.md).
