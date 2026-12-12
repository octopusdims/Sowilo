# Scene and asset contracts

Sowilo reads standard JSON with `format: "sowilo.scene"`.
Scenes support triangle meshes, generated quads and boxes, native cubic B-splines,
shared placements, matte and plastic surfaces, conductors, dielectrics, RGB
principled materials, diffuse transmission, layered coatings, UV texture graphs,
area and analytic lights, separate lighting and camera backgrounds,
bounded homogeneous/grid media, perspective/thin-lens, orthographic and panorama cameras,
pixel reconstruction filters and continuous translation motion blur.
Unsupported properties and types are errors; they are not discarded or approximated
by the loader. Object and resource IDs must be unique within their respective arrays.
The `volume_fields`, `volume_materials`, `media` and `volumes` schemas,
instance `interior`/`exterior`, camera media,
emission fields, coefficient units and OpenVDB/NanoVDB restrictions
are documented in [volume rendering](volumes.md).

`integrator` accepts the render setup otherwise supplied by command-line flags:
`spp`, `depth`, `seed`, `sampler`, `light_sampler`, `color_mode`, `transmittance`,
`volume_statistics`. Transmittance accepts `dt`, `rt` or `rrt`. Volume collision
sampling, phase directions and bounds-fitted constant control are fixed; the
former single-value properties are rejected and should be removed from scenes.
Unsupported values and properties are errors, including disabled experimental
properties. Omitted fields keep the command-line defaults. A present
command-line flag replaces the scene value.

### Spectral surfaces and lights

Set `integrator.color_mode` to `"spectral"` to trace one wavelength per camera
sample over 360–830 nm. `--color-mode rgb|spectral` overrides the scene setting.
Omitting both selects RGB. The effective mode is also checked by `--validate`.
The spectral mode accepts existing RGB surface and lighting inputs through
role-specific reconstruction. Beauty remains linear sRGB before display processing.

On supported material and light parameters, replace the RGB array with a sampled curve.

```json
{"id":"paint","type":"matte","color":{"samples":[[420,0.1],[520,0.75],[720,0.2]]}}
{"id":"lamp","type":"area","radiance":{"samples":[[520,0],[530,3],[540,0]]}}
{"id":"glass","type":"dielectric","ior":1.5,"abbe_number":50}
```

Each curve has at least two finite wavelength/value pairs, with strictly increasing
wavelengths in nanometres and nonnegative values. Curves interpolate linearly
and evaluate to zero outside their authored range. Surface `color`, diffuse
`transmittance` and coated conductor `reflectance` curves are bounded by 1 and
replace the corresponding color texture input. Conductor and coated conductor
accept paired `eta` and `k` curves spanning the entire 360–830 nm interval.
Every `eta` value must be positive. Area `radiance`, point and spot `intensity`,
and directional `irradiance` accept unbounded nonnegative curves.

`abbe_number` enables dispersion for a standalone smooth or rough `dielectric`.
`ior` is the refractive index at 587.56 nm and the Abbe number must be positive.
Explicit medium boundaries and children of mixtures or layered materials use
scalar IOR. Native spectral parameters require spectral mode. The volume guide
covers [spectral homogeneous and grid media](volumes.md#spectral-homogeneous-media).

`film` may also name the beauty output and its display: `file` (relative to the
scene, ending in ppm, pfm, exr or png), `tone` (`standard` or `reinhard`),
`exposure` in stops, and `aovs` (`shadow`, `ng`, `ns`, `ns-raw`). `--path` or
`--out` still chooses the output location when passed.

The optional `lights` array accepts analytic delta lights:

```json
{"id":"bulb","type":"point","position":[0,2,0],"intensity":[10,10,10]}
{"id":"spot","type":"spot","position":[0,2,0],"direction":[0,-1,0],"intensity":[10,10,10],"inner_angle":20,"outer_angle":30}
{"id":"sun","type":"directional","direction":[0,-1,0],"irradiance":[1,1,1]}
```

`direction` points from the source into the scene; `distant` aliases `directional`.
Positions use scene units. Point/spot intensity is RGB radiant intensity in W/sr
and decays with squared distance in metres; directional irradiance is W/m² on a
plane perpendicular to the light. Spot cone half angles are degrees, with a
quartic falloff between inner and outer cones (defaults 20 and 30). Equal angles
give a hard edge. These lights participate in every light-selection strategy,
surface and volume direct lighting, and shadow transmittance; they have no
camera-visible geometry. Discrete light probabilities do not compete with BSDF
solid-angle densities in MIS.

### Receiver groups and primary visibility

Declare up to 32 unique names in the top-level `light_link_groups` array.
A light or area emitter with `"light_link":"key"` contributes to receivers
whose `light_links` array includes `"key"`. Ungrouped lights illuminate every
receiver. Groups apply to direct lighting and to emission reached by a
scattered ray. A camera can see a linked emitter directly. Volume receivers
have no groups. The environment is independent of these groups.

Set `camera_visible` to `false` on an instance to hide it from camera rays
while retaining its shadow and indirect interactions. The default is `true`.
A medium boundary must remain camera-visible. A point batch and its prototype
parts contribute the union of their groups and must both permit visibility.

### Anisotropy, thin sheets and material mixtures

Plastic, conductor and dielectric accept `u_roughness`, `v_roughness`, and the
float texture references `u_roughness_texture` and `v_roughness_texture`. Each
axis defaults to the existing `roughness`/`roughness_texture`; axis textures
override axis constants. `remap_roughness` applies to both axes. Both zero axes
give a smooth conductor/dielectric; if just one axis is zero it is clamped to
alpha 1e-6. The GGX distribution, masking, visible-normal proposal and PDFs use
both axes. The U tangent follows mesh UV derivatives, with a stable geometric
frame for meshes without usable UVs. Coated materials retain isotropic layers.

`{"id":"pane","type":"thindielectric","ior":1.5}` models a lossless,
infinitesimally thin parallel glass sheet. It includes repeated internal
reflections, transmits straight through and leaves the surrounding IOR unchanged.
Its only scattering is specular; there is no roughness or absorption parameter.
Like smooth dielectric, it blocks ordinary straight NEE shadow connections;
specular paths continue through it. Normal/bump and outer alpha maps are supported.

```json
{"id":"blend","type":"mix","first":"paint","second":"metal","amount":0.4}
```

The BSDF is `(1-amount)*first + amount*second`, with optional float
`amount_texture` overriding `amount` (default 0.5). Forward references and nested
mixtures are supported in an acyclic graph. The integrator
selects a constituent independently at each surface vertex and uses that same
constituent for direct-light evaluation and continuation. This is an unbiased
stochastic material mixture, including delta/continuous pairs, rather than a blend
of material parameters. Children may have their own normal/bump maps. Put cutout
coverage on the outer mixture; child alpha and null-interface materials are rejected.
Ordinary mixtures can combine branches with different IORs. A mixture used as an
interface in a stack or as a scene medium boundary needs a single transmission
IOR ratio. A standalone thin sheet transmits within the current scene medium.

### Reconstruction filters and camera projections

Film accepts `"filter":{"type":"box|tent|gaussian|mitchell","radius":2}`.
Radius is in pixels, in [0.001,16], and defaults to 0.5 for Box, 1 for Tent and 2
for Gaussian/Mitchell. Gaussian accepts `alpha` (default 2, in [0.001,64]); Mitchell
accepts `b` and `c` (both default 1/3, in [0,1]). The default half-pixel Box
preserves the original pixel sample sequence. The separable filter is integrated
by sampling camera positions around each output pixel; Gaussian/Mitchell use
importance sampling with explicit density compensation. Mitchell's negative
lobes are retained. Beauty and sampled AOVs use the same filter, with deterministic
accumulation across batches. Filter support can extend beyond the raster boundary;
the camera continues into that region instead of clipping and renormalizing it.

`"type":"orthographic"` accepts `scale`, the vertical view span in scene units
(default 2), and `screen_window` in units of half that span. It emits parallel
rays with a finite initial footprint. `"type":"panorama"` (alias `spherical`)
uses a 360° by 180° latitude-longitude projection: the image centre looks toward
`target`, the top/bottom are the poles, and the left/right edges share the rear
seam. Both preserve `origin`, `target`, `up` and `horizontal_flip`; lens radius
requires perspective, and panorama rejects `screen_window`.

### Continuous translation motion blur

Camera accepts `shutter_open` and `shutter_close` in seconds (both default zero),
and camera/instances accept `velocity:[x,y,z]` in scene units per second. Authored
transforms and camera positions describe time zero; each path samples one uniform
shutter time and uses it for every bounce, shadow, cutout and emitter connection.
A zero-width shutter freezes the scene at that time. Motion of area emitters is
included in sampling and their selection bounds cover the shutter interval.
Camera motion translates its entire viewing frame. The standalone geometry AOV
utility evaluates the midpoint; progressive AOVs integrate the full shutter.

Translation uses native static acceleration structures with rays shifted into
each moving instance's reference frame. It is continuous, without time slices or
interpolated images, and costs an extra native query per moving instance. Rotation,
deformation, moving medium boundaries and animated volume fields are not supported;
analytic lights remain fixed. Static scenes retain their single-acceleration path.

See [the combined feature fixture](../scenes/features/scene.json). For example:
`sowilo scenes/features/scene.json --spp 256 --depth 8 --film png --path out/features`.
The delta-light and thin-sheet conventions follow the
[PBRT light models](https://pbr-book.org/4ed/Light_Sources/Point_Lights) and
[thin dielectric model](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF).

JSON syntax failures include the scene filename and the JSON parser's line and
column, for example `scene.json: ... parse error at line 2, column 4 ...`.
Semantic failures identify the filename and property path, such as
`scene.json/instances/surface: unknown reference 'missing'`. OBJ diagnostics
include the asset filename and line; PFM diagnostics identify the image path.

## Native curves and shared placements

`{"id":"strand","type":"bspline_curves","filename":"hair.sowcv"}` reads
nonperiodic cubic B-splines on CPU, Vulkan and Metal. Each group of four
consecutive controls within a strand defines one span. Widths are diameters
in source units. Supplying normals selects oriented ribbons. Omitting them
selects round curves. Curves cannot be area emitters or medium boundaries.

The little-endian `.sowcv` layout starts with the eight bytes `SOWCV001`.
Three uint32 fields give the strand count, total control count and a normal
flag (0 or 1). Next come one uint32 control count per strand (at least four),
all float32 `(x, y, z, width)` records, then one float32 `(nx, ny, nz)` per
control if enabled. Widths must be nonnegative and normals must be nonzero.
A hit identifies the instance and the mesh-local span.

The optional top-level `point_instance_batches` array adds placements of
shared geometry. Each record contains `filename`, an optional row-major
4×4 `matrix` and `prototypes`. A prototype is an array of parts with
`geometry` and `surface` IDs, optional `matrix`, orientation, receiver groups,
camera visibility and medium settings. The loader composes batch, point and
part matrices in that order and converts to metres once.

```json
{
  "point_instance_batches": [
    {"filename": "row.sowpt", "prototypes": [[{"geometry": "strand", "surface": "fiber"}]]}
  ]
}
```

A `.sowpt` file contains the eight bytes `SOWPT001` followed by 100-byte
little-endian records. Each holds a zero-based uint32 prototype index and
12 float64 values for the first three rows of an affine transform. The index
`0xffffffff` marks an inactive placement. A partial record, an unknown index
or a non-finite active transform is an error.

## Host representation and geometry

`load_scene()` returns an owning `HostScene`; it performs no device work. Meshes
contain indexed `Vertex` values and triangle indices. OBJ position, normal and
UV indices are combined into a shared vertex key, preserving seams and source
attribute values. Positive and negative OBJ indices are accepted. Faces must
be triangles, with normals and UVs consistently present or absent across each
face. Unsupported OBJ material statements, nonzero smoothing groups and other
geometry types are rejected. Normals are not generated from smoothing groups.

`{"id":"mesh", "type":"ply", "filename":"assets/mesh.ply"}` loads indexed
binary little-endian PLY triangles directly. The supported schema has vertex
then face elements, float32/float64 positions, optional complete normal/UV
attributes, and uint8/uint32 list counts with int32/uint32 vertex indices.
UV names `u/v`, `s/t`, `texture_u/texture_v` and `texture_s/texture_t` are accepted.
Optional scalar `face_indices` (int32 or uint32) may precede or follow the
index list. Values are nonnegative source polygon IDs, shared by instances
and kept aligned with retained triangles when degenerate faces are discarded.
Other properties, ASCII/big-endian files and polygons are rejected explicitly.
PLY uses the same `normal` modes as OBJ. Optional `"degenerate":"discard"`
removes strictly zero-area triangles; the default is `"reject"`. Discard uses
an exact FP32-coordinate area predicate, preserving arbitrarily thin nonzero
triangles. Device upload separately checks representable transformed area bounds.
The source file is unchanged, and all-zero geometry is rejected. Binary reads
use bounded staging chunks and validate payload length before allocation.

OBJ and PLY optionally use `"uv":"triangle"` to supply `(0,0), (1,0), (1,1)`
at triangle corners without authored UVs; the default `"zero"` supplies zero.
Instances default to `"orientation":"winding"`, facing shading normals to the
world triangle winding. `"orientation":"source"` instead faces geometric
normals to interpolated authored normals, or compensates mirrored transforms
when source normals are absent or cancel. `"reverse_orientation":true` reverses
the surface, including authored normals. Hit shading and single-sided area
emission share these rules; UV gradients remain tied to the original edges.

Device shading and native acceleration structures share each mesh's local vertex
and index data across instances. Hits resolve an instance and primitive pair,
then transform positions, edges, normals and ray error bounds in the shader.
Only unique geometry needs uint32 vertex/triangle addressing; the implied
triangle count across instances can exceed that range. Area-light tables store
only nonblack emitting triangles, and diagnostic boundary masks remain shared.
Mesh statistics and instance transforms are validated without expanding the
geometry. Extremely small, large or ill-conditioned transforms that exceed
finite FP32 area, normal or ray-error bounds are rejected.

Code follows rendering-domain boundaries: `scene/io/` parses and validates JSON;
`geometry/` owns meshes and primitive generation; `assets/` loads OBJ, PLY, images
and volume files; `light/` owns emitters and environments; `camera/`, `surface/` and
`texture/` own their records. `core/math.hpp` aliases `Vec2`, `Vec3`, and `Mat4`
to Runes host types, available without linking the DSL or Runtime. `Vec3` has
16-byte size/alignment; matrices store columns and use `(row, column)` access.
Use `runes::identity_matrix<4>()` for an identity transform: value initialization
now produces a zero matrix. JSON, image codecs and external formats still pack
individual components in their original order; never serialize these objects
using the former packed struct layout. Affine inverses and scene validation
continue to use FP64 intermediates. `checked_normalize` retains host validation;
device normalization uses `normalize_safe(v, 1e-30f)`.

Geometry upload packs positions, normals/attribute flags and UVs with one host
batch map per mesh, then uploads each plane. The temporary planes occupy 40 bytes
per vertex together, compared with a maximum 16-byte plane in the previous
three-traversal implementation. Acceleration structure input preparation and
geometry validity checks retain their separate responsibilities.
`scene/scene.hpp` composes those records into `HostScene` and remains an umbrella
include for callers; the domain loaders do not depend on scene parsing.

`Vertex::has_normal` and `has_uv` distinguish missing attributes from zero-valued
ones. For missing normals, shading should use the triangle's geometric normal.
Source normals are preserved without normalization; transform and normalize
them at the geometry-to-shading boundary, then orient them consistently with
the geometric normal. `transform_normal(world_to_object, n)` uses the inverse
transpose and accepts the **inverse** matrix. Compute the geometric normal from
world-space triangle edges so transformed winding is retained.
OBJ geometry defaults to `"normal": "source"`, which normalizes each transformed
vertex normal before interpolation. Opt in to `"normal": "source_weighted"` when
the source encodes interpolation weights in normal lengths, as PBRT Loop
subdivision does. This mode keeps the inverse-transpose-transformed magnitudes
until hit interpolation, then normalizes the result. Explicit finite zero
normals are allowed in this mode; a zero interpolated normal falls back to the
geometric normal. The default `source` mode continues to reject zero normals.
Programmatic meshes use `Mesh::preserve_normal_magnitude` for the same opt-in.
Generated quads and boxes retain the source loader's lack of explicit normals
and UVs; use geometric normals and zero UVs rather than introducing a new mapping.

Scene matrix arrays use row-major order and multiply column vectors; Runes host
matrices store columns internally. Instance TRS is
`T * Rz * Ry * Rx * S`, with rotation angles in degrees; a 16-value affine
`matrix` is mutually exclusive with TRS. Instance transforms must be finite and
invertible. `meters_per_unit` is applied once to the camera and the world side
of each instance transform. Mesh object-space coordinates remain unchanged.
`HostScene::source_meters_per_unit` is provenance, not an instruction to scale
the uploaded vertices a second time. Normals and radiance are not unit-scaled.

## Camera

`clipping_range` sets near and far depth along the forward axis in scene
units for perspective and orthographic cameras. Both must be finite, with
`0 <= near < far`. It affects primary and geometry AOV rays. Omitting it
retains the normal ray interval. Panorama cameras reject this option.

Perspective cameras use `origin`, `target`, `up` and `fov` in degrees. The
default right axis is `cross(up, forward)`; `horizontal_flip: true` reverses
it without reversing the vertical axis. By default `fov` is vertical and the
raster aspect ratio sets the horizontal view. An explicit
`screen_window: [left, right, bottom, top]` sets view-plane bounds in units of
`tan(fov/2)`, independently of output resolution. This preserves imported
cropping and field of view when rendering a smaller preview.

`lens_radius` defaults to zero. A positive radius uniformly samples a circular
aperture; `focal_distance` is the positive distance along the forward axis to
the plane of sharp focus. Both lengths use scene units. The `pinhole` alias
requires zero radius. Standalone geometric AOV probes use the lens center;
integrated AOVs average the actual lens samples used by the beauty render.

An optional `film` object accepts `resolution: [width,height]`, `iso` (default
100), `white_balance` (zero by default, otherwise 4000–25000 K daylight), and
nonnegative `max_component` (unlimited by default). ISO must be positive.
The resolution is an integer raster size and can be overridden by `--size`.
Use an explicit camera `screen_window` to retain a source crop; Film resolution
alone does not crop the view. The [Film response](sampling-and-film.md#film-and-outputs)
is applied before accumulation and is separate from display tone mapping.

## Material and environment semantics

`principled` is an RGB surface with `color`, perceptual `roughness` and
`ior` (at least 1). The controls `metallic`, `specular_tint`, `anisotropy`,
`clearcoat`, `clearcoat_gloss`, `sheen`, `sheen_tint`, `specular_transmission`
and `flatness` are in [0,1]. `diffuse_transmission` uses [0,2]. Each of
these ten scalar controls accepts a float node via its `_texture` suffix.
`clearcoat_gloss` defaults to 1 and `sheen_tint` to 0.5. The other eight
default to zero. Color and roughness have their own texture inputs.
Anisotropy follows the surface U tangent.

Use `"thin":true` for diffuse transmission or flatness. Thin sheets
cannot define a medium interface. For a thick object, put absorption in
the medium and define both `interior` and `exterior` on the instance or
prototype part. A boundary cannot use cutout coverage.

`dielectricdiffusetransmission` combines a dielectric interface with a
diffuse transmission lobe using `ior`, `roughness`, `transmittance` and
`scale`. Transmittance defaults to black. The roughness and transmittance
parameters also accept texture inputs.

`camera_environment` uses the same image, projection, scale and rotation
fields as `environment`. It supplies primary misses without adding a light
or changing the lighting PDF. Omit it to show the lighting environment on
primary misses. Either image may be supplied alone.

Matte and plastic colors are reflectances in `[0,1]`. Plastic preserves
`roughness`, `remap_roughness`, `ior`, nonnegative `absorption` and nonnegative
`thickness`. In particular the testball uses roughness `0.001` with remapping
disabled: the renderer must not accidentally square this value. A referenced
checker supplies the color input; its `even`, `odd`, UV scale and UV offset are
retained for the renderer's filtered checker evaluation. The loader does not
replace the procedural texture with an image or apply filtering on the CPU.

Plastic records its absorption and attenuation formulas through the Runes DSL.
Material tables are sealed as immutable when published to Runes. Within its
content budget, Runes can use their field facts to remove arithmetic when value
and range proofs establish the same result. A read-only shader binding alone
does not imply immutable contents. The `opaque` publication policy prohibits
content specialization even for an immutable resource.
Material preparation does not create a separate unit-transmission classification
or choose an absorption implementation. Mixed material dispatch preserves the
selected leaf's data. Signed zero, grazing paths and potentially overflowing
intermediates remain part of the arithmetic contract; an unproved simplification
retains the original expression. Fresnel terms, sampling probabilities, roughness
and texture evaluation remain renderer semantics.

An image color texture uses `{"id":"cover", "type":"image",
"filename":"textures/cover.pfm", "coordinates":{"type":"uv_mapping",
"scale":[1,1], "offset":[0,0]}}`. Reference its ID with `color_texture`.
Pixels must be finite linear RGB reflectances in `[0,1]`. `filename` may be
`.pfm` (linear), `.png` (8-bit sRGB decoded to linear), or `.exr` (linear).
Images use repeat addressing and trilinear mip filtering, with UV `(0,0)` at
the bottom-left. Ray-cone footprints and the absolute UV scale select the LOD.
Area-weighted mip chains include every level through 1x1 and preserve edge
pixels for odd dimensions. Anisotropic image filtering is not implemented.
PNG textures retain RGBA8 storage at their original resolution. Filtering and
mip construction operate in linear RGB; mip levels are encoded back to 8 bits
and therefore have bounded storage quantization. Alpha always remains linear.
Large atlases use separate device buffers and bounded staging transfers. PFM, EXR
and programmatic float textures retain floating-point texels and mip levels.

`dielectric` surfaces take a positive `ior` (default 1.5) and optional
`roughness` (default zero). Zero roughness samples a delta reflection/transmission
pair; positive roughness uses isotropic GGX visible normals and Fresnel branch
selection, including total internal reflection. The relative IOR
follows the geometric normal: outside `wo` uses `ior`, inside uses `1/ior`.
Radiance-mode transmission includes the `1/eta^2` correction; Russian roulette
undoes that temporary scale. `conductor` surfaces take RGB `eta` and `k` and
optional `roughness` (default zero). Zero roughness samples a delta reflection;
positive roughness uses isotropic GGX visible-normal sampling and complex
Fresnel. These RGB optical constants are an authored approximation, not a
spectral metal. Color textures on either type are unsupported. Index-matched
dielectrics remain exact straight-through events at any roughness.

`diffusetransmission` is a two-sided Lambertian reflector/transmitter, with
`color`/`color_texture` for reflection and `transmittance`/`transmittance_texture`
for transmission. Both default to RGB 0.25. A nonnegative `scale` (default 1)
multiplies both after texture evaluation, then clamps each independently to
[0,1], matching the source material's convention rather than renormalizing their
sum. Sampling chooses a hemisphere by the two RGB maximum components and
includes that probability in its solid-angle PDF. Transmission changes neither
medium IOR nor roulette scaling, and respects the geometric hemisphere.

`coateddiffuse` places an isotropic dielectric interface above a Lambertian
substrate, with `color`/`color_texture`, `roughness`, `ior`, `remap_roughness`,
and `thickness`. Defaults are roughness 0.1, IOR 1.5 and optical thickness 0.01.
The layer's extinction is 1. Optional RGB `albedo` defaults to zero (absorption
only); positive albedo enables free-flight scattering with Henyey–Greenstein
`g` in [-1,1], clamped to [-0.99,0.99] when evaluated. Zero interface roughness
produces a discrete Fresnel reflection alongside continuous substrate scattering.

`coatedconductor` shares that layer over an isotropic GGX metal. `roughness`
controls the interface (default zero); required positive `substrate_roughness`
controls the metal. Use RGB `eta`/`k`, or `reflectance`/`reflectance_texture`;
the latter derives eta=1 and k from reflectance clamped to 0.9999. Both optical
constants are divided by the layer IOR before evaluating the substrate. The
same roughness remapping applies to both interfaces. A perfectly smooth metal
substrate is not supported; the coating interface may be perfectly smooth.

Both coated models are lowered to the general layered transport kernel. They
retain their two-sided, opaque reflection convention. Internal paths use Russian
roulette after four scattering interactions instead of a fixed bounce cutoff.
These materials are distinct from the existing approximate Plastic model.

`layered` accepts an ordered `interfaces` array of surface IDs and a `slabs`
array with exactly one fewer entry. Order runs from the positive geometric-normal
side to the negative side; the final interface is the substrate. A one-interface
stack uses `slabs:[]`. Each slab accepts optical `thickness` (default 0), RGB
`albedo` (default black) and HG `g` (default 0). For example:

```json
{"id":"glass_front","type":"dielectric","ior":1.5,"roughness":0.1}
{"id":"glass_back","type":"dielectric","ior":0.6666667,"roughness":0.1}
{"id":"sheet","type":"layered",
 "interfaces":["glass_front","glass_back"],
 "slabs":[{"thickness":0.2,"albedo":[0.9,0.95,0.8],"g":0.3}]}
```

These are individual entries in the scene's `surfaces` array. Interface IOR is
the ratio below/above that interface, inverted on reverse crossings. Thin
dielectrics have unit net IOR. A Mix used in a stack or at a scene medium boundary
requires matching ratios for its active transmitting branches. An explicitly assigned scene
`interior`/`exterior` must match the stack's endpoint ratio. Scene medium state
changes only after the entire stack transmits.

All surface BSDFs, including Mix, Layered and the legacy coated types, can be
referenced in an acyclic graph. Scene `interface` control nodes and cutout child
materials are rejected; put cutout coverage on the outermost material. Slab
parameters have no texture inputs. Existing leaf color, roughness and normal/
bump maps are evaluated at the current hit UV. Layers are locally parallel;
neither lateral displacement nor subsurface transport is simulated. Zero
thickness removes propagation, preserving the Fresnel interfaces.

Layered sampling returns the full path weight and an explicit continuous/delta
event. Its marginal directional PDF is unavailable. Continuous light MIS uses
the deterministic proxy `abs(dot(ng,wi))/(2*pi)` solely for complementary weights,
never for throughput division. See [the transport implementation and validation
notes](layered-materials.md).

For imported PBRT v4 materials, convert its roughness to alpha on import and
write `remap_roughness:false`: PBRT's square-root mapping is different from the
native historical Plastic-style square mapping. Do not remap an imported
alpha a second time.

Texture nodes have `value_type:"color"` (default) or `"float"`. A constant uses
`{"id":"factor","type":"constant","value_type":"float","value":0.8}`.
A product uses `{"id":"scaled","type":"scale","value_type":"color",
"a":"cover","b":"factor"}`. Color products allow a color and scalar input;
float products require two float inputs. References may point forward, but
cycles, missing inputs and incompatible types are rejected. `color_texture`
accepts color roots; `roughness_texture` accepts float roots for plastic,
conductor, dielectric, both coated materials and principled surfaces.
Reflectance and roughness roots must stay in [0,1]. Evaluation preserves
spatial variation and is limited to 64 reachable nodes per root.

Use `{"id":"alpha","type":"sqrt","value_type":"float","input":"roughness"}`
for a scalar square root, evaluated after its input's filtering and products.
This preserves imported roughness mapping without rewriting texture pixels;
the material must then use `remap_roughness:false`. Zero stays exactly zero.

`add` takes the same `a` and `b` input types as `scale`. `mix` interpolates
matching inputs `a` and `b` with a scalar `weight` in [0,1]. `power`
uses `input` and a positive `exponent` of the same value type. Its input
must be nonnegative. `channel` selects `r`, `g` or `b` from a color
`input` and returns a float. `linearize` applies the sRGB transfer function
to its `input`. Apply it only to encoded color values. A PNG decoded as
sRGB is already linear. Constants and intermediate values can be signed.

Every surface can use either `normal_texture` (color) or `bump_texture` (float).
Normal maps decode RGB from [0,1] to [-1,1] in the right-handed shading tangent
frame; use `encoding:"linear"` for their PNG image nodes. Height maps perturb
the shading tangents using filtered finite differences and the interpolated
normal derivatives. Signed heights use world-space distances by default.
With `"bump_space":"object"` the offset follows the normalized object normal
in source units. The instance transform carries the offset and its derivatives
into world space. An explicit `bump_space` requires `bump_texture`. Neither
mapping changes geometry, coverage, medium classification or ray-origin
offsets. Geometric normals and raw source normals remain separate
from the mapped shading-normal AOV. A degenerate UV frame falls back to an
orthogonal geometric frame.

Scalar image nodes select `channel` (`r`, `g`, `b`, `luminance`, `alpha` or `average`, default `r`).
`average` takes the arithmetic mean of decoded RGB, excluding alpha.
The `alpha` channel requires a PNG or EXR that contains an alpha plane.
Color PNG defaults to sRGB decoding; scalar PNG defaults to linear decoding.
An explicit `encoding` selects `srgb` or `linear` for PNG. Identical image
paths with the same encoding share decoded pixels and device texels while
retaining each texture's UV mapping. Alpha remains linear regardless of RGB encoding.

Any surface or instance may reference a float `alpha_texture` in
`[0,1]`; an instance override replaces the material's coverage. Camera, bounce
and shadow rays accept each candidate with that probability and continue past
rejected hits without consuming a scattering event. Primary/bounce and shadow
queries have separate random seeds; retries consume only their local streams.
Scenes without cutouts keep the existing eight scattering draws per bounce.
Area-light samples multiply radiance by filtered endpoint coverage. Accepted
path hits retain the original emission, since stochastic visibility has already
applied coverage. Both strategies use the same outgoing ray-cone footprint;
coverage does not alter the geometric light PDF. Light selection uses the full
emitting area, so heavily masked lights may waste samples but remain unbiased.

Specular events do not add diffuse ray-cone spread. Index-matched transmission
preserves the footprint; refraction propagates a conservative circular bound
of the planar differential ellipse. Curvature of interpolated normals and
anisotropic image filtering are not modeled by this footprint approximation.

PFM loading supports RGB `PF`, either endianness and its magnitude scale factor.
File rows are bottom-to-top; `ImageRgb::pixels` are **top-to-bottom** linear RGB
radiance. EXR environments also contain linear RGB radiance, with no reflectance
upper bound. Values must be finite and nonnegative. Scene RGB values use linear
sRGB primaries. The renderer does not interpret EXR chromaticities; convert
assets with different primaries before loading them:

```sh
python tools/exr_color.py sky.exr out/sky-srgb.pfm --reader build-release/sowilo_exr_read
```

This CPU tool requires NumPy, reads EXR chromaticities, preserves HDR values,
and converts through XYZ to linear sRGB. Missing colorimetry defaults to sRGB.
It rejects negative destination radiance rather than silently clipping it.
The image projection is preserved, so retain the source projection and rotation
when using the converted asset as an environment. White balance and display
tone mapping are separate from this color-space conversion.

Environment `rotation` is a row-major orthonormal local-to-world basis. Its
inverse is the transpose. Local `+Y` is the north pole; latitude-longitude UVs
use `atan2(z,x)` for azimuth and `acos(y)` for polar angle. Orthonormal bases with
negative determinant are valid: the inherited Shaderball basis has determinant
`-1` and must not be silently replaced with a right-handed rotation. Apply the
same basis to sampling, radiance lookup and PDF evaluation. The default
`projection: "latlong"` uses bilinear radiance with azimuth wrapping and
clamped polar rows. Its cell probabilities integrate the reconstruction against
solid angle, including radiance filtered into neighboring cells.
`projection: "equal_area"` uses the PBRT square map (+Z center, -Z corners),
seamless bilinear radiance, and uniform UV samples per cell. Both projections
use a piecewise constant solid-angle PDF matching their alias distributions.
See [environment sampling](environment-sampling.md) for the sampling contract.

The fixture's separate geometry and environment licenses are retained in
`scenes/shaderball/LICENSE.txt`. The environment image has attribution and
non-commercial terms; the geometry's CC0 notice does not cover it.

## Validation

`sowilo_scene_tests` loads both complete fixtures and exercises references,
unsupported properties, units/transforms, source normals/UVs, negative OBJ
indices, JSON diagnostics, PFM endianness/scaling and row orientation.
These tests validate CPU scene loading and asset interpretation independently
of device rendering. Generated test images belong under ignored `out/`.

`python -B tests/obj_repair_tests.py` checks exact OBJ repair and the fixture digest.
