# Scene and asset contracts

Sowilo reads standard JSON with `format: "sowilo.scene"` and
`format_version: 1`. The first supported subset is exactly the one needed by
Cornell and Material Testball: static triangle meshes or generated quads/boxes,
opaque matte/plastic surfaces, smooth conductor and dielectric interfaces, UV
checker and linear RGB image textures, area emitters, one PFM image environment,
vacuum and a pinhole perspective camera. Unsupported properties and types are
errors; they are not discarded or approximated by the loader. Object and resource
IDs must be unique within their respective arrays.

JSON syntax failures include the scene filename and the JSON parser's line and
column, for example `scene.json: ... parse error at line 2, column 4 ...`.
Semantic failures identify the filename and property path, such as
`scene.json/instances/surface: unknown reference 'missing'`. OBJ diagnostics
include the asset filename and line; PFM diagnostics identify the image path.

## Host representation and geometry

`load_scene()` returns an owning `HostScene`; it performs no GPU work. Meshes
contain indexed `Vertex` values and triangle indices. OBJ position, normal and
UV indices are combined into a shared vertex key, preserving seams and source
attribute values. Positive and negative OBJ indices are accepted. Faces must
be triangles, with normals and UVs consistently present or absent across each
face. Unsupported OBJ material statements, nonzero smoothing groups and other
geometry types are rejected. Normals are not generated from smoothing groups.

Code follows rendering-domain boundaries: `scene/scene_file.cpp` parses and
validates JSON; `geometry/` owns meshes, primitive generation and OBJ loading;
`light/` owns emitters, environments and PFM loading; `camera/`, `surface/` and
`texture/` own their records. Shared host mathematics live in `core/math.hpp`.
`scene/scene.hpp` composes those records into `HostScene` and remains an umbrella
include for callers; the domain loaders do not depend on scene parsing.

`Vertex::has_normal` and `has_uv` distinguish missing attributes from zero-valued
ones. For missing normals, shading should use the triangle's geometric normal.
Source normals are preserved without normalization; transform and normalize
them at the geometry-to-shading boundary, then orient them consistently with
the geometric normal. `transform_normal(world_to_object, n)` uses the inverse
transpose and accepts the **inverse** matrix. Compute the geometric normal from
world-space triangle edges so transformed winding is retained.
Generated quads and boxes retain the source loader's lack of explicit normals
and UVs; use geometric normals and zero UVs rather than introducing a new mapping.

Matrices use row-major storage and multiply column vectors. Instance TRS is
`T * Rz * Ry * Rx * S`, with rotation angles in degrees; a 16-value affine
`matrix` is mutually exclusive with TRS. Instance transforms must be finite and
invertible. `meters_per_unit` is applied once to the camera and the world side
of each instance transform. Mesh object-space coordinates remain unchanged.
`HostScene::source_meters_per_unit` is provenance, not an instruction to scale
the uploaded vertices a second time. Normals and radiance are not unit-scaled.

## Material and environment semantics

Matte and plastic colors are reflectances in `[0,1]`. Plastic preserves
`roughness`, `remap_roughness`, `ior`, nonnegative `absorption` and nonnegative
`thickness`. In particular the testball uses roughness `0.001` with remapping
disabled: the renderer must not accidentally square this value. A referenced
checker supplies the color input; its `even`, `odd`, UV scale and UV offset are
retained for the renderer's filtered checker evaluation. The loader does not
replace the procedural texture with an image or apply filtering on the CPU.

An image color texture uses `{"id":"cover", "type":"image",
"filename":"textures/cover.pfm", "coordinates":{"type":"uv_mapping",
"scale":[1,1], "offset":[0,0]}}`. Reference its ID with `color_texture`.
Pixels must be finite linear RGB reflectances in `[0,1]`. `filename` may be
`.pfm` (linear), `.png` (8-bit sRGB decoded to linear), or `.exr` (linear).
Images use repeat addressing and bilinear reconstruction, with UV `(0,0)` at
the bottom-left. There is currently no mipmapping or anisotropic image filtering.

Smooth `dielectric` surfaces take a positive `ior` (default 1.5) and sample a
delta reflection/transmission pair with dielectric Fresnel. The relative IOR
follows the geometric normal: outside `wo` uses `ior`, inside uses `1/ior`.
Radiance-mode transmission includes the `1/eta^2` correction; Russian roulette
undoes that temporary scale. Smooth `conductor` surfaces take RGB `eta` and `k`
and sample a delta reflection with complex Fresnel. These RGB optical constants
are an authored approximation, not a spectral metal. Rough conductor, rough
dielectric, and color textures on either type are errors.

PFM loading supports RGB `PF`, either endianness and its magnitude scale factor.
File rows are bottom-to-top; `ImageRgb::pixels` are **top-to-bottom** linear RGB
radiance. Values must be finite and nonnegative. Environment texel lookup should
use nearest-texel, level-zero lookup consistently with environment sampling.

Environment `rotation` is a row-major orthonormal local-to-world basis. Its
inverse is the transpose. Local `+Y` is the north pole; latitude-longitude UVs
use `atan2(z,x)` for azimuth and `acos(y)` for polar angle. Orthonormal bases with
negative determinant are valid: the inherited Shaderball basis has determinant
`-1` and must not be silently replaced with a right-handed rotation. Apply the
same basis to sampling, radiance lookup and PDF evaluation.

The fixture's separate geometry and environment licenses are retained in
`scenes/shaderball/LICENSE.txt`. The environment image has attribution and
non-commercial terms; the geometry's CC0 notice does not cover it.

## Validation

`sowilo_scene_tests` loads both complete fixtures and exercises references,
unsupported properties, units/transforms, source normals/UVs, negative OBJ
indices, JSON diagnostics, PFM endianness/scaling and row orientation.
These tests validate CPU scene loading and asset interpretation independently
of GPU rendering. Generated test images belong under ignored `out/`.

`python -B tests/obj_repair_tests.py` checks exact OBJ repair and the fixture digest.
