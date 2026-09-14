# Material Testball

This scene describes the Material Test Ball using standard JSON with
`format: sowilo.scene`. Geometry, source normals, UVs, material parameters,
relative asset paths and the environment basis are explicit scene inputs.

The floor uses a filtered procedural checker with UV scale 20. The checker PFM
is retained as a source asset but is not used by `scene.json`. Coated diffuse
is represented by a dielectric-coated diffuse Plastic model, an approximation
of the PBRT random-walk layered model.

`environment_envmap.pfm` is a 2:1 latitude-longitude reprojection of the source
equal-area map. The orthonormal environment basis has determinant -1; its
handedness is part of the scene orientation.

Geometry is the Material Test Ball by Benedikt Bitterli, released as CC0.
The environment map by Bernhard Vogl has separate attribution/non-commercial
terms and is **not** covered by the geometry's CC0 grant. See the unchanged
[LICENSE.txt](LICENSE.txt) for original source links and license notices.

The asset conversion comment was standardized for this project. Vertex,
normal, texture-coordinate and face records were preserved by that comment
change. Asset inputs belong in the repository; rendered images belong in
ignored `out/`.

## Geometry repair

The source floor mesh contained 128 zero-area triangles with coincident FP32
positions. `tools/repair_obj.py` removed those face lines: 13,312 triangles
became 13,184. Vertices, normals, UVs and surviving face indices were preserved.
Triangle ordinals following removed faces change. The loader rejects remaining
degenerate faces instead of silently dropping them during rendering.

Reproduce a repair with `python tools/repair_obj.py <source.obj> <new-output.obj>`.
The paths must differ and the destination must not exist. The tool reports
source/output hashes, face counts and removed line numbers. Its exact FP32
geometry checks do not discard small but nonzero triangles.

Current `geometry/shape_4_Mesh000.obj` SHA-256 (including its standardized comment):
`939a3258dc0bdfe38d8d71289ae289bddd03648c8809848a9a5adb0bbcc30080`.
