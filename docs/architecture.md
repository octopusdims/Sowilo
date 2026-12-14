# Architecture and development notes

## Responsibility boundary

| Owner | Responsibility |
| --- | --- |
| Sowilo | Scene and asset interpretation, texture/material/light semantics, sampling and transport algorithms, Film, rendering schedules and output. |
| Runes | Typed values and storage layouts, IR validation and optimization, CPU/GPU code generation, buffer upload ownership, command resource uses, dependencies, synchronization and resource lifetime. |

Sowilo expresses rendering through the portable DSL and typed runtime resources.
Generic compiler, math, storage or execution fixes belong in Runes; renderer
modules do not encode vendor commands, device addresses or backend workarounds.
Texture reachability and Environment constraints remain rendering domain logic.
Stopping a render drains its active Runes submission before saving completed
samples. The module boundary checker enforces the production include/link layers.

## Writing device code

Use the [Runes shader guide](../src/runes/docs/shader-writing.md) for the
language rules. Include `core/shader.hpp` in files using device control flow
and link the `sowilo_shader` interface in the target that exposes those headers.

- Use `Float`, `Float3`, `UInt` and `Bool` for immutable device values.
  Use `Var sum = 0.f` for mutable locals.
- Pass matching literals and expressions directly to typed arguments and
  record fields, for example `Ray{path.origin, path.direction, 0.f, limit}`.
  Use a typed value when a snapshot must outlive an update to a variable.
- Assign fields directly and use compound updates. A copied component
  such as `const auto z = wi.z` stays fixed when `wi.z` changes.
- Use Runes `min`, `max`, `clamp`, `dot`, `cross` and `abs`. In transport
  code, `normalize_safe(v, 1e-30f)` floors the **squared** length before
  taking its square root. Use vector operations directly for componentwise
  arithmetic. `abs` maps both zeros to positive zero. Where a sign selects a
  side of a seam, copy the sign bit from the original input as in the
  equal-area environment map.
- Use host `if` for recording-time choices and `$if` for device conditions.
  Terminate the complete device block with a semicolon. A loop condition
  must read its changing state inside `$while`.
- Use `all`, `any` and `none` for independent predicates. These helpers and
  `select` evaluate every argument. Guard resource reads, division and
  side effects with a device branch.

For example, the host chooses whether to record a transport calculation.
A device branch can then guard an operation for one sample.

```cpp
Var result = Float3{0.f};
if (transport) {
    $if (all(valid, pdf > 0.f)) {
        result += weight / pdf;
    };
}
```

## Runes components

Sowilo uses Runes 0.2. Host types and layouts come from Core. DSL records an
independent AST and a resource binding sidecar; Runtime collects bindings,
lowers through ASTToIR, and runs the structured IR Pass pipeline before backend
compilation. Device resources, `runes::PreparationDiagnostics`, and
`runes::CompilationDiagnostics` belong in Runtime. Targets using compilation
diagnostics link `Runes::Runtime`.
Backend factory headers are under `runes/backends/`; `app/device.cpp` still
registers the selected factories explicitly with `Context`.

The CPU descriptions target does not link any Runes component or include its
AST, IR, DSL, Runtime, code generation or backend headers. The layer checker checks
all `Runes::` targets and these header families so a newly split component
cannot bypass that boundary. Host math and structure headers remain usable
independently. See the [component dependencies](../src/runes/docs/architecture.md).

## Development

Keep lasting usage, contracts and validation methods in Git. Keep local experiment
records, logs and generated images out of commits; `archive/` and `out/` are ignored.

Develop generic backend capabilities in Runes; implement scene and transport policy
in Sowilo. Commit and verify Runes changes before updating the submodule pointer.
Until a referenced Runes commit is published, its Sowilo checkpoint is only
reproducible where that commit is available locally.

Retain source and license notices for imported assets.

The source is grouped by rendering functionality: `core`, `camera`, `geometry`,
`assets`, `field`, `medium`, `phasefunction`, `sampler`, `surface`, `texture`, `light`, `scene`, `transport`,
`renderer`, `integrator`, `film` and `app`. `HostScene` owns validated CPU data.
`prepare_scene_resources` assembles materials, volumes and physical lights;
`prepare_render_resources` adds camera, film and sampling resources.
`PathRenderer` owns execution of the recorded path kernel. Device resources are
created and used through Runes. Algorithmic helpers remain independent of the
mega-kernel's path state and scheduling.

## Program reuse and output bindings

The host Device shares a bounded `RenderPrograms` library among copies.
`renderer/programs.cpp` and `geometry_bindings.cpp` project a scene to a
`RenderBindings` resource table plus a `KernelSpecialization`. The key includes
the pass, DSL signature, block dimensions, active material algorithms, host
constants, table sizes, enabled features, missing slots and alias patterns.
Add any new host branch or literal used during recording to this projection.
A cache entry owns compiled code and capture indices only. Dynamic tables
compile with immutable fact extraction disabled so changing buffer contents
or replacing the AS can reuse a program. Changes to baked light distribution
constants or moving instance transforms require another specialization.
The library retains the 32 most recently used variants per device.

`PathRenderer` owns the execution state, current bindings and Film. On a
miss it records and compiles one 2D path kernel. On a hit it binds the
current scene to the stored indices and reports fresh lookup time and zero
recording, validation and compilation time. Camera data, Film accumulators
and shutter parameters use a typed argument group. Each batch passes its
sample range by value and the shader reads dimensions from the dispatch.
Primary AOV and display use their own programs. Exposure changes and varying
image dimensions do not require recording.

The path kernel writes beauty through `PathArgs` and binds optional planes
through `PathOutputBuffers`. `PathOutputLayout::visit` gives allocation,
validation and binding the same slot order. The renderer retains its scene
slots and an unbound copy of the program. [Replacing the Film and its
diagnostics](sampling-and-film.md#replacing-path-outputs) binds the new
slots directly, even after the shared cache evicts that specialization.
Changing the requested AOV mask or statistics layout selects another
specialization when constructing a renderer.

The render record reports `program_cache_hit` and `program_cache_lookup_cpu_ms`
under kernel preparation. A cache hit leaves compilation stages absent or
zero. Each row in `timing.submissions` has `dispatch_count`, `dependency_count`
and `submit_cpu_ms`. The last field measures host time spent submitting the
encoded work. The broader `cpu_ms` includes the wait until the batch result
is published. `gpu_ms` is absent on devices without GPU timestamps.

## Path tracing state

In [`integrator/path_tracing.hpp`](../src/integrator/path_tracing.hpp),
`PathContext` separates the scene, prepared resources and settings in
`PathEnvironment` from the output slots and optional sampler observer.
`path_tracing.cpp` records the loops. The scope of each object determines
which values survive the next iteration.

| Scope | Object | State |
| --- | --- | --- |
| One pixel in one dispatch | `PixelAccumulator` | Loads beauty and requested AOV sums and residuals, numerical status and enabled counters. Commits them once after the sample loop. |
| One camera sample | `SampleContext` | Advances the sampler and retains the filter weight, primary ray, clipping data and optional shutter time and wavelength. |
| One path through all bounces | `PathState<Color>` | Owns the mutable ray, medium, cone, throughput, radiance, previous sampling information and bounce count. RGB uses `runes::float3` and spectral transport uses `float`. |

`record_volume` and `record_surface` receive the same path by reference.
Its fields are individual device locals. C++ helpers record their reads
and writes with the active Runes builder. The primary ray in `SampleContext`
stays fixed when an interface changes the live ray, so the camera far plane
still applies through null crossings. The depth limit counts real scattering
events and leaves a terminal ray for emission or environment evaluation.

### Device function boundaries

The path loop and its volume and surface recording helpers share the path
locals. Material evaluators and samplers use typed Runes `Callable` definitions.
Sowilo compiles the graph with the default `CallPolicy::Auto`. The current
runtime keeps calls inline after comparing throughput on each tested backend.
Runes can also retain eligible repeated bodies under `CallPolicy::Preserve`.
An IR function boundary does not imply a reduction in physical registers.

Use the [Runes policy benchmark](../src/runes/docs/examples.md) to isolate
scalar and aggregate call overhead. Check the resulting render against a
fixed scene, seed, depth and sample count before changing a production call
boundary. Compare compilation time and steady GPU time separately.

For example, a Vulkan trial on an RTX 4060 Laptop GPU extracted dielectric
Fresnel into one function shared by nine sites. With the mixed plastic scene
at 192 × 144, 128 spp, depth 4 and seed 20261013, the five paired PFM outputs
matched exactly. Median compilation grew from 1.34 to 2.21 seconds and steady
GPU time from 0.075 to 0.117 ms per sample. The production formula stays
inline. These measurements apply to this scene and driver.

## Surface transport

`surface/material_kind.hpp` defines the shared material enumeration and
`material_tag` conversion used for both upload and device dispatch. Keep Mix
leaf resolution and Interface behavior in the existing material pipeline.

General layered transport lives in `surface/material_scattering.hpp` and
`surface/layered_walk.hpp`, above the existing leaf BSDFs. Host graph validation
and buffer preparation remain in `surface/`; the scene parser only resolves
authored references and boundary IORs. Layer count is a buffer length. The DSL
walk uses an explicit stack sized by composition-graph depth and roulette for
path termination. Runes supplies generic private arrays and loops without
knowing about layers or BSDFs. The material API returns complete sample weights,
separate event measures and optional MIS densities; the integrator owns the
complementary light weights and external scene-medium changes. See
[layered transport](layered-materials.md) for the estimators and validation.

## Project layout and tests

The root `CMakeLists.txt` keeps project options and dependency discovery.
`src/CMakeLists.txt` defines the shared source/configuration contract; each
implementation module defines its own targets and dependencies. CPU geometry
and image loading have separate `sowilo_geometry` and `sowilo_images` targets.
`tools/` and `tests/` define their own targets. Executables and tests build into
the build root, beside the deployed runtime libraries.
`tests/cmake/` groups volume, host, shading, native-backend and CLI test
registrations. The test entry point retains shared timeout policy, backend
selection, working directories and runtime deployment; include the registration
files in that directory scope to preserve relative source paths.

`scene/io/` contains private JSON and section parsers. `SceneParser` owns the
scene, reference tables and shared asset caches, and exposes only the ordered
`parse()` operation. Keep file/schema policy there and public CPU data in
`scene/scene.hpp`; device upload remains in `scene/upload_geometry.cpp`.

`app/render_options.hpp` defines application configuration independently of CLI
parsing. `app/options.cpp` parses arguments and formats help. After the scene
loads, `app/film_output.cpp` applies unset fields from the scene and resolves
the beauty, record, and AOV paths once. That resolver has a separate CPU-only
target, so records and rendering do not link the CLI parser. `core/path.hpp`
shares file-name validation and UTF-8 path serialization.

`app/main.cpp` dispatches commands, `app/render.cpp` coordinates a render, and
`app/render_session.cpp` schedules submissions and preview. `app/render_record.cpp`
serializes configuration and compiler diagnostics from CPU values, so its
contracts can be tested without creating a Runes device. Shared path serialization
uses `core/path.hpp` to preserve UTF-8 in JSON and diagnostics.

Apply the root `.clang-format` to changed C++ files. Include headers for the
types/functions used directly, keep parser implementation headers private to
`scene/io/`, and declare dependencies on the target that uses them. Extend the
existing contract tests when changing scene validation, CLI behavior or records.

JSON records, baseline manifests and validation evidence use their format name
and actual fields rather than a manually maintained format/schema version.
Comparisons check settings, case coverage, image hashes and explicit criteria;
legacy version fields do not gate those checks.
