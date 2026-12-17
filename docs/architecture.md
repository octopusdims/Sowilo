# Architecture

[README](../README.md) · [Transport & film](transport-and-film.md) · [Volume internals](volume-internals.md)

## Sowilo vs Runes 0.3

Sowilo is built on **Runes 0.3.0** (`src/runes`). The boundary between the two projects stays strict:

- **Sowilo** owns scene/asset loading, texture/material/light/volume physics, sampling, path tracing, Film accumulation, scheduling, and CLI/output formats.
- **Runes** owns the C++23 embedded DSL, canonical struct layouts, IR validation/optimization, CPU/Vulkan/Metal code generation, buffer/texture/AS lifetimes, hazard tracking, and swapchain presentation.

Renderer modules never call Vulkan, Metal, or LLVM APIs directly; generic math, compiler, or runtime improvements belong in Runes. `tools/check_layers.py` enforces module include/link boundaries in CTest, including verifying that `SOWILO_CPU_DESCRIPTIONS_ONLY` never links or includes Runes DSL/Runtime/backend headers (only header-only Runes math/struct types).

## Module layout

```mermaid
graph TD
    app --> renderer
    app --> film
    renderer --> integrator
    renderer --> scene
    integrator --> surface
    integrator --> transport
    integrator --> light
    integrator --> sampler
    integrator --> camera
    integrator --> film
    scene --> assets
    scene --> geometry
    scene --> texture
    scene --> field
    scene --> medium
    scene --> surface
    scene --> light
    transport --> medium
    transport --> phasefunction
    surface --> texture
    surface --> phasefunction
    geometry --> core
    assets --> core
```

| Directory | Responsibility |
| --- | --- |
| `src/core` | Math aliases (`Vec2/3`, `Mat4` via Runes host math), CIE/RGB2Spec spectra, PCG/MIS/warp helpers, UTF-8 path utils, `core/shader.hpp` |
| `src/assets` | OBJ, PLY, PNG/PFM/EXR, `.sowcv`/`.sowpt`, and OpenVDB/NanoVDB loaders |
| `src/geometry` | Triangle & B-spline curve data, ray-origin finite-precision error bounds |
| `src/camera` | Perspective/thin-lens, orthographic, and panorama ray generation + clipping/shutter |
| `src/texture` | Typed texture graphs, checker filtering, streaming mip-row encoder, image atlases |
| `src/surface` | 13 surface BSDFs, `BsdfParameters`/`Surface`/`Evaluation`/`Scatter` records, `DispatchTable`, layered random walk |
| `src/field`, `src/medium`, `src/phasefunction` | Spatial field expressions, NanoVDB reader/cache, control-cell hierarchies, HG/dual-HG/Rayleigh closures |
| `src/light`, `src/sampler` | Light set, HDR environment alias tables, Independent PCG & 128-D Sobol, Uniform/Power/BVH light samplers |
| `src/scene` | `HostScene`, `scene/io/` JSON parsers, chunked geometry upload, compact `VolumeTables` & BVHs, `MediumRayQuery` |
| `src/transport` | Interval traversal, `PreparedScatteringEvent`, delta/ratio/residual-ratio tracking |
| `src/integrator` | Mega-kernel path tracing (`PathContext`, `PixelAccumulator`, `SampleContext`, `PathState`), light sampling, [manifold connections](manifold.md), [SPPM camera paths, photon tracing and density estimation](sppm.md) |
| `src/film` | Compensated TwoSum `Film`, `ToneMapper`, `Display` GPU/CPU kernel, blue-noise dither, `FilmStatistics` |
| `src/renderer` | `prepare_render_resources`, `RenderPrograms` LRU cache, `PathRenderer`, `SppmRenderer`, `RenderSessionState`, `Preview` |
| `src/app` | CLI parsing (`options.cpp`), output path resolution (`film_output.cpp`), render orchestration (`render.cpp`, `render_loop.cpp`), `sowilo.render` JSON (`render_record.cpp`) |

## Writing Runes 0.3 device code in Sowilo

Files that record device shaders include `core/shader.hpp` and link `sowilo_shader` (which brings in Runes' DollarSyntax macros). See the [Runes DSL reference](../src/runes/docs/dsl.md) for the full language rules.

Key idioms used across `src/`:
- **Values vs locals:** `Float`, `Float3`, `UInt`, `Bool` are immutable `Value<T>` snapshots; declare mutable locals with `Var` (`Var weight = Float3{1.f};`). Use `snapshot(v)` to capture a value before mutating and `clone(v)` for an independent mutable copy (`def(...)` is for host constants only).
- **Control flow:** host `if`/`for` choose what gets recorded; device `$if`/`$elif`/`$else`/`$for`/`$while`/`$return` record device branches and loops (always terminated with a semicolon). Combine safe predicates with `all`/`any`/`none`; guard memory loads or divisions inside `$if` or `if_value`.
- **Safe normalization:** `normalize_safe(v, 1e-30f)` floors the **squared** length before taking `sqrt`.
- **BSDF records & unified dispatch:** `surface/bsdf.hpp` passes registered `RUNES_STRUCT` values (`BsdfParameters`, `Surface`, `Evaluation`, `Scatter`) through a single Runes `DispatchTable`:

```cpp
// Simplified excerpt from src/surface/bsdf.hpp
inline Evaluation evaluate_bsdf(const BsdfParameters &material, const Surface &surface,
                                Float3 wi, TransportMode mode = TransportMode::Radiance,
                                const runes::DispatchCandidates &candidates = {}) {
    return bsdf_detail::Materials::dispatch(
        material.kind, candidates, [] { return Evaluation{}; },
        [&]<bsdf_detail::Evaluable M> {
            const auto &evaluate = mode == TransportMode::Importance
                                       ? bsdf_detail::evaluator<M, TransportMode::Importance>()
                                       : bsdf_detail::evaluator<M, TransportMode::Radiance>();
            return evaluate(material, surface, wi);
        });
}
```

Each leaf material evaluator/sampler is recorded lazily into a static `Callable` only when `DispatchCandidates` admits that material kind for the current scene. `MaterialResources` stores layered stack buffers as `stack_nodes`, `stack_interfaces`, and `stack_media`, interpreted by `surface/layered_walk.hpp`.

Sowilo compiles shaders with Runes' default `CallPolicy::Auto` (which keeps calls inline on current backends). Use the [Runes call-policy benchmark](../src/runes/docs/examples.md#benchmarks-runes_build_benchmarkson) and paired PFM/EXR checks before changing production call boundaries.

## Host-to-device pipeline and program reuse

1. **`load_scene()` (`src/scene/io/`):** parses and validates `sowilo.scene` JSON into an owning CPU `HostScene` without touching a device.
2. **Geometry & texture upload:**
   - `scene/upload_geometry.cpp` packs positions, normals/flags, and optional UVs in bounded **262,144-vertex** chunks (32 MiB upload windows), omits the UV buffer when no mesh has authored UVs, builds native triangle/B-spline BLAS + TLAS via `Runes::RayTracing`, and on large CPU renders (≥1,000,000 instances) releases consumed CPU mesh/instance arrays early.
   - `texture/upload_images.cpp` streams mip rows through two worker tasks into bounded chunks (32 MiB batch limit, 256 MiB transient cap) into shared device atlases.
3. **Program caching (`RenderPrograms`):**
   - Each `runes::Device` owns a bounded **32-entry LRU cache** (`device.program_library<RenderPrograms>()`) storing `UnboundShader`s keyed by `KernelSpecialization` (pass kind, DSL signature, block size, active material `DispatchCandidates`, host recording constants, table sizes, enabled features, and `BindingTable::layout()`).
   - `PathRenderer` and `render_aovs` compile with **`.immutable_fact_bytes = 0`**, disabling Runes' immutable-buffer content specialization so compiled mega-kernels can be detached and reused across scenes with different geometry/material/volume payloads.
   - Cache hits skip recording, validation, and backend compilation (reported via `program_cache_hit` in render JSON).
4. **Output rebinding (`PathRenderer::rebind_outputs`):**
   - Beauty writes through `PathArgs` and optional planes through `PathOutputBuffers` (`PathOutputLayout::visit`).
   - When idle, `rebind_outputs(renderer.make_outputs(w, h))` swaps in fresh beauty/AOV/status/counter buffers at any new resolution and resets SPP to 0 without recompiling the shader, returning the prior completed `PathOutputs` so its film and AOVs stay readable.

## Path tracing state

In `src/integrator/path_tracing.hpp`, lifetimes are split cleanly across three scopes:

| Scope | Type | What it holds |
| --- | --- | --- |
| One pixel per batch | `PixelAccumulator` | Loads beauty + requested AOV sums/residuals, numerical status, and counters once; commits once after the sample loop |
| One camera sample | `SampleContext` | Advances the sampler; holds filter weight, fixed primary ray (for camera near/far clipping across null interfaces), shutter time, and optional wavelength |
| One path across bounces | `PathState<Color>` | Mutable live ray, current medium, ray cone, throughput, radiance, previous BSDF/MIS info, and bounce counter (`float3` for RGB, `float` for spectral) |

`record_volume` and `record_surface` mutate `PathState` in place inside named `record_region("path.volume", ...)` / `record_region("path.surface", ...)` spans reported in `kernel_preparation.recording_regions`.

## Session loop and preview

`renderer/session.cpp` (`RenderSessionState`) holds sample counts, cancellation state, and adaptive batch scheduling without device or window dependencies. `app/render_loop.cpp` (`RenderLoop`) drives window event polling, progress updates, and preview timing while `PathRenderer::submit_batch` / `wait_batch_for` / `poll_batch` keep one sampling submission in flight at a time.
