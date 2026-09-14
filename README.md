# Sowilo

Sowilo is an RGB, FP32 path tracer written with the Runes GPU DSL. It is also
a practical workload for improving Runes's compiler and GPU runtime.

The Vulkan renderer uses hardware ray queries, a mega-kernel path integrator,
next-event estimation, power-heuristic MIS and Russian roulette. It supports
static triangle instances, pinhole cameras, matte and dielectric-coated plastic,
filtered checker textures, triangle emitters and rotated HDR environments.
Metal ray tracing remains unimplemented and unvalidated; it is a later delivery.

See the [validation methods and current limits](docs/validation.md) and
[measurement protocol](docs/validation.md#measurement-methods).

## Build

Runes is pinned as the `src/runes` Git submodule. Start with:

```sh
git submodule update --init --recursive
cmake -S . -B build -DSOWILO_ENABLE_VULKAN=ON -DSOWILO_FETCH_DEPENDENCIES=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Use a C++23 compiler and CMake 3.25 or newer. Installed Runes dependencies can
instead be supplied through `CMAKE_PREFIX_PATH`, keeping dependency downloads off.
Check the device with `sowilo --device-info --backend vulkan`. The GPU must support
Vulkan acceleration structures, ray queries and buffer device addresses.
`--validate scenes/cornell.json` checks a scene without creating GPU resources.
The Cornell and Shaderball fixtures are included; see [scene contracts](docs/scenes.md)
and the assets' source/license records. JSON parsing uses pinned nlohmann/json 3.12.0.

## Render

```sh
sowilo scenes/cornell.json --backend vulkan --size 640 640 --spp 256 --depth 8 --out out/cornell
sowilo scenes/shaderball/scene.json --backend vulkan --size 1280 720 --spp 256 --depth 8 --preview --out out/shaderball
```

Each output prefix produces a linear FP32 EXR, a PNG and a JSON render record.
The default prefix is `out/<scene-stem>`; `--out` accepts an explicit path.
Generated outputs under `out/` are not tracked in Git.
PNG and preview use the same exposure, Reinhard mapping and sRGB encoding.
Use `--seed N`, `--batch-spp N` and `--exposure EV` to control the run. Samples
depend on seed, pixel and global sample index; batching and preview preserve
the sample sequence and FP32 accumulation order.
`--depth N` permits at most N BSDF scattering events and evaluates emission or
the environment along the final ray.

Close the window, press Escape or Ctrl+C to save the completed sample batches.
The preview closes when rendering completes. Resizing it changes only the
display size. Set `SOWILO_BUILD_PREVIEW=OFF` for a build without GLFW.
The JSON record includes dimensions, seed, completed/requested SPP, depth,
device/backend, both Git revisions and build-time dirty flags, and raw batch
CPU/GPU timings. Kernel compilation, AS factory calls and first completed batch
have separate CPU timings; GPU batch times include transfers and status readback.

The first version excludes glass, participating media, motion blur, curves,
denoising, wavefront scheduling and neural rendering. Raw non-finite path
arithmetic fails the render instead of being cleaned during image output.

## Development

Develop generic GPU capabilities in Runes; implement scene and transport policy
in Sowilo. Commit and verify Runes changes before updating the submodule pointer.
Until a referenced Runes commit is published, its Sowilo checkpoint is only
reproducible where that commit is available locally.

Retain source and license notices for imported assets.

The source is grouped by rendering functionality: `core`, `camera`, `geometry`, `sampler`,
`surface`, `texture`, `light`, `scene`, `integrator`, `film` and `app`, with a
`Renderer` facade. `HostScene` owns validated CPU data; `GpuScene` and the
integrator create and use resources exclusively through Runes. Algorithmic
helpers remain independent of the mega-kernel's path state and scheduling.
