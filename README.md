# Sowilo

Sowilo is an RGB, FP32 path tracer written with the Runes DSL. It is also
a practical workload for improving Runes's compiler and CPU/GPU runtime.

The renderer uses Vulkan/Metal ray queries or Runes's LLVM CPU backend with Embree, a mega-kernel path integrator,
next-event estimation, power-heuristic MIS and Russian roulette. It supports
static and linearly translating triangle instances, perspective/thin-lens, orthographic
and panorama cameras, Box/Tent/Gaussian/Mitchell reconstruction, matte, dielectric-coated plastic,
smooth/rough conductor, smooth/rough dielectric, diffuse transmission and scattering
layered coated diffuse/conductor, typed texture graphs, filtered checker textures, mipmapped image
textures, anisotropic plastic/conductor/dielectric, thin glass and stochastic material mixtures,
normal and bump maps, stochastic alpha cutouts, point/spot/directional lights, triangle emitters
and rotated latitude-longitude or equal-area HDR environments. Scene Film controls
preserve ISO, per-sample XYZ clamping and daylight white balance.
Native preview uses Runes Window with Metal on macOS and Vulkan or CPU software
presentation on Windows/Linux, including native Wayland. All backends support headless rendering.
Homogeneous media and OpenVDB/NanoVDB grids support spatial RGB albedo and HG
anisotropy through shared scalar fields, RGB absorption, multiple
scattering, volume shadows and additive regions. Mesh interior/exterior media,
relative dielectric IORs, null boundaries and camera media support nested
liquids and glass. Volume sources support constant emission, independent
emission fields and temperature-driven fire; see [volume rendering](docs/volumes.md).

See the [validation methods and current limits](docs/validation.md) and
[measurement protocol](docs/validation.md#measurement-methods).
The [surface and BSDF record interface](docs/surface-records.md) describes
typed values, mutable state and Runes call boundaries.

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

## Build

Runes and OpenVDB/NanoVDB are pinned Git submodules. Fresh builds download
missing dependencies and build OpenVDB 12.0.1 from source. Windows/Linux default
to Vulkan, macOS to Metal; preview and VDB import are enabled.

```sh
git submodule update --init --recursive
cmake -S . -B build
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release -L host --output-on-failure
```

Install a C++23 toolchain, CMake 3.25+, Git and Python first; tests also need
NumPy. See [build workflow](docs/build.md) for platform packages, presets,
offline builds, system dependencies and old-cache migration. The `host` suite
excludes GPU and window tests. Run `-L gpu` separately on supported hardware,
or `-L window` in a desktop session for preview tests, including CPU presentation.

CTest defaults to the everyday contracts. Set `-DSOWILO_TEST_EXTENDED=ON` at
configuration time to register the exhaustive volume statistics and native render
matrix. See [validation](docs/validation.md#repeating-checks) for commands and scope.

For CPU descriptions, texture graph compilation, geometry, Film and session
state without runtime or loader dependencies, use the production subset:

```sh
cmake -S . -B build-descriptions -DSOWILO_CPU_DESCRIPTIONS_ONLY=ON
cmake --build build-descriptions --config Release
cmake -S tests/cpu_consumer -B build-consumer
cmake --build build-consumer --config Release
ctest --test-dir build-consumer -C Release --output-on-failure
```

This entry point uses the same module targets as the renderer and returns before
backend, JSON, image codec or VDB package discovery. Packed texture/medium records
use the standalone Runes math headers from the submodule, without linking Runes.

For a CPU build on Windows or Linux x86-64, install LLVM 22 development libraries:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DSOWILO_ENABLE_CPU=ON -DSOWILO_ENABLE_VULKAN=OFF -DSOWILO_ENABLE_METAL=OFF \
  -DSOWILO_BUILD_PREVIEW=ON -DSOWILO_FETCH_DEPENDENCIES=ON \
  -DLLVM_DIR=/path/to/llvm-22/lib/cmake/llvm
cmake --build build-cpu --config Release --parallel 4
ctest --test-dir build-cpu -C Release --output-on-failure
```

The official Windows LLVM archive uses the static MSVC runtime; configure with
`-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` to match it. For OpenVDB import, use
`-DSOWILO_BUILD_OPENVDB=ON` to build the pinned core with the matching runtime;
prebuilt C++ dependencies must also match that runtime. Preview needs GLFW 3.4;
Linux also needs X11 and wayland-client development libraries. CPU rendering
shares the full integrator and scene features with the GPU paths. See
[CPU rendering](docs/cpu-backend.md) for thread/cache controls and software preview.

On macOS, build and test the Metal renderer with native preview:

```sh
git submodule update --init --recursive
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release \
  -DSOWILO_ENABLE_METAL=ON -DSOWILO_ENABLE_VULKAN=OFF \
  -DSOWILO_BUILD_PREVIEW=ON -DSOWILO_FETCH_DEPENDENCIES=ON
cmake --build build-metal --parallel 6
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  ctest --test-dir build-metal --output-on-failure
./build-metal/sowilo --device-info --backend metal
```

Numerical diagnostics follow Runes' `NDEBUG` convention: enabled in Debug,
disabled in Release/RelWithDebInfo/MinSizeRel. Override either default with
`-DSOWILO_ENABLE_NUMERICAL_CHECKS=ON` or `OFF`. Disabled builds omit diagnostic
shader checks, pixel-status buffers and readbacks, and per-pixel host scans.
Scene/file validation and arithmetic needed by the sampling algorithms remain.
Checks-enabled builds reject numerical failures at checkpoints and exports.
Render JSON records `numerics.enabled`. The former `--validate-numerics` runtime
flag has been removed; use the compile option above.

With `SOWILO_BUILD_TESTS=ON`, install NumPy for the Python 3 interpreter selected
by CMake; the EXR color and comparison checks run through CTest.

Use a C++23 compiler and CMake 3.25 or newer; Metal also requires Xcode 26, macOS 26
or newer and a device reporting ray-tracing support. Installed dependencies can
be supplied through `CMAKE_PREFIX_PATH`, keeping dependency downloads off.
For Vulkan, check `sowilo --device-info --backend vulkan`; the GPU must support
acceleration structures, ray queries and buffer device addresses.
`--validate scenes/cornell_box/scene.json` checks a scene without creating device resources.
The Cornell and Shaderball fixtures are included; see [scene contracts](docs/scenes.md)
and the assets' source/license records. JSON parsing uses pinned nlohmann/json 3.12.0.

## Render

Large optional scenes (Book, Ganesha, Killeroo, LTE Orb and additional packs) live
in the private [Sowilo-scene](https://github.com/octopusdims/Sowilo-scene)
repository. Clone it alongside this repository and fetch its Git LFS assets.
The renderer repository retains Cornell and Shaderball as regression fixtures.

```sh
git clone https://github.com/octopusdims/Sowilo-scene.git ../Sowilo-scene
git -C ../Sowilo-scene lfs pull
sowilo ../Sowilo-scene/scenes/book/scene.json --size 1280 720 --spp 256 --film png --path out/book
```

Use `sowilo --help` for common options and `sowilo --help-all` for the full
option list, diagnostics and output naming rules.

```sh
sowilo scenes/cornell_box/scene.json --backend vulkan --size 640 640 --spp 256 --depth 8 --path out/cornell --film exr --time
sowilo scenes/shaderball/scene.json --backend vulkan --size 1280 720 --spp 256 --depth 8 --preview --path out/shaderball --film png
```

On macOS, Metal is selected automatically; `--preview` opens a native window:

```sh
./build-metal/sowilo scenes/cornell_box/scene.json --size 640 640 --spp 256 --depth 8 --path out/cornell-metal --film exr
./build-metal/sowilo scenes/shaderball/scene.json --preview --size 1280 720 --spp 256 --depth 8 --path out/shaderball-metal --film exr
```

Automatic selection prefers Metal, then Vulkan, then CPU among compiled backends.
An unavailable or unsupported GPU, including missing ray queries, falls back to CPU
when enabled. `--backend metal|vulkan|cpu` selects explicitly; `--backend auto`
restores automatic selection. An unavailable explicit backend fails.
Logs and render records identify the selected backend.

Defaults use the scene Film resolution (256x256 when absent), 64 SPP, depth 4
and seed 0. `--size` overrides the raster size. `--film ppm|pfm|exr|png`
selects one beauty image format (default PPM), accompanied by a JSON render record.
Without `--path`, write `out/NAME/NAME.FORMAT` relative
to the working directory. `--path DIR` writes directly inside DIR and defaults
NAME to DIR's last component, falling back to the scene stem for `.` or a root.
`--out NAME` overrides only the name; it cannot contain directories. Extensions
are appended, never inferred. For example `--path results/demo --out test --film exr`
writes `results/demo/test.exr` and `results/demo/test.json`.
Migrate old `--out out/name` commands to `--path out --out name` to retain the old
file location, or `--path out/name` for a per-render directory.
Output/log paths that would overwrite the scene or each other are rejected.
Generated outputs under `out/` are not tracked in Git.
PPM, PNG and preview share `--tone standard|reinhard` and `--exposure EV`.
Standard is the default: exposure followed by sRGB encoding, with negative values
clamped to black and highlights above the display range clipped to white.
Use `--tone reinhard` to restore the previous per-channel Reinhard tone mapping.
PFM and EXR preserve linear FP32 averages and bypass both display settings.
`--aov shadow,ng,ns,ns-raw` adds only the requested diagnostic images, using
`NAME_AOV.FORMAT` beside beauty. Repeated `--aov` options merge. Normal images
encode world-space unit normals as `(n+1)/2`: `ng` is geometric, `ns` is the
corrected shading normal and `ns-raw` retains the authored orientation before
correction. Background is black; edges average the actual camera samples.
AOVs bypass exposure, tone mapping and sRGB conversion in every output format.
All outputs use the same completed sample count, including cancelled renders.

Shadow diagnostics use dark gray for an unobstructed light connection, green
for another instance blocking it, yellow for a near-origin self-hit, cyan for
a front-facing hit on the same instance, blue for a back-facing self-hit and
magenta for such a hit near an open mesh boundary. Red marks a shading/geometric
normal hemisphere mismatch. These diagnose opaque primary-vertex light
connections; pixels without a sampled connection remain black. The diagnostic
performs an additional closest-hit query without changing beauty's random draws.

Use `--seed N` and `--exposure EV` to control the run. Samples
use all 64 seed bits. `--sampler independent|sobol` selects independent PCG
or scrambled 128-dimensional Sobol sampling with hashed fallback dimensions.
`--light-sampler power|uniform|bvh` selects power-weighted (default), uniform,
or spatial BVH light selection; direct lighting and MIS use matching probabilities.
Sample draws depend on seed, pixel and global sample index; batching and preview preserve
the sample sequence and FP32 accumulation order.
`--depth N` permits at most N real surface or volume scattering events and
evaluates emission or the environment along the final ray. Depth zero evaluates
only camera-visible emission/environment, including medium attenuation.

Options may precede or follow the scene. Repeated scalar options use the last
value; `--` ends option parsing. Argument errors return 2; runtime errors return 1.
`--log FILE` overrides the default project-root `render.log` (independent of
`--path`). Logs are overwritten per run and contain UTC timestamps, settings,
device/build provenance, stage timings, outputs and errors. Diagnostics do not
create a render log. `--time` prints detailed stage timings on success or failure;
timings are always recorded in the log and render JSON. Preparation details are
nested timings, not additional stages to add to the total. JSON timing excludes
its own serialization/write; the log and terminal include that final stage.
Preparation reports scene upload/build, integrator uploads, kernel recording
and compilation separately, retaining elapsed phases on failure. `--time` also
prints submission CPU/GPU totals and first-submission latency; unavailable GPU timing is
explicitly labelled.

Sampling is scheduled automatically: the first submission is 1 SPP, then measured
completion times choose groups of 1–64 SPP, targeting 16 ms with preview or 100 ms
without it. Growth is limited to twice the previous group; slow samples still
finish in full. The removed `--batch-spp` option reports a migration error.

Progress and ETA are on by default and refresh at most every 100 ms, with forced
start/end updates. `SOWILO_NO_PROGRESS=1` disables text without changing sampling
or preview policy. ETA uses the completed-sample rate from the start of sampling
(including preview, excluding preparation and output). Redirected progress has
no terminal escape codes. Cancelled progress is not forced to 100%.

Preview attempts to show the first completed 1 SPP result immediately, then
shows the latest completed result at most 30 times per second. Intermediate
images may be skipped; normal completion forces a final presentation attempt.
A minimized window or unavailable drawable does not stop sampling. Window events
are handled at most 5 ms apart while waiting for a sampling submission; backend
completion wakes the wait immediately.
These are scheduling targets, not hard latency guarantees.

Close the window, press Escape or Ctrl+C to stop new submissions, finish the
current submission, then save completed samples. On macOS, Cmd+Q
and the Dock Quit action do the same. A failed submission invalidates the image;
cancellation before any completed samples writes no image.
The preview closes when rendering completes. Resizing it changes only the
display size, with drawable pixels following the screen backing scale on macOS.
Set `SOWILO_BUILD_PREVIEW=OFF` to omit native preview window support.

The JSON record uses `format: "sowilo.render"`. It includes dimensions, seed,
`exposure_ev`, `tone_mapping`,
completed/requested/submitted/displayed SPP, depth, device/backend, both Git
revisions and build-time dirty flags. `scheduling` records the automatic policy;
`timing.submissions` records actual sample intervals, CPU/GPU times and backend
enqueue-to-completion `elapsed_ms`. The old `batch_spp` and `timing.batches`
fields are removed. `timing.preview_updates` records successful presentation
completion times relative to sampling and process start.
Kernel compilation, AS factory calls and first completed submission have
separate CPU timings; GPU sampling times include uniform transfers. The separate
`validate_result` stage in checks-enabled builds reads numerical status before
output, including on cancellation.

`scene_film.filter` records the reconstruction kernel and parameters; `camera`
records projection, shutter interval and camera velocity. See
[scene contracts](docs/scenes.md) and the combined `scenes/features/scene.json` fixture
for analytic lights, anisotropic/mixed materials and motion settings.

Rotation/deformation motion blur, animated media, curves, denoising, wavefront scheduling and neural rendering remain
unsupported. With numerical checks enabled, path failures stop continuation while preserving earlier
contributions. Non-finite Film
additions are discarded; every attempted sample still counts toward SPP. Numerical
failures reject output with a failing pixel and reason, including violated
volume majorants.

## Development

Keep lasting usage, contracts and validation methods in Git. Store experiment
records, logs and result images in the independent local `archive/` repository,
which this repository ignores; generated working outputs may remain in `out/`.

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

`renderer/path_renderer.cpp` owns resources, the single `Kernel2D` construction,
compilation, submission, replay and readback. Within `integrator/`, `path_tracing.cpp`
records the sample/bounce loop and accumulation; `path_volume.cpp` and
`path_surface.cpp` record its medium and surface branches. Their private
declarations stay in `path_tracing.hpp` beside the implementations. Borrowed
state aggregates record no DSL operations, and ordinary C++ calls across these
translation units use the same active Runes builder. Recording count follows
kernel construction and host calls, not whether code resides in a header.

`surface/material_kind.hpp` defines the shared material enumeration and
`material_tag` conversion used for both upload and device dispatch. Keep Mix
leaf resolution and Interface behavior in the existing material pipeline.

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
