# Volume rendering

The volume pipeline imports OpenVDB data on the CPU, converts it with the official
`createNanoGrid` interface, and uploads the unchanged NanoVDB buffer. A cached
device reader and separate majorant octree serve density lookup and traversal.
The Runes implementation supports static RGB absorption, HG scattering, multiple
scattering, volume shadows and additive overlapping regions. Surface and volume
events share the path depth; null collisions and region boundaries do not consume it.

## Module boundaries

`medium.hpp` and `bounds.hpp` describe CPU regions without depending on a scene
or GPU runtime. `density_grid.hpp` holds prepared NanoVDB data and its preparation
entry point; `vdb_loader.hpp` is the separate file-import interface.
`gpu_volumes.hpp` exposes GPU resources and a span-based upload interface, with
validation, shared asset uploads and metrics implemented in `sowilo_gpu_volumes`.
The renderer passes only media and regions. Light bounds and upload share CPU
region queries while retaining their existing validation policies and transform
evaluation order.

Device-side `density_sampling.hpp` owns local transforms and cached/uncached
density reads. `traversal.hpp` walks region and majorant intervals and sums
overlapping coefficients without drawing random numbers. `delta_tracking.hpp`
samples collisions and updates path throughput; `ratio_tracking.hpp` estimates
shadow transmittance, including exact homogeneous attenuation. They retain
separate estimator loops and share only basic operations in `tracking_common.hpp`.
`phase.hpp` evaluates and samples HG phase mixtures. Integrators may continue
including `transport.hpp`, which collects these entry points.

Traversal transforms directions without normalization so distances stay in
world metres. Ray activity uses half-open intervals, while phase point queries
include both bounds. Density cache lifetimes, region accumulation order and
random draw order remain part of the transport contract. Every volume header
is compiled independently in test builds without upstream VDB include paths.

## Dependencies

`src/ext/openvdb` pins OpenVDB/NanoVDB **12.0.1** to
`f552aab85926ecd22abffdb0165815023c375447`. Initialize it with
`git submodule update --init src/ext/openvdb`. NanoVDB is header-only; Sowilo
links OpenVDB's CPU core and uses no OpenVDB tools, Python, AX or GPU runtime.
Dependency licenses are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).

An installed OpenVDB **12.0.1** is required by default. Supply its prefix with
`CMAKE_PREFIX_PATH`; dependencies include TBB, Imath, Blosc, zlib and, for a
delayed-loading OpenVDB build, Boost iostreams.

Alternatively set `SOWILO_BUILD_OPENVDB=ON` to build the pinned core, with those
dependencies installed. Tools, tests, Python, AX and plugins are disabled in
this mode. `SOWILO_ENABLE_OPENVDB=OFF` disables `.vdb` loading; homogeneous
media, the NanoVDB reader and the interpreter transport tests remain available.
No external `.nvdb` file loader is exposed.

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
`filename` is relative to the JSON file; `grid` defaults to `density`.

Volume transforms use the same affine matrix or TRS convention as mesh instances.
`meters_per_unit` applies to the world side of both transforms. A grid's VDB
index-to-world transform is composed inside the volume transform. Scaling a
volume changes its physical length and optical thickness, without changing the
coefficients. Homogeneous regions require local `min`/`max`. Grid bounds are
derived from the complete nonzero density support, including inactive values
and the one-voxel trilinear halo; grid regions reject explicit bounds.

Only affine, finite, nonnegative, zero-background **FloatGrid** inputs are
supported. Quantized grids, flames/emission, motion, mesh interior/exterior media
and unbounded non-vacuum `environment_medium` are deferred. A pure volume scene
can omit geometry, instances and surfaces; no triangle acceleration structure
is created, and the application does not require hardware ray tracing for them.
Empty and vacuum regions produce no transport resources.

## Sampling and validation

The reader follows NanoVDB root tiles, upper/lower internal tiles and FP32 leaf
values. Three cached node addresses accelerate adjacent lookups. Eight software
reads use `floor`, including negative coordinates. The CPU uses official NanoVDB
iterators on the in-process conversion, checking
all stored densities and FP32 coordinate capacity before upload; it does not
re-parse or validate serialized topology. The device layout is checked against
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
the render through numerical status, even without `--validate-numerics`.

RGB weighted delta tracking uses a common extinction majorant and separate
scattering/null weights. Shadow connections use an independent ratio-tracking
stream; homogeneous intervals use exact exponential transmittance. Overlapping
regions sum extinction and scattering. Their RGB phase functions are weighted
by scattering coefficients; direction sampling evaluates the full scalar
mixture PDF for MIS. Phase connections have no surface cosine. Shadow rays are
converted from their original parameterization to world metres, including area
light segments whose direction is not normalized.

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
constant-grid interpolation support, additive overlap, camera placement and
scale, pure-volume rendering, surface clipping, multiple-scattering energy,
majorant failure propagation and batch/Film consistency. `volume_cli_tests.py`
checks real VDB smoke through Film export, AOVs and preview, including exact
preview/headless image equality. Run the native Vulkan/Metal variants and the
complete existing regression suite as described in [validation.md](validation.md).
