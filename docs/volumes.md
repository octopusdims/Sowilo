# Volume rendering

Bounded homogeneous media support RGB absorption, HG scattering, multiple
scattering, volume shadows and overlapping regions. Real surface and volume
events share the path depth; null collisions and region boundaries do not.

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
`debug/bin`; Release uses `lib` and `bin`. Put the corresponding DLL directory on
`PATH`. `Tbb_tbb_LIBRARY_DEBUG` and `Tbb_tbb_LIBRARY_RELEASE` can select TBB's two
variants when using the upstream module without the vcpkg toolchain.

## Homogeneous regions

```json
{
  "media": [{"id":"fog", "type":"homogeneous", "sigma_a":[0.1,0.2,0.3],
             "sigma_s":[0.8,0.8,0.8], "g":0.2}],
  "volumes": [{"id":"fog-box", "medium":"fog", "min":[-1,-1,-1], "max":[1,1,1]}]
}
```

Coefficients are nonnegative linear RGB values in inverse world metres. They
are not scaled by region transforms or `meters_per_unit`. Regions use local
bounds and the same affine matrix or TRS conventions as mesh instances.
`g` defaults to zero, lies strictly between -1 and 1, and is positive for forward
scattering. `vacuum` remains supported; unbounded non-vacuum media are rejected.

Pure volume scenes may omit geometry, instances and surfaces. They build no
triangle acceleration structure. Homogeneous shadow intervals have analytic
transmission, while paths use RGB weighted delta tracking and directional MIS.
Overlapping regions add their coefficients and mix their phase functions by
scattering contribution. Scenes without effective media retain their sampler
sequence and Film behavior.

See [the homogeneous example](../scenes/volumes/homogeneous.json). Run
`ctest --test-dir build-release -R volume --output-on-failure` for the reader,
analytic transmission, weighted tracking, HG, overlap, furnace, scale, camera
placement, surface-shadow and batching checks on Interpreter and native backends.

CPU import and NanoVDB data APIs are available; grid scene regions are introduced
by the subsequent stage.
