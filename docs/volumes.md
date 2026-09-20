# Volume data pipeline

This stage provides CPU `.vdb` import, validated FP32 NanoVDB storage, a cached
Runes device reader and independent conservative density majorants. Scene and
integrator support are introduced by subsequent stages.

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
this mode. `SOWILO_ENABLE_OPENVDB=OFF` disables `.vdb` loading; the NanoVDB
reader and its interpreter tests remain available.
No external `.nvdb` file loader is exposed.

Windows libraries must match the configuration and CRT. The upstream FindOpenVDB
module accepts `OpenVDB_openvdb_LIBRARY` to select the appropriate import library.
For a vcpkg installation, Debug libraries live under `debug/lib`, and DLLs under
`debug/bin`; Release uses `lib` and `bin`. Put the corresponding DLL directory on
`PATH`. `Tbb_tbb_LIBRARY_DEBUG` and `Tbb_tbb_LIBRARY_RELEASE` can select TBB's two
variants when using the upstream module without the vcpkg toolchain.

## Validation

`sowilo_volume_data_tests` compares the device reader to native NanoVDB on the
Interpreter, Vulkan and Metal. It covers negative coordinates, constant tiles,
inactive values, cache replacement, interpolation and invalid serialized resources.
