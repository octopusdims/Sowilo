# Additional build configurations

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
NumPy. See [build workflow](build.md) for platform packages, presets,
offline builds, system dependencies and old-cache migration. The `host` suite
excludes GPU and window tests. Run `-L gpu` separately on supported hardware,
or `-L window` in a desktop session for preview tests, including CPU presentation.

CTest defaults to the everyday contracts. Set `-DSOWILO_TEST_EXTENDED=ON` at
configuration time to register the exhaustive volume statistics and native render
matrix. See [validation](validation.md#repeating-checks) for commands and scope.

## Runtime-free descriptions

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

## LLVM CPU backend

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
[CPU rendering](cpu-backend.md) for thread/cache controls and software preview.

## Metal backend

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

## Numerical diagnostics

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
The Cornell and Shaderball fixtures are included; see [scene contracts](scenes.md)
and the assets' source/license records. JSON parsing uses pinned nlohmann/json 3.12.0.
