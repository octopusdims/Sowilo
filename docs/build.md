# Build workflow

## Platform setup and presets

Install CMake 3.25+, Git, Python 3 and a C++23 compiler. Tests require NumPy
(`python -m pip install numpy`). Python also generates SPIR-V sources.
Initialize submodules with `git submodule update --init --recursive`.
CMake never initializes submodules or installs system packages.

Windows needs Visual Studio 2022 or newer with Desktop development with C++
and a Windows SDK. macOS needs macOS 26+, Xcode 26+ and command-line tools. Unix presets need
Ninja. Linux CI uses GCC 14 with the following Ubuntu packages:

```sh
sudo apt-get install ninja-build g++-14 libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libwayland-dev libxkbcommon-dev wayland-protocols
```

Use `windows`, `linux` or `macos` in these commands:

```sh
cmake --preset windows
cmake --build --preset windows
ctest --preset windows
```

Each preset uses `build/<preset>`. Append `-headless` to omit preview while
retaining VDB, or `-descriptions` to build the runtime-free subset. Descriptions
presets only configure/build; validate through `tests/cpu_consumer` as shown in
[additional build configurations](build-options.md#runtime-free-descriptions).
Standard `cmake -S . -B build` also works. Repeat the build command for
incremental work. Visual Studio Debug uses `--config Debug` and CTest `-C Debug`.

Full renderer builds require a C++23 compiler that accepts `$` in identifiers.
Runes probes this extension during configuration. The `sowilo_shader` interface
propagates the DollarSyntax definitions to device code. The CPU description
build (`SOWILO_CPU_DESCRIPTIONS_ONLY=ON`) does not require the extension.

## Dependency policy

Fresh caches default `SOWILO_FETCH_DEPENDENCIES` and `SOWILO_BUILD_OPENVDB` to ON.
Missing libraries are downloaded at configure time and compiled at build time.
OpenVDB comes from its pinned submodule, with TBB, Blosc and ZIP support.
Delayed loading, OpenEXR/Imath integration, upstream tools and tests are disabled.
Bulk explicit template instantiation is disabled; importers instantiate the
templates they actually use instead of precompiling every upstream tool/type.
Blosc uses bundled LZ4, zlib and Zstandard. Compatible installed packages are
reused; explicitly select system OpenVDB 12.0.1 with
`SOWILO_BUILD_OPENVDB=OFF` and `CMAKE_PREFIX_PATH`.
`SOWILO_ENABLE_OPENVDB=OFF` removes VDB import but retains NanoVDB.

After a successful online configuration, the same populated source cache can
be reused offline:

```sh
cmake -S . -B build -DSOWILO_FETCH_DEPENDENCIES=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build --config Release --parallel 4
```

Fresh offline directories need installed packages or explicit
`FETCHCONTENT_SOURCE_DIR_<UPPERCASE_CONTENT_NAME>` paths. Missing dependencies
fail with repair instructions; requested features are never silently disabled.
Restore online operation with fetch ON and fully-disconnected OFF.

Existing caches retain their selected values. Migrate by explicitly setting
both Sowilo switches ON, or use a new build directory. Use separate directories
when changing compiler, architecture, generator or CRT. Windows defaults to
`/MD` (Release) and `/MDd` (Debug), propagated to source dependencies. Explicit
`CMAKE_MSVC_RUNTIME_LIBRARY` overrides remain supported; prebuilt libraries must
match. The opt-in LLVM CPU backend needs the CRT specified by its LLVM package
(the official Windows archive uses `/MT`); see the
[CPU build instructions](build-options.md#llvm-cpu-backend).
Runtime DLLs are copied beside executables and tested with a minimal PATH.

## Validation

The three-platform workflow builds full Release and runs `host` tests without
GPU/window access, repeats configuration offline, and builds descriptions.
The ordinary Release build keeps numerical checks at their `NDEBUG` default
(OFF). The separate headless Release build sets
`SOWILO_ENABLE_NUMERICAL_CHECKS=ON` and runs the same host/quick registry,
exercising enabled Film and transport diagnostics. This host selection does
not run Vulkan/Metal tests; native checks require a separate device run.
Windows also builds Debug and checks CLI startup, device policy, scene/image I/O
and compressed VDB loading. GPU tests require a supported native device; run
`ctest -L gpu` separately. Tests that create windows carry the `window` label
and require a desktop session, including CPU preview and CLI preview checks.
They are excluded from `host`; select them with `ctest -L window`.
Extended tests remain opt-in.
Host volume tests cover ZIP and Blosc VDB round trips. CI deliberately uses
cold dependency directories; a workflow definition is not a passing result.

## Source provenance

The bootstrap archives have fixed versions and SHA256 hashes in
`cmake/BootstrapDependencies.cmake`. License files remain in downloaded sources.
Existing Runes/JSON/image dependency revisions are retained.

| Library | Version | Upstream | License |
| --- | --- | --- | --- |
| zlib | 1.3.1 | https://github.com/madler/zlib | zlib |
| oneTBB | 2022.0.0 | https://github.com/oneapi-src/oneTBB | Apache-2.0 |
| c-blosc | 1.21.6 | https://github.com/Blosc/c-blosc | BSD-3-Clause |
| bundled LZ4 | 1.9.4 | c-blosc internal-complibs | BSD-2-Clause |
| bundled zlib | 1.3.1 | c-blosc internal-complibs | zlib |
| bundled Zstandard | 1.5.6 | c-blosc internal-complibs | BSD/GPL dual license |

macOS CI selects Xcode 26.3 on macOS 26 explicitly. Use Xcode 26 or newer:
older Apple standard libraries keep `std::jthread` behind experimental flags.
The workflow pins the compiler rather than relying on the runner image default.
See [Apple's C++ library release notes](https://developer.apple.com/documentation/xcode-release-notes/xcode-26-release-notes).

The renderer uses floating-point `std::from_chars`, whose Apple runtime requires
macOS 26. Configuration probes this before downloading dependencies. Runes on its
own is also validated on macOS 15 because it does not use that runtime function.
