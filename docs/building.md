# Building Sowilo

[README](../README.md) · [Testing & limits](testing.md)

## Prerequisites

- **Common:** Git, CMake 3.25+, Python 3 (plus `numpy` for tests), and a C++23 compiler accepting `$` identifiers (Runes' DollarSyntax; not needed for `SOWILO_CPU_DESCRIPTIONS_ONLY=ON`).
- **Submodules:** initialize once with `git submodule update --init --recursive` (pins `src/runes` and `src/ext/openvdb` 12.0.1).
- **Windows:** Visual Studio 2022+ with Desktop C++ tools and a Windows SDK.
- **Linux:** Ninja, GCC 14 (or C++23 Clang), and X11/Wayland dev packages:
  ```sh
  sudo apt-get install ninja-build g++-14 libx11-dev libxrandr-dev libxinerama-dev \
    libxcursor-dev libxi-dev libwayland-dev libxkbcommon-dev wayland-protocols
  ```
- **macOS:** macOS 26+ and Xcode 26+ for floating-point `std::from_chars` and `std::jthread`. All macOS presets require Ninja.

## Presets

Each preset builds into `build/<preset>`:

| Preset | What it builds |
| --- | --- |
| `windows` / `linux` / `macos` | Full renderer (Vulkan on Win/Linux, Metal on macOS) + preview + OpenVDB + tests |
| `*-headless` | Same without native preview window support (`SOWILO_BUILD_PREVIEW=OFF`) |
| `*-descriptions` | Runtime-free CPU descriptions subset (`SOWILO_CPU_DESCRIPTIONS_ONLY=ON`, configure/build only) |

```sh
cmake --preset windows
cmake --build --preset windows
ctest --preset windows
```

`ctest --preset` runs the `host` test suite (no GPU or desktop session required). For Visual Studio multi-config builds, pass `--config Release` (or `Debug`) to `cmake --build` and `-C Release` to `ctest`.

## CMake options

| Option | Default | Effect |
| --- | --- | --- |
| `SOWILO_ENABLE_VULKAN` | `ON` (Win/Linux), `OFF` (macOS) | Vulkan 1.3 ray-query backend |
| `SOWILO_ENABLE_METAL` | `ON` (macOS), `OFF` elsewhere | Metal ray-query backend |
| `SOWILO_ENABLE_CPU` | `OFF` | Optional LLVM 22 + Embree 4.4 CPU backend |
| `SOWILO_BUILD_PREVIEW` | `ON` | Native progressive preview window (`Runes::GUI`) |
| `SOWILO_ENABLE_OPENVDB` | `ON` | Enable `.vdb` file import (disabling keeps NanoVDB `.nvdb` and homogeneous media; `.nvdb` ZIP decompression still needs zlib) |
| `SOWILO_BUILD_OPENVDB` | `ON` | Compile OpenVDB 12.0.1 CPU core from `src/ext/openvdb` (set `OFF` to use an installed 12.0.1 package via `CMAKE_PREFIX_PATH`) |
| `SOWILO_FETCH_DEPENDENCIES` | `ON` | Download missing pinned archives (zlib, oneTBB, c-blosc, nlohmann/json, TinyEXR, stb, Runes deps) |
| `SOWILO_ENABLE_NUMERICAL_CHECKS` | `ON` in Debug, `OFF` in Release | Compile per-pixel NaN/Inf and volume-majorant checks into shaders (`numerics.enabled` in render JSON) |
| `SOWILO_CPU_DESCRIPTIONS_ONLY` | `OFF` | Build only CPU scene/texture/geometry/film descriptions with no Runes runtime, JSON, codec, or VDB deps |
| `SOWILO_BUILD_TESTS` | `ON` | Register CTest suite |
| `SOWILO_TEST_EXTENDED` | `OFF` | Add the exhaustive (multi-hour) volume and render matrix to CTest |
| `SOWILO_BUILD_BENCHMARKS` | `OFF` | Build `sowilo_batch_benchmark` |

## Dependencies, OpenVDB, and offline builds

By default, missing dependencies download from pinned, SHA-256-verified archives in `cmake/BootstrapDependencies.cmake`, and OpenVDB builds from `src/ext/openvdb` with TBB, Blosc (LZ4/zlib/Zstd), and ZIP support (delayed loading, OpenEXR/Imath, tools, and tests disabled). On Windows, runtime DLLs are copied next to each executable automatically (`SOWILO_RUNTIME_DLL_DIRS` can add custom DLL search paths).

After one online configure, reuse the populated build directory offline:

```sh
cmake -S . -B build/linux -DSOWILO_FETCH_DEPENDENCIES=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build/linux --parallel 4
```

For a fresh offline directory, provide installed packages on `CMAKE_PREFIX_PATH` or set `FETCHCONTENT_SOURCE_DIR_<UPPERCASE_NAME>` for each archive.

Windows builds default to the dynamic MSVC CRT (`/MD` Release, `/MDd` Debug) propagated to all fetched dependencies. Keep separate build directories when switching compilers, generators, or CRT settings.

## LLVM + Embree CPU backend

`SOWILO_ENABLE_CPU=ON` enables Runes' LLVM 22 JIT backend paired with **Embree 4.4+** (Windows and Linux x86-64). The CPU backend shares the exact same integrator, materials, curves, volumes, AOVs, and software preview as the GPU backends.

Prerequisites (not downloaded by `SOWILO_FETCH_DEPENDENCIES`):
- **LLVM 22.x:** pass `-DLLVM_DIR=/path/to/llvm/lib/cmake/llvm`.
- **Embree 4.4+:** pass `-DCMAKE_PREFIX_PATH=/path/to/embree`, built with triangles, curves, instances, and ray masks enabled and backface culling disabled.
- **Windows CRT matching:** official LLVM 22.1.8 Windows archives use the static release CRT (`/MT`). Match it across Sowilo, Embree, and OpenVDB with `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` and `-DSOWILO_BUILD_OPENVDB=ON` (and see [Runes LLVM CPU dependencies](../src/runes/docs/build.md#llvm-cpu-dependencies)).

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release \
  -DSOWILO_ENABLE_CPU=ON -DSOWILO_ENABLE_VULKAN=OFF -DSOWILO_ENABLE_METAL=OFF \
  -DLLVM_DIR=/path/to/llvm-22/lib/cmake/llvm \
  -DCMAKE_PREFIX_PATH=/path/to/embree
cmake --build build/cpu --config Release --parallel 4
```

Runtime behavior:
- Use `--backend cpu` to select CPU explicitly. With `SOWILO_ENABLE_CPU=ON`, CPU is the last candidate in [automatic backend selection](rendering.md#backend-selection). Control thread count with `--cpu-threads N` (`0` = hardware concurrency).
- Barrier-free kernels without private arrays auto-vectorize to the host ISA width (**16** AVX-512, **8** AVX2, **4** SSE2/NEON) and issue matching Embree packet queries (`rtcIntersect4/8/16`). Kernels with private arrays (such as volumes or layered walks) stay scalar. Both `cpu_selected_vector_width` and `cpu_effective_vector_width` are recorded in render JSON.
- Sowilo compiles fresh per process (does not enable Runes' disk object cache) with `fast_math = false`.
- `--preview` renders through the same `Display` kernel and presents RGBA8 frames via `Runes::GUI` (GDI on Windows, X11/Wayland `wl_shm` on Linux).

## Runtime-free CPU descriptions

To build and test the CPU-only data/geometry/texture/film subset without linking Runes, JSON, image codecs, or OpenVDB:

```sh
cmake --preset windows-descriptions
cmake --build --preset windows-descriptions
cmake -S tests/cpu_consumer -B build/cpu-consumer
cmake --build build/cpu-consumer --config Release
ctest --test-dir build/cpu-consumer -C Release --output-on-failure
```
