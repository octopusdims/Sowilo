# Sowilo

Sowilo is a personal toy renderer for surfaces and volumes. It supports RGB and spectral path tracing with optional manifold next event estimation (MNEE), plus stochastic progressive photon mapping (SPPM) for surface caustics. Both integrators run on [Runes](https://github.com/octopusdims/Runes) (a companion toy C++23 compute DSL) with hardware ray queries on Vulkan and Metal plus an optional LLVM/Embree CPU backend. Built for learning and experimenting with rendering algorithms, so APIs and scene formats may change freely.

[Build](#build) · [Usage](#usage) · [Scenes](#scenes) · [Docs](#documentation) · [Contributing](CONTRIBUTING.md)

![Sowilo cloud lettering rendered with Sowilo](assets/product/sowilo-hero.png)

*Cloud lettering · 1920 × 1080 · 128 spp · Vulkan. Cloud data derived from © 2017 Disney Enterprises, Inc. ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)); letterforms based on Manrope (SIL OFL 1.1).*

## What's in it

- **Backends:** Vulkan 1.3 ray queries (Windows/Linux), Metal ray queries (macOS), and an optional LLVM 22 + Embree 4.4 CPU backend (Windows/Linux x86-64).
- **Transport:** unidirectional path tracing with NEE, MIS, Russian roulette, RGB and single-wavelength spectral modes (360–830 nm), plus unbiased layered material walks and heterogeneous volume tracking.
- **Geometry:** OBJ/PLY triangle meshes, generated quads/boxes, cubic B-spline curves (round tubes and oriented ribbons), instancing, point-instance batches, and continuous translation motion blur.
- **Cameras & film:** perspective (with thin-lens DOF), orthographic, and panorama cameras, near/far clipping, Box/Tent/Gaussian/Mitchell reconstruction filters, CIE sensor response, compensated TwoSum FP32 accumulation, and blue-noise dithered display.
- **Materials & lighting:** matte, plastic, conductor, dielectric, thin dielectric, diffuse transmission, dielectric + diffuse transmission, RGB principled, coated diffuse/conductor, general `layered` stacks, stochastic `mix`, typed UV texture graphs, normal/bump/alpha maps, analytic and mesh lights, light linking, and separate lighting/camera HDR environments.
- **Volumes:** homogeneous and OpenVDB/NanoVDB grids with spatial fields, single/dual HG and Rayleigh phase functions, mesh medium boundaries, thermal blackbody and grid emission, and RRT/RT/DT transmittance.
- **Output:** progressive native preview window, headless rendering, PNG/PPM/PFM/EXR images, diagnostic AOVs (`shadow`, `ng`, `ns`, `ns-raw`), and `sowilo.render` JSON records.

## Build

Requires Git, CMake 3.25+, Python 3 (plus NumPy for tests), and a C++23 compiler:
- **Windows:** Visual Studio 2022+ with C++ tools and Windows SDK.
- **Linux:** Ninja, GCC 14 (or C++23 Clang), and the X11/Wayland dev packages in [Building Sowilo](docs/building.md).
- **macOS:** macOS 26+, Xcode 26+, and Ninja for the CMake presets.

Clone with submodules and build using your platform preset (`windows`, `linux`, or `macos`):

```sh
git clone --recurse-submodules https://github.com/octopusdims/Sowilo.git
cd Sowilo
cmake --preset linux
cmake --build --preset linux
ctest --preset linux
```

Missing dependencies (zlib, oneTBB, c-blosc, nlohmann/json, TinyEXR, stb, and Runes' Vulkan/GLFW packages) download from pinned SHA-256 archives automatically. `ctest --preset` runs host-only tests; see [Building Sowilo](docs/building.md) for headless/offline builds, LLVM/Embree CPU setup, and GPU/window test labels.

## Usage

Run from the repository root (`build/linux/sowilo`, `build/macos/sowilo`, or `build/windows/Release/sowilo.exe`):

```sh
./build/linux/sowilo --device-info
./build/linux/sowilo scenes/cornell_box/scene.json --size 640 640 --spp 256 --depth 8 --film png --path out/cornell
```

By default, Sowilo tries the backends included in your build in `metal` → `vulkan` → `cpu` order. It moves on only if a backend is unavailable or unsupported, or if its device lacks ray tracing. Other device creation errors stop the render.

Sowilo writes the beauty image and a `sowilo.render` JSON record under `out/<name>/`. If you press Ctrl+C or close the preview window, it saves completed samples.

- Pass `--backend vulkan|metal|cpu` to use only that backend, with no fallback.
- Pass `--preview` to watch progressive rendering in a native window.
- Pass `--validate scene.json` to check scene syntax and references without touching a GPU.
- Run `sowilo --help-all` or see [Rendering & CLI](docs/rendering.md) for the complete flag list.

## Scenes

Sowilo reads JSON scenes (`"format": "sowilo.scene"`) with asset paths relative to the scene file. Included fixtures:

- [Cornell box](scenes/cornell_box/scene.json) — diffuse box with an area light:
  ```sh
  sowilo scenes/cornell_box/scene.json --size 640 640 --spp 1024 --depth 8 --film png --path out/cornell
  ```
- [Shaderball](scenes/shaderball/README.md) — coated-plastic material fixture (note separate non-commercial terms on its HDR environment map).
- [Feature scene](scenes/features/scene.json) — analytic lights, anisotropic materials, thin glass, mixtures, and translation motion blur.
- [Volume scenes](scenes/volumes/) — homogeneous media, Rayleigh scattering, and OpenVDB smoke/attribute examples (generate procedural `.vdb` inputs with `sowilo_volume_fixture`).

Extra scene packs live in the separate [Sowilo-scene repository](https://github.com/octopusdims/Sowilo-scene) (requires access and Git LFS).

## Documentation

**User guides**
- [Building Sowilo](docs/building.md) — prerequisites, presets, CMake options, offline builds, LLVM/Embree CPU backend, OpenVDB
- [Rendering & CLI](docs/rendering.md) — every CLI flag, output naming, tone mapping, AOVs, preview, and `sowilo.render` records
- [Progressive photon mapping](docs/sppm.md) — surface caustics, iteration settings and reproducible comparisons
- [Scene format](docs/scenes.md) — complete `sowilo.scene` JSON schema (cameras, meshes, curves, materials, textures, lights, spectral inputs)
- [Manifold next event estimation](docs/manifold.md) — opt-in smooth caustics, a white-light prism and energy checks
- [Volume rendering](docs/volumes.md) — media, VDB/NanoVDB grids, spatial fields, mesh boundaries, emission, and transmittance

**Internals & testing**
- [Architecture](docs/architecture.md) — Sowilo/Runes 0.3 boundary, module layers, writing device code, program caching, and path state
- [Transport & film](docs/transport-and-film.md) — PCG/Sobol sampling, HDR environment alias tables, ray-origin offsets, layered walks, TwoSum film, and display dithering
- [Volume internals](docs/volume-internals.md) — compact `VolumeTables`, physical/emitter BVHs, query cursors, and NanoVDB caches
- [Testing & limits](docs/testing.md) — test labels, Vulkan/Metal validation layers, numerical checks, parity/benchmark tools, and current limits

Also see [Contributing](CONTRIBUTING.md) and [Third-party notices](THIRD_PARTY.md).

## License

Sowilo is licensed under the [MIT License](LICENSE). Third-party code and assets keep their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
