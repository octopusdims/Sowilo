# Sowilo

Sowilo is a path tracer with RGB transport and opt-in spectral transport for surfaces and homogeneous media. It combines a portable mega-kernel integrator with hardware ray queries through [Runes](https://github.com/octopusdims/Runes), a C++-embedded DSL for CPU and GPU computing.

[Building](#building) · [Usage](#usage) · [Scenes](#scenes) · [Documentation](#documentation) · [Contributing](CONTRIBUTING.md)

![Sowilo cloud lettering rendered with Sowilo](assets/product/sowilo-hero.png)

*Cloud lettering · 1920 × 1080 · 128 samples per pixel · Vulkan. Derived from © 2017 Disney Enterprises, Inc. cloud data, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); letterforms based on Manrope (SIL OFL 1.1).*

## Features

- **Backends:** Vulkan ray queries on Windows and Linux, Metal ray queries on macOS, and an optional LLVM/Embree CPU backend.
- **Transport:** path tracing with next-event estimation, multiple importance sampling and Russian roulette; surface and volume scattering.
- **Scenes:** triangle meshes and instances, perspective, orthographic and panorama cameras, translation motion blur, and JSON scene descriptions.
- **Materials and light:** diffuse, plastic, conductor, dielectric, coated and mixed materials; texture graphs; analytic and mesh lights; HDR environments.
- **Media:** homogeneous media and OpenVDB/NanoVDB grids, with absorption, scattering and emission.
- **Output:** progressive native preview, headless rendering, PNG, PPM, PFM and EXR images, diagnostic AOVs and JSON render records.

See [validation and current limits](docs/validation.md) for supported behavior and test coverage.

## Building

### Requirements

- Git, CMake 3.25+, Python 3 and a C++23 compiler. The test suite also needs NumPy.
- Windows: Visual Studio 2022 or newer with C++ tools and a Windows SDK.
- Linux: Ninja and the development packages listed in the [build guide](docs/build.md).
- macOS: macOS 26+, Xcode 26+ and command-line tools.
- For GPU rendering, a device supporting Vulkan ray queries or Metal ray tracing. The optional CPU backend has additional LLVM requirements.

Sowilo uses pinned Runes and OpenVDB submodules. The current CI obtains Runes with a private deploy key, so access to its repository and pinned revision may be necessary. Configuration can download missing dependencies.

### Configure and build

Clone the repository and its submodules:

```sh
git clone --recursive https://github.com/octopusdims/Sowilo.git
cd Sowilo
```

Choose the preset for your platform: `windows`, `linux` or `macos`. For example, on Linux:

```sh
cmake --preset linux
cmake --build --preset linux
ctest --preset linux
```

The test preset runs host tests. GPU and window tests require a compatible device or desktop session and can be selected separately. For platform packages, headless and offline builds, CPU setup and test labels, see the [build guide](docs/build.md) and [additional configurations](docs/build-options.md).

## Usage

Run from the repository root. On Linux, for example:

```sh
./build/linux/sowilo --device-info --backend vulkan
./build/linux/sowilo scenes/cornell_box/scene.json --size 640 640 --spp 256 --depth 8 --film png --path out/cornell
```

The image and a JSON render record are written to `out/cornell/`. On Windows, the Visual Studio preset places the executable at `build/windows/Release/sowilo.exe`; on macOS the Ninja preset uses `build/macos/sowilo`.

| Backend | Selection | Availability |
| --- | --- | --- |
| Vulkan | `--backend vulkan` | Windows and Linux; enabled by default |
| Metal | `--backend metal` | macOS; enabled by default |
| LLVM/Embree CPU | `--backend cpu` | Optional build on Windows/Linux x86-64 |

Omit `--backend` for automatic selection among compiled backends. Add `--preview` for a native progressive window, or use `--validate scenes/cornell_box/scene.json` to check a scene without creating a device. Run `sowilo --help` or `--help-all` on the built executable for the option list. See the [rendering guide](docs/rendering.md) for output paths, formats, sampling and diagnostics.

## Scenes

Sowilo reads JSON scenes with `format: "sowilo.scene"`. Asset paths are relative to the scene file. The repository includes:

- [Cornell box](scenes/cornell_box/scene.json) — a hand-authored regression fixture with diffuse surfaces and an area light. The image above was rendered from this scene with the command below, using the standard display transform and default exposure:

  ```sh
  sowilo scenes/cornell_box/scene.json --backend vulkan --size 640 640 --spp 4096 --depth 8 --film png --path out/cornell
  ```

- [Shaderball](scenes/shaderball/README.md) — a material test scene. Its geometry and environment map have separate terms; the environment map has non-commercial restrictions.
- [Feature scene](scenes/features/scene.json) — a test fixture for analytic lights, anisotropic materials, thin glass, mixtures and motion.
- [Volume scenes](scenes/volumes/) — examples for homogeneous and spatial media.

Additional scene packs are in the private [Sowilo-scene repository](https://github.com/octopusdims/Sowilo-scene) and require access and Git LFS. For the scene format and supported properties, see the [scene guide](docs/scenes.md) and [volume guide](docs/volumes.md).

## Documentation

- [Build workflow](docs/build.md) and [additional configurations](docs/build-options.md)
- [Rendering and CLI reference](docs/rendering.md)
- [Scene format](docs/scenes.md), [volumes](docs/volumes.md) and [CPU backend](docs/cpu-backend.md)
- [Validation and measurement](docs/validation.md)
- [Architecture](docs/architecture.md), [surface records](docs/surface-records.md) and [sampling and film](docs/sampling-and-film.md)
- [Contributing](CONTRIBUTING.md) and [third-party notices](THIRD_PARTY.md)

## License

A license for Sowilo itself has not yet been specified in this repository. Third-party code and assets retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md).
