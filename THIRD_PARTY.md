# Third-party dependencies and assets

This file lists the external libraries, data tables, and assets used by Sowilo. Sowilo itself is licensed under the [MIT License](LICENSE); third-party components keep their own terms.

## Submodules

- **Runes** (`src/runes`) — MIT License (see `src/runes/LICENSE` and `src/runes/third_party/licenses/` for Vulkan/SPIRV/GLFW notices).
- **OpenVDB / NanoVDB 12.0.1** (`src/ext/openvdb`, commit `f552aab85926ecd22abffdb0165815023c375447`) — [Apache-2.0](licenses/Apache-2.0.txt), Copyright Contributors to the OpenVDB Project.

## Downloaded / optional C++ dependencies

Pinned revisions and SHA-256 checksums live in `cmake/BootstrapDependencies.cmake` and `CMakeLists.txt`:

| Dependency | Version / commit | License | Notes |
| --- | --- | --- | --- |
| [nlohmann/json](https://github.com/nlohmann/json) | 3.12.0 | MIT | JSON scene & record I/O |
| [TinyEXR](https://github.com/syoyo/tinyexr) | `1b106618644dbf8a0935c2348ba51a2d863dd7c2` | BSD-3-Clause | Linear EXR I/O (includes bundled `miniz`) |
| [stb](https://github.com/nothings/stb) | `31c1ad37456438565541f4919958214b6e762fb4` | MIT / Public Domain | PNG I/O |
| [zlib](https://github.com/madler/zlib) | 1.3.1 | zlib | OpenVDB & compressed NanoVDB |
| [oneTBB](https://github.com/oneapi-src/oneTBB) | 2022.0.0 | Apache-2.0 | OpenVDB CPU build |
| [c-blosc](https://github.com/Blosc/c-blosc) | 1.21.6 | BSD-3-Clause | OpenVDB compression (bundles LZ4 1.9.4 BSD-2-Clause, zlib 1.3.1, Zstandard 1.5.6 BSD/GPL dual) |

## Bundled color, sampling, and scene assets

- **CIE 1931 2-degree color-matching functions** (`src/core/spectrum.hpp`) — International Commission on Illumination (CIE), 2019 ([DOI 10.25039/CIE.DS.xvudnb9b](https://doi.org/10.25039/CIE.DS.xvudnb9b)), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Subsampled every 5 nm over 360–830 nm.
- **PBRT-v4 RGB2Spec optimizer** (`tools/third_party/rgb2spec_opt.cpp`, SHA-256 `f157cf4ee6ceabd43122776199a751f07ad45dba16abafc05abb0cf97a3569ec`) — Matt Pharr, Wenzel Jakob, and Greg Humphreys, [Apache-2.0](licenses/Apache-2.0.txt). Generates `src/core/rgb2spec_data.inl` via `tools/generate_rgb2spec.py`.
- **Joe–Kuo Sobol direction numbers** (`src/sampler/sequence/sobol_directions.hpp`) — MIT License, extracted from Tungsten / Leonhard Gruenschloss's Sobol matrices (notice kept inline).
- **Hero render** (`assets/product/sowilo-hero.png`) — cloud density derived from © 2017 Disney Enterprises, Inc. cloud data ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)); letterforms based on Manrope (SIL OFL 1.1).
- **Shaderball fixture** (`scenes/shaderball/`) — CC0 geometry paired with an environment map under separate attribution and non-commercial terms; see [scenes/shaderball/LICENSE.txt](scenes/shaderball/LICENSE.txt) and [scenes/shaderball/README.md](scenes/shaderball/README.md).
