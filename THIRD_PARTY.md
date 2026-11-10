# Third-party dependencies and data

OpenVDB/NanoVDB 12.0.1 is included as the `src/ext/openvdb` submodule at
`f552aab85926ecd22abffdb0165815023c375447`, from the
[OpenVDB project](https://github.com/AcademySoftwareFoundation/openvdb).
Copyright Contributors to the OpenVDB Project. Its Apache License 2.0 and
upstream copyright records are retained in the submodule.

The license text is [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

`src/core/spectrum.hpp` uses the [CIE 1931 2-degree colour-matching functions](https://doi.org/10.25039/CIE.DS.xvudnb9b),
published by the International Commission on Illumination (CIE), 2019, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Sowilo selects the 360–830 nm samples at 5 nm intervals directly from the
official 1 nm CSV and arranges them as XYZ triples.

`tools/third_party/rgb2spec_opt.cpp` is a modified copy of PBRT-v4's standalone
RGB2Spec optimizer, copyright Matt Pharr, Wenzel Jakob, and Greg Humphreys,
under [Apache 2.0](licenses/Apache-2.0.txt). The original source snapshot has
SHA-256 `f157cf4ee6ceabd43122776199a751f07ad45dba16abafc05abb0cf97a3569ec`.
Sowilo retains the optimizer's normalized wavelength coefficients and packs
its 64³ sRGB grid and D65 samples in `src/core/rgb2spec_data.inl`. See
`tools/generate_rgb2spec.py` for the offline regeneration procedure.

## Automatic bootstrap dependencies

The default source build additionally downloads zlib 1.3.1 (zlib license),
oneTBB 2022.0.0 (Apache-2.0), and c-blosc 1.21.6 (BSD-3-Clause).
Blosc bundles LZ4 1.9.4 (BSD-2-Clause), zlib 1.3.1 (zlib license), and
Zstandard 1.5.6 (BSD/GPL dual license). Original notices remain in each source
archive. See [build provenance](docs/build.md#source-provenance) for upstream
locations; archive SHA256 values are pinned in the bootstrap CMake file.

## Other bundled data and dependencies

- `src/sampler/sequence/sobol_directions.hpp` contains Joe–Kuo direction numbers
  extracted from Tungsten. Its MIT permission and copyright notice is retained
  in the file.
- The [Shaderball fixture](scenes/shaderball/README.md) includes CC0 geometry
  and a separate environment map with attribution and non-commercial terms.
  Its [original notices](scenes/shaderball/LICENSE.txt) describe the distinction.
- CMake can use installed packages or download pinned sources for
  [nlohmann/json](https://github.com/nlohmann/json) (MIT),
  [TinyEXR](https://github.com/syoyo/tinyexr) (BSD-3-Clause), and
  [stb](https://github.com/nothings/stb) (MIT or public domain). TinyEXR's
  bundled miniz is also compiled in the source build; consult the downloaded
  source for its notices. Runes and its dependencies retain their own notices.

This inventory does not grant a license for Sowilo itself. Consult the source
notices for the precise terms of every component in a distribution.
