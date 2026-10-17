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

## Automatic bootstrap dependencies

The default source build additionally downloads zlib 1.3.1 (zlib license),
oneTBB 2022.0.0 (Apache-2.0), and c-blosc 1.21.6 (BSD-3-Clause).
Blosc bundles LZ4 1.9.4 (BSD-2-Clause), zlib 1.3.1 (zlib license), and
Zstandard 1.5.6 (BSD/GPL dual license). Original notices remain in each source
archive. See [build provenance](docs/build.md#source-provenance) for upstream
locations; archive SHA256 values are pinned in the bootstrap CMake file.
