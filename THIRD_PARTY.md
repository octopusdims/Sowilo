# Third-party dependencies and data

OpenVDB/NanoVDB 12.0.1 is included as the `src/ext/openvdb` submodule at
`f552aab85926ecd22abffdb0165815023c375447`, from the
[OpenVDB project](https://github.com/AcademySoftwareFoundation/openvdb).
Copyright Contributors to the OpenVDB Project. Its Apache License 2.0 and
upstream copyright records are retained in the submodule.

The license text is [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

`src/film/spectrum.hpp` uses the [CIE 1931 2-degree colour-matching functions](https://doi.org/10.25039/CIE.DS.xvudnb9b),
published by the International Commission on Illumination (CIE), 2019, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Sowilo selects the 360–830 nm samples at 5 nm intervals directly from the
official 1 nm CSV and arranges them as XYZ triples.
