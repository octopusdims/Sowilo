# Sampling and film

The sampler uses the 32-bit PCG RXS-M-XS variant discussed in
[Hash Functions for GPU Rendering](https://jcgt.org/published/0009/03/02/).
The LCG state advances modulo 2^32 with multiplier 747796405 and increment
2891336453; the output permutation uses multiplier 277803737. The fixed vectors
in `tests/sampling_tests.cpp` freeze this choice. Seed, linear pixel index and
global sample index are mixed in order. Each sample consumes two camera draws
and eight draws per bounce: light selection, light index, light U, light V,
BSDF component, BSDF U, BSDF V, and Russian roulette. All eight are drawn before
material or visibility branches. Light-index sampling has its own dimension so
the light-selection variate does not lose precision when indexing large maps.
The top 24 output bits produce exactly representable FP32 values in `[0,1)`.
The light-selection draw also retains its full uint32 value. Discrete source
selection uses multiply-high with rejection and a local PCG retry stream, so
float rounding does not distort large non-power-of-two source sets. Retries
leave the main path dimensions unchanged. The stream is deterministic
pseudorandomness; it is not an independent-entropy guarantee.

Film stores FP32 sums in top-to-bottom row order. A pixel's samples are added
in increasing global sample order; dividing by the completed sample count occurs
only when reading the average. EXR saves that linear average using lossless ZIP
and FLOAT channels, preserving finite HDR and negative values. PNG and preview
share exposure in stops, a nonnegative display clamp, Reinhard tone mapping and
the sRGB transfer function. Invalid sums are errors, including NaN and infinity.

Dependencies are nlohmann/json 3.12.0, TinyEXR at
`1b106618644dbf8a0935c2348ba51a2d863dd7c2`, and stb at
`31c1ad37456438565541f4919958214b6e762fb4`. Image codec implementations are private
targets; the renderer does not depend on their APIs. Installed codec libraries
and headers may be supplied instead of fetching these revisions.
