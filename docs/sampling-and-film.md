# Sampling and film

## Ownership and interfaces

`sampling/` contains reusable PCG, PDF/MIS and warp
utilities. `sampler/` implements Independent and Sobol sample generators behind
`next_raw()`, `next_1d()` and `next_2d()`. `prepare_sampler()` owns algorithm
resource uploads. The path integrator's camera/bounce dimension arrangement
lives separately in `integrator/path_samples.hpp`.

`light/light_set.*` assigns light IDs once, including the mapping from scene
triangles to lights and from light IDs to their type-specific data. Selection
strategies consume this set; they never regenerate its IDs. `light/sampler/`
implements Uniform, Power and BVH selection behind matching sample/PMF queries.
Uniform owns no distribution buffers. Power owns a scalar probability tree and
a direct PMF lookup table. Only BVH owns spatial bounds and leaf-to-parent links.

`light/light_sampling.hpp` dispatches light types and combines the selection PMF
with the conditional solid-angle PDF, including the reverse query used when a
BSDF ray reaches an emitter. Integrators retain visibility, BSDF evaluation and
MIS weighting. `renderer/resources.*` prepares light data, selection resources,
sample generators, camera and materials before the integrator records its kernel.

## Sampling contracts

The default independent sampler uses the 32-bit PCG RXS-M-XS variant discussed in
[Hash Functions for GPU Rendering](https://jcgt.org/published/0009/03/02/).
The LCG state advances modulo 2^32 with multiplier 747796405 and increment
2891336453; the output permutation uses multiplier 277803737. The fixed vectors
in `tests/sampling_tests.cpp` freeze this choice. Seed, linear pixel index and
global sample index are mixed in order; the upper 32 seed bits additionally mix
the initial state. `--seed` accepts the full unsigned 64-bit range.
Each sample consumes two camera draws
and eight draws per bounce: light selection, light index, light U, light V,
BSDF component, BSDF U, BSDF V, and Russian roulette. All eight are drawn before
material or visibility branches. Light-index sampling has its own dimension so
the light-selection variate does not lose precision when indexing large maps.
The top 24 output bits produce exactly representable FP32 values in `[0,1)`.
The light-selection draw also retains its full uint32 value. Discrete source
selection in uniform mode uses multiply-high with rejection and a local PCG retry stream, so
float rounding does not distort large non-power-of-two source sets. Retries
leave the main path dimensions unchanged. The stream is deterministic
pseudorandomness; it is not an independent-entropy guarantee.

Sobol mode uses 32 dimensions of direction numbers, a per-pixel/dimension/seed
digital XOR scramble, and a hashed fallback for dimensions 32 and higher.
Power and BVH light selection traverse a binary distribution. Power stores the
PMF computed from its rounded branch probabilities; BVH reconstructs those
probabilities at the reference point for MIS. The spatial strategy weights node
power by inverse squared distance to its bounds and uses an outer power split
for the environment. Geometric intersections use the native acceleration structure.

## Film and outputs

Film stores FP32 sums in top-to-bottom row order. A pixel's samples are added
in increasing global sample order; dividing by the completed sample count occurs
only when reading the average. EXR saves that linear average using lossless ZIP
and FLOAT channels, preserving finite HDR and negative values. PFM also stores
linear floats, with bottom-to-top scanlines and explicit endian sign. PPM, PNG and preview
share exposure in stops, a nonnegative display clamp, Reinhard tone mapping and
the sRGB transfer function. Invalid sums are errors, including NaN and infinity.
AOVs accumulate alongside primary samples without advancing the sampler. Their
encoded values bypass exposure and display transfer. The separate pixel-center
geometry AOV API remains a testing tool.

Dependencies are nlohmann/json 3.12.0, TinyEXR at
`1b106618644dbf8a0935c2348ba51a2d863dd7c2`, and stb at
`31c1ad37456438565541f4919958214b6e762fb4`. Image codec implementations are private
targets; the renderer does not depend on their APIs. Installed codec libraries
and headers may be supplied instead of fetching these revisions.
