# Sampling and film

## Ownership and interfaces

Flat `core/` headers contain the reusable PCG, PDF/MIS and warp
utilities. `sampler/` implements Independent and Sobol sample generators behind
`next_raw()`, `next_1d()` and `next_2d()`. `prepare_sampler()` owns algorithm
resource uploads. The path integrator's camera/bounce dimension arrangement
lives separately in `integrator/path_samples.hpp`.

`light/light_set.*` assigns light IDs once, including the mapping from scene
triangles to lights and from light IDs to their type-specific data. Selection
strategies consume this set; they never regenerate its IDs. `sampler/light/`
implements Uniform, Power and BVH selection behind matching sample/PMF queries.
Uniform owns no distribution buffers. Power owns a scalar probability tree and
a direct PMF lookup table. Only BVH owns spatial bounds and leaf-to-parent links.

`integrator/light_sampling.hpp` dispatches light types and combines the selection PMF
with the conditional solid-angle PDF, including the reverse query used when a
BSDF ray reaches an emitter. Integrators retain visibility, BSDF evaluation and
MIS weighting. `scene/resources.*` assembles physical light, material and volume resources.
`renderer/resources.*` adds selection resources, sample generators, film and camera
before the integrator records its kernel.

## Sampling contracts

The default independent sampler uses the 32-bit PCG RXS-M-XS variant discussed in
[Hash Functions for GPU Rendering](https://jcgt.org/published/0009/03/02/).
The LCG state advances modulo 2^32 with multiplier 747796405 and increment
2891336453; the output permutation uses multiplier 277803737. The fixed vectors
in `tests/sampling_tests.cpp` freeze this choice. Seed, linear pixel index and
global sample index are mixed in order; the upper 32 seed bits additionally mix
the initial state. `--seed` accepts the full unsigned 64-bit range.
Each sample consumes two pixel-jitter draws, followed by two lens draws only
when the camera has a positive lens radius. A concentric square-to-disk map
samples the aperture; radius zero retains the original sampling sequence.
Each bounce consumes eight draws: light selection, light index, light U, light V,
BSDF component, BSDF U, BSDF V, and Russian roulette. All eight are drawn before
material or visibility branches. Light-index sampling has its own dimension so
the light-selection variate does not lose precision when indexing large maps.
The top 24 output bits produce exactly representable FP32 values in `[0,1)`.
The light-selection draw also retains its full uint32 value. Discrete source
selection in uniform mode uses multiply-high with rejection and a local PCG retry stream, so
float rounding does not distort large non-power-of-two source sets. Retries
leave the main path dimensions unchanged. The stream is deterministic
pseudorandomness; it is not an independent-entropy guarantee.

Sobol mode uses 128 dimensions of direction numbers, a per-pixel/dimension/seed
digital XOR scramble, and a hashed fallback for dimensions 128 and higher.
The first 32 dimensions retain their original sequence. The additional Joe-Kuo
direction numbers are from Leonhard Gruenschloss's MIT-licensed Sobol matrices;
their source revision and license are retained in `sampler/sequence/sobol_directions.hpp`.
Collision tracking preserves the first Sobol distance draw directly; subsequent
null-collision retries use the local PCG stream without consuming path dimensions.
Path roulette starts after the third scattering event. Paths whose maximum
absolute RGB throughput, corrected for radiance-mode refraction, is at least
0.5 survive without a roulette decision. Lower-throughput paths retain a minimum
survival probability of 0.05 and divide surviving throughput by that probability.
Power and BVH light selection traverse a binary distribution. Power stores the
PMF computed from its rounded branch probabilities; BVH reconstructs those
probabilities at the reference point for MIS. The spatial strategy weights node
power by inverse squared distance to its bounds and uses an outer power split
for the environment. Geometric intersections use the native acceleration structure.

## Film and outputs

The optional scene `film` object controls the response of each completed path
sample, before compensated accumulation. `iso` multiplies linear RGB by `iso/100` for
a unit exposure duration. `max_component` limits the largest CIE XYZ component,
uniformly scaling that sample's RGB, then `white_balance` adapts the source
daylight white to D65 using Bradford adaptation. This ordering follows the
CIE 1931 sensor path; clipping the averaged image or clipping RGB components
instead produces different results. AOVs bypass this response.

White balance accepts zero (disabled) or daylight temperatures from 4000 to
25000 K. The source white uses integrals of the CIE S0/S1/S2 daylight basis
against the 1931 matching functions over 360–830 nm. In spectral mode, the
completed path's radiance and wavelength sampling weight are projected through
the CIE 1931 observer and converted to linear sRGB before Film accumulation.
ISO and white balance apply to that projected sample. `max_component` also acts
on each projected sample. It is nonlinear, so clipping single-wavelength
estimates can change the mean and hue. The default unbounded setting avoids this
clipping. Omitting `film` keeps the original raw RGB behavior in RGB mode
(ISO 100, no clamp, no white adaptation), without a round trip through XYZ.

Scene `film.resolution` supplies the default output size. `--size W H` overrides
it; scenes without either use 256×256. Camera `screen_window` controls framing
independently of that raster size. Render records retain both the effective
size and source Film settings. Display `--exposure` and `--tone` apply after
accumulation and do not alter EXR/PFM samples. Render records and logs include
`exposure_ev` and `tone_mapping` so the chosen display treatment is explicit.

Film stores a leading FP32 sum and an FP32 residual in top-to-bottom row order.
Each addition uses full TwoSum to retain its rounding error, then renormalizes
the sum and residual. This retains dim contributions after bright samples,
reduces drift at high sample counts, and handles signed reconstruction filters
without a magnitude-order assumption. Runes compilation uses strict arithmetic
(`fast_math=false`); native FP64 support is not required. This is compensated
FP32 arithmetic, not an exact accumulator, and it retains FP32's leading
exponent range. With numerical checks enabled, non-finite samples or overflow leave both prior components
intact and record a numerical failure.

A pixel's samples are added in increasing global sample order. Both components
persist across batches, including requested AOVs. Changing batch size never
rounds compensation away. The extra storage is one aligned Runes `float3`
(16 bytes) per pixel for beauty and each requested AOV; it contains three FP32
compensation channels.

Dividing by the completed sample count occurs only when reading the average.
CPU resolve adds both components in FP64 and divides by the exact integer SPP,
then rounds once to FP32. This also avoids rounding the denominator above
2^24 samples. `Film::sums()` exposes the leading component; `residuals()` and
`residual(index)` expose the compensation. Consumers should use `average()`
for resolved pixel values. EXR saves that linear average using lossless ZIP
and FLOAT channels, preserving finite HDR and negative values. PFM also stores
linear floats, with bottom-to-top scanlines and explicit endian sign. PPM, PNG and preview
share `ToneSettings`: exposure in stops and a selectable tone mapping.
`--tone standard` is the default, applying exposure and the sRGB transfer function
with negative values clamped to black and highlights clipped to the display range.
`--tone reinhard` restores the previous per-channel `x/(1+x)` mapping before sRGB.
Invalid sums are errors, including NaN and infinity.
AOVs accumulate alongside primary samples without advancing the sampler. Their
encoded values bypass exposure and display transfer. The separate pixel-center
geometry AOV API remains a testing tool.

`ToneMapper` in `film/tone_mapping.*` prepares the CPU tone settings once and accepts averaged
linear RGB independently of Film. Film accumulation and scene sensor response
remain separate from display processing. This follows [Blender/Cycles' separation
of scene-linear rendering from color management](https://github.com/blender/blender/blob/main/source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc); Standard is a direct sRGB
display path, without an AgX or OCIO integration. Future denoising or HDR effects
belong before this display transform, while raw linear output remains available.

Dependencies are nlohmann/json 3.12.0, TinyEXR at
`1b106618644dbf8a0935c2348ba51a2d863dd7c2`, and stb at
`31c1ad37456438565541f4919958214b6e762fb4`. Image codec implementations are private
targets; the renderer does not depend on their APIs. Installed codec libraries
and headers may be supplied instead of fetching these revisions.

## Device film and preview

`PathRenderer::film_view()` returns a read-only view of the two completed
beauty planes and their SPP. It retains the device buffers after the producer
is destroyed. The next batch **on those same buffers** invalidates existing
views before writing. Finish downloading or displaying the view before starting
that batch. Empty, stale and failed-batch views cannot be downloaded or
converted. `film()` downloads a CPU Film for file output.
`DeviceFilmView::upload()` creates an independent immutable device copy
of an existing CPU Film.

`Display` converts that view to a reusable RGBA32F texture. For exposure at or
below 100 EV, it resolves the pair using a compensated quotient and an exact
two-component representation of the uint32 SPP, then applies exposure and the selected Standard
or Reinhard mapping in bounded log space, then sRGB, blue-noise dithering and
8-bit quantization on the selected device.
Each dispatch takes both SPP components, the exposure and the tone mapping
choice by value. These changes reuse the same kernel. The accepted
preview error for either mapping is at most one 8-bit code value per channel
relative to the CPU helper.
Above 100 EV it uses the CPU
helper and transfers the image: native GPU subnormal flushing can otherwise
lose dark values that such large exposures make visible. The full existing
exposure domain is retained.

Preview and PNG/PPM beauty export use the same fixed 64x64 periodic
void-and-cluster rank tile. A centered threshold in (-0.5, 0.5) code values is
added after the sRGB transform and before rounding/clamping to 8 bits. RGB
shares one threshold to keep neutral pixels neutral. Coordinates are anchored
to the top-left Film pixel, independent of SPP and frame number, so repeated
previews do not flicker. Linear EXR/PFM, accumulation and diagnostic AOVs are
unchanged. Display uploads the 16 KiB tile once at construction. Regenerate the original
tile with `python tools/generate_blue_noise.py` (NumPy required); no generation
or new dependency is needed at runtime. `sowilo.blue_noise` checks the rank
distribution and suppression of low spatial frequencies.

For a reproducible smooth-gradient comparison, run
`sowilo_film_tests <output-directory>` to export the same Float32 Film as a
dithered PNG and linear EXR/PFM. Dithering only addresses the final output
quantization: stripes already present in a linear Film require a separate
transport, geometry, texture or numerical diagnosis.

Raw ranks and coordinate lookup live in `film/blue_noise.hpp`; output thresholds
and CPU quantization live in `film/dither.hpp`. The fixed 2D tile alone does not
define a rendering sampler's sample-index or dimension decorrelation.

`Preview` combines Runes Window, Display and Swapchain. Conversion and presentation
share one encoder and the sampling stream; presentation waits for their completion.
A missing drawable discards the unsubmitted display commands. Resizing changes the
window extent only. The display texture is overwritten on the next conversion;
consumers must finish using it first. Normal preview conversion downloads zero
image bytes and needs no separate settings upload. In checks-enabled builds, numerical failures
are recorded per pixel and read at explicit checkpoints or before saving, outside
sampling batches. A failed checkpoint rejects output with the pixel and reason.

`tests/display_tests.cpp` checks exponent sweeps, subnormals, sRGB/quantization
boundaries, extreme exposures, compensated sums, and SPP counts through
2^32-1 on Interpreter, Metal
and Vulkan. `sowilo_display_tests <backend> --measure` compares synchronous device
conversion with the previous download/CPU-convert/upload path at 48x32 and
1920x1080, excluding compilation and presentation. It reports five post-warmup
means, logical image transfer bytes, and GPU time when available. Run it alone
with validation disabled; it is a conversion measurement, not an end-to-end
render speedup or a driver-allocation measurement.

`tests/film_response_tests.cpp` additionally integrates 131071 device inputs
per pixel against an independently accumulated FP64 reference. It covers
repeated fractional values, a bright sample followed by dim paths, signed
cancellation and 40-bit input ranges; it checks both components for whole versus
split batches and verifies that invalid additions preserve prior state.
`tests/mega_path_tests.cpp` checks the production integrator's 8191-sample
constant-emission result, normal AOVs, batching, view download and CPU-to-device
round trips. Transport and CLI suites also cover preview and cancellation.
These describe available coverage; actual backend execution results belong
in the independent archive.

`submit_batch(count)` starts one batch without waiting. `poll_batch()` returns
no result until it has finished, then checks submission errors and publishes
completion exactly once. `wait_batch_for(timeout)` waits for completion or the
timeout, using the same completion path. While a batch is pending, the renderer
rejects further submissions and any attempt to read the active Film or AOVs.
Destruction drains outstanding work before releasing integrator resources.
`BatchStatistics::elapsed_ms` is the backend submission's
enqueue-to-completion time, independent of application polling delay.

## Replacing path outputs

Use [`PathRenderer::make_outputs`](../src/renderer/path_renderer.hpp) to
allocate a fresh set of beauty and AOV sums and residuals, numerical status
and volume counters as enabled by the renderer. The new dimensions can differ.
Once the renderer is idle, `rebind_outputs` replaces the complete set and
restarts sampling at index zero. The scene, camera and compiled program stay
in place.

```cpp
// renderer is a newly constructed sowilo::PathRenderer.
(void)renderer.render_batch(4);
auto view = renderer.film_view();
auto previous = renderer.rebind_outputs(renderer.make_outputs(1280, 720));
// The renderer now has 0 spp. Both previous and view retain the 4 spp result.
(void)renderer.render_batch(1);
auto original = previous->film();
auto resized = renderer.film();
```

The return type is `std::optional<PathOutputs>`. If the old destination had
no completed samples, the renderer returns `std::nullopt`. Otherwise, the
move-only `PathOutputs` keeps the old result readable through `film()`,
`film_view()`, `aov(kind)`, `volume_statistics()` and
`numerical_failure_pixels()`. Only requested AOVs are available. In builds
with numerical checks, downloading beauty or an AOV checks the status of
that output set. Keep the retired set to retain its AOVs and counters.

The renderer accepts only a fresh set on the same device with the same AOV
mask and statistics layout. A pending batch, a moved-from set or a completed
set also prevents replacement. A rejected bind leaves both the current
publication and the proposed set untouched. On success,
`compilation_diagnostics().program_cache_hit` is true and
`program_cache_lookup_ms` is absent because the renderer already holds the
program. Recording, validation and compilation times reset to zero.

## Automatic application scheduling

`renderer/RenderSessionState` owns sample counts, cancellation and adaptive batch
policy without a device or window. `app/RenderLoop` owns event polling, progress
and preview clocks. `PathRenderer` executes explicit ranges. The recording layer
provides an optional random-draw observer for contract tests; ordinary rendering
does not install one and records no trace instructions. `render_batch(count)` remains a synchronous convenience
wrapper around submit/wait/poll and always uses one dispatch.

The first submission is 1 SPP. Subsequent counts use backend
`SubmissionProfile::elapsed_ms / sample_count` with an exponential moving
average (new observation weight 0.25). Divide the 16 ms preview or 100 ms headless
budget by this estimate, round down, clamp to 1–64 and remaining samples, and
limit growth to twice the previous count. Shrinking is immediate; invalid,
zero or missing timing resets the policy to 1 SPP. Application waiting and validation
are excluded from this estimate. A slow single sample is never interrupted.

While the single submission is pending, the application handles window events
at most 5 ms apart without reading shared sums. Waiting wakes as soon as the
submission completes, so short submissions incur no fixed polling delay. The
JSON `scheduling.poll_ms` field records this maximum wait interval. After completion,
it may present the latest Film view. The first successful presentation and
normal final result bypass the 30 Hz limit. Missing drawables are skipped;
restoration presents the latest completed result at a safe completion boundary.
Sampling uses its own encoder; display conversion and presentation share another.

Cancellation stops new submissions and drains the current one. Completed samples
count toward saved output; a submission failure prevents output. Numerical status
is checked before saving, including cancelled renders with completed samples.
Progress reports only completed counts, at most every 100 ms plus forced
start/end updates. It has no input into the sampling policy.

The first-sample and measured-cost approach is informed by
[Cycles' render scheduler](https://github.com/blender/blender/blob/main/intern/cycles/integrator/render_scheduler.cpp).
The budgets, smoothing weight and count limits above are Sowilo's policy.

## Explicit Film statistics

`FilmStatistics` in `film/statistics.hpp` prepares a multi-output pixel map and
two fixed-tree reductions for total luminance and invalid-pixel count. It shares
the compensated average calculation with display conversion. Invalid pixels
(non-finite resolved channels or a numerical status flag) contribute zero
luminance and one to the invalid count; status storage is never modified.

Create a `FilmStatisticsWorkspace` for the published pixel count, then construct
`FilmStatistics(device, view, workspace)`. `encode(commands)` appends work to the
caller's encoder without submission, waiting or downloading. After submitting
and successfully waiting, read `workspace.luminance_sum` and
`workspace.invalid_count`. Use separate workspace/output storage for concurrent
executions. The retained view must remain valid until the work completes;
encoding a view invalidated by a new producer batch is rejected. As with display,
serialize statistics consumption against producer writes. Display texture writes
remain in the display kernel.

Film upload/download now use the Runes `float3` planes directly. External image
encoders still write their explicit RGB/BGR channels, without the 16-byte padding.
