# Manifold next event estimation

A diffuse floor under a glass prism is a useful test. The camera sees the floor, but a straight shadow ray to a directional light hits glass. A BSDF sample almost never finds the exact outgoing direction to the sun. With MNEE enabled, the path tracer also tries to aim a ray through the two faces of the prism and measures how much light that bundle carries.

## Try the prism

From the repository root, put the built `sowilo` executable on your path and run

```sh
python tools/mnee_scenes.py out/fixtures
sowilo out/fixtures/prism.json --size 448 252 --spp 64 --no-mnee --film exr --path out/control
sowilo out/fixtures/prism.json --size 448 252 --spp 512 --mnee --mnee-statistics --preview --film exr --path out/prism
```

The camera looks at the projection screen. Expect a dark control. The prism has a single Abbe number, and the source has one white spectrum. Each path carries its camera wavelength all the way through the solve. The visible spectrum emerges in a single render. Removing `abbe_number` makes the projected channels coincide.

## Authoring a scene

Keep the path integrator and opt in at two levels. These are excerpts from a scene.

```json
{
  "integrator": {"type": "path", "mnee": true, "color_mode": "spectral", "depth": 6},
  "instances": [
    {"id": "prism", "geometry": "prism-mesh", "surface": "flint", "mnee_caster": true},
    {"id": "screen", "geometry": "floor", "surface": "matte"}
  ]
}
```

- Both switches default to false. `--mnee` and `--no-mnee` override the integrator flag only. Enable at least one valid caster and one supported light. Use `depth >= 2`. Each camera-side scatter, receiver and mirror or glass interaction counts toward depth. The final light does not. A floor and a solid triangular prism need at least three events.
- Mark static triangle instances or individual point-batch prototype parts. Smooth conductors and dielectrics with zero roughness are supported. Interpolated vertex normals and tangent-space normal textures are supported. A marked rough, cutout, height bump-mapped, moving or native curve caster is rejected. Leave those surfaces unmarked for regular path tracing. Give closed glass outward winding. Explicit medium interfaces use the same relative IOR override as ordinary paths.
- Receivers include continuous BSDF events and volume scattering events in multiple-scattering mode. Single-scattering volume mode keeps its direct-only behavior. The solver connects area triangles, point lights, spots and directional lights. Environment and volume emission continue to use the existing estimators.
- A specular chain can contain one to 32 marked interactions. It may mix reflection and transmission. Unmarked objects still occlude connections. Cutout textures on occluders and area lights use the ray cone propagated along the specular chain. Light linking applies at the final scatter. Existing shadow, normal and albedo diagnostics retain their ordinary meanings.

## Estimator

The implementation in [manifold.cpp](../src/integrator/manifold.cpp) uses a two-dimensional shooting parameterization of the specular constraints. For a fixed target and a sampled discrete configuration it solves for the direction leaving the receiver. The first cast fixes the instance sequence. Later iterations may cross triangle edges on the same instance. Backtracking shrinks steps that change the sequence or increase the residual.

Propagate two orthogonal unit angular perturbations along the ray. Intersect them with each geometric tangent plane, differentiate the normalized barycentric shading normal, then differentiate reflection or Snell refraction. The ordinary smooth BSDF code supplies the event mass and radiance weight, including Fresnel, transport factors and total internal reflection. An impossible transmission contributes zero. A converged path is retraced for full visibility and transmittance on every segment.

On a normal-mapped caster the solver uses the same tangent frame and texture filtering as a camera path. It propagates the ray cone and its two angular derivatives from the receiver, including refraction. Two central differences of the filtered normal on the current triangle replace the analytic normal derivatives. Probes from a path-traced emitter hit start with the saved receiver cone. This adds texture fetches only in the mapped case. UV seams, abrupt mip changes and sub-texel features can still make this local derivative unreliable.

For a finite source, project the endpoint error and the two differentials onto a plane perpendicular to the final ray. The absolute determinant `J` has units of projected area per receiver solid angle. For a distant source both the residual and the determinant are angular. The source factor before division by proposal probabilities is

| Source | Factor |
| --- | --- |
| Area | emitted radiance × absolute emitter cosine / J |
| Point or spot | radiant intensity including cone falloff / J |
| Directional | irradiance / J |

Distance falloff is already in the finite-source determinant. Multiply by the receiver BSDF and shading cosine, or by the phase function, and by transmittance and the discrete scattering weights. Divide by the selected light probability, conditional area density if present, first-instance probability, length probability and dielectric event probabilities. A uniform component preserves support for lights behind the receiver.

### Sampling chains

Choose a length uniformly, with a separate proposal for two interfaces when available. That proposal receives half the mass in RGB and three quarters in spectral mode. By default each dielectric vertex reflects with probability 1/4. For chains longer than eight, half the draws instead transmit at every glass surface. For spectral two-interface chains to analytic lights this fraction is three quarters. The density uses the sum of both proposal probabilities for the realized path. Conductors always reflect. This keeps reflective paths in the distribution even when most of the light passes through glass.

A bevel may have many triangles covering very little solid angle. For spectral connections to analytic lights, some triangle seeds use reservoir sampling over six candidate faces weighted by approximate apparent area. Other proposals keep uniform triangle sampling and direct aiming. The inverse trials repeat this same seed distribution. A rare realization may still produce a large contribution.

### Multiple solutions and competing paths

A seed can miss, converge to a different solution, or recover the desired one. Let `q` denote the probability of recovering a particular root conditional on the configuration. Failed trials count. The first return time `T` from fresh seeds has mean `1/q`. Multiplying a successful analytic-light connection by this waiting time compensates for the probability of finding the root. A single successful solve does not imply uniqueness.

An area emitter can also be reached by ordinary BSDF or phase sampling. Conditional on its endpoint and the same discrete choices, the manifold estimator uses `min(T,K)`. Its expected share for that root is `1 - (1-q)^K`. At an actual path-traced emitter hit, an independent set of K probes leaves that contribution intact if all probes miss it. This gives the remaining share `(1-q)^K`. K is 8, or 256 for triangles whose area divided by squared receiver distance is below 1e-5. Camera-visible emission, zero-length chains, unsupported chains and paths unreachable by any probe stay with the path tracer.

The matching rule uses the instance sequence hash, reflection mask and an angular chord tolerance of 1e-4. Inverse trials also compare the determinant sign. The solver uses single precision, a 64-step budget per attempt, a relative endpoint tolerance and an angular update tolerance of 2e-6 each. Singular determinants are rejected. Closely spaced folds can be misclassified and a root with zero probability of discovery cannot be recovered by resampling. The weighting argument assumes distinct regular roots and independent proposals. It is not a completeness guarantee.

### Continuation and diagnostics

Analytic lights enable a bounded, double-buffered work queue. Each pending sample saves its receiver bounce, the low and high words of its trial ordinal and prior manifold contributions. The camera path is deterministically replayed to reconstruct the pending configuration. Workers can test disjoint ranges of ordinals in parallel for sparse tails. The owner reduces them in order, so the first successful ordinal is independent of dispatch size. Only completed samples reach film accumulation. The public film and sample count advance at the end of a batch.

`--mnee-trial-batch N` sets the work per worker (default 4). It does not cap the total waiting time. Rare roots can delay an update or cancellation. State stays on the device for the active batch and does not survive process termination. Area-only scenes need no replay queue. The solver uses separate random streams and does not consume the ordinary sampler's dimensions.

`--mnee-statistics` enables counters in the JSON record. `candidates` counts primary proposals that entered the solver. Their outcomes are `projection_failed`, `stalled`, `singular` and `converged`. A converged path can be `blocked_or_dark`. `connections` counts accepted connections before receiver evaluation. `pt_owned` counts ordinary emitter contributions handed to the manifold strategy. `inverse_trials`, `over_16_trials` and `resumes` describe analytic-light waiting times and continuation. `scratch_bytes` reports queue storage. Inspect unclamped linear output when measuring energy.

## Validation

Run the native tests with a ray tracing backend, for example

```sh
ctest --test-dir build/v -C Release -R "sowilo[.](manifold|mnee)[.]vulkan" -V
```

The C++ test checks pending film access, output rebinding and split batches. The Python test reads linear PFM pixels with the standard library. It integrates a virtual mirror source over the camera footprint, tests two solutions in one mesh, checks both interpolated and texture-mapped normal fields against independent double precision finite differences, and checks absorption, nested boundaries, total internal reflection, occlusion, volume reception, area-light energy, scheduling and wavelength separation. The five-seed interval measures sampling variability on the two-mirror fixture only.

To exercise the 32-interface limit, generate the stack in a separate directory. The receiver brings the path depth to 33.

```sh
python tools/mnee_scenes.py out/deep --stack-interfaces 32
sowilo out/deep/stack.json --size 40 40 --spp 1024 --film exr --path out/deep-on --mnee-statistics
sowilo out/deep/stack.json --size 40 40 --spp 1024 --film exr --path out/deep-off --no-mnee
```

Subtract the control in linear space. Finite planes let ordinary indirect paths escape at the edges. The expected added signal at normal incidence is `0.8 / pi * 0.96^32`.

For the optional portfolio review install NumPy, OpenEXR 3 and Pillow. Supply an existing Sowilo-scene checkout with its LFS assets. Run in a new output directory.

```sh
python tools/mnee_review.py out/comparison --exe /path/to/sowilo --scenes /path/to/Sowilo-scene/scenes
```

Open `out/comparison/review/index.html`. Pass `--sppm /path/to/sowilo` to add photon-mapped reference images. The same executable supports both estimators. `--resume` reuses named EXR and JSON pairs in that directory. Omit `--exe` to rebuild the viewer from existing films. Review PNGs share a display curve per pair. Raw EXRs and renderer records are linked separately. The generated portfolio scene copies resolve assets against the source checkout, which must remain available.

- **Dispersion** keeps the studio plate separate. A single spectral path render of the slit replaces the band-by-band caustic pass. The viewer adds both layers in linear RGB. The standalone prism benchmark above uses no plate.
- **Dew** uses the original lens, lighting and droplets. Ordinary camera refraction is present on both sides.
- **Vow** marks the worn metal, water film and droplets. The generator also writes `vow-water.json` with only the film and droplets marked, and `vow-smooth.json` with the ring marked and its normal map removed. The photon mapper has a finite gathering radius. Treat the bright inner arc as a local convergence check and inspect it separately from the full-frame mean.

### Measured example

The table reports Vulkan Release measurements on an RTX 4060 Laptop GPU. The same native MNEE suite also ran on the LLVM CPU backend. The test measures mean linear RGB. For analytic lights it subtracts a paired ordinary render to isolate the new paths. The area tests compare the entire film to ordinary path tracing to catch double counting. Both require successful manifold connections and competing path-traced hits.

| Fixture | Measured | Reference | Relative difference |
| --- | ---: | ---: | ---: |
| Point or spot at the mirror | 0.167234 | 0.166090 | +0.69% |
| Directional mirror | 0.165847 | 0.165896 | −0.03% |
| Two mirror solutions | 0.332422 | 0.332180 | +0.07% |
| Area emitter | 0.816713 | 0.817224 | −0.06% |
| Area emitter, mapped mirror | 0.743478 | 0.743512 | −0.005% |
| Glass slab | 0.234562 | 0.234684 | −0.05% |
| 12 parallel interfaces | 0.153260 | 0.156025 | −1.77% |
| 32 parallel interfaces | 0.068407 | 0.068964 | −0.81% |
| Air pocket inside glass | 0.215399 | 0.216284 | −0.41% |
| Internal reflection | 0.222858 | 0.220532 | +1.06% |
| Absorbing slab | 0.182678 | 0.182772 | −0.05% |

Five independent seed settings for the two-mirror case gave a mean of 0.332207 and a 95% Student interval of [0.328368, 0.336047]. The analytic value lies inside. The interpolated-normal test inferred a projected determinant of 14.56000035 against 14.56000000 by central differences. The mapped test inferred 14.600146 on Vulkan and 14.599924 on CPU against 14.600784. On the 56-pixel-wide prism test, red and blue centroids were 12.34 pixels apart. The separation fell below 0.06 pixels with a constant index.

For a replay stress test, render `mixed.json` at `--size 353 189 --spp 8 --aov ng,ns,shadow --film exr --mnee-statistics`. This crosses the tile boundary with both area and point sources in spectral mode. With trial batches 1 and 16 the film and all three AOV files matched byte for byte. The 30,648 inverse trials required 7,550 and 374 continuation entries respectively. Disabling statistics gave the same images.

For Vow, the review script measures an inner region spanning normalized image coordinates x = 0.52–0.69 and y = 0.34–0.56 from the top left. At 480 × 270 and 256 spp, enabling the mapped metal along with the film and droplets raised the mean there from 0.02626 to 0.09682. At 960 × 540 and 1024 spp the same change raised it from 0.02612 to 0.09767. The 32-iteration SPPM reference gave 0.09542. Frame means were 0.044556 and 0.044681. Scene-specific visual agreement does not establish correctness for every path.

For a noise check, compare two independent linear RGB renders with `sqrt(mean((A - B)^2) / 2)` before any display adjustment. At 256 spp the white prism (224 × 126, seeds 0 and 1947) went from 2.835 to 1.614. The portfolio slit alone (384 × 216, seeds 4800 and 9147) went from 0.665 to 0.327. The baseline used the previous uniform triangle seeds and length and event distributions. These two-seed estimates measure repeatability at equal sample counts. They cannot rule out missed solutions or establish an equal-time speedup.

## Further reading

[Manifold Next Event Estimation](https://doi.org/10.1111/cgf.12681) discusses specular-chain connections. [Specular Manifold Sampling for Rendering High-Frequency Caustics and Glints](https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Zeltner2020Specular.pdf) develops stochastic inverse probabilities for multiple solutions.
