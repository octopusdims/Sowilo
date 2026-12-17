# Stochastic progressive photon mapping

The renderer follows [Hachisuka and Jensen (2009)](https://graphics.ucsd.edu/~henrik/papers/stochastic_progressive_photon_mapping.pdf)
and the [PBRT SPPM estimator](https://www.pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping).
The implementation uses Runes kernels for both path directions and the photon index.
See [rendering options](rendering.md#integrator-selection) for the scene restrictions.

## First render

Run from the repository root with the built executable on your path. The Cornell box uses a diffuse room and an area light. It works without an external scene pack.

```sh
sowilo scenes/cornell_box/scene.json --validate --integrator sppm
sowilo scenes/cornell_box/scene.json --integrator sppm --size 480 480 --spp 32 --photons-per-iteration 262144 --depth 6 --preview --film png --path out/cornell-sppm
```

For [manifold connections](manifold.md), select `--integrator path --mnee` and mark eligible objects with `mnee_caster`. Selecting SPPM on a path scene disables its manifold estimator. Explicit MNEE controls cannot be combined with SPPM.

For a glass or metal caustic, try the original Vow scene from Sowilo-scene. Its JSON already specifies SPPM. Each iteration samples the camera once per pixel and emits a new set of light paths when indirect illumination is possible. Use the same camera and exposure to compare the two integrators.

```sh
sowilo ../Sowilo-scene/scenes/vow/scene.json --spp 32 --film exr --path out/vow-sppm
sowilo ../Sowilo-scene/scenes/vow/scene.json --integrator path --spp 32 --film exr --path out/vow-path
```

A large radius smooths noise but broadens bright edges. A small radius may miss most photons. Increase the photon budget for denser coverage and the iteration count for progressive refinement. Finite-radius estimates are biased. Compare elapsed time as well as sample count when evaluating cost.

## One iteration

1. Jitter the camera sample. Follow ideal specular events with radiance weights.
   Accumulate visible emission along the path. At the first continuous BSDF,
   estimate direct illumination by light sampling, then store the hit, camera
   throughput (including the filter weight) and depth. A rough conductor or
   dielectric is eligible for merging even when its lobe is narrow.
2. Draw independent light paths with a separate sampler seed. Select the source
   by power. Area emission uses cosine sampling on one side or an equiprobable
   choice of sides. Point emission uses a uniform sphere and flux `4π I / p_light`.
   Scatter with importance weights. Skip first-hit deposits to avoid counting
   the direct term twice. Store incident direction, flux, position and normal.
3. Hash photon positions into cells of side length equal to the initial
   radius. Each deposit reserves its rank within the bucket. Allocate disjoint
   ranges in groups of 32 buckets and scatter slot indices. A pixel searches
   the cells overlapping its current disk's bounding box. It checks the actual
   cell, distance, geometric normal orientation and combined scattering depth.
   Actual cell coordinates distinguish neighbors that share a hash bucket.
   Density already accounts for the incident cosine.
4. Accumulate the count `M` and the sum `Phi = Σ f(wo, wi) flux` across all
   photon blocks. The per-block budget is 2^20 deposit slots, with space for
   every eligible bounce. Large batches advance the global photon index.
   Only after all blocks finish does a pixel with hits update its state.

```text
N'    = N + alpha M
q     = N' / (N + M)
R'²   = q R²
tau'  = q (tau + camera_weight Phi)
L_k   = sum_direct / k + tau' / (k P π R'²)
```

Here `P` is the number of emitted light paths per iteration and `k` counts
completed iterations. With zero hits, keep the previous N, R and tau. Film
publishes the numerator and performs the division by k once. The JSON
buffer count excludes scene storage, acceleration structures
and device overhead. Photon matches count pixel-photon pairs across iterations.

## Dispatch and timing

One command encoder records an entire iteration. Its only submission contains
camera and update plus five dispatches for each photon block (clear, trace,
allocate, scatter and gather). Runes orders dependent buffer accesses. The
film becomes available only after the complete submission succeeds. Cancellation
between iterations preserves the last completed sample count.

Each pass declares a typed binding group with its buffers and value arguments.
The iteration and first photon index travel with the dispatch, so each block
keeps its own starting index. Camera, gather and update use an 8 × 8 block
and read the raster size from the dispatch. The four linear kernels use
128 threads per block. Compatible scenes can reuse recorded programs on
the same device with their own scene resources and per-iteration buffers.

The JSON `sppm` object reports cumulative `submission_count`, `dispatch_count`
and `dependency_count`. A two-block iteration contributes one submission
and twelve dispatches. When GPU intervals are available, `stage_ms` sums
`camera`, `clear_and_trace`, `index`, `gather` and `update` across blocks
and iterations. A device without interval timing returns an empty object.

## Regression tests

The CLI suite checks direct emission, a glass plate, a planar mirror, a two-sided area emitter, progressive radius updates and a photon batch that crosses a block boundary. It reads linear PFM images. Run it with NumPy installed after building the CLI with tests enabled. Choose a backend present in the build.

```sh
ctest --test-dir build/windows -C Release -R "sowilo[.]cli[.]sppm[.](cpu|vulkan)" --output-on-failure
```

For the glass plate, the point light is 3 m above a diffuse receiver. At normal incidence the half-metre slab changes the effective distance to `2.5 + 0.5 / 1.5` metres. The test checks that depth two is dark and depth three recovers the paraxial irradiance after both Fresnel losses. The finite disk, small field of view and random samples allow some variation.

## Reproducing the comparison

These commands assume a Release build with Vulkan and tests enabled in
`build/vk`. Adjust `--binary` and `--reader` for other build layouts. The
scripts require Python 3.10+, NumPy, Pillow and curl. Run the native analytic
tests first. Generated assets and renders belong under ignored `out/`.

```powershell
ctest --test-dir build/vk -C Release -R sowilo.cli.sppm.vulkan --output-on-failure
python tools/prepare_sppm_scenes.py --scene-pack ../Sowilo-scene --validate build/vk/sowilo.exe
$env:SOWILO_NO_PROGRESS = "1"
python tools/benchmark_sppm.py --mode smoke --out out/caustics
python tools/benchmark_sppm.py --mode reference --out out/caustics
python tools/benchmark_sppm.py --mode bench --out out/caustics
python tools/benchmark_sppm.py --mode long --out out/caustics
python tools/benchmark_sppm.py --mode report --out out/caustics
```

For the public subset, pass `plane slab slabs crab` as positional arguments
to the preparation script and `--cases plane slab slabs crab` to each
benchmark command. Conversion reads the pinned Mitsuba XML and referenced
assets. Per-scene provenance records the input hashes and changes.
Use an empty output directory after changing assets or settings.

| ID | Source and changes |
| --- | --- |
| water | Tungsten Water Caustic via the PBRT v4 conversion in the local archive. Supply the converted folder with `--water` if absent. |
| sphere | [Bitterli](https://benedikt-bitterli.me/resources/) Volumetric Caustic with the gas and its front boundary removed. Keeps the glass sphere. |
| glass | PBRT v4 Glass of Water in the local scene pack, with rough metal floor. |
| glass-matte | Glass of Water with the floor replaced by a matte surface of reflectance 0.7. |
| plane, slab | [Bernstein Bounds for Caustics](https://zhiminfan.work/bound_caustics.html), original point lights, reflection and double refraction. Plane uses RGB gold constants. |
| slabs | [Manifold Path Guiding](https://github.com/mollnn/manifold-path-guiding/tree/e59443c98a324e5a82641eef4e71fdefb597c466/scenes/slabs), small area source. |
| crab | [Neural Progressive Photon Mapping](https://justinbenoist.github.io/publications/nppm.html), standard camera, two colored area sources. |

All comparisons use Sowilo's PT and SPPM. The cited publications supply test
scenes. The experiment does not run their specialized algorithms.

## Reading the results

Use the three-seed median of the complete sampling stage. The script also
records GPU and total times. Compilation and image output can dominate short
renders. The PT calibration targets the 128-iteration SPPM median, reports
the actual gap and flags trials outside 5%. A fixed seed supplies all main
comparison images. Linear full-frame and crop statistics use the original
floating-point pixels, with a common display transform only for PNGs.

The high-sample PT image averages independent 4096-spp runs. Half of their
RMS difference estimates the noise in that mean. Look at this estimate and
the 8 by 8 grid of regional means before interpreting pixel error on small
area lights. PT cannot sample ideal specular connections to a point source
from a diffuse receiver. For those scenes the error target is an independent
1024-iteration SPPM result, which measures stability and may share bias.
The optional long runs for area lights leave the quantitative targets unchanged.
