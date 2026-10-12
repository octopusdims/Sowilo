# Manifold next-event estimation

The opening sections describe the finite-bank MNEE baseline. SMS development
checkpoints follow in order; the final sections describe the current mapped
backend and explicit outer configuration law. Historical pending items apply
to their stated checkpoint, not automatically to HEAD.

`--mnee` connects surface or volume scattering vertices to triangle area lights
through smooth conductor reflections, dielectric reflections and transmissions, or chains that
combine both. Connections support up to eight caster events. The option is off
by default and is recorded as `mnee` in the render configuration and JSON output.

```sh
sowilo ../Sowilo-scene/scenes/volumetric-caustic/scene.json --mnee --depth 8 --spp 256 --film exr
```

## Connections and weights

Each seed captures a fixed sequence of instance identities and reflection or
transmission events. Projection follows that sequence across triangle seams;
only the final segment intersects the emitter plane. Connections use the same
smooth BSDF samplers and direction-normalization sequence as path tracing,
including the offset origin for the final segment. Analytic reflection and
Snell ray differentials propagate the derivative of the endpoint with respect
to the initial direction. A two-dimensional Newton solve with backtracking
moves that endpoint onto the sampled light point. Visibility is evaluated
separately from projection.

The endpoint tolerance includes a small FP32 roundoff allowance proportional to
the Jacobian norm. Newton convergence requires a remaining angular correction
of at most `2e-6`; root matching requires a direction distance below `1e-4`
and the same sign of the endpoint Jacobian determinant, separating opposite
fold orientations. For reference, the official SMS implementation uses a
[`1e-4` uniqueness threshold](https://github.com/tizian/specular-manifold-sampling/blob/1f0e40342a8760450d5aa6202ea096feaa70256a/include/mitsuba/render/manifold.h#L15-L17)
with a [dot-product metric](https://github.com/tizian/specular-manifold-sampling/blob/1f0e40342a8760450d5aa6202ea096feaa70256a/src/librender/manifold_ms.cpp#L104-L114),
which differs from Sowilo's direction-distance test.
The differential model omits the small derivatives of numerical ray-origin
offsets, and FP32 conditioning near folds limits convergence and root identity.

The endpoint Jacobian maps local solid angle at the receiver to area on the
emitter. Its geometric factor is `1 / abs(det(J))`. The contribution combines
this factor with the receiver's BSDF or phase function, the light sampling
probability, RGB conductor Fresnel reflection, dielectric transmission with
radiance-mode IOR factors, and medium transmittance along the path.

## Seed mixture and path ownership

The deterministic seed bank contains the direct light direction, each eligible
caster's object-space bounds center, and 16 surface points per caster by default.
`--manifold-seed-points N` (scene field `manifold_seed_points`, range 1..4096)
controls the surface point count. Area strata select triangles in world-space
area order; deterministic barycentric samples distinguish points on the same
triangle. Stored points follow instance transforms and translation motion.

One seed is selected uniformly. A separate sampler draw supplies eight event
bits: each dielectric vertex chooses reflection or transmission with probability
1/2; conductors always reflect. This proposal probability is separate from
physical Fresnel. Impossible branches (including transmission under total
internal reflection) keep their probability mass as failures. Newton projection
holds the captured instance/event sequence fixed.

For a root with `d` dielectric events reached by `k` of the `N` seeds under that
sequence, the probability is `(k/N) * 2^-d`. Its reciprocal weights the physical
contribution. Replaying the root's event sequence counts multiplicity without
enumerating all 256 masks; unused and conductor event bits integrate out.
Reflection preserves the current medium, including at dielectric boundaries.

Terminal area-emitter contributions are partitioned between MNEE and path
tracing. When path tracing reaches an area light through an eligible chain, it
replays its recorded direction to obtain the endpoint Jacobian orientation,
then searches the bank from the saved receiver to that light point. MNEE owns
the contribution only when a root matches the exact instance/event sequence,
the recorded initial direction within FP32 tolerance, and the Jacobian
orientation. Path tracing retains other roots and unsupported connections.
Only terminal emitter contributions are partitioned; throughput and volume
emission remain intact.

`--depth` retains its count of real surface and volume scattering events.
Connections must fit both the remaining event budget and the eight-event chain
limit. Longer chains remain with path tracing. Null medium
interfaces consume no depth; ordinary dielectric surfaces consume one event
even when their relative IOR is exactly one.

## Scope

Casters use smooth conductor or dielectric materials without normal, bump or
roughness maps. Rough scattering and mixed caster
materials remain with the existing path tracer. A dielectric relative IOR of
exactly one permits roughness and roughness maps because transmission does not
bend. A chain may combine conductor and dielectric instances; this does not
enable the `Mix` material type as a caster.

Scenes containing any alpha cutouts disable MNEE for the entire scene, keeping
visibility filtering consistent between connections and path ownership.
Point, spot, directional and environment lights, and volumetric emission
endpoints, retain their existing PT/NEE estimators. Volume scattering vertices
can receive MNEE caustics from area lights.

The finite seed mixture is not full Specular Manifold Sampling (SMS) and does
not guarantee finding every root. Newton convergence and root matching use
finite FP32 tolerances; paths outside the bank's covered roots remain sampled
by path tracing.

## References

- Hanika, Droske and Fascione, [Manifold Next Event Estimation (2015)](https://doi.org/10.1111/cgf.12681).
- [Cycles MNEE at `73cfbda0`](https://github.com/blender/blender/blob/73cfbda0a06d4d0f841b9b444c42f82a3b1aab46/intern/cycles/kernel/integrator/mnee.h): geometric projection, differential constraints and light transfer.
- Zeltner, Georgiev and Jakob, [Specular Manifold Sampling (2020)](https://rgl.epfl.ch/publications/Zeltner2020Specular), with [official code at `1f0e4034`](https://github.com/tizian/specular-manifold-sampling/tree/1f0e40342a8760450d5aa6202ea096feaa70256a): stochastic root sampling and probability estimation.

Sowilo's implementation is independently written. It does not copy Cycles'
geometry clamp or its [biased light-path culling](https://github.com/blender/blender/blob/73cfbda0a06d4d0f841b9b444c42f82a3b1aab46/intern/cycles/kernel/integrator/intersect_closest.h#L397-L420).
The finite-bank multiplicity calculation above is a separate estimator, not
SMS's stochastic inverse-probability estimator.

## Implementation references and validation baseline

The expansion started from Sowilo `a72fd69ba21a03bd65baca2373f0b13aa5758ae3`.
The original five-point/transmission implementation remains available at that
revision for comparisons. Reference heads recorded before implementation:

- Cycles: `a456b761034dda42c32eef9f4aae0fa5a5c9f604`.
- SMS reference: `1f0e40342a8760450d5aa6202ea096feaa70256a`.

The endpoint solver normalizes residuals by receiver-to-light distance and uses
an initial 0.1 damping factor, growing on accepted steps and shrinking after
rejection. It allows 64 iterations and reports seed, projection, singular,
arithmetic, and iteration-limit failures. No geometric weight clamp is applied.
These changes are finite-bank MNEE, not a stochastic SMS implementation.

## SMS probability contract

`sowilo_manifold_probability_tests` provides an independent finite model for
the stochastic estimator. For a root sampled with probability `p`, an
independent geometric waiting time `K`, including the successful trial, has
`E[K] = 1/p`. Thirty-two further independent probes give an ownership indicator `H`
with expectation `h = 1 - (1-p)^32`. The SMS root term `f*K*H` then has expectation
`f*h` after initial root selection; the ordinary path contribution multiplied
by `1-H` supplies `f*(1-h)`. A root with `p=0` stays entirely with PT and never
enters the waiting-time estimator. These equations apply to roots in a common
conditional path space, not to PDFs in incompatible measures.

The model covers unequal root probabilities, duplicate seed slots, failed
solves, zero support, eight independent seeds, and resumable trial budgets of
1, 7, 64 and 1024. An unfinished/cancelled wait exposes no contribution, and
resumption retains its trial count. This is a mathematical contract test, not
a production GPU work queue, a validation of floating-point root equivalence,
or an equal-time rendering benchmark.

## Initial opt-in stochastic rendering backend

`--manifold-method sms` (or scene `integrator.manifold_method: "sms"`)
enables stochastic root sampling for smooth conductor/dielectric chains and
area, point, spot, directional and environment lights. Explicit `mnee` retains the finite-bank method; `--mnee` and the
existing scene boolean retain their defaults. `--sms-trial-batch N` / scene
`sms_trial_batch` accepts 1..64, default 4. This controls scheduling only, not a
maximum waiting time or a contribution cutoff.

Initial directions mix world-area triangle sampling (3/4) and a uniform sphere
(1/4). Event bits are random and fixed during each Newton solve. Root trials
include their topology and event proposals in the measured probability, rather
than assuming equiprobable seed-bank entries. Initial selection, the independent allocation
gate, and geometric waiting trials use separate sampler seeds.
The failed initial trial returns zero. Failed repeat trials still count. The
ordinary emitter contribution uses an independent gate with the same proposal.

Three persistent uint4 rows per pixel/sample/bounce retain a 64-bit waiting count,
RNG state, completion flag, sample key and cached contribution. Each dispatch advances pending jobs
by a bounded number of trials. The megakernel replays fixed-dimensional path
sampling and recomputes unfinished contributions from the previous committed film;
trial RNG states resume. Completed connections reuse their cached RGB and numerical
status, and completed pixel lanes skip later attempts. The same fixed sampler
draws occur on cache hits. Caching is disabled for URM and volume-statistics
recording so their scratch refinement and logical query counts are replayed. Candidate beauty, residuals, AOVs and numerical status are
published together only after all jobs complete. Cancellation drains the active
dispatch, preserves the prior film, and reports incomplete output. Overflow is
an explicit error, never a truncated contribution. Queue allocation currently
scales with pixels * submitted samples * depth; this is a dense replay queue,
not yet a compact standalone wavefront solver.

`sowilo_sms_tests vulkan` exercises the production integrator, including
cancellation, energy against an independent virtual-image integral, and
bit-identical pixels for trial batches 1 and 8. `sms_statistics()` exposes
session dispatch count and queue capacity, plus inverse-estimation counts and
maximum waiting time for the latest submitted batch when it has completed. Host tests cover CLI, scene,
metadata and cancellation integration. These checks supplement, rather than
replace, the finite probability-model tests.

Still pending: filtered textures and mapped-normal differentials, compact
queue scheduling and the complete equal-time benchmark suite. Constant rough
GGX uses the conditional extension described below. FP32 solver and root-matching tolerances remain numerical
limitations; these tests do not establish strict numerical unbiasedness.

### Stochastic endpoint measures

SMS samples the existing light selection distribution once. Area endpoints keep
position constraints and their area PDF. Point and spot endpoints use fixed
positions and a discrete source PMF, with the constraint-plane projected cosine
removed from the geometric factor; spot falloff uses the final light segment.
Directional and environment endpoints constrain the outgoing chain direction.
Their derivatives and geometric factors live in direction space; directional
sources use a discrete PMF and environment sources retain the existing
importance-sampled solid-angle density. Infinite visibility segments preserve
the ordinary medium transmittance path.

Area/environment paths receive complementary PT allocation. Delta source
caustics whose final caster is delta use the full SMS estimate over its solver
support, without the probe gate. A rough final caster also permits PT next-event
sampling of a delta source, and therefore requires complementary allocation.
The environment escape term probes the same direction-endpoint root
distribution as SMS. `sowilo_sms_endpoints_tests` checks point, spot and
directional mirror paths against independent formulas and checks environment
allocation against high-sample PT. Volumetric emission endpoints remain outside
this extension.

### Local manifold constraints

The stochastic backend initializes a fixed instance/event chain, then solves
normalized reflection/refraction constraints at its local vertices. Each vertex
moves in its geometric tangent plane. Analytic derivatives include interpolated
shading-normal and frame derivatives. The resulting 2x2 block-tridiagonal system
uses block elimination and back substitution. A damped step projects back to
the same instance, with failed projections counted as failed root trials. A
final direction-space polish verifies actual ray replay, endpoint precision
and transfer Jacobian without relaxing root equivalence.

`sowilo_sms_solver_tests` compares all diagonal and neighboring derivative
blocks with independently perturbed barycentric residuals for reflection and
transmission, with flat and interpolated normals. The `local` mode of
`sowilo_manifold_roots_tests` recovers the glass sphere's three FP64-reference
roots from perturbed directions and checks direction, Jacobian magnitude and
orientation against the existing solver.

At this historical checkpoint the allocation gate permitted 32 independent
trials (HEAD uses one for every chain), stopping at the first
hit. This increases coverage of the SMS partition; it does not bound or
truncate the separate geometric waiting estimator.

### Replay caching and cancellation validation

The production SMS test also compares cached and uncached execution (the volume
statistics path), as well as one-sample and whole-batch submissions, bit for bit.
Cancellation after completed samples restores a fresh valid GPU view of the
previous film while keeping earlier views invalid. No partial estimate becomes
a completed sample. The benchmark driver now uses the same adaptive headless
batch policy as the application; its pilot chooses a fixed sample count with
no minimum of 64 or 128 samples, and records GPU time separately when available.

### Conditional GGX paths

The explicit SMS backend supports untextured rough conductors and dielectrics,
including anisotropy, with the same GGX evaluation and shading-normal correction
as PT. Eight local microfacet normals are drawn from an independent substream
before the first root trial and held fixed during Newton, allocation probes and
all inverse trials. The position-independent proposal mixes isotropic GGX NDFs
with alpha 0.02, 0.2 and 1 with exact binary probabilities 1/4, 1/2 and 1/4.
Its full mixture density is used;
the physical BSDF still uses the actual, possibly anisotropic material alpha.
This proposal has support throughout the upper hemisphere but is not tailored
to highly polished or strongly anisotropic materials.

For a rough vertex the conditional coefficient is `f * abs(cos(wi)) /
(q(h) * J)`, where `J` is `1 / (4 * abs(wo.h))` for reflection and
`abs(wi.h) / (wi.h + wo.h / eta)^2` for transmission. The BSDF supplies Fresnel,
masking/shadowing and the radiance IOR factor. Only transmitted events update
the medium. Local constraint and direction-space derivatives include rotation
of the shading and anisotropic tangent frames with position. The original
smooth solver specialization remains available for the finite MNEE baseline.

At the initial rough-material checkpoint, root trials sampled discrete
instance/event sequences jointly; the waiting estimate inverted their joint
root probability, including failures and branch choices. That implementation
had no additional division by an assumed uniform configuration
probability. Conditional normal densities and the outer light density are
accounted for separately.

PT reconstructs the local microfacet normal for every rough scattering event.
The chain starts at the last unsupported continuous receiver (or the first
continuous camera interaction) and continues through eligible rough vertices.
Both terminal emitter hits and next-event connections at a rough last caster
use independent complementary probes. This includes point, spot and directional
sources when PT can sample the final connection. The allocation never inserts
a stochastic density estimate into the ordinary power heuristic.

`sms_solver_tests` checks reflection/refraction blocks with flat and interpolated
normals, including anisotropic conditional frames, against independent finite
differences. `sms_rough_tests` compares full renderer energy against separately
seeded high-sample PT for anisotropic metal reflection, glass reflection and
glass transmission to a point source. Its `queue` mode compares every pixel for
inverse-trial batches 1 and 16. Filtered color, normal, bump and roughness maps on
rough casters remain on PT until cone propagation and mapped derivatives are
implemented; merely allowing their material tags would use a different BSDF
footprint from ordinary tracing.

### Endpoint-guided initialization

For scenes with eligible dielectric casters, one quarter of root trials can
start along the receiver-to-endpoint ray when its first hit is a conductor or
dielectric. Rejected guidance falls back to the original area/sphere proposal;
at least three quarters of trials retain the complete global proposal. This
does not retry failed solves. Initial sampling, complementary allocation and
inverse waiting all use the identical mixture, including its discrete atom.

### Bounded image-strip queue storage

The integrator reuses inverse-trial storage across image strips with a default
64 MiB job-storage budget, exposed as an optional constructor argument for
embedding and tests. The smallest allocation is one full image row at the
requested sample count and depth; exceptionally large rows can exceed that
budget and must still fit GPU addressing limits. Film/AOV buffers and URM
scratch are separate from this budget. This is bounded strip scheduling, not
a compact wavefront path-state implementation.

Job keys include the global pixel and absolute sample index. Pending flags
use strip-local pixels, reducing their host readback to the active strip.
Every strip completes all its inverse trials before its storage is reused;
candidate Film, AOVs and numerical status remain unpublished until the whole
submitted batch completes. Cancellation after finished strips preserves the
previous published batch and leaves the render incomplete. Per-job inverse
statistics now describe the final strip, while dispatch counts cover the
session; pending queries return host counters and finished image rows without
reading in-flight GPU buffers.

The production SMS regression compares unstriped rendering with 3/3/2-row
strips, both with contribution caching and with uncached volume-statistics
execution. It also cancels after the first strip finishes and checks that the
previous Film remains bit-identical. The existing inverse-trial batch and
one-sample submission comparisons remain part of that regression.

### Mapped differential building blocks

`texture/differential.hpp` differentiates the existing bilinear/trilinear
image sampler with respect to UV and filter footprint, filtered checkers,
scalar channel extraction and Scale/Sqrt texture-graph nodes.
`surface/mapping_differential.hpp` adds normal-map frame rotation and bump-map
forward-step derivatives, including the step's dependence on footprint.
Normalization derivatives scale their arguments before squaring. These
derivatives are valid within the current reconstruction piece; discontinuous
piece transitions still require solver-side rejection.

The interpreter and Vulkan `mapping_differential` tests compare ordinary BSDF
mapping values and two independent finite-difference steps for constant,
image, checker and composed maps, rotating geometry, varying mip footprints
and all six scalar image channels. Separate extreme-scale normalization
checks use magnitudes 1e-30 and 1e30. Point bump differences use larger outer
steps because the ordinary BSDF already divides its FP32 texture difference
by 0.0005. This module alone does not enable mapped SMS casters: propagated
ray-cone constraints, mapped transfer Jacobians and piece handling still have
to be integrated and tested in production rendering.

The geometry-side differential now propagates position, incoming direction
and cone width into UV, footprint and the stored tangent frame. Tests also
use actual interpolated triangle normals, degenerate UVs and a subsequent
medium-interface normal flip, rather than only synthetic surface inputs.
`roughness_differential.hpp` follows both isotropic and anisotropic texture
roots, remapping and zero/clamped-alpha pieces; it supplies the derivatives
needed when rough scattering changes the cone spread. These extensions pass
the same interpreter/Vulkan finite-difference suite but do not yet change
mapped-caster eligibility.

### Production mapped SMS integration

SMS now admits mapped conductor and dielectric casters. The local solver uses
four unknowns per vertex: two geometric tangent coordinates and outgoing ray
cone width/spread. Analytic angular and cone recurrence constraints form a
4-by-4 block tridiagonal system. Damped reprojection stays in the initial
triangle and mapping piece, followed by direction-space polish and visibility
replay. Ordinary BSDF texture coordinates, filtering, normal/bump evaluation,
anisotropic GGX frames and shading-normal corrections are shared.

Point checker cells, bump-offset cells, rough/delta classification and normal
fallback/frame branches participate in piece validation. Filtered image
reconstruction is continuous across texel/mip knots. Independent finite
differences exercise the constraint blocks and complete transfer Jacobians.
The geometric cone constraints use point distances; final replay uses actual
offset-ray travel. Derivatives omit the floating-point ray-origin offset's
change, so this remains an explicitly documented numerical approximation.

Mapped inverse estimation records one solver body shared by its independent
initial, allocation and inverse random streams. The host executes at most 64
mapped pixels and one completed sample per pixel per dispatch. Completed sample
prefixes (including compensated film sums, AOVs and diagnostics) survive replay;
incomplete samples never overwrite those prefixes. Inverse trials have no total
cap. Only a fully completed image batch is published. This avoids the observed
Windows driver timeout from the former large mapped dispatch, without dropping
unfinished contributions or modifying the waiting-count weight.

The 11-by-7 production queue regression passes bit-identical comparisons for
inverse batches 1/8, cached/uncached execution, individual sample submissions,
64/13 and 33/33/11 pixel tiles, and cancellation preserving Film and AOVs.

The image benchmark compares per-pixel images against independently
seeded PT references and records calibration, actual time, compilation
and queue storage. Output remains incomplete until every run finishes.
Generated measurements and reports are local artifacts, not repository data.

The mapped sample-prefix scheduler also passes a production grid-medium URM
scratch-growth test at depth zero, comparing a 16-spp batch against 5+11 spp
with nonzero volume query statistics and all AOVs. The offscreen mapped caster
selects the actual scheduler while zero depth isolates its publication contract
from inverse estimation. Manifold recording is now pruned for depth below two,
since a receiver plus a caster cannot fit; recording that unreachable program
previously exceeded the compiler's one-million-node expansion limit in this test.

The high-frequency normal fixture places the caster 0.01 units above the
receiver, with the camera inside the gap. Its spatial benchmark uses a 0.5-unit
view. At the original unit separation the diffuse cone filtered every periodic
normal field to its coarsest mip, so that earlier fixture did not test surviving
high-frequency variation and is not used for the final spatial comparison.
The subsequent profiling audit also found that these generated caster quads
had no authored UVs. Measurements predating `7ba84ea` therefore did not test
spatially varying normal maps even at this smaller separation. The corrected
fixture authors continuous UVs on every caster, including both mixed-map halves;
performance comparisons must rebuild both the baseline and candidate with it.

### Explicit outer path configurations

The current SMS backend samples a length L uniformly from 1 through
B=min(8, remaining depth), then samples each instance uniformly from the N
eligible casters. Each dielectric chooses reflection/transmission with mass
1/2; conductors choose reflection with mass 1. Consequently the known outer
mass is Q=1/(B*N^L*2^D), where D counts dielectric events. Impossible sequences
remain failed initial samples. Integer rejection sampling avoids modulo bias,
using a separate configuration stream with no effect on later sampler dimensions.

Initial and inverse trials hold this exact configuration and the conditional
microfacet normals fixed. Their area proposal is normalized over the first
requested caster, mixed with full-sphere exploration and endpoint guidance.
A successful root receives waiting weight K/Q, with E[K | configuration, root]
=1/p. The light and conditional-normal densities remain separate factors.
Allocation probes keep their independent global exploratory distribution on
both SMS and PT; they do not reuse the inverse trials or insert a random PDF
estimate into a power heuristic.

Tracing stops after the requested number of actual events, so a fixed-position
endpoint before another eligible caster is supported. Null interfaces do not
consume events. The configuration's events override exploratory seed bits and
remain unchanged throughout local Newton and direction polish. Configuration
mismatches, extra requested events and exhausted depth remain sampling failures.

The production configuration sampler is checked against all twelve discrete
configurations of a two-caster, two-depth model in both interpreter and Vulkan,
including its nonuniform event masses and a non-power-of-two rejection loop.
A separate eight-seed hierarchical model validates Q, conditional waiting and an
independent complementary probe law. Analytic plane tests exercise finite
endpoints before another caster, fixed events, mismatched instances and depth
zero/one/two. The smooth, rough and mapped production queue tests pass,
including cancellation, split submissions, tile sizes and cache/statistics
variants with bit-identical completed films. The point, spot, directional and
environment regressions and all three constant-roughness energy cases pass.

### Shared solver execution and rough-path allocation

Initial selection, allocation probes and inverse trials now use the same
recorded solver site for both mapped and unmapped chains. This preserves their
separate RNG streams and the resumable inverse counter while avoiding three
copies of the unmapped solver program. The 2x2 solver's residual-only line
search no longer constructs unused normal derivatives; its Newton blocks
retain the analytic derivatives.

At this historical checkpoint, rough paths used one independent allocation
probe on both PT and SMS, while entirely smooth chains retained 32. This was
temporarily superseded by the single-probe policy for all chains described below; the final curved-allocation update restores 32 for smooth backends. For global
per-trial hit probability r and this shared path-dependent count m, the allocation mean is
h=1-(1-r)^m. SMS contributes f*h in expectation, PT contributes f*(1-h), and
zero-support paths remain entirely with PT. This changes allocation variance
and cost, not the conditional inverse waiting law. Delta endpoints with a
smooth final caster still receive the full SMS estimate over supported roots.
There is no trial cap, weight clamp or renormalization of failed inverse trials.

The queue also reports session-wide inverse-resume dispatches using a separate
pending flag. This distinguishes actual inverse waits from mapped sample-prefix
and URM scratch retries, and avoids treating the final tile's maximum wait as
an image-wide statistic. Cancellation preserves already published pixels; the
counter describes observed scheduling work rather than accepted contributions.

The energy-test helper accumulates completed inverse jobs over all submitted
batches, rather than requiring the final batch to contain a gated root.

Smooth and mapped production queue
regressions pass all six schedules, including cancellation and AOV publication;
the rough queue, three constant-roughness energy cases, endpoint suite and
block solver regressions pass as well. The finite model checks both uniform
32-probe and shared path-dependent 1/32-probe allocation over eight seeds.

### Session statistics and mapped URM at nonzero depth

The next implementation checkpoint replaces final-tile inverse readback with
aggregation before every tile is reused. Counts, maximum waiting time and a
64-bin floor(log2(K)) histogram are published transactionally with the completed
batch, with separate session totals. Cancellation retains the previous published
statistics. The histogram reports bounded ranges, not exact percentile values.

`--manifold-statistics` (scene field `integrator.manifold_statistics`) enables
executed ray-query counts, solve outcomes by failure category, solve counts by
initial/allocation/inverse/PT-allocation phase, and root matches/comparisons.
Executed work includes retries and cancellation; accepted inverse counts do not.
Instrumentation consumes no random numbers. It adds buffer traffic and readback,
so performance measurements leave it disabled and use separate diagnostic runs.
The render record includes these fields alongside existing compile/render timings.
Counters detect overflow rather than wrapping silently.

The `sms_urm_scattering` Vulkan regression uses visible mapped rough glass,
a diffuse receiver, a point emitter and an absorbing density grid at depth two.
It compares 32 spp against 13+19 spp with bit-identical beauty/AOV output and
volume counters, requires nonzero radiance and actual inverse continuation, and
checks numerical status. The original depth-zero publication test remains a
separate scratch/prefix regression. This establishes one real mapped-volume
combination, not exhaustive coverage of all scattering media and map types.

### Allocation and mapped scheduling cost

At that historical checkpoint the optimization used one independent allocation probe for smooth
as well as rough PT-supported paths; see the final curved-allocation update below for the current policy. Both SMS and PT use the same complementary
law; only the allocation probability changes. Delta endpoints unsupported by
PT retain their full SMS assignment, and inverse waiting remains unbounded.
The finite probability regression covers the previous 32-probe law, the mixed
32/1 law, and the new one-probe law across eight seeds.

At this checkpoint mapped tiles allowed 256 active pixels (a 16x16 dispatch), still constrained
by the queue byte budget and completed-sample prefixes. No queue entry is
discarded to meet a scheduling limit.

### Reject geometrically incompatible mapped events early

Mapped residual evaluation now checks the geometric hemispheres of each fixed
event before evaluating texture constraints and backtracking. Reflection keeps
the two directions on the same side; transmission places them on opposite
sides. Finite and directional endpoints use their own outgoing direction, and
reversing the geometric normal does not change the result. This changes trial
failure/convergence basins, not the event probabilities or inverse weighting;
initial, inverse and independent allocation trials run the identical solver.
An infeasible current iterate fails immediately, even if motion along the same
instance could lead to a feasible root. An infeasible backtracking candidate
instead reduces the step and tries again. Non-grazing physical roots retain
geometrically feasible neighborhoods within their surface pieces; this alone
is not a proof of positive proposal/convergence probability for every root.
Existing floating-point, projection and root-identity limitations remain.

The mapped energy suite contains a reflection fixture whose black blocker
removes direct receiver-to-light illumination, so its reference checks
the reflected contribution rather than a much brighter direct term.

### Implementation limits

SMS remains explicitly enabled. The queue uses dense replay with persistent
sample prefixes, not a compact standalone solver queue. The mapped+URM
regression covers an absorbing grid, not all scattering media. Volumetric
emission endpoints remain with PT; mixed materials and actual displacement
remain outside this extension. Floating-point precision, finite solver
tolerances and root identity remain numerical limitations.

### Color-only textures and reference implementation comparison

Seed classification no longer lets color-only checker, image or texture-graph
references select the mapped backend or enable the offset-normal random stream.
Only normal, bump and roughness maps do so. This is a defensive classification
fix, not a measured production speedup: `upload_materials` rejects all three
color forms on both Conductor and Dielectric. Reflectance color is supported
only on CoatedConductor, which is not an eligible manifold caster. A synthetic
HostScene passed directly to seed preparation can exercise the old condition,
but that input cannot pass the ordinary rendering resource preparation.

The references inspected for this correction are the pinned
[official SMS implementation](https://github.com/tizian/specular-manifold-sampling/blob/1f0e40342a8760450d5aa6202ea096feaa70256a/src/librender/manifold_ms.cpp)
and [Cycles MNEE](https://github.com/blender/cycles/blob/a456b761034dda42c32eef9f4aae0fa5a5c9f604/src/kernel/integrator/mnee.h).
SMS separates `newton_solver` from `specular_reflectance` and chooses offset
normals from roughness; Cycles evaluates closure weight in
`mnee_eval_bsdf_contribution`. These support separating directional constraints
from throughput. Their implementations are not copied. Supporting new caster
color parameters would additionally require ordinary ray-cone filtering during
path replay; this correction does not add that material feature or remove its upload validation.

The SMS reference validates geometric reflection/refraction hemispheres after
convergence. Our early guard remains a different convergence-domain policy,
with the limits described above; sharing it between trials establishes matching
trial laws, not a global root-coverage proof. No change to that guard or claim
of improved curved-root coverage is made by this color-only correction.

Regression coverage distinguishes synthetic seed classification from valid
rendering. Tests check all three rejected caster-color forms on both conductor
and dielectric, all five supported constraint-map fields, and valid textured
receivers/coated conductors that must not select mapped SMS. Production smooth
and rough SMS runs compare high-frequency receiver checker/image/graph colors
pixelwise against their filtered mean, alongside ordinary PT. Direct lighting
is blocked and actual inverse jobs and one-trial queue continuation are required.
A different fallback color prevents accidentally ignoring the texture from
passing the comparison. These tests establish eligibility and rendering
compatibility, not a performance improvement on mapped normal/roughness scenes.
The configuration tests passed on interpreter and Vulkan; `sms_color` passed
all 18 production renders on Vulkan (8x8, 32 spp). The completed inverse-job
counts were 548 for smooth and 392 for rough casters, unchanged across color
forms and trial batch sizes. The application build and clang-format check passed.

### Integer waiting time and floating-point weight

The persistent waiting counter K is a pair of 32-bit words and the histogram
uses integer counts. Weight evaluation converts it to float as
`float(high) * 2^32 + float(low)` and stores Q/K before dividing the contribution
by that value. Every integer through 2^24 is representable; beyond that range
some low bits are rounded, with further rounding in the division. Integer
counter precision therefore does not imply exact weight arithmetic.

For IID geometric waiting, the identity is E[K]=1/p, not E[1/K]=p. In fact, for
0<p<1, E[1/K]=-p*log(p)/(1-p). The estimator uses the former identity, with
conditional waiting weight K/Q. Float rounding is an additional numerical
limitation, even below 2^24 for non-exact divisions; there is no trial cap,
contribution clipping or renormalization in this correction.

### Bounded multi-sample mapped dispatches

The profiled scheduler uses 32x32 tiles and at most four completed samples per
lane per dispatch, subject to the existing queue byte budget. Each complete
sample stores its film, compensated residual, AOV, numerical status and volume
counter prefix before the next sample starts. A subsequent inverse or URM wait
leaves that checkpoint untouched. Candidate buffers are still published only
after the whole requested batch completes; cancellation restores the prior
published batch. Trial batches, random substreams, event/configuration masses,
allocation probes and inverse waiting weights are unchanged.

The mapped queue regression uses a 35x31 image, crossing the default tile
boundary and exercising a short tail tile, non-aligned rows, smaller byte
budgets, split sample submissions, instrumentation and cancellation. Its GPU
fixture check verifies interpolated UVs, positive texture footprints and actual
normal variation rather than relying on texture metadata alone.

This larger cancellation test exposed stale inverse-statistics entries when
the cancelled batch and subsequent batch used different tile strides. Readback
now visits only active slots and requires each key to match that slot's exact
sample and pixel, rather than merely falling inside the batch ranges. Rendering
already checked keys before using cached contributions; this fixes duplicate
logical job/trial counts without changing the estimator.

### Zero input columns in the mapped Jacobian

Only the current vertex position and the preceding vertex's position/cone
change the current mapped normal and roughness inputs. The current outgoing
cone and all following-vertex coordinates have zero input differentials for
this texture calculation. The mapped solver skips rebuilding geometry and
texture differentials for these columns: two evaluations at the first vertex,
at most six elsewhere, instead of twelve. It still evaluates every angular
and cone constraint column, including the following vertex's effect on the
outgoing direction. There is no residual approximation, cached cross-trial
normal, changed convergence tolerance or new random draw.

The profiling driver supports an isolated `constraints` mode. Each timing
submission repeats 64 dispatches of 8192 vertices and reports milliseconds per
dispatch; one warmup submission is discarded and seven are retained. These
microbenchmarks include output writes and are not a measured fraction of
production rendering time. The separate production runs retain full pixels,
inverse totals, executed solve/ray counts and GPU/CPU timings. Instrumented
timings are kept separate from ordinary rendering comparisons.

### Curved allocation and redundant solve work

The current policy uses 32 independent global allocation probes for smooth
backends, stopping at the first match; rough and mapped backends use one.
Both SMS and PT call the same policy. For per-trial root probability r, their
expected allocation weights are h=1-(1-r)^32 and 1-h on smooth paths. The
configuration-conditioned initial proposal and inverse distribution are
unchanged, and the inverse waiting time is still unbounded. Render records
include both counts. Smooth vertices in a scene using the rough/mapped backend
also use that backend's one-probe policy on both sides.

A topology mismatch (instance/event sequence) cannot reach the required root
under fixed-topology Newton. Allocation trials now reject that mismatch before
Newton, without removing the failed trial's probability mass. PT reconstructs
its transfer Jacobian only after a probe matches its direction and topology;
orientation and mapped-piece checks still participate in final root identity.
Smooth Newton records each constraint once per iterate for both residual and
block elimination, while backtracking keeps residual-only evaluations.

For smooth backends without null/medium interfaces or cutouts, an initial
solved path checks the same offset visibility segments as ordinary incident
radiance before allocation. This removes exact-zero occluded connections, such
as a single transmission into a closed sphere with an omitted exit. It does
not test initial seeds for visibility before Newton, change the inverse trial
solver, or reject unfinished waiting jobs. Scenes requiring interface/cutout
traversal retain the original evaluation path. Geometry visibility is distinct
from volumetric attenuation, which remains in ordinary incident radiance.

The numerical limits described above still apply. In particular, the inverse
identity is E[K]=1/p; the integer counter does not eliminate float weighting
error, and shared trial laws do not establish universal solver root coverage.
