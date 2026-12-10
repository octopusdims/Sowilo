# General layered materials

The `layered` surface is a local parallel stack of arbitrary finite length. See
[scene syntax](scenes.md) for the input contract. All dimensions inside a slab
are optical. Extinction is one and albedo supplies the scattering fraction.
RGB and spectral modes share the leaf BSDF formulas and local UV lookup.
Spectral mode evaluates the slab albedo and both layer walks at the camera
path's wavelength. The stack uses geometric optics with fixed interface IORs.

## Transport and composition

The path-space model follows [Guo et al., A Statistical Framework for Efficient
and Unbiased Rendering of Layered Materials (2018)](https://projects.shuangz.com/layered-sa18/).
`layered_walk.hpp` interprets immutable node, interface-index and slab buffers.
Its private stack stores active composition frames, not internal bounces. Host
validation sizes this stack from the acyclic material graph. More interfaces
change buffer contents and loop execution, not generated shader bodies. Mix
decisions are sampled again at every visit, including repeated visits from an
internal reflection. Matching active Mix occurrences in two prefixes have their
probability divided out once at the connection.

An analog walk samples interface reflection/transmission and HG free flights
until it exits either side. Collision albedo, absorption and the existing
leaf throughput weights accumulate directly. After four non-identity scattering
events, roulette uses `clamp(max(beta) * eta^2, .05, .95)` in radiance mode and
`clamp(max(beta), .05, .95)` in importance mode. Survivors divide by that
probability. Index-matched straight-through interfaces are identity operations;
they do not spend a roulette event. There is no internal path-length cutoff.
The integrator's ordinary scene-bounce limit is independent of these steps.

For continuous interfaces, evaluation implements the transmission-only reverse
suffix construction and connection exclusions of [Gamboa et al., An Efficient
Transport Estimator for Complex Layered Materials (2020), section 4.1](https://diglib.eg.org/bitstream/handle/10.1111/cgf13936/v39i2pp363-371.pdf).
A surface connection is made at the final reflection, a volume connection at
the final collision, or at the first interface for paths with neither event.
Connections at other transmitted events are excluded to avoid duplicates.

If any reachable interface can be singular, evaluation instead uses a two-ended
Guo-style construction with a unique split at the **last continuous event**.
The reverse suffix accepts only delta events, including reflections. Forward
prefixes can contain arbitrary mixtures of delta and continuous scattering.
Thus continuous paths behind specular chains remain in evaluation; all-delta
paths contribute only through sampling. This is a particular unbiased path
partition, not a reproduction of every bidirectional strategy or heuristic in
the paper. It can have higher variance than a full strategy mixture.

Reverse prefixes are replayed from an independent seed at each forward event.
Storage is bounded by material-graph depth, with no fixed vertex buffer or tail
truncation. Worst-case evaluation work is proportional to the product of the
two sampled path lengths. Textured roughness conservatively enables the delta
construction if zero is possible. Very reflective or deeply scattering stacks
can be expensive; no paper speedup is assumed.

Connections use geometric projected solid angle. A reverse surface event
converts the leaf's shading-normal measure to the adjoint geometric measure;
the connection converts back to the outer Evaluation cosine convention.
Geometric normals still determine interface sides. Legacy coated surfaces are
lowered to mirrored two-interface stacks, preserving their opaque, two-sided
normal-map convention. New stacks have a genuinely directed layer order.

## PDFs, MIS and scene boundaries

`Scatter::weight` is the complete throughput multiplier. Layered `pdf` is empty
because the marginal direction density is not computed. `event_measure` records
continuous or discrete support independently, and `mis_density` supplies
`q(wi)=abs(dot(ng,wi))/(2*pi)` for continuous events. Delta events do not compete
with continuous light proposals. Ordinary analytic leaves retain their exact
PDFs and fast path.

For a light density p, complementary power weights `p^2/(p^2+q^2)` and
`q^2/(p^2+q^2)` sum to one pointwise. The light estimator divides by p; the
material estimator uses its already-complete path weight. No term divides by q.
Independence between direction selection and stochastic evaluation is essential.
Surface lights, environment hits and volume-source connections use this same
contract. As usual, a continuous light sampler cannot replace the all-delta
component of a BSDF estimator.

Only an external transmission updates the scene medium. Internal interface
crossings are private to the solver. The net exit/entry IOR is returned for
transmission and one for reflection; explicit scene medium IORs are checked at
load/upload time. Nonfinite path arithmetic sets the existing numerical failure
bit rather than being reported as absorption.

## Reproducible checks

`sowilo_layered_tests` runs on Interpreter and every configured native backend.
It covers single-interface leaf equivalence, both sides, 1/2/3/64/256 interfaces,
Beer absorption, the smooth glass reflection series, diffuse transmission
series, conservative scattering, thin dielectric, smooth metal, plastic,
Mix/nesting/legacy coats, mapped normals, net IOR, adjoint reciprocity and proxy
MIS means. The FP64 oracle in `tests/layered_reference.hpp` has independent
Fresnel, free-flight and random-number code and compares angular bins.
Statistical tolerances use six combined standard errors plus `1e-4`.
Deterministic identity stacks use up to four seeds per side. Continuous
evaluation retains the full statistical stream; purely discrete roots have
explicit zero-continuous-component checks. Packing the tested lanes preserves
the original stochastic indices and seeds.

```powershell
cmake --build --preset windows
ctest --test-dir build/windows -C Release --output-on-failure -R 'sowilo\.(layered|coating|material|path_sample_trace)\.'
build/windows/Release/sowilo_layered_tests.exe vulkan 262144
```

The longer run checks a one-percent standard-error bound for the principal
glass, diffuse transmission and scattering-furnace energy measurements. The
ordinary tests use smaller budgets, particularly on Interpreter. Renderer
regressions additionally exercise point and area lights, environment MIS,
volume emission, explicit scene media and random-stream consumption. CPU-only
consumers can use the graph validation and records without Runtime.
