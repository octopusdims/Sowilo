# Manifold next-event estimation

`--mnee` connects surface or volume scattering vertices to triangle area lights
through smooth conductor reflections, dielectric transmissions, or chains that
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

The deterministic seed bank contains the direct light direction and five points
per eligible caster instance: its object-space bounds center and four triangle
centroids selected at surface-area quantiles. Stored points follow instance
transforms and translation motion; a point coinciding with the receiver uses
the direct direction. There is no cap on the number of caster instances.

For each sampled light point, one of the `N` seeds is chosen uniformly using a
separate sampler draw, independent of light selection. If `k` seeds converge to
the same root, its selection probability is `k / N`, so its contribution is
multiplied by `N / k`. Duplicate seeds count toward `k`; failed seeds retain their
probability mass. Counting multiplicity replays the finite bank, so this work
grows with the number of caster instances.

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
roughness maps. Rough scattering, dielectric reflection and mixed caster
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
