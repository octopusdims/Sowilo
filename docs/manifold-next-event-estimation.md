# Manifold next-event estimation

`--mnee` enables refractive caustic connections from surface or volume scattering
vertices to triangle area lights. It is off by default and is recorded as `mnee`
in the render configuration and JSON output.

```sh
sowilo ../Sowilo-scene/scenes/volumetric-caustic/scene.json --mnee --depth 8 --spp 256 --film exr
```

The method follows the refractive connection approach of Hanika, Droske and
Fascione, [Manifold Next Event Estimation (2015)](https://doi.org/10.1111/cgf.12681).
Sowilo implements smooth dielectric transmission with a two-dimensional shooting
solver; it does not implement the paper's rough-transmission extension.

## Connections and weights

For a sampled area-light point, the solver starts from the direction toward that
point and traces the refractive chain. Exact Snell ray differentials propagate
the derivative of the final endpoint with respect to the initial direction.
A two-dimensional Newton solve with backtracking moves that endpoint onto the
sampled light point.

The endpoint Jacobian maps local solid angle at the receiver to area on the
emitter. Its geometric factor is `1 / abs(det(J))`. The contribution combines
this factor with the receiver's BSDF or phase function, the light sampling
probability, dielectric transmission and medium transmittance along the path.

Terminal area-emitter contributions are partitioned between MNEE and path
tracing. When path tracing reaches an area light through an eligible chain, it
repeats the same deterministic solve from the saved receiver to that light
point. MNEE owns the contribution only when the solve reproduces that path;
path tracing retains alternate roots and connections the solver does not find.
This avoids adding the same refractive connection twice.

`--depth` retains its count of real surface and volume scattering events.
Refractive connections must fit the remaining event budget. Null medium
interfaces consume no depth; ordinary dielectric surfaces consume one event
even when their relative IOR is exactly one.

## Scope

Caustic casters use smooth dielectric transmission without normal, bump or
roughness maps. A relative IOR of exactly one permits roughness and roughness
maps because transmission does not bend. Mirror and mixed caster materials
remain with the existing path tracer.

Scenes containing any alpha cutouts disable MNEE for the entire scene, keeping
visibility filtering consistent between connections and path ownership.
Point, spot, directional and environment lights, and volumetric emission
endpoints, retain their existing PT/NEE estimators. Volume scattering vertices
can receive MNEE caustics from area lights.

The solve uses finite FP32 tolerances and finds a local root, not every possible
specular path. It is not a global all-roots solver; paths outside its selected
root remain sampled by path tracing.
