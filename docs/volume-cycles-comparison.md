# Cycles implementation comparison, 2026-10-02

This is a source comparison, not a cross-renderer speed benchmark. It compares
Sowilo's reworked source `036480152ad1a97872fc68e7b78b1a936ec6b49c` with two
immutable Blender revisions obtained from the official mirror:

- Blender 5.0.0: `a37564c4df7a9b604809e5192918400e46a0205f`, matching the roadmap's reference.
- Main at inspection: `7a16cbfbd43b14c942d6aba08745711ff6e5258c`, not a release designation.

The main differences are the quality of the illumination estimate, the phase
representation, and the cost and guarantees of spatial bounds. A correct PDF
alone does not make Sowilo's static lighting proxy equivalent to Cycles guiding.

## Material and phase interfaces

Cycles 5.0 already dispatches HG, Rayleigh, Draine and Fournier-Forand through
shared phase evaluation and sampling functions. This is a useful extension
boundary: integrators consume closures instead of knowing each model's
parameters. See the [5.0 phase dispatch](https://github.com/blender/blender/blob/a37564c4df7a9b604809e5192918400e46a0205f/intern/cycles/kernel/closure/volume.h#L31-L67).

Sowilo has separated scalar assets, field bindings, material coefficients and
physical regions. Its extinction query is independent of scattering and phase,
and events cache the complete RGB mixture. However,
[`PhaseKind`](../src/volume/phase_descriptor.hpp) still describes only HG and
dual HG, and [`RuntimePhaseMixture`](../src/volume/runtime_phase.hpp) stores
anisotropy values and calls HG directly. A new phase needs a typed local closure
and central sample/evaluate/PDF dispatch, with proposal moments available only
when supported. The affine guide must not force every future phase to be HG.
This is an extension limitation, not a discovered error in the tested HG PDFs.

The subsequent value/query/phase rework addresses this limitation through
`PreparedScatteringEvent` and `PhaseClosure`, adding Rayleigh and a proposal
first-moment vector. The comparison above describes its pinned baseline.

A field interpreter is not intrinsically the architectural problem: Cycles
also runs SVM instructions with a private evaluation stack. The relevant costs
are the executed program, repeated evaluation and live storage, not whether
there is an interpreter at all. See its [shader dispatch](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_shader.h#L489-L491)
and [SVM stack](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/svm/svm.h#L114-L124).

Cycles also distinguishes cheap extinction evaluation from event closures:
its [shader entry](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_shader.h#L509-L521)
allocates no scattering closures for shadow or extinction-only requests.
Sowilo's RRT/ratio point queries likewise skip spatial albedo, phase and
temperature evaluation. There is still removable overhead:
[`RuntimeTraversalCursor`](../src/volume/runtime_traversal.hpp) prepares a
scattering proxy using albedo range metadata during interval traversal,
including shadow traversal. An extinction-only cursor role could omit that
work; the present implementation does not eliminate every attribute-related
table read.

The subsequent rework adds `QueryRole::Extinction` to the production cursor and
skips the scattering proxy and source metadata in shadow traversal. Mutable
certificates and density caches now belong to each cursor, separately from the
immutable ray geometry. See [the ownership contract](volume-query-architecture.md).

Thermal source semantics intentionally differ. Cycles Principled constructs
blackbody emission from temperature and intensity/tint without multiplying by
local absorption in [its node implementation](https://github.com/blender/blender/blob/a37564c4df7a9b604809e5192918400e46a0205f/intern/cycles/kernel/svm/closure.h#L1386-L1411).
Sowilo follows the roadmap's absorption-based source model, using local
`sigma_a * blackbody(T)` while retaining independent emission. Therefore a
white-albedo thermal test is a Sowilo contract, not a Cycles image-parity test.

## What guiding actually learns and samples

Cycles records traced path segments and converts them into radiance training
samples, with explicit controls for direct illumination and MIS weights, before
adding them to shared OpenPGL sample storage. See the [CPU training path](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/integrator/path_trace_work_cpu.cpp#L437-L459).
It can consequently learn transport that a source-power proxy never observes.
Sowilo's current cache has no such training loop: its affine angular moments
omit visibility, extinction and multiply scattered illumination. A first angular
moment also cannot represent symmetric opposing illumination lobes.

Cycles initializes a local learned distribution and applies an HG product
before sampling it; it also bypasses guiding for almost delta HG parameters.
See [product initialization and sampling](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/guiding.h#L706-L746).
With multiple closures, its main revision selects one by sample weight to form
that product and adjusts the guiding probability accordingly. It does not
construct an exact product with every physical lobe at once. The subsequent
direction PDF combines the guide with the phase-mixture PDF in both sampling
branches and direction evaluation; see [guide preparation](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_shader.h#L87-L153)
and [guided sampling](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_shader.h#L288-L359).
Its [direction evaluation](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_shader.h#L221-L250)
uses the same combined PDF. The [5.0 continuation helper](https://github.com/blender/blender/blob/a37564c4df7a9b604809e5192918400e46a0205f/intern/cycles/kernel/integrator/volume_shader.h#L262-L325)
uses a selected-closure interface, so its code must
not be substituted mechanically for the main revision's mixture interface.

Cycles itself defaults to a 0.5 volume-guiding probability in
[integrator configuration](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/scene/integrator.cpp#L100-L108).
Thus a 50/50 mixture is not intrinsically the earlier Sowilo bug. The harmful
choice was mixing a phase-independent illumination proposal into a sharply
anisotropic phase. The rework conditions its bounded-cost proposal on the
complete scalar phase proposal, retaining the RGB physical evaluation, and
reports its unconditional PDF. That fixes
the identified distribution mismatch without producing a learned radiance
field. Its two measured controls still do not beat physical phase sampling;
see [the measurements](volume-guiding.md#measured-regression-controls).

OpenPGL integration is also not a ready-made Vulkan implementation. At the
inspected revision [path guiding is enabled only in the non-GPU kernel branch](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/features.h#L163-L168),
the Blender [guiding UI requires CPU rendering](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/blender/addon/ui.py#L374-L382),
and activation is gated by [device capability](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/scene/integrator.cpp#L555-L570).
Sowilo would need a GPU sampling representation, training/update ownership and
replay rules, not merely a call to the CPU library.

## Tracking and spatial bounds

Cycles 5.0 already contains weighted delta tracking with local octree segments;
describing it as only fixed-step ray marching would be outdated. The inspected
main retains weighted tracking and a separate ray-marching option. Its sampled
shader bounds may underestimate extinction; the [tracking implementation](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/shade_volume.h#L1426-L1490)
adjusts local null-event coefficients and the sampled-event weight after an
underestimate, explicitly recognizing the resulting bias. That does not repair
the octree or establish a conservative bound for the entire segment.
This is a different guarantee from Sowilo's verified field ranges and signed
RRT residual bounds. Copying that recovery policy would weaken Sowilo's contract.

Sowilo's current composed bounds are safe but potentially loose:
[`volume_arena.cpp`](../src/volume/volume_arena.cpp) combines local density bounds
with the independent extinction field's full range. A bright extinction feature
in one distant area can therefore inflate candidate rates elsewhere. A useful
next optimization is a material-space hierarchy with conservative bounds for
each transformed field over the queried cell, including interpolation support
and background values. The existing global range should remain a safe fallback.
Measure candidate counts, field evaluations, private-memory cost and GPU time
before selecting the refinement depth.

The rework already retains active-region certificates and NanoVDB accessor
state across candidate points, with complete overflow handling. This removes
measured repeated queries, but its 48-byte private allocation per cached region
slot can affect GPU occupancy. A reduction in tree searches alone does not
establish a whole-renderer speedup.

Cycles maintains the current object/shader membership through boundary
[volume-stack updates](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_stack.h#L11-L71).
Sowilo instead queries an additive region tree plus the active boundary-medium
partition and caches certified intervals. These representations have different
activation and overflow contracts; replacing one with the other is not a
mechanical optimization.

For direct-distance sampling, Cycles combines material flags with the selected
light: finite lights can use distance, equiangular or MIS, while distant lights
use distance sampling. See [material policy](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/volume_stack.h#L232-L268)
and [light-dependent selection](https://github.com/blender/blender/blob/7a16cbfbd43b14c942d6aba08745711ff6e5258c/intern/cycles/kernel/integrator/shade_volume.h#L1945-L1965).
This does not validate Sowilo's former scene-wide optical-depth heuristic.

## Recommended next steps

1. Profile the corrected physical-phase baseline. Separate interval traversal,
   null collisions, field evaluation, shadow work and private-memory pressure.
   The subsequent architecture rework adds an extinction-only cursor; measure
   its cost alongside tighter certified material bounds on held-out
   heterogeneous scenes.
2. The subsequent architecture rework implements a typed event-phase closure,
   centralized dispatch and Rayleigh. When adding further models, preserve
   complete overlap PDFs and keep trackers independent of the phase family.
   A proposal must expose its actual first moment or bypass the affine guide.
3. If angular variance remains dominant, prototype radiance training separately
   from the physical medium. Freeze an immutable guide during measurement and
   URM replay; count training, transfer and sampling costs. Retain physical-phase
   support and validate any mixture/product PDF against the actual sampler.
4. Keep `auto` on collision until a direct-distance policy earns activation on
   independent equal-time tests. Cycles' successful integration is not evidence
   for Sowilo's withdrawn optical-depth/light-count thresholds.

The remaining steps are proposals, not claims that this rework implements
learned guiding, arbitrary phase closures or local bounds for independent fields.
Only Sowilo was executed, on Vulkan. No Cycles rendering or cross-renderer
performance comparison was performed. Downloaded official source snapshots and
hash manifests are retained under `out/volume-rework-2026-10-02/cycles-reference`
in the original checkout; they are not vendored into the renderer.
