# Ray origins and finite-precision geometry

Sowilo reconstructs hit positions from a transformed triangle origin and edges
while the native acceleration structure intersects object-space vertices through
instance transforms. A position-only epsilon misses rounding error from the triangle's
extent and traversal transforms. In particular, a large ground triangle can
self-shadow even when its hit point is close to the origin.

`geometry/triangle.hpp` combines two nonnegative world-space error terms:

- A base bound computed from the local triangle and instance transforms covers
  vertex transformation, barycentric reconstruction, native triangle intersection,
  and the translation part of native world-to-object error.
- The uploaded per-instance `traversal_error` coefficient multiplies
  `max(abs(world_position))` for the remaining world-to-object error.

The bounds use FP32 `gamma(n) = n*u/(1-n*u)`, where `u=2^-24`: seven operations for
the shading position, four for transforms, and three for native intersection.
The intersection contribution uses twice the largest object-space edge extent,
including its effect along every coordinate. Absolute matrix products propagate
these bounds through nonuniform scale and shear. This is a conservative
whole-triangle estimate; it deliberately does not assume fused arithmetic or
reuse a camera-distance epsilon.

The geometric normal projects the combined error into an outward displacement.
The final coordinates move to the next representable float in that direction.
Connection rays apply the same construction at both endpoints; their target
error also includes the absolute origin and direction magnitudes. Their
unnormalized direction retains `t_max=next_float_down(1)`. MIS distances always
use the original surface positions.

The error sources follow NVIDIA's
[self-intersection analysis](https://developer.nvidia.com/blog/solving-self-intersection-artifacts-in-directx-raytracing/).
Hardware intersection constants are not specified uniformly across vendors.
Validate these coefficients on each native Vulkan or Metal device; they are not
a proved guarantee for every driver. Backend support does not establish the
validity of these bounds without native regression results.

## Regression scenarios

`mega_path_tests`, run through the `.vulkan` and `.metal` CTest entries, traces
65,536 deterministic samples over a 200-unit plane.
The current offset must avoid false self-occlusion and preserve the analytic
unit-Lambert estimate. The position-only comparison method need not fail on
every GPU. Tests also cover tiny/large geometry, mirrored nonuniform scale,
shear, both normal directions, grazing rays and nearby blockers; offsets are
bounded relative to geometry size.

Analytic environment-lit Lambert transport, terminal emission depth and exact
FP32 accumulation across batch sizes and threadgroup shapes are independent
integrator regressions. Record actual device results and commit revisions in
ignored `out/`; historical numerical observations remain in their original
external evidence archive.
