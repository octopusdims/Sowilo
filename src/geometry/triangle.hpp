#pragma once
#include "geometry/resources.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl {
inline Float3 abs3(V3 v) {
    return make_float3(absolute(extract<0>(v)), absolute(extract<1>(v)), absolute(extract<2>(v)));
}
inline Float3 max3(V3 a, V3 b) {
    return make_float3(maximum(extract<0>(a), extract<0>(b)), maximum(extract<1>(a), extract<1>(b)),
                       maximum(extract<2>(a), extract<2>(b)));
}
inline Float absolute_max(V3 v) { return maximum_component(abs3(v)); }
struct Affine {
    Float4 x, y, z;
    [[nodiscard]] Float3 vector(V3 p) const { return make_float3(dot3(xyz(x), p), dot3(xyz(y), p), dot3(xyz(z), p)); }
    [[nodiscard]] Float3 translation() const { return make_float3(extract<3>(x), extract<3>(y), extract<3>(z)); }
    [[nodiscard]] Float3 point(V3 p) const { return vector(p) + translation(); }
    [[nodiscard]] Float3 abs_vector(V3 p) const {
        return make_float3(dot3(abs3(xyz(x)), p), dot3(abs3(xyz(y)), p), dot3(abs3(xyz(z)), p));
    }
    [[nodiscard]] Float3 transpose_vector(V3 p) const {
        return scale(xyz(x), extract<0>(p)) + scale(xyz(y), extract<1>(p)) + scale(xyz(z), extract<2>(p));
    }
};
inline Affine affine(const runes::Buffer<runes::float4> &rows, U instance) {
    return {rows->read(instance * affine_rows), rows->read(instance * affine_rows + 1u),
            rows->read(instance * affine_rows + 2u)};
}
inline UInt triangle_index(const GeometryResources &scene, const Hit &hit) {
    return scene.instance_offsets->read(hit.instance_index) + hit.primitive_index;
}
struct WorldTriangle {
    UInt3 indices;
    Float3 a, b, c; // Shared object-space positions.
    Affine transform;
    Float3 e1, e2; // World-space edges, unaffected by translation rounding.
    [[nodiscard]] Float3 point(F b1, F b2) const {
        return transform.point(scale(a, 1.f - b1 - b2) + scale(b, b1) + scale(c, b2));
    }
    [[nodiscard]] Float3 normal() const {
        const auto n = cross3(e1, e2);
        return scale(n, 1.f / sqrt(dot3(n, n)));
    }
};
inline WorldTriangle world_triangle(const GeometryResources &scene, U instance, U primitive,
                                    const runes::Float *shutter = nullptr) {
    const auto indices = scene.triangles->read(scene.instance_offsets->read(instance) + primitive);
    const auto a = scene.positions->read(extract<0>(indices)), b = scene.positions->read(extract<1>(indices)),
               c = scene.positions->read(extract<2>(indices));
    const auto base_transform = affine(scene.transforms, instance);
    Var<runes::float4> x = base_transform.x, y = base_transform.y, z = base_transform.z;
    if (!scene.velocities.empty() && shutter) {
        const auto offset = scale(scene.velocities->read(instance), *shutter);
        x.store(pack(xyz(x.load()), extract<3>(x.load()) + extract<0>(offset)));
        y.store(pack(xyz(y.load()), extract<3>(y.load()) + extract<1>(offset)));
        z.store(pack(xyz(z.load()), extract<3>(z.load()) + extract<2>(offset)));
    }
    const Affine transform{x.load(), y.load(), z.load()};
    return {indices, a, b, c, transform, transform.vector(b - a), transform.vector(c - a)};
}
// Conservative reconstruction, affine-transform and native traversal bounds.
// The device regression suite exercises normal and grazing ray offsets; these
// floating-point estimates are not a cross-vendor traversal guarantee.
inline Float3 triangle_position_error(const GeometryResources &scene, U instance, const WorldTriangle &t, V3 position) {
    const auto object_bound = max3(abs3(t.a), max3(abs3(t.b), abs3(t.c)));
    const auto world_bound = t.transform.abs_vector(object_bound) + abs3(t.transform.translation());
    const auto extent = 2.f * maximum(absolute_max(t.b - t.a), absolute_max(t.c - t.a));
    const auto inverse = affine(scene.inverses, instance);
    const auto base = scale(world_bound, gamma(7) + gamma(4)) +
                      t.transform.abs_vector(splat(extent * gamma(3)) + scale(abs3(inverse.translation()), gamma(4)));
    return base + scale(scene.traversal_error->read(instance), absolute_max(position));
}
} // namespace sowilo::dsl
