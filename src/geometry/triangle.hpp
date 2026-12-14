#pragma once
#include "geometry/resources.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl {
inline Float3 abs3(Float3 v) {
    return make_float3(abs_preserve_negative_zero(v.x), abs_preserve_negative_zero(v.y),
                       abs_preserve_negative_zero(v.z));
}
inline Float3 max3(Float3 a, Float3 b) { return make_float3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
inline Float absolute_max(Float3 v) { return maximum_component(abs3(v)); }
struct Affine {
    Float4 x, y, z;
    [[nodiscard]] Float3 vector(Float3 p) const {
        return make_float3(dot(x.xyz(), p), dot(y.xyz(), p), dot(z.xyz(), p));
    }
    [[nodiscard]] Float3 translation() const { return make_float3(x.w, y.w, z.w); }
    [[nodiscard]] Float3 point(Float3 p) const { return vector(p) + translation(); }
    [[nodiscard]] Float3 abs_vector(Float3 p) const {
        return make_float3(dot(abs3(x.xyz()), p), dot(abs3(y.xyz()), p), dot(abs3(z.xyz()), p));
    }
    [[nodiscard]] Float3 transpose_vector(Float3 p) const { return x.xyz() * p.x + y.xyz() * p.y + z.xyz() * p.z; }
};
inline Affine affine(const runes::Buffer<runes::float4> &rows, UInt instance) {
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
    [[nodiscard]] Float3 point(Float b1, Float b2) const {
        return transform.point(a * (1.f - b1 - b2) + b * b1 + c * b2);
    }
    [[nodiscard]] Float3 normal() const {
        const auto n = cross(e1, e2);
        return n * (1.f / sqrt(dot(n, n)));
    }
};
inline WorldTriangle world_triangle(const GeometryResources &scene, UInt instance, UInt primitive,
                                    const runes::Float *shutter = nullptr) {
    const auto indices = scene.triangles->read(scene.instance_offsets->read(instance) + primitive);
    const auto a = scene.positions->read(indices.x), b = scene.positions->read(indices.y),
               c = scene.positions->read(indices.z);
    const auto base_transform = affine(scene.transforms, instance);
    Var x = base_transform.x, y = base_transform.y, z = base_transform.z;
    if (!scene.velocities.empty() && shutter) {
        const auto offset = scene.velocities->read(instance) * *shutter;
        x = pack(x.xyz(), x.w + offset.x);
        y = pack(y.xyz(), y.w + offset.y);
        z = pack(z.xyz(), z.w + offset.z);
    }
    const Affine transform{x, y, z};
    return {indices, a, b, c, transform, transform.vector(b - a), transform.vector(c - a)};
}
// Conservative reconstruction, affine-transform and native traversal bounds.
// The device regression suite exercises normal and grazing ray offsets; these
// floating-point estimates are not a cross-vendor traversal guarantee.
inline Float3 triangle_position_error(const GeometryResources &scene, UInt instance, const WorldTriangle &t,
                                      Float3 position) {
    const auto object_bound = max3(abs3(t.a), max3(abs3(t.b), abs3(t.c)));
    const auto world_bound = t.transform.abs_vector(object_bound) + abs3(t.transform.translation());
    const auto extent = 2.f * max(absolute_max(t.b - t.a), absolute_max(t.c - t.a));
    const auto inverse = affine(scene.inverses, instance);
    const auto base = world_bound * (gamma(7) + gamma(4)) +
                      t.transform.abs_vector((extent * gamma(3)) + abs3(inverse.translation()) * gamma(4));
    return base + scene.traversal_error->read(instance) * absolute_max(position);
}
} // namespace sowilo::dsl
