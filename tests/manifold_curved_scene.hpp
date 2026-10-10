#pragma once
#include "manifold_test_scene.hpp"

namespace sowilo::test::manifold_fixture {
struct Double3 {
    double x, y, z;
    Double3 operator+(Double3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Double3 operator-(Double3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Double3 operator*(double b) const { return {x * b, y * b, z * b}; }
};

inline double dot64(Double3 a, Double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Double3 cross64(Double3 a, Double3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Double3 normalize64(Double3 v) { return v * (1. / std::sqrt(dot64(v, v))); }
inline Double3 double3(Vec3 v) { return {v.x, v.y, v.z}; }
inline Vec3 single3(Double3 v) { return {float(v.x), float(v.y), float(v.z)}; }

inline HostScene curved_glass() {
    HostScene host;
    host.camera = {{0, -3.8f, 2.6f}, {0, 0, .5f}, {0, 0, 1}};
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    host.materials.push_back({.name = "receiver", .kind = MaterialKind::Matte});
    host.materials.push_back({.name = "black", .kind = MaterialKind::Matte, .color = {}});
    Mesh sphere;
    const auto subdivide = [&](auto &&self, Double3 a, Double3 b, Double3 c, unsigned depth) -> void {
        if (depth) {
            const auto ab = normalize64(a + b), bc = normalize64(b + c), ca = normalize64(c + a);
            self(self, a, ab, ca, depth - 1u);
            self(self, ab, b, bc, depth - 1u);
            self(self, ca, bc, c, depth - 1u);
            self(self, ab, bc, ca, depth - 1u);
        } else {
            const auto first = static_cast<std::uint32_t>(sphere.vertices.size());
            for (const auto n : {a, b, c})
                sphere.vertices.push_back(
                    {.position = single3(Double3{0, 0, 1.15} + n * .5), .normal = single3(n), .has_normal = true});
            sphere.triangles.push_back({first, first + 1u, first + 2u});
        }
    };
    for (const double x : {-1., 1.})
        for (const double y : {-1., 1.})
            for (const double z : {-1., 1.}) {
                const Double3 a{x, 0, 0}, b{0, y, 0}, c{0, 0, z};
                if (x * y * z > 0.)
                    subdivide(subdivide, a, b, c, 4u);
                else
                    subdivide(subdivide, a, c, b, 4u);
            }
    host.meshes.push_back(std::move(sphere));
    host.instances.push_back({.name = "glass sphere"});
    host.meshes.push_back(
        make_quad_mesh({-1.5f, -1.5f, .1f}, {1.5f, -1.5f, .1f}, {1.5f, 1.5f, .1f}, {-1.5f, 1.5f, .1f}));
    host.instances.push_back({.name = "receiver", .mesh_index = 1u, .material_index = 1u});
    host.meshes.push_back(
        make_quad_mesh({-.015f, -.015f, 3}, {-.015f, .015f, 3}, {.015f, .015f, 3}, {.015f, -.015f, 3}));
    host.emitters.push_back({"area", emission, false});
    host.instances.push_back({.name = "area", .mesh_index = 2u, .material_index = 2u, .emitter_index = 0u});
    return host;
}

} // namespace sowilo::test::manifold_fixture
