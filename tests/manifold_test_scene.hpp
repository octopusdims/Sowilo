#pragma once
#include "integrator/manifold_lighting.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "test_device.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace sowilo::test::manifold_fixture {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace gpu = sowilo::gpu;

constexpr Vec3 albedo{.6f, .8f, 1.f}, emission{2.f, 1.f, .5f};
constexpr std::array<double, 3> metal_eta{.2, .8, 1.4}, metal_k{3.5, 2.3, 1.7};

inline void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

inline void near(double actual, double expected, const std::string &message, double tolerance) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * std::abs(expected),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}

inline void radiance_near(Vec3 actual, Vec3 expected, const std::string &message, double tolerance) {
    near(actual.x, expected.x, message + "/red", tolerance);
    near(actual.y, expected.y, message + "/green", tolerance);
    near(actual.z, expected.z, message + "/blue", tolerance);
}

inline HostScene two_mirrors() {
    HostScene host;
    host.camera = {{0, 0, .2f}, {0, 0, 0}, {0, 1, 0}};
    host.camera.kind = CameraKind::Orthographic;
    host.camera.orthographic_scale = 1e-4f;
    host.materials.push_back({.name = "metal",
                              .kind = MaterialKind::Conductor,
                              .eta = {.2f, .8f, 1.4f},
                              .k = {3.5f, 2.3f, 1.7f},
                              .roughness = 0.f});
    host.materials.push_back({.name = "receiver", .kind = MaterialKind::Matte, .color = albedo});
    host.materials.push_back({.name = "black", .kind = MaterialKind::Matte, .color = {}});
    host.meshes.push_back(make_quad_mesh({-1, -1, .1f}, {-1, 1, .1f}, {-1, 1, 1.9f}, {-1, -1, 1.9f}));
    host.meshes.push_back(make_quad_mesh({1, 1, .1f}, {1, -1, .1f}, {1, -1, 1.9f}, {1, 1, 1.9f}));
    host.instances.push_back({.name = "left mirror"});
    host.instances.push_back({.name = "right mirror", .mesh_index = 1u});
    host.meshes.push_back(make_quad_mesh({-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}));
    host.instances.push_back({.name = "receiver", .mesh_index = 2u, .material_index = 1u});
    host.meshes.push_back(make_quad_mesh({-.2f, -.2f, 2}, {-.2f, .2f, 2}, {.2f, .2f, 2}, {.2f, -.2f, 2}));
    host.emitters.push_back({"area", emission, false});
    host.instances.push_back({.name = "area", .mesh_index = 3u, .material_index = 2u, .emitter_index = 0u});
    return host;
}

// Independent complex-amplitude Fresnel equations, with no renderer BSDF calls.
inline double fresnel(double cosine, unsigned channel) {
    const std::complex<double> n{metal_eta[channel], metal_k[channel]};
    const auto ct = std::sqrt(1. - (1. - cosine * cosine) / (n * n));
    const auto rs = (cosine - n * ct) / (cosine + n * ct);
    const auto rp = (n * cosine - ct) / (n * cosine + ct);
    return .5 * (std::norm(rs) + std::norm(rp));
}

inline std::array<double, 3> mirror_integrand(double x, double y, bool glass = false) {
    std::array<double, 3> result{};
    for (double plane : {-1., 1.}) {
        // Unfold the reflection: the source's virtual image lies behind x=plane.
        const double image_x = 2. * plane - x;
        const double distance2 = image_x * image_x + y * y + 4.;
        const double distance = std::sqrt(distance2), t = plane / image_x;
        check(t > 0. && t < 1. && std::abs(t * y) < 1. && 2. * t > .1 && 2. * t < 1.9,
              "analytic reflected ray lies inside its finite mirror patch");
        const double receiver_cosine = 2. / distance;
        const double area_geometry = 2. / (distance2 * distance);
        for (unsigned channel = 0; channel < 3; ++channel) {
            const double ci = std::abs(image_x) / distance;
            const double ct = std::sqrt(1. - (1. - ci * ci) / 2.25);
            const double rs = (ci - 1.5 * ct) / (ci + 1.5 * ct);
            const double rp = (1.5 * ci - ct) / (1.5 * ci + ct);
            const double reflectance = glass ? .5 * (rs * rs + rp * rp) : fresnel(ci, channel);
            result[channel] += receiver_cosine * area_geometry * reflectance;
        }
    }
    return result;
}

inline Vec3 radiance(const std::array<double, 3> &integral) {
    return {static_cast<float>(integral[0] * albedo.x * emission.x / std::numbers::pi),
            static_cast<float>(integral[1] * albedo.y * emission.y / std::numbers::pi),
            static_cast<float>(integral[2] * albedo.z * emission.z / std::numbers::pi)};
}

inline Vec3 quadrature(bool glass = false, bool include_direct = true) {
    constexpr unsigned resolution = 192;
    std::array<double, 3> integral{};
    for (unsigned y = 0; y < resolution; ++y)
        for (unsigned x = 0; x < resolution; ++x) {
            const double u = -.2 + .4 * (x + .5) / resolution, v = -.2 + .4 * (y + .5) / resolution;
            const auto reflected = mirror_integrand(u, v, glass);
            const double direct = include_direct ? 4. / std::pow(u * u + v * v + 4., 2) : 0.;
            for (unsigned channel = 0; channel < 3; ++channel) integral[channel] += direct + reflected[channel];
        }
    for (auto &value : integral) value *= .16 / (resolution * resolution);
    return radiance(integral);
}

} // namespace sowilo::test::manifold_fixture
