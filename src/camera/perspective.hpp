#pragma once
#include "camera/camera.hpp"
#include "core/dsl_math.hpp"
#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>
#include <runes/raytracing/trace.hpp>
#include <array>
#include <numbers>

namespace sowilo {
inline std::array<runes::float4, 4> perspective_data(const Camera &camera) {
    if (!finite(camera.position) || !finite(camera.target) || !finite(camera.up) ||
        !std::isfinite(camera.fov_degrees) || camera.fov_degrees <= 0.f || camera.fov_degrees >= 180.f)
        throw std::invalid_argument("perspective camera requires finite vectors and a field of view in (0, 180)");
    const auto forward = normalize(camera.target - camera.position);
    // The camera right axis is cross(up, forward); the basis is part of the scene convention.
    const auto right = normalize(cross(camera.up, forward));
    const auto up = normalize(cross(forward, right));
    const auto tangent = std::tan(camera.fov_degrees * std::numbers::pi_v<float> / 360.f);
    return {runes::float4{camera.position.x, camera.position.y, camera.position.z, tangent},
        runes::float4{forward.x, forward.y, forward.z, 0},
        runes::float4{right.x, right.y, right.z, 0},
        runes::float4{up.x, up.y, up.z, 0}};
}
} // namespace sowilo

namespace sowilo::gpu {
struct CameraSample { Ray ray; Float cone_spread; };
inline CameraSample perspective_ray(BufferRead<runes::float4> camera, U x, U y,
                                     U width, U height, F jitter_x, F jitter_y) {
    const auto origin_tangent = camera.read(0u);
    const auto tangent = extract<3>(origin_tangent);
    const auto aspect = cast<float>(width) / cast<float>(height);
    const auto fx = ((cast<float>(x) + jitter_x) / cast<float>(width) * 2.f - 1.f) * aspect * tangent;
    const auto fy = (1.f - (cast<float>(y) + jitter_y) / cast<float>(height) * 2.f) * tangent;
    const auto direction = normalized(xyz(camera.read(1u)) + scale(xyz(camera.read(2u)), fx) +
                                      scale(xyz(camera.read(3u)), fy));
    return {{xyz(origin_tangent), direction, Float{0.f}, Float{0x1.fffffep127f}},
        2.f * tangent / cast<float>(height)};
}
} // namespace sowilo::gpu
