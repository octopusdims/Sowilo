#pragma once
#include "camera/camera.hpp"
#include "core/dsl_math.hpp"
#include <runes/raytracing/ray.hpp>
#include <array>
#include <numbers>

namespace sowilo {
inline std::array<runes::float4, 5> perspective_data(const Camera &camera) {
    validate_camera(camera);
    const auto forward = normalize(camera.target - camera.position);
    const auto right = normalize(cross(camera.up, forward));
    const auto up = normalize(cross(forward, right));
    const auto horizontal = right * (camera.horizontal_flip ? -1.f : 1.f);
    const auto tangent = camera.kind == CameraKind::Orthographic ? camera.orthographic_scale * .5f
                         : camera.kind == CameraKind::Perspective
                             ? std::tan(camera.fov_degrees * std::numbers::pi_v<float> / 360.f)
                             : 0.f;
    const auto window = camera.screen_window.value_or(std::array<float, 4>{});
    return {runes::float4{camera.position.x, camera.position.y, camera.position.z, tangent},
            runes::float4{forward.x, forward.y, forward.z, camera.lens_radius},
            runes::float4{horizontal.x, horizontal.y, horizontal.z, camera.focal_distance},
            runes::float4{up.x, up.y, up.z, camera.screen_window ? 1.f : 0.f},
            runes::float4{window[0], window[1], window[2], window[3]}};
}
} // namespace sowilo

namespace sowilo::gpu {
inline Float2 concentric_lens(F u, F v) {
    const auto x = 2.f * u - 1.f, y = 2.f * v - 1.f;
    Float radius = 0.f, phi = 0.f;
    if_((x != 0.f) | (y != 0.f), [&] {
        if_else(
            absolute(x) > absolute(y),
            [&] {
                radius = x;
                phi = (pi / 4.f) * (y / x);
            },
            [&] {
                radius = y;
                phi = pi / 2.f - (pi / 4.f) * (x / y);
            });
    });
    return make_float2(radius * cos(phi), radius * sin(phi));
}
struct CameraSample {
    Ray ray;
    Float cone_spread;
    Float cone_width = 0.f;
};
inline CameraSample perspective_ray(BufferRead<runes::float4> camera, U x, U y, U width, U height, F jitter_x,
                                    F jitter_y, bool thin_lens = false, F lens_u = Float{.5f}, F lens_v = Float{.5f}) {
    const auto origin_tangent = camera.read(0u), forward_lens = camera.read(1u);
    const auto right_focus = camera.read(2u), up_window = camera.read(3u);
    const auto tangent = extract<3>(origin_tangent);
    const auto aspect = cast<float>(width) / cast<float>(height);
    const auto u = (cast<float>(x) + jitter_x) / cast<float>(width);
    const auto v = (cast<float>(y) + jitter_y) / cast<float>(height);
    Float fx = (u * 2.f - 1.f) * aspect * tangent, fy = (1.f - v * 2.f) * tangent;
    Float spread = 2.f * tangent / cast<float>(height);
    if_(extract<3>(up_window) != 0.f, [&] {
        const auto w = camera.read(4u);
        const auto dx = extract<1>(w) - extract<0>(w), dy = extract<3>(w) - extract<2>(w);
        fx = (extract<0>(w) + u * dx) * tangent;
        fy = (extract<3>(w) - v * dy) * tangent;
        spread = tangent * maximum(dx / cast<float>(width), dy / cast<float>(height));
    });
    const auto view = xyz(forward_lens) + scale(xyz(right_focus), fx) + scale(xyz(up_window), fy);
    Float3 origin = xyz(origin_tangent), direction = normalized(view);
    if (thin_lens) {
        const auto disk = concentric_lens(lens_u, lens_v);
        const auto offset = scale(xyz(right_focus), extract<0>(disk) * extract<3>(forward_lens)) +
                            scale(xyz(up_window), extract<1>(disk) * extract<3>(forward_lens));
        origin = origin + offset;
        direction = normalized(scale(view, extract<3>(right_focus)) - offset);
    }
    return {{origin, direction, Float{0.f}, Float{ray_max}}, spread};
}
inline CameraSample camera_ray(CameraKind kind, BufferRead<runes::float4> camera, U x, U y, U width, U height,
                               F jitter_x, F jitter_y, bool thin_lens = false, F lens_u = Float{.5f},
                               F lens_v = Float{.5f}) {
    if (kind == CameraKind::Perspective)
        return perspective_ray(camera, x, y, width, height, jitter_x, jitter_y, thin_lens, lens_u, lens_v);
    const auto p = camera.read(0u), forward = camera.read(1u), right = camera.read(2u), up = camera.read(3u);
    const auto u = (cast<float>(x) + jitter_x) / cast<float>(width),
               v = (cast<float>(y) + jitter_y) / cast<float>(height);
    Float3 origin = xyz(p), direction = xyz(forward);
    Float spread = 0.f, cone_width = 0.f;
    if (kind == CameraKind::Panorama) {
        const auto longitude = 2.f * pi * (u - .5f), latitude = pi * (.5f - v);
        direction = normalized(scale(xyz(forward), cos(latitude) * cos(longitude)) +
                               scale(xyz(right), cos(latitude) * sin(longitude)) + scale(xyz(up), sin(latitude)));
        spread = maximum(2.f * pi / cast<float>(width), pi / cast<float>(height));
    } else {
        const auto half = extract<3>(p), aspect = cast<float>(width) / cast<float>(height);
        Float fx = (2.f * u - 1.f) * aspect * half, fy = (1.f - 2.f * v) * half;
        cone_width = 2.f * half / cast<float>(height);
        if_(extract<3>(up) != 0.f, [&] {
            const auto w = camera.read(4u);
            const auto dx = extract<1>(w) - extract<0>(w), dy = extract<3>(w) - extract<2>(w);
            fx = (extract<0>(w) + u * dx) * half;
            fy = (extract<3>(w) - v * dy) * half;
            cone_width = half * maximum(dx / cast<float>(width), dy / cast<float>(height));
        });
        origin = origin + scale(xyz(right), fx) + scale(xyz(up), fy);
    }
    return {{origin, direction, Float{0.f}, Float{ray_max}}, spread, cone_width};
}
} // namespace sowilo::gpu
