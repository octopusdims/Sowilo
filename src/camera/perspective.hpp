#pragma once
#include "core/shader.hpp"
#include "camera/camera.hpp"
#include "core/dsl_math.hpp"
#include <runes/raytracing/ray.hpp>
#include <array>
#include <numbers>

namespace sowilo {
inline std::array<runes::float4, 6> perspective_data(const Camera &camera) {
    validate_camera(camera);
    const auto forward = checked_normalize(camera.target - camera.position);
    const auto right = checked_normalize(cross(camera.up, forward));
    const auto up = checked_normalize(cross(forward, right));
    const auto horizontal = right * (camera.horizontal_flip ? -1.f : 1.f);
    const auto tangent = camera.kind == CameraKind::Orthographic ? camera.orthographic_scale * .5f
                         : camera.kind == CameraKind::Perspective
                             ? std::tan(camera.fov_degrees * std::numbers::pi_v<float> / 360.f)
                             : 0.f;
    const auto window = camera.screen_window.value_or(std::array<float, 4>{});
    const auto clipping = camera.clipping_range.value_or(std::array<float, 2>{0.f, ray_max});
    return {runes::float4{camera.position[0], camera.position[1], camera.position[2], tangent},
            runes::float4{forward[0], forward[1], forward[2], camera.lens_radius},
            runes::float4{horizontal[0], horizontal[1], horizontal[2], camera.focal_distance},
            runes::float4{up[0], up[1], up[2], camera.screen_window ? 1.f : 0.f},
            runes::float4{window[0], window[1], window[2], window[3]},
            runes::float4{clipping[0], clipping[1], 0.f, 0.f}};
}
} // namespace sowilo

namespace sowilo::dsl {
inline Float2 concentric_lens(Float u, Float v) {
    const auto x = 2.f * u - 1.f, y = 2.f * v - 1.f;
    Var radius = 0.f, phi = 0.f;
    $if (any(x != 0.f, y != 0.f)) {
        $if (absolute(x) > absolute(y)) {
            radius = x;
            phi = (pi / 4.f) * (y / x);
        } $else {
            radius = y;
            phi = pi / 2.f - (pi / 4.f) * (x / y);
        };
    };
    return make_float2(radius * cos(phi), radius * sin(phi));
}
struct CameraSample {
    Ray ray;
    Float cone_spread;
    Float cone_width = 0.f;
};
inline Ray clip_camera_ray(const Ray &ray, CameraKind kind, BufferRead<runes::float4> camera) {
    const auto planes = camera.read(5u);
    if (kind == CameraKind::Orthographic) return {ray.origin, ray.direction, planes.x, planes.y};
    const auto axial_cosine = dot3(ray.direction, camera.read(1u).xyz());
    return {ray.origin, ray.direction, minimum(planes.x / axial_cosine, ray_max),
            minimum(planes.y / axial_cosine, ray_max)};
}
inline CameraSample perspective_ray(BufferRead<runes::float4> camera, UInt x, UInt y, UInt width, UInt height,
                                    Float jitter_x, Float jitter_y, bool thin_lens = false, Float lens_u = Float{.5f},
                                    Float lens_v = Float{.5f}) {
    const auto origin_tangent = camera.read(0u), forward_lens = camera.read(1u);
    const auto right_focus = camera.read(2u), up_window = camera.read(3u);
    const auto tangent = origin_tangent.w;
    const auto aspect = cast<float>(width) / cast<float>(height);
    const auto u = (cast<float>(x) + jitter_x) / cast<float>(width);
    const auto v = (cast<float>(y) + jitter_y) / cast<float>(height);
    Var fx = (u * 2.f - 1.f) * aspect * tangent, fy = (1.f - v * 2.f) * tangent;
    Var spread = 2.f * tangent / cast<float>(height);
    $if (up_window.w != 0.f) {
        const auto w = camera.read(4u);
        const auto dx = w.y - w.x, dy = w.w - w.z;
        fx = (w.x + u * dx) * tangent;
        fy = (w.w - v * dy) * tangent;
        spread = tangent * maximum(dx / cast<float>(width), dy / cast<float>(height));
    };
    const auto view = forward_lens.xyz() + right_focus.xyz() * fx + up_window.xyz() * fy;
    Var origin = origin_tangent.xyz(), direction = normalized(view);
    if (thin_lens) {
        const auto disk = concentric_lens(lens_u, lens_v);
        const auto offset = right_focus.xyz() * (disk.x * forward_lens.w) + up_window.xyz() * (disk.y * forward_lens.w);
        origin += offset;
        direction = normalized(view * right_focus.w - offset);
    }
    return {{origin, direction, Float{0.f}, Float{ray_max}}, spread};
}
inline CameraSample camera_ray(CameraKind kind, BufferRead<runes::float4> camera, UInt x, UInt y, UInt width,
                               UInt height, Float jitter_x, Float jitter_y, bool thin_lens = false,
                               Float lens_u = Float{.5f}, Float lens_v = Float{.5f}) {
    if (kind == CameraKind::Perspective)
        return perspective_ray(camera, x, y, width, height, jitter_x, jitter_y, thin_lens, lens_u, lens_v);
    const auto p = camera.read(0u), forward = camera.read(1u), right = camera.read(2u), up = camera.read(3u);
    const auto u = (cast<float>(x) + jitter_x) / cast<float>(width),
               v = (cast<float>(y) + jitter_y) / cast<float>(height);
    Var origin = p.xyz(), direction = forward.xyz();
    Var spread = 0.f, cone_width = 0.f;
    if (kind == CameraKind::Panorama) {
        const auto longitude = 2.f * pi * (u - .5f), latitude = pi * (.5f - v);
        direction = normalized(forward.xyz() * (cos(latitude) * cos(longitude)) +
                               right.xyz() * (cos(latitude) * sin(longitude)) + up.xyz() * sin(latitude));
        spread = maximum(2.f * pi / cast<float>(width), pi / cast<float>(height));
    } else {
        const auto half = p.w, aspect = cast<float>(width) / cast<float>(height);
        Var fx = (2.f * u - 1.f) * aspect * half, fy = (1.f - 2.f * v) * half;
        cone_width = 2.f * half / cast<float>(height);
        $if (up.w != 0.f) {
            const auto w = camera.read(4u);
            const auto dx = w.y - w.x, dy = w.w - w.z;
            fx = (w.x + u * dx) * half;
            fy = (w.w - v * dy) * half;
            cone_width = half * maximum(dx / cast<float>(width), dy / cast<float>(height));
        };
        origin = origin + right.xyz() * fx + up.xyz() * fy;
    }
    return {{origin, direction, Float{0.f}, Float{ray_max}}, spread, cone_width};
}
} // namespace sowilo::dsl
