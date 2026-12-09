#pragma once

#include "core/math.hpp"
#include <array>
#include <cstdint>
#include <optional>

namespace sowilo {
enum class CameraKind { Perspective, Orthographic, Panorama };

struct Camera {
    Vec3 position{}, target{}, up{0.f, 1.f, 0.f};
    float fov_degrees{45.f};
    bool horizontal_flip{};
    // Left, right, bottom, top in units of tan(fov/2); independent of raster size.
    std::optional<std::array<float, 4>> screen_window;
    float lens_radius{}, focal_distance{1e6f};
    std::optional<std::uint32_t> medium_index;
    CameraKind kind{CameraKind::Perspective};
    // Vertical span in metres; screen_window replaces the aspect-based bounds.
    float orthographic_scale{2.f};
    float shutter_open{}, shutter_close{};
    Vec3 velocity{};
    // Axial distances in metres from the camera plane.
    std::optional<std::array<float, 2>> clipping_range;
};

inline void validate_camera(const Camera &camera) {
    if (camera.kind != CameraKind::Perspective && camera.kind != CameraKind::Orthographic &&
        camera.kind != CameraKind::Panorama)
        throw std::invalid_argument("unsupported camera kind");
    if (camera.kind == CameraKind::Orthographic &&
        (!std::isfinite(camera.orthographic_scale) || camera.orthographic_scale <= 0.f))
        throw std::invalid_argument("orthographic scale must be positive and finite");
    if (camera.kind != CameraKind::Perspective && camera.lens_radius != 0.f)
        throw std::invalid_argument("lens radius requires a perspective camera");
    if (camera.kind == CameraKind::Panorama && camera.screen_window)
        throw std::invalid_argument("panorama camera does not support screen_window");
    if (camera.clipping_range) {
        const auto [near, far] = *camera.clipping_range;
        if (camera.kind == CameraKind::Panorama || !std::isfinite(near) || !std::isfinite(far) ||
            near < 0.f || far <= near)
            throw std::invalid_argument("camera clipping requires ordered finite planes on a non-panorama camera");
    }
    if (!std::isfinite(camera.shutter_open) || !std::isfinite(camera.shutter_close) ||
        camera.shutter_close < camera.shutter_open || !std::isfinite(camera.shutter_close - camera.shutter_open) ||
        !finite(camera.velocity) || !finite(camera.position + camera.velocity * camera.shutter_open) ||
        !finite(camera.position + camera.velocity * camera.shutter_close))
        throw std::invalid_argument("camera shutter must be finite and ordered, with finite motion endpoints");
    if (!finite(camera.position) || !finite(camera.target) || !finite(camera.up))
        throw std::invalid_argument("camera requires finite position, target and up vectors");
    if (camera.kind == CameraKind::Perspective &&
        (!std::isfinite(camera.fov_degrees) || camera.fov_degrees <= 0.f || camera.fov_degrees >= 180.f))
        throw std::invalid_argument("perspective camera field of view must be in (0, 180)");
    try {
        (void)checked_normalize(cross(checked_normalize(camera.target - camera.position), checked_normalize(camera.up)));
    } catch (const std::exception &) {
        throw std::invalid_argument("camera origin/target/up must define a nondegenerate frame");
    }
    if (!std::isfinite(camera.lens_radius) || camera.lens_radius < 0.f || !std::isfinite(camera.focal_distance) ||
        camera.focal_distance <= 0.f)
        throw std::invalid_argument("camera lens radius must be nonnegative and focal distance positive and finite");
    if (camera.screen_window) {
        const auto &w = *camera.screen_window;
        for (float value : w)
            if (!std::isfinite(value)) throw std::invalid_argument("camera screen window must be finite");
        if (!(w[0] < w[1] && w[2] < w[3]) || !std::isfinite(w[1] - w[0]) || !std::isfinite(w[3] - w[2]))
            throw std::invalid_argument("camera screen window must have positive finite width and height");
    }
}

} // namespace sowilo
