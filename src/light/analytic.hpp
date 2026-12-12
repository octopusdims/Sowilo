#pragma once
#include "core/math.hpp"
#include "core/spectral_curve.hpp"
#include <numbers>
#include <cstdint>
#include <optional>
#include <string>

namespace sowilo {
enum class AnalyticLightKind : std::uint32_t { Point, Spot, Directional };
struct AnalyticLight {
    std::string name;
    AnalyticLightKind kind{AnalyticLightKind::Point};
    Vec3 position{}, direction{0, 0, 1}, intensity{1, 1, 1};
    // Cone half angles in degrees. Direction points from the light into the scene.
    float inner_angle{20.f}, outer_angle{30.f};
    std::optional<SpectralCurve> intensity_spectrum;
    std::uint32_t light_link_mask{};
};
inline void validate_analytic_light(const AnalyticLight &light) {
    if (light.kind != AnalyticLightKind::Point && light.kind != AnalyticLightKind::Spot &&
        light.kind != AnalyticLightKind::Directional)
        throw std::invalid_argument("unsupported analytic light kind");
    if (!finite(light.position) || !finite(light.direction) || !nonnegative(light.intensity))
        throw std::invalid_argument("analytic light vectors must be finite and intensity nonnegative");
    if (light.kind != AnalyticLightKind::Point) (void)checked_normalize(light.direction);
    if (light.kind == AnalyticLightKind::Spot &&
        (!std::isfinite(light.inner_angle) || !std::isfinite(light.outer_angle) || light.inner_angle < 0 ||
         light.inner_angle > light.outer_angle || light.outer_angle <= 0 || light.outer_angle >= 180))
        throw std::invalid_argument("spot angles require 0 <= inner_angle <= outer_angle < 180 and outer_angle > 0");
}
} // namespace sowilo
