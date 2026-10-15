#pragma once
#include "core/math.hpp"
#include <cstdint>
#include <span>
namespace sowilo {
inline constexpr std::uint32_t invalid_light_id = ~std::uint32_t{0};
enum class LightKind : std::uint32_t { Area, Environment, Analytic };

struct HostLight {
    LightKind kind{};
    std::uint32_t index{};
    Vec3 lower{}, upper{};
    double power{};
};

// Borrowed only during synchronous selection-distribution preparation.
struct LightSelectionInput {
    std::span<const HostLight> lights;
    std::uint32_t environment_id{invalid_light_id};
    Vec3 scene_lower{}, scene_upper{};
};
} // namespace sowilo
