#pragma once

#include "light/area.hpp"
#include "light/analytic.hpp"
#include "light/environment_distribution.hpp"


namespace sowilo {
struct HostScene;
inline constexpr std::uint32_t invalid_light_id = ~std::uint32_t{0};
enum class LightKind : std::uint32_t { Area, Environment, Analytic };

struct HostLight {
    LightKind kind{};
    std::uint32_t index{};
    Vec3 lower{}, upper{};
    double power{};
};

// This is the sole assignment of light IDs. Each nonblack emitting triangle is
// one area light; nonblack analytic lights have one ID each. An enabled
// environment has an ID even when its image is black.
// Selection distributions consume this collection without assigning new IDs.
struct HostLightSet {
    std::vector<HostLight> lights;
    std::vector<runes::uint2> area_triangles;
    std::vector<std::uint32_t> instance_offsets, triangle_lights;
    std::vector<runes::float4> triangle_emission;
    std::vector<float> triangle_inverse_area;
    std::uint32_t environment_id{invalid_light_id};
    Vec3 scene_lower{}, scene_upper{};
    std::vector<runes::float4> analytic_position, analytic_direction, analytic_intensity;
};
struct GpuLightSet {
    std::uint32_t count{}, environment_id{invalid_light_id};
    GpuAreaLights area;
    GpuEnvironment environment;
    // Light ID -> {LightKind, index within that kind}; area record -> light ID.
    runes::Buffer<runes::uint2> references;
    runes::Buffer<std::uint32_t> triangle_lights;
    std::uint32_t analytic_count{};
    runes::Buffer<runes::float4> analytic_position, analytic_direction, analytic_intensity;
};

[[nodiscard]] HostLightSet make_light_set(const HostScene &, const EnvironmentDistribution &);
[[nodiscard]] GpuLightSet upload_light_set(const runes::Device &, const HostLightSet &,
                                           const EnvironmentDistribution &);
} // namespace sowilo
