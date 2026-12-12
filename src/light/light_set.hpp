#pragma once

#include "light/area.hpp"
#include "light/selection_input.hpp"
#include "light/analytic.hpp"
#include "light/environment_distribution.hpp"

namespace sowilo {
// This is the sole assignment of light IDs. Each nonblack emitting triangle is
// one area light; nonblack analytic lights have one ID each. An enabled
// environment has an ID even when its image is black.
// Selection distributions consume this collection without assigning new IDs.
struct HostLightSet {
    operator LightSelectionInput() const { return {lights, environment_id, scene_lower, scene_upper}; }
    std::vector<HostLight> lights;
    std::vector<runes::uint2> area_triangles;
    std::vector<std::uint32_t> instance_offsets, triangle_lights;
    std::vector<runes::float4> triangle_emission;
    std::vector<float> triangle_inverse_area;
    std::uint32_t environment_id{invalid_light_id};
    Vec3 scene_lower{}, scene_upper{};
    std::vector<runes::float4> analytic_position, analytic_direction, analytic_intensity;
    std::vector<runes::uint2> area_spectra, analytic_spectra;
    std::vector<runes::float2> spectral_knots;
    std::vector<std::uint32_t> light_links, triangle_light_links;
};
struct LightResources {
    std::uint32_t count{}, environment_id{invalid_light_id};
    AreaLightResources area;
    EnvironmentResources environment;
    EnvironmentResources camera_environment;
    // Light ID -> {LightKind, index within that kind}; area record -> light ID.
    runes::ImmutableBuffer<runes::uint2> references;
    runes::ImmutableBuffer<std::uint32_t> triangle_lights;
    std::uint32_t analytic_count{};
    runes::ImmutableBuffer<runes::float4> analytic_position, analytic_direction, analytic_intensity;
    EmissionSpectrumResources analytic_spectra;
    runes::ImmutableBuffer<std::uint32_t> light_links;
};

[[nodiscard]] LightResources upload_light_set(const runes::Device &, const HostLightSet &,
                                              const EnvironmentDistribution &);
} // namespace sowilo
