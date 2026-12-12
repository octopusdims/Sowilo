#pragma once

#include "light/environment.hpp"
#include <runes/runtime.hpp>

namespace sowilo {

struct EnvironmentDistribution {
    bool enabled{};
    std::uint32_t width{}, height{}, alias_count{};
    std::array<float, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    EnvironmentProjection projection{EnvironmentProjection::LatLong};
    // RGB is scaled linear radiance. W is conditional density per steradian,
    // constant over the cell's exact spherical area. EqualArea filters RGB only.
    std::vector<runes::float4> radiance_pdf;
    // Power-of-two bucket count makes each bucket equally likely under a
    // 24-bit uniform. Padding has zero mass and aliases a real radiance cell.
    std::vector<float> alias_probability;
    std::vector<std::uint32_t> alias;
    double integral{}; // Integral of scaled luminance over the sphere.
};
struct EnvironmentResources {
    bool enabled{};
    std::uint32_t width{}, height{}, alias_count{};
    std::array<float, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    EnvironmentProjection projection{EnvironmentProjection::LatLong};
    runes::ImmutableBuffer<runes::float4> radiance_pdf;
    runes::ImmutableBuffer<float> alias_probability;
    runes::ImmutableBuffer<std::uint32_t> alias;
};
struct EnvironmentSample {
    Vec3 wi{}, radiance{};
    float pdf{};
};

[[nodiscard]] EnvironmentDistribution make_environment_distribution(const Environment &);
[[nodiscard]] EnvironmentResources upload_environment(const runes::Device &, const EnvironmentDistribution &);
[[nodiscard]] Vec3 environment_eval(const EnvironmentDistribution &, Vec3 world_direction);
[[nodiscard]] float environment_pdf(const EnvironmentDistribution &, Vec3 world_direction);
// Three independent uniforms in [0,1): bucket selection, alias coin/phi jitter,
// and row cosine. Splitting a 24-bit bucket draw would quantize the alias coin.
[[nodiscard]] EnvironmentSample environment_sample(const EnvironmentDistribution &, float u_index, float u_alias_phi,
                                                   float v_cos);

[[nodiscard]] EnvironmentResources upload_camera_environment(const runes::Device &, const Environment &);

} // namespace sowilo
