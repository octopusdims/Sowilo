#pragma once

#include "light/light_set.hpp"
#include "volume/bounds.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace sowilo {
inline constexpr std::uint32_t direction_guide_header_rows = 4;
inline constexpr std::uint32_t direction_guide_rows_per_cell = 1;
// Strict positivity is a representation constraint, not a fitted scene policy.
inline constexpr float direction_guide_max_slope = .95f;

// Positive first-order, unoccluded angular illumination. Only finite area
// lights and environments contribute angular moments. Analytic delta lights
// contribute to the separate scalar fluence only; continuation cannot hit them.
struct DirectionGuideConfig {
    bool enabled{true};
    std::array<std::uint32_t, 3> resolution{8, 8, 8};
    // Stratified samples per angular dimension, evaluated once for the whole cache.
    std::uint32_t environment_subsamples{4};
    std::uint64_t max_bytes{64ull * 1024 * 1024};
    float minimum_fluence{1e-4f};
};
struct HostDirectionGuide {
    bool enabled{};
    bool angular_enabled{};
    VolumeBounds bounds;
    std::array<std::uint32_t, 3> resolution{};
    std::uint32_t cell_count{};
    // Header: {lower.xyz,nx}, {upper.xyz,ny}, {inverse_extent.xyz,nz},
    // {rows_per_cell,cell_count,angular_enabled,0}. Each cell stores one row:
    // {b.xyz,normalized_fluence}, L(omega)=1+b.dot(omega), |b|<1.
    // Fluence is independent of angular normalization, and remains positive
    // even for black, flat, or delta-only illumination.
    std::vector<runes::float4> table;
    [[nodiscard]] std::uint64_t bytes() const { return table.size() * sizeof(runes::float4); }
};
struct GpuDirectionGuide {
    bool enabled{};
    // Recording-time bypass preserves the original phase and its random draws
    // when every prepared angular row is uniform.
    bool angular_enabled{};
    runes::Buffer<runes::float4> table;
    std::uint64_t upload_bytes{};
};

[[nodiscard]] HostDirectionGuide make_direction_guide(const HostLightSet &, const EnvironmentDistribution &,
                                                       const VolumeBounds &, const DirectionGuideConfig & = {});
[[nodiscard]] GpuDirectionGuide upload_direction_guide(const runes::Device &, const HostDirectionGuide &);
// Inspection density of the affine illumination proxy alone. Production uses
// phase times this proxy with the K1 acceptance/fallback density, not this PDF.
[[nodiscard]] bool direction_guide_valid_at(const HostDirectionGuide &, Vec3 position);
[[nodiscard]] float direction_guide_pdf(const HostDirectionGuide &, Vec3 position, Vec3 wi);
[[nodiscard]] float direction_guide_fluence(const HostDirectionGuide &, Vec3 position);
[[nodiscard]] Vec3 direction_guide_slope(const HostDirectionGuide &, Vec3 position);
} // namespace sowilo
