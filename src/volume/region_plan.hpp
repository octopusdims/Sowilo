#pragma once
#include "volume/bounds.hpp"
#include <algorithm>
#include <cstdint>

namespace sowilo {
// CPU-only input to arena cell/flag and emission-proposal construction. No GPU
// descriptor or field program is needed to plan conservative region metadata.
struct VolumeRegionPlan {
    Mat4 world_to_local;
    VolumeBounds bounds;
    VolumeBounds control_bounds;
    Vec3 sigma_a{}, sigma_s{};
    Vec3 sigma_t{};
    Mat4 local_to_material;
    struct FieldRange {
        Vec3 lower{}, upper{};
    } albedo;
    Vec3 extinction_lower{}, extinction_average{};
    bool extinction_varying{};
    bool material{}, scattering_varying{}, emission_varying{};
    float g{}, density_scale = 1.f;
    bool grid{};
    bool emissive{};
    std::uint32_t medium_id{};
    bool unbounded{};
    Vec3 emission{};
    float emission_sampling_rate{};
    Mat4 local_to_temperature;
    float temperature_scale = 1.f, temperature_offset{}, emission_scale = 1.f;
    bool thermal{};
    bool temperature_varying{};
    VolumeBounds temperature_bounds;
};
inline Vec3 volume_extinction(const VolumeRegionPlan &v) { return v.material ? v.sigma_t : v.sigma_a + v.sigma_s; }
// Test the factors before multiplication: a per-unit FP32 product may underflow
// even though multiplication by density first yields physical scattering.
inline bool volume_has_scattering(const VolumeRegionPlan &v) {
    if (!v.material) return std::max({v.sigma_s.x, v.sigma_s.y, v.sigma_s.z}) > 0.f;
    return (v.sigma_t.x > 0.f && v.albedo.upper.x > 0.f) || (v.sigma_t.y > 0.f && v.albedo.upper.y > 0.f) ||
           (v.sigma_t.z > 0.f && v.albedo.upper.z > 0.f);
}
} // namespace sowilo
