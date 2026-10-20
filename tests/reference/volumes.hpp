#pragma once
// Descriptor resources belong exclusively to the test reference implementation.
#include "scene/placed_volume.hpp"
#include "reference/field_sampling.hpp"
#include "reference/phase.hpp"
#include "scene/render_settings.hpp"
#include <runes/runtime.hpp>
#include <algorithm>
#include <span>
#include <vector>

namespace sowilo {
class StartupMetrics;

struct ReferenceVolume {
    Mat4 world_to_local = runes::identity_matrix<4>();
    VolumeBounds bounds;
    VolumeBounds control_bounds; // Octree extent; physical support remains bounds.
    Vec3 sigma_a{}, sigma_s{};
    // Legacy coefficients retain their exact arithmetic. Material coefficients
    // use sigma_t. Field transforms are bound to density-local coordinates at
    // upload, avoiding a lossy index -> material -> index round trip at runtime.
    Vec3 sigma_t{}, scattering_upper{}, absorption_upper{};
    Mat4 local_to_material = runes::identity_matrix<4>();
    ReferenceField albedo, anisotropy;
    ReferencePhase phase;
    ReferenceField extinction_field;
    Vec3 extinction_lower{}, extinction_average{}, extinction_control{};
    // Three RGB entries/node: upper, lower, mean.
    runes::Buffer<runes::float3> composed_extinction_bounds;
    bool extinction_varying{};
    bool material{}, scattering_varying{}, emission_varying{};
    float g{}, density_scale = 1.f;
    runes::Buffer<std::uint32_t> density;
    runes::Buffer<runes::uint4> majorants;         // max, children, min, average (float bits)
    runes::Buffer<runes::float3> residual_control; // Per-cell RGB, in world inverse metres.
    std::uint32_t root_byte{};
    bool grid{};
    bool emissive{};
    std::uint32_t medium_id{}; // Zero: additive region; otherwise host medium index + 1.
    bool unbounded{};          // Homogeneous boundary media are clipped by mesh hits.
    Vec3 emission{};
    float emission_sampling_rate{};
    runes::Buffer<std::uint32_t> temperature;
    runes::Buffer<runes::float3> blackbody;
    Mat4 local_to_temperature = runes::identity_matrix<4>();
    std::uint32_t temperature_root{};
    float temperature_scale = 1.f, temperature_offset{}, emission_scale = 1.f;
    bool thermal{};
    bool temperature_varying{};
    VolumeBounds temperature_bounds;
};
struct ReferenceVolumes {
    struct Emitter {
        Mat4 unit_to_world = runes::identity_matrix<4>(), world_to_unit = runes::identity_matrix<4>();
        // Global CDF interval, unit-volume PDF, and first child (bitcast uint).
        // Eight children partition a unit-cube octree; zero denotes a leaf.
        runes::Buffer<runes::float4> nodes;
        float cdf_begin{}, cdf_end{};
        float volume_scale{}; // Cube root of world volume, computed in FP64 at upload.
    };
    std::vector<ReferenceVolume> regions;
    std::vector<Emitter> emitters;
    std::uint64_t density_bytes{}, majorant_bytes{};
    std::uint64_t emitter_bytes{};
    std::uint64_t field_bytes{};
    bool emissive{};
    bool scattering{};
    std::uint64_t residual_control_bytes{};
    [[nodiscard]] std::size_t region_count() const { return regions.size(); }
    [[nodiscard]] std::size_t emitter_count() const { return emitters.size(); }
    [[nodiscard]] bool empty() const { return region_count() == 0; }
    [[nodiscard]] bool has_emitters() const { return emitter_count() != 0; }
};
inline Vec3 volume_extinction(const ReferenceVolume &v) { return v.material ? v.sigma_t : v.sigma_a + v.sigma_s; }
inline Vec3 volume_scattering_bound(const ReferenceVolume &v) { return v.material ? v.scattering_upper : v.sigma_s; }
inline Vec3 volume_absorption_bound(const ReferenceVolume &v) { return v.material ? v.absorption_upper : v.sigma_a; }
// Support is a logical property of the factors. Their per-unit FP32 product
// may underflow even when multiplying extinction by grid density first yields
// a representable physical scattering/absorption coefficient.
inline bool volume_has_scattering(const ReferenceVolume &v) {
    if (!v.material) return std::max({v.sigma_s[0], v.sigma_s[1], v.sigma_s[2]}) > 0.f;
    return (v.sigma_t[0] > 0.f && v.albedo.upper[0] > 0.f) || (v.sigma_t[1] > 0.f && v.albedo.upper[1] > 0.f) ||
           (v.sigma_t[2] > 0.f && v.albedo.upper[2] > 0.f);
}
inline bool volume_has_absorption(const ReferenceVolume &v) {
    if (!v.material) return std::max({v.sigma_a[0], v.sigma_a[1], v.sigma_a[2]}) > 0.f;
    return (v.sigma_t[0] > 0.f && v.albedo.lower[0] < 1.f) || (v.sigma_t[1] > 0.f && v.albedo.lower[1] < 1.f) ||
           (v.sigma_t[2] > 0.f && v.albedo.lower[2] < 1.f);
}
inline bool volume_extinction_constant(const ReferenceVolume &v) { return !v.grid && !v.extinction_varying; }
inline bool volume_scattering_constant(const ReferenceVolume &v) {
    return volume_extinction_constant(v) && !v.scattering_varying;
}
inline bool volume_emission_constant(const ReferenceVolume &v) { return !v.grid && !v.emission_varying; }
// Upload effective regions, sharing buffers for each distinct density asset.
[[nodiscard]] ReferenceVolumes upload_volumes(const runes::Device &, std::span<const Medium>, std::span<const Volume>,
                                              StartupMetrics * = nullptr, VolumeControlSettings = {});

} // namespace sowilo
