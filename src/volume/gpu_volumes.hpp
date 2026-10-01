#pragma once
#include "volume/runtime_volumes.hpp"
#include "volume/medium.hpp"
#include "volume/field_sampling.hpp"
#include "volume/gpu_phase.hpp"
#include "core/render_settings.hpp"
#include <runes/runtime.hpp>
#include <span>
#include <vector>

namespace sowilo {
class StartupMetrics;

struct GpuVolume {
    Mat4 world_to_local;
    VolumeBounds bounds;
    VolumeBounds control_bounds; // Octree extent; physical support remains bounds.
    Vec3 sigma_a{}, sigma_s{};
    // Legacy coefficients retain their exact arithmetic. Material coefficients
    // use sigma_t. Field transforms are bound to density-local coordinates at
    // upload, avoiding a lossy index -> material -> index round trip at runtime.
    Vec3 sigma_t{}, scattering_upper{}, absorption_upper{};
    Mat4 local_to_material;
    GpuField albedo, anisotropy;
    GpuPhase phase;
    GpuField extinction_field;
    Vec3 extinction_lower{}, extinction_average{}, extinction_control{};
    // Three RGB entries/node: upper, lower, mean; two entries/node for signed
    // residual limits of the density trilinear control multiplied by a midpoint.
    runes::Buffer<runes::float3> composed_extinction_bounds, composed_residual_bounds;
    bool extinction_varying{};
    bool material{}, scattering_varying{}, emission_varying{};
    float g{}, density_scale = 1.f;
    runes::Buffer<std::uint32_t> density;
    runes::Buffer<runes::uint4> majorants;          // max, children, min, average (float bits)
    runes::Buffer<runes::float3> residual_control;  // Per-cell RGB, in world inverse metres.
    runes::Buffer<runes::float4> trilinear_control; // Three entries/node: 8 corners, signed residual bounds.
    std::uint32_t root_byte{};
    bool grid{};
    bool emissive{};
    std::uint32_t medium_id{}; // Zero: additive region; otherwise host medium index + 1.
    bool unbounded{};          // Homogeneous boundary media are clipped by mesh hits.
    Vec3 emission{};
    float emission_sampling_rate{};
    runes::Buffer<std::uint32_t> temperature;
    runes::Buffer<runes::float3> blackbody;
    Mat4 local_to_temperature;
    std::uint32_t temperature_root{};
    float temperature_scale = 1.f, temperature_offset{}, emission_scale = 1.f;
    bool thermal{};
    bool temperature_varying{};
    VolumeBounds temperature_bounds;
};
struct GpuVolumes {
    struct Emitter {
        Mat4 unit_to_world, world_to_unit;
        // Global CDF interval, unit-volume PDF, and first child (bitcast uint).
        // Eight children partition a unit-cube octree; zero denotes a leaf.
        runes::Buffer<runes::float4> nodes;
        float cdf_begin{}, cdf_end{};
        float volume_scale{}; // Cube root of world volume, computed in FP64 at upload.
    };
    std::vector<GpuVolume> regions;
    std::vector<Emitter> emitters;
    std::uint64_t density_bytes{}, majorant_bytes{};
    std::uint64_t emitter_bytes{};
    std::uint64_t field_bytes{};
    bool emissive{};
    bool scattering{};
    std::uint64_t residual_control_bytes{};
    bool trilinear{};
    std::shared_ptr<const RuntimeVolumes> runtime;
    [[nodiscard]] std::size_t region_count() const { return runtime ? runtime->region_count : regions.size(); }
    [[nodiscard]] std::size_t emitter_count() const { return runtime ? runtime->emitter_count : emitters.size(); }
    [[nodiscard]] bool empty() const { return region_count() == 0; }
    [[nodiscard]] bool has_emitters() const { return emitter_count() != 0; }
};
inline Vec3 volume_extinction(const GpuVolume &v) { return v.material ? v.sigma_t : v.sigma_a + v.sigma_s; }
inline Vec3 volume_scattering_bound(const GpuVolume &v) { return v.material ? v.scattering_upper : v.sigma_s; }
inline Vec3 volume_absorption_bound(const GpuVolume &v) { return v.material ? v.absorption_upper : v.sigma_a; }
// Support is a logical property of the factors. Their per-unit FP32 product
// may underflow even when multiplying extinction by grid density first yields
// a representable physical scattering/absorption coefficient.
inline bool volume_has_scattering(const GpuVolume &v) {
    if (!v.material) return std::max({v.sigma_s.x, v.sigma_s.y, v.sigma_s.z}) > 0.f;
    return (v.sigma_t.x > 0.f && v.albedo.upper.x > 0.f) ||
           (v.sigma_t.y > 0.f && v.albedo.upper.y > 0.f) ||
           (v.sigma_t.z > 0.f && v.albedo.upper.z > 0.f);
}
inline bool volume_has_absorption(const GpuVolume &v) {
    if (!v.material) return std::max({v.sigma_a.x, v.sigma_a.y, v.sigma_a.z}) > 0.f;
    return (v.sigma_t.x > 0.f && v.albedo.lower.x < 1.f) ||
           (v.sigma_t.y > 0.f && v.albedo.lower.y < 1.f) ||
           (v.sigma_t.z > 0.f && v.albedo.lower.z < 1.f);
}
inline bool volume_extinction_constant(const GpuVolume &v) { return !v.grid && !v.extinction_varying; }
inline bool volume_scattering_constant(const GpuVolume &v) { return volume_extinction_constant(v) && !v.scattering_varying; }
inline bool volume_emission_constant(const GpuVolume &v) { return !v.grid && !v.emission_varying; }
// Upload effective regions, sharing buffers for each distinct density asset.
[[nodiscard]] GpuVolumes upload_volumes(const runes::Device &, std::span<const Medium>, std::span<const Volume>,
                                        StartupMetrics * = nullptr, VolumeControlSettings = {});
// Runtime tables and aggregates capture a fixed resource count. The legacy
// uploader remains available for low-level descriptor contract checks.
[[nodiscard]] GpuVolumes upload_compact_volumes(const runes::Device &, std::span<const Medium>, std::span<const Volume>,
                                              StartupMetrics * = nullptr, VolumeControlSettings = {});

} // namespace sowilo
