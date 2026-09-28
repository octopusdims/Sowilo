#pragma once
#include "volume/medium.hpp"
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
    bool emissive{};
    bool scattering{};
    std::uint64_t residual_control_bytes{};
    bool trilinear{};
};
// Upload effective regions, sharing buffers for each distinct density asset.
[[nodiscard]] GpuVolumes upload_volumes(const runes::Device &, std::span<const Medium>, std::span<const Volume>,
                                        StartupMetrics * = nullptr, VolumeControlSettings = {});

} // namespace sowilo
