#include "volume/gpu_volumes.hpp"
#include "volume/region.hpp"
#include "volume/blackbody.hpp"
#include "volume/emitter_distribution.hpp"
#include "volume/residual_control.hpp"
#include "core/runes.hpp"
#include "core/startup_metrics.hpp"
#include <bit>
#include <limits>
#include <map>
#include <tuple>

namespace sowilo {
namespace {
void validate_medium(const Medium &medium) {
    auto nonnegative = [](Vec3 v) { return finite(v) && v.x >= 0 && v.y >= 0 && v.z >= 0; };
    if (!nonnegative(medium.sigma_a) || !nonnegative(medium.sigma_s) || !nonnegative(medium.emission) ||
        !finite_extinction(medium) || !valid_phase_asymmetry(medium.g) || !std::isfinite(medium.density_scale) ||
        medium.density_scale < 0.f)
        throw std::invalid_argument("volume requires finite nonnegative coefficients and -1 < g < 1");
    if (!std::isfinite(medium.temperature_scale) || medium.temperature_scale < 0.f ||
        !std::isfinite(medium.temperature_offset) || !std::isfinite(medium.emission_scale) ||
        medium.emission_scale < 0.f)
        throw std::invalid_argument("temperature and emission scales must be finite and nonnegative");
    if (medium.temperature_grid)
        validate_temperature_range(medium.temperature_grid->maximum(), medium.temperature_offset,
                                   medium.temperature_scale);
    if (medium.material) {
        const auto &m = *medium.material;
        if (!nonnegative(m.extinction) || !m.albedo || !m.anisotropy ||
            m.albedo->type != VolumeFieldType::Color || m.anisotropy->type != VolumeFieldType::Scalar ||
            !finite(m.albedo->lower) || !finite(m.albedo->upper) ||
            m.albedo->lower.x < 0.f || m.albedo->lower.y < 0.f || m.albedo->lower.z < 0.f ||
            m.albedo->upper.x > 1.f || m.albedo->upper.y > 1.f || m.albedo->upper.z > 1.f ||
            !valid_phase_asymmetry(m.anisotropy->lower.x) || !valid_phase_asymmetry(m.anisotropy->upper.x))
            throw std::invalid_argument(
                "volume material requires nonnegative extinction, RGB albedo in [0,1] and -1 < g < 1");
    }
}

struct GridBuffers {
    runes::Buffer<std::uint32_t> density;
    runes::Buffer<runes::uint4> majorants;
    runes::Buffer<runes::float4> trilinear;
    std::vector<MajorantNode> nodes;
    VolumeBounds bounds;
};
GridBuffers upload_density(const runes::Device &device, const DensityGrid &grid, VolumeControlSettings settings,
                           FieldUploadCache &fields) {
    DensityHierarchy control_hierarchy;
    const bool rebuild = settings.resolution || settings.kind != VolumeControlKind::Constant ||
                         settings.grid != VolumeControlGrid::Bounds;
    if (rebuild) control_hierarchy = rebuild_density_hierarchy(grid.nano, settings);
    const auto &tree = rebuild ? control_hierarchy.majorants : grid.hierarchy.majorants;
    std::vector<runes::uint4> nodes;
    nodes.reserve(tree.size());
    for (const auto &node : tree) {
        if (!std::isfinite(node.maximum) || !std::isfinite(node.minimum) || !std::isfinite(node.average) ||
            node.minimum < 0.f || node.average < node.minimum || node.average > node.maximum)
            throw std::invalid_argument("volume density statistics require 0 <= minimum <= average <= maximum");
        nodes.push_back({std::bit_cast<std::uint32_t>(node.maximum), node.children,
                         std::bit_cast<std::uint32_t>(node.minimum), std::bit_cast<std::uint32_t>(node.average)});
    }
    // Runes also checks the backend's actual maximum storage-buffer range.
    auto density = fields.asset_buffer(grid);
    auto majorants = check_gpu(device.create_buffer<runes::uint4>(nodes));
    runes::Buffer<runes::float4> trilinear;
    if (!control_hierarchy.controls.empty()) {
        std::vector<runes::float4> values;
        for (const auto &c : control_hierarchy.controls) {
            values.push_back({c.corners[0], c.corners[1], c.corners[2], c.corners[3]});
            values.push_back({c.corners[4], c.corners[5], c.corners[6], c.corners[7]});
            values.push_back({c.residual_minimum, c.residual_maximum, 0, 0});
        }
        trilinear = check_gpu(device.create_buffer<runes::float4>(values));
    }
    return {std::move(density), std::move(majorants), std::move(trilinear), tree,
            rebuild ? control_hierarchy.bounds : grid.hierarchy.bounds};
}
} // namespace

GpuVolumes upload_volumes(const runes::Device &device, std::span<const Medium> media, std::span<const Volume> regions,
                          StartupMetrics *metrics, VolumeControlSettings settings) {
    StartupTimer timer{metrics, "volume_upload"};
    GpuVolumes result;
    result.trilinear = settings.kind != VolumeControlKind::Constant;
    std::map<const DensityGrid *, GridBuffers> shared;
    FieldUploadCache fields(device);
    using ControlKey = std::tuple<const DensityGrid *, double, double, double, double>;
    std::map<ControlKey, runes::Buffer<runes::float3>> controls;
    runes::Buffer<runes::float3> blackbody;
    bool blackbody_uploaded = false;
    auto buffers = [&](const DensityGrid &grid) -> const GridBuffers & {
        auto [it, inserted] = shared.try_emplace(&grid);
        if (inserted) {
            it->second = upload_density(device, grid, settings, fields);
            result.density_bytes += grid.nano.words.size() * 4;
            result.majorant_bytes += it->second.nodes.size() * sizeof(runes::uint4);
            if (!it->second.trilinear.empty())
                result.residual_control_bytes += it->second.nodes.size() * 3 * sizeof(runes::float4);
        }
        return it->second;
    };
    double total_bound = 0.;
    std::vector<VolumeEmissionProposal> emission_proposals;
    auto upload_region = [&](const Volume &region, const Medium &medium) {
        if (medium.kind == MediumKind::Vacuum) return;
        validate_medium(medium);
        const auto extinction = maximum_extinction(medium);
        const auto absorption = medium.material
                                    ? medium.material->extinction * (Vec3{1, 1, 1} - medium.material->albedo->lower)
                                    : medium.sigma_a;
        const auto st = medium.material ? medium.material->extinction : medium.sigma_a;
        const auto a = medium.material ? medium.material->albedo->lower : Vec3{};
        const bool has_absorption = (st.x > 0.f && a.x < 1.f) || (st.y > 0.f && a.y < 1.f) ||
                                    (st.z > 0.f && a.z < 1.f);
        const bool thermal = medium.temperature_grid && medium.emission_scale > 0.f && has_absorption;
        const bool emissive = std::max({medium.emission.x, medium.emission.y, medium.emission.z}) > 0.f || thermal;
        if (extinction == 0.f && !emissive) return;
        GpuVolume v;
        v.emissive = emissive;
        v.world_to_local = inverse_affine(region.object_to_world);
        v.bounds = region.bounds;
        v.sigma_a = medium.sigma_a;
        v.sigma_s = medium.sigma_s;
        v.g = medium.g;
        if (medium.material) {
            v.material = true;
            v.sigma_t = medium.material->extinction;
            v.scattering_upper = v.sigma_t * medium.material->albedo->upper;
            v.absorption_upper = absorption;
            v.scattering_varying = !medium.material->albedo->constant();
        }
        v.grid = medium.kind == MediumKind::Grid;
        v.medium_id = region.boundary_medium ? region.medium_index + 1u : 0u;
        v.unbounded = region.boundary_medium && !v.grid;
        v.emission = medium.emission;
        double bound = extinction;
        if (v.grid) {
            if (!medium.grid) throw std::invalid_argument("grid medium has no density asset");
            const auto &grid = *medium.grid;
            if (!has_volume_density(medium)) return;
            v.world_to_local = grid.object_to_index * v.world_to_local;
            v.local_to_material = grid.index_to_object;
            (void)inverse_affine(v.world_to_local);
            v.bounds = volume_local_bounds(region, medium);
            v.root_byte = grid.nano.root_byte;
            v.density_scale = medium.density_scale;
            bound *= double(grid.maximum()) * medium.density_scale;
            const auto &data = buffers(grid);
            v.control_bounds = data.bounds;
            v.density = data.density;
            v.majorants = data.majorants;
            v.trilinear_control = data.trilinear;
        }
        if (medium.material) {
            v.albedo = bind_field(upload_field(medium.material->albedo, fields), v.local_to_material);
            v.anisotropy = bind_field(upload_field(medium.material->anisotropy, fields), v.local_to_material);
        }
        if (thermal) {
            const auto &temperature = *medium.temperature_grid;
            v.temperature_varying = !temperature.empty();
            if (v.temperature_varying) v.temperature = buffers(temperature).density;
            v.temperature_root = temperature.nano.root_byte;
            v.temperature_bounds = temperature.bounds();
            v.local_to_temperature = temperature.object_to_index * v.local_to_material;
            (void)inverse_affine(v.local_to_temperature);
            v.temperature_scale = medium.temperature_scale;
            v.temperature_offset = medium.temperature_offset;
            v.emission_scale = medium.emission_scale;
            v.thermal = true;
            v.emission_varying = v.temperature_varying || v.scattering_varying;
            if (!blackbody_uploaded) {
                std::vector<runes::float3> samples;
                samples.reserve(8193);
                for (unsigned i = 0; i <= 8192; ++i)
                    samples.push_back(to_runes(blackbody_rgb(maximum_blackbody_temperature * i / 8192.)));
                blackbody = check_gpu(device.create_buffer<runes::float3>(samples));
                blackbody_uploaded = true;
            }
            v.blackbody = blackbody;
        }
        if (!v.unbounded &&
            (!finite(v.bounds.min) || !finite(v.bounds.max) ||
             !(v.bounds.max.x > v.bounds.min.x && v.bounds.max.y > v.bounds.min.y && v.bounds.max.z > v.bounds.min.z)))
            throw std::invalid_argument("volume bounds must be finite and have positive extent");
        const auto local_to_world = inverse_affine(v.world_to_local);
        for (unsigned c = 0; c < 8; ++c)
            if (!finite(transform_point(local_to_world, volume_corner(v.bounds, c))))
                throw std::invalid_argument("volume transform exceeds finite world coordinates");
        if (v.grid) {
            // Every octree child scales all three cell axes by 1/2. The longest
            // transformed body diagonal also handles shear and nonuniform scale.
            double diagonal = 0.;
            for (unsigned corner = 0; corner < 8; ++corner) {
                double length_squared = 0.;
                for (unsigned row = 0; row < 3; ++row) {
                    double component = 0.;
                    const double extent[]{double(v.control_bounds.max.x) - v.control_bounds.min.x,
                                          double(v.control_bounds.max.y) - v.control_bounds.min.y,
                                          double(v.control_bounds.max.z) - v.control_bounds.min.z};
                    for (unsigned axis = 0; axis < 3; ++axis)
                        component += local_to_world(row, axis) * extent[axis] * ((corner & (1u << axis)) ? 1. : -1.);
                    length_squared += component * component;
                }
                diagonal = std::max(diagonal, std::sqrt(length_squared));
            }
            const auto st = volume_extinction(v);
            const double coefficient[]{double(st.x) * v.density_scale, double(st.y) * v.density_scale,
                                       double(st.z) * v.density_scale};
            const ControlKey key{medium.grid.get(), diagonal, coefficient[0], coefficient[1], coefficient[2]};
            auto [it, inserted] = controls.try_emplace(key);
            if (inserted) {
                const auto &nodes = buffers(*medium.grid).nodes;
                std::vector<runes::float3> values(nodes.size());
                auto build = [&](auto &self, unsigned index, double size) -> void {
                    const auto &node = nodes[index];
                    for (unsigned channel = 0; channel < 3; ++channel)
                        values[index][channel] = float(residual_control(node.minimum * coefficient[channel],
                                                                        node.average * coefficient[channel],
                                                                        node.maximum * coefficient[channel], size));
                    if (node.children)
                        for (unsigned child = 0; child < 8; ++child) self(self, node.children + child, size * .5);
                };
                build(build, 0, diagonal);
                it->second = check_gpu(device.create_buffer<runes::float3>(values));
                result.residual_control_bytes += values.size() * sizeof(runes::float3);
            }
            v.residual_control = it->second;
        }
        if (v.grid && extinction == 0.f && emissive) {
            // Emission can have support where extinction is zero. A positive
            // Poisson proposal there estimates the source without inventing absorption.
            const auto extent = v.bounds.max - v.bounds.min;
            auto axis_length = [&](Vec3 axis) {
                const auto v = transform_vector(local_to_world, axis);
                return std::hypot(double(v.x), double(v.y), double(v.z));
            };
            const double diameter =
                axis_length({extent.x, 0, 0}) + axis_length({0, extent.y, 0}) + axis_length({0, 0, extent.z});
            v.emission_sampling_rate = float(4. / diameter);
            if (!(v.emission_sampling_rate > 0.f) || !std::isfinite(v.emission_sampling_rate))
                throw std::invalid_argument("emission sampling rate exceeds FP32 range");
            bound = v.emission_sampling_rate;
        }
        total_bound += bound;
        if (!(total_bound < double(std::numeric_limits<float>::max()) / 4.))
            throw std::invalid_argument("overlapping extinction majorants exceed FP32 capacity");
        result.emissive |= emissive;
        result.scattering |= volume_has_scattering(v);
        if (emissive) emission_proposals.push_back(make_volume_emission_proposal(v, medium));
        result.regions.push_back(std::move(v));
    };
    for (const auto &region : regions) {
        if (region.medium_index >= media.size()) throw std::invalid_argument("volume medium index out of range");
        const auto &medium = media[region.medium_index];
        Medium transport = medium;
        if (medium.emission_grid) transport.emission = {};
        upload_region(region, transport);
        if (medium.emission_grid) {
            Medium source = medium;
            source.kind = MediumKind::Grid;
            source.grid = medium.emission_grid;
            source.sigma_a = {};
            source.sigma_s = {};
            source.material.reset();
            source.density_scale = 1.f;
            source.temperature_grid.reset();
            source.emission_grid.reset();
            upload_region(region, source);
        }
    }
    upload_volume_emitters(device, emission_proposals, result);
    result.field_bytes = fields.bytes - result.density_bytes;
    if (metrics) {
        metrics->count("volume_regions", result.regions.size());
        metrics->count("volume_density_bytes", result.density_bytes);
        metrics->count("volume_field_bytes", result.field_bytes);
        metrics->count("volume_majorant_bytes", result.majorant_bytes);
        metrics->count("volume_residual_control_bytes", result.residual_control_bytes);
        metrics->count("volume_emitter_bytes", result.emitter_bytes);
        metrics->count("volume_emitters", result.emitters.size());
    }
    return result;
}
} // namespace sowilo
