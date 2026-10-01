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
        if (m.phase) validate_phase_descriptor(*m.phase);
        if (m.extinction_field) {
            validate_volume_field(m.extinction_field);
            if (m.extinction_field->type != VolumeFieldType::Color ||
                !nonnegative(m.extinction_field->lower) || !nonnegative(m.extinction_field->upper))
                throw std::invalid_argument("volume extinction requires a finite nonnegative RGB field");
        }
        if (!nonnegative(material_extinction_lower(m)) || !nonnegative(material_extinction_upper(m)) ||
            !m.albedo || !m.anisotropy ||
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
    std::vector<TrilinearControlNode> control_nodes;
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
            rebuild ? control_hierarchy.bounds : grid.hierarchy.bounds, control_hierarchy.controls};
}
float upper_bound(double value) {
    if (value == 0.) return 0.f;
    const auto expanded = value * (1. + 32. * std::numeric_limits<float>::epsilon());
    const auto result = std::nextafter(float(expanded), INFINITY);
    if (!std::isfinite(result)) throw std::invalid_argument("composed volume extinction exceeds FP32 headroom");
    return std::max(result, std::numeric_limits<float>::min());
}
float lower_bound(double value) {
    if (value <= 0.) return 0.f;
    return std::max(0.f, std::nextafter(float(value * (1. - 32. * std::numeric_limits<float>::epsilon())), 0.f));
}
Vec3 midpoint(Vec3 lo, Vec3 hi) {
    return {float((double(lo.x) + hi.x) * .5), float((double(lo.y) + hi.y) * .5),
            float((double(lo.z) + hi.z) * .5)};
}
struct ComposedBuffers {
    runes::Buffer<runes::float3> bounds, control, residual;
};
ComposedBuffers upload_composed_bounds(const runes::Device &device, const GridBuffers &density,
                                      const GpuVolume &v, double diagonal, GpuVolumes &result) {
    std::vector<runes::float3> bounds(density.nodes.size() * 3), control(density.nodes.size());
    std::vector<runes::float3> residual(density.control_nodes.empty() ? 0 : density.nodes.size() * 2);
    const float lo[]{v.extinction_lower.x, v.extinction_lower.y, v.extinction_lower.z};
    const float hi[]{v.sigma_t.x, v.sigma_t.y, v.sigma_t.z};
    const float proxy[]{v.extinction_average.x, v.extinction_average.y, v.extinction_average.z};
    auto build = [&](auto &self, unsigned index, double size) -> void {
        const auto &node = density.nodes[index];
        for (unsigned channel = 0; channel < 3; ++channel) {
            const auto lower = lower_bound(double(node.minimum) * v.density_scale * lo[channel]);
            const auto upper = upper_bound(double(node.maximum) * v.density_scale * hi[channel]);
            const auto average = std::clamp(float(double(node.average) * v.density_scale * proxy[channel]), lower, upper);
            bounds[index * 3][channel] = upper;
            bounds[index * 3 + 1][channel] = lower;
            bounds[index * 3 + 2][channel] = average;
            control[index][channel] = float(residual_control(lower, average, upper, size));
            if (!residual.empty()) {
                const auto &corners = density.control_nodes[index].corners;
                const auto [begin, end] = std::minmax_element(corners.begin(), corners.end());
                const double control_lower = double(*begin) * v.density_scale * proxy[channel];
                const double control_upper = double(*end) * v.density_scale * proxy[channel];
                // The field may attain any verified value independently of the
                // density interpolant. Bound their product versus all control
                // corners, with headroom for FP32 polynomial reconstruction.
                const double error = 64. * std::numeric_limits<float>::epsilon() *
                    std::max({double(upper), std::abs(control_lower), std::abs(control_upper)});
                residual[index * 2][channel] = std::nextafter(float(lower - control_upper - error), -INFINITY);
                residual[index * 2 + 1][channel] = std::nextafter(float(upper - control_lower + error), INFINITY);
            }
        }
        if (node.children)
            for (unsigned child = 0; child < 8; ++child) self(self, node.children + child, size * .5);
    };
    build(build, 0, diagonal);
    ComposedBuffers buffers{check_gpu(device.create_buffer<runes::float3>(bounds)),
                            check_gpu(device.create_buffer<runes::float3>(control)), {}};
    result.majorant_bytes += bounds.size() * sizeof(runes::float3);
    result.residual_control_bytes += control.size() * sizeof(runes::float3);
    if (!residual.empty()) {
        buffers.residual = check_gpu(device.create_buffer<runes::float3>(residual));
        result.residual_control_bytes += residual.size() * sizeof(runes::float3);
    }
    return buffers;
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
    using ComposedKey = std::tuple<const DensityGrid *, const MediumMaterial *, double, double>;
    std::map<ComposedKey, ComposedBuffers> composed;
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
                                    ? material_extinction_upper(*medium.material) * (Vec3{1, 1, 1} - medium.material->albedo->lower)
                                    : medium.sigma_a;
        const auto st = medium.material ? material_extinction_upper(*medium.material) : medium.sigma_a;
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
            v.sigma_t = material_extinction_upper(*medium.material);
            v.extinction_lower = material_extinction_lower(*medium.material);
            v.extinction_average = midpoint(v.extinction_lower, v.sigma_t);
            v.extinction_varying = material_extinction_varying(*medium.material);
            v.scattering_upper = v.sigma_t * medium.material->albedo->upper;
            v.absorption_upper = absorption;
            v.scattering_varying = v.extinction_varying || !medium.material->albedo->constant();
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
            // The physical evaluator scales density before multiplying a
            // material coefficient. A finite final double product cannot make
            // an overflowing intermediate FP32 density query valid.
            if (double(grid.maximum()) * medium.density_scale >
                double(std::numeric_limits<float>::max()) / (1. + 32. * std::numeric_limits<float>::epsilon()))
                throw std::invalid_argument("scaled volume density exceeds FP32 headroom");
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
            v.phase = upload_phase(*medium.material, fields, v.local_to_material);
            if (medium.material->extinction_field)
                v.extinction_field = bind_field(upload_field(medium.material->extinction_field, fields), v.local_to_material);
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
        auto world_diagonal = [&](const VolumeBounds &bounds) {
            // Every octree child scales all three cell axes by 1/2. The longest
            // transformed body diagonal also handles shear and nonuniform scale.
            double diagonal = 0.;
            for (unsigned corner = 0; corner < 8; ++corner) {
                double length_squared = 0.;
                for (unsigned row = 0; row < 3; ++row) {
                    double component = 0.;
                    const double extent[]{double(bounds.max.x) - bounds.min.x,
                                          double(bounds.max.y) - bounds.min.y,
                                          double(bounds.max.z) - bounds.min.z};
                    for (unsigned axis = 0; axis < 3; ++axis)
                        component += local_to_world(row, axis) * extent[axis] * ((corner & (1u << axis)) ? 1. : -1.);
                    length_squared += component * component;
                }
                diagonal = std::max(diagonal, std::sqrt(length_squared));
            }
            return diagonal;
        };
        if (v.grid) {
            const auto diagonal = world_diagonal(v.control_bounds);
            if (v.extinction_varying) {
                const ComposedKey key{medium.grid.get(), medium.material.get(), v.density_scale, diagonal};
                auto [it, inserted] = composed.try_emplace(key);
                if (inserted) it->second = upload_composed_bounds(device, buffers(*medium.grid), v, diagonal, result);
                v.composed_extinction_bounds = it->second.bounds;
                v.composed_residual_bounds = it->second.residual;
                v.residual_control = it->second.control;
            } else {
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
        } else if (v.extinction_varying) {
            const auto size = v.unbounded ? 1. : world_diagonal(v.bounds);
            float *control[]{&v.extinction_control.x, &v.extinction_control.y, &v.extinction_control.z};
            const float lo[]{v.extinction_lower.x, v.extinction_lower.y, v.extinction_lower.z};
            const float hi[]{v.sigma_t.x, v.sigma_t.y, v.sigma_t.z};
            const float average[]{v.extinction_average.x, v.extinction_average.y, v.extinction_average.z};
            for (unsigned channel = 0; channel < 3; ++channel)
                *control[channel] = float(residual_control(lo[channel], average[channel], hi[channel], size));
        }
        if (v.grid && emissive) {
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
            if (!(v.emission_sampling_rate >= std::numeric_limits<float>::min()) ||
                !std::isfinite(v.emission_sampling_rate))
                throw std::invalid_argument("emission sampling rate exceeds FP32 range");
            bound = std::max(bound, double(v.emission_sampling_rate));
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
GpuVolumes upload_compact_volumes(const runes::Device &device, std::span<const Medium> media,
                                  std::span<const Volume> regions, StartupMetrics *metrics,
                                  VolumeControlSettings settings) {
    GpuVolumes result;
    result.runtime = std::make_shared<RuntimeVolumes>(upload_runtime_volumes(device, media, regions, settings, metrics));
    result.scattering = result.runtime->scattering;
    result.emissive = result.runtime->emissive;
    result.trilinear = result.runtime->trilinear;
    return result;
}
} // namespace sowilo
