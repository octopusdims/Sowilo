#include "scene/volume_table_cursor.hpp"
#include "assets/asset_table.hpp"
#include "field/field_table.hpp"
#include "medium/material_table.hpp"
#include "medium/cell_table.hpp"
#include "light/emitter_table.hpp"
#include "medium/blackbody.hpp"
#include <limits>
#include <map>
#include <tuple>

namespace sowilo {
namespace {
using namespace volume_table;

bool finite_nonnegative(float value) { return std::isfinite(value) && value >= 0.f; }
bool medium_coefficients_valid(const Medium &m) {
    return nonnegative(m.sigma_a) && nonnegative(m.sigma_s) && nonnegative(m.emission) && finite_extinction(m) &&
           valid_phase_asymmetry(m.g) && finite_nonnegative(m.density_scale) &&
           finite_nonnegative(m.temperature_scale) && std::isfinite(m.temperature_offset) &&
           finite_nonnegative(m.emission_scale);
}
bool material_ranges_valid(const MediumMaterial &v) {
    return nonnegative(material_extinction_lower(v)) && nonnegative(material_extinction_upper(v)) &&
           (!v.extinction_field || v.extinction_field->type == VolumeFieldType::Color) &&
           v.albedo->type == VolumeFieldType::Color && nonnegative(v.albedo->lower) && v.albedo->upper.x <= 1.f &&
           v.albedo->upper.y <= 1.f && v.albedo->upper.z <= 1.f && v.anisotropy->type == VolumeFieldType::Scalar &&
           valid_phase_asymmetry(v.anisotropy->lower.x) && valid_phase_asymmetry(v.anisotropy->upper.x);
}
void validate_medium(const Medium &m) {
    if (!medium_coefficients_valid(m))
        throw std::invalid_argument("volume arena medium has invalid coefficients or scales");
    if (m.kind == MediumKind::Grid && !m.grid)
        throw std::invalid_argument("volume arena grid medium has no density asset");
    if (m.grid && double(m.grid->maximum()) * m.density_scale >
                      double(std::numeric_limits<float>::max()) / (1. + coefficient_ulp_margin))
        throw std::invalid_argument("scaled volume density exceeds FP32 headroom");
    if (m.temperature_grid)
        validate_temperature_range(m.temperature_grid->maximum(), m.temperature_offset, m.temperature_scale);
    if (!m.material) return;
    const auto &v = *m.material;
    validate_volume_field(v.albedo);
    validate_volume_field(v.anisotropy);
    if (v.extinction_field) validate_volume_field(v.extinction_field);
    if (!material_ranges_valid(v)) throw std::invalid_argument("volume arena material has invalid parameter ranges");
    if (v.phase) validate_phase_descriptor(*v.phase);
}

VolumeRegionPlan make_region_plan(const Volume &region, const Medium &m, Vec3 extinction, bool emissive, bool thermal) {
    VolumeRegionPlan v;
    v.world_to_local = inverse_affine(region.object_to_world);
    v.local_to_material = Mat4{};
    v.grid = m.kind == MediumKind::Grid;
    v.material = bool(m.material);
    v.unbounded = region.boundary_medium && !v.grid;
    v.medium_id = region.boundary_medium ? region.medium_index + 1u : 0u;
    v.bounds = volume_local_bounds(region, m);
    v.sigma_a = m.sigma_a;
    v.sigma_s = m.sigma_s;
    v.sigma_t = extinction;
    v.g = m.g;
    v.emission = m.emission;
    v.emissive = emissive;
    v.thermal = thermal;
    v.density_scale = v.grid ? m.density_scale : 1.f;
    if (v.grid) {
        v.world_to_local =
            rounded(multiply(inverse_double(m.grid->index_to_object), inverse_double(region.object_to_world)));
        v.local_to_material = m.grid->index_to_object;
        v.control_bounds = m.grid->hierarchy.bounds;
    }
    if (m.material) {
        v.extinction_lower = material_extinction_lower(*m.material);
        v.extinction_average = midpoint(v.extinction_lower, extinction);
        v.extinction_varying = material_extinction_varying(*m.material);
        v.scattering_varying = v.extinction_varying || !m.material->albedo->constant();
        v.albedo.lower = m.material->albedo->lower;
        v.albedo.upper = m.material->albedo->upper;
    }
    if (!v.unbounded && (!finite(v.bounds.min) || !finite(v.bounds.max) || v.bounds.max.x <= v.bounds.min.x ||
                         v.bounds.max.y <= v.bounds.min.y || v.bounds.max.z <= v.bounds.min.z))
        throw std::invalid_argument("volume arena region bounds require finite bounds with positive extent");
    return v;
}

std::uint32_t append_region_values(VolumeTableCursor &cursor, const VolumeRegionPlan &v, const Mat4 &local_to_world, VolumeBounds world) {
    using namespace volume_table;
    auto &out = cursor.out;
    const auto value = index(out.values.size());
    add_matrix(cursor, v.world_to_local);
    out.values.push_back(row(v.bounds.min, v.density_scale));
    out.values.push_back(row(v.bounds.max, v.emission_sampling_rate));
    add_matrix(cursor, local_to_world);
    out.values.push_back(row(v.control_bounds.min));
    out.values.push_back(row(v.control_bounds.max));
    out.values.push_back(row(v.sigma_a));
    out.values.push_back(row(v.sigma_s));
    out.values.push_back(row(v.emission, v.g));
    add_matrix(cursor, v.local_to_temperature);
    out.values.push_back({v.temperature_scale, v.temperature_offset, v.emission_scale, 0});
    out.values.push_back(row(world.min));
    out.values.push_back(row(world.max));
    return value;
}

void add_region(VolumeTableCursor &cursor, const Volume &region, const Medium &m) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &region_rows = cursor.region_rows;
    auto &total_bound = cursor.total_bound;
    auto &blackbody = cursor.blackbody;
    auto &proposals = cursor.proposals;
    if (m.kind == MediumKind::Vacuum) return;
    validate_medium(m);
    const auto extinction = m.material ? material_extinction_upper(*m.material) : m.sigma_a + m.sigma_s;
    const bool thermal = m.temperature_grid && m.emission_scale > 0.f && medium_absorbs(m);
    const bool emissive = positive(m.emission) || thermal;
    if (!positive(extinction) && !emissive) return;
    if (!has_volume_density(m)) return;
    auto v = make_region_plan(region, m, extinction, emissive, thermal);
    const auto local_to_world = inverse_affine(v.world_to_local);
    const auto world = world_bounds(inverse_double(v.world_to_local), v.bounds);
    const auto [ray_k, ray_bias] = ray_error(v.world_to_local);
    const auto density = v.grid ? encode_asset(cursor, *m.grid, m.grid.get()) : invalid;
    const auto material = m.material ? encode_material(cursor, *m.material, v.local_to_material) : invalid;
    std::uint32_t temperature = invalid;
    if (thermal) {
        temperature = encode_asset(cursor, *m.temperature_grid, m.temperature_grid.get());
        v.local_to_temperature = rounded(
            multiply(inverse_double(m.temperature_grid->index_to_object), double_matrix(v.local_to_material)));
        v.temperature_scale = m.temperature_scale;
        v.temperature_offset = m.temperature_offset;
        v.emission_scale = m.emission_scale;
        v.temperature_varying = !m.temperature_grid->empty();
        v.temperature_bounds = m.temperature_grid->bounds();
        v.emission_varying = v.temperature_varying || v.scattering_varying;
        blackbody = true;
    }
    const auto cell = v.grid ? encode_density_cells(cursor, m, v, diameter(local_to_world, v.control_bounds))
                             : encode_homogeneous_cell(cursor, v, local_to_world, extinction);
    double bound = maximum_extinction(m) * (v.grid ? double(m.grid->maximum()) * m.density_scale : 1.);
    if (v.grid && emissive) {
        const auto extent = source_proposal_extent(local_to_world, v.bounds);
        constexpr double legacy_emission_proposal_numerator = 4.;
        v.emission_sampling_rate = float(legacy_emission_proposal_numerator / extent);
        if (!(v.emission_sampling_rate >= std::numeric_limits<float>::min()) ||
            !std::isfinite(v.emission_sampling_rate))
            throw std::invalid_argument("volume arena emission rate exceeds FP32");
        bound = std::max(bound, double(v.emission_sampling_rate));
    }
    total_bound += bound;
    constexpr double majorant_sum_headroom = 4.;
    if (!(total_bound < std::numeric_limits<float>::max() / majorant_sum_headroom))
        throw std::invalid_argument("volume arena majorant sum exceeds FP32");
    const auto id = index(out.regions.size());
    const auto value = append_region_values(cursor, v, local_to_world, world);
    std::uint32_t flags =
        (v.grid ? Grid : 0u) | (v.material ? Material : 0u) | (v.unbounded ? Unbounded : 0u) |
        (emissive ? Emissive : 0u) | (thermal ? Thermal : 0u) | (v.extinction_varying ? ExtinctionVarying : 0u) |
        (v.scattering_varying ? ScatteringVarying : 0u) | (v.emission_varying ? EmissionVarying : 0u) |
        (v.temperature_varying ? TemperatureVarying : 0u) | (volume_has_scattering(v) ? ScatteringSupport : 0u);
    region_rows.push_back({flags, v.medium_id, material, density});
    region_rows.push_back({cell.first, cell.second, value, temperature});
    region_rows.push_back({invalid, 0, 0, 0});
    out.regions.push_back({world, v.medium_id, v.unbounded, id, ray_k, ray_bias});
    if (emissive) proposals.emplace_back(id, make_volume_emission_proposal(v, m));
}

HostVolumeTables assemble_volume_tables(VolumeTableCursor &cursor, std::span<const Medium> media,
                                             std::span<const Volume> regions) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &region_rows = cursor.region_rows;
    auto &material_rows = cursor.material_rows;
    auto &asset_rows = cursor.asset_rows;
    auto &field_rows = cursor.field_rows;
    auto &emitter_rows = cursor.emitter_rows;
    auto &blackbody = cursor.blackbody;
    for (const auto &r : regions) {
        if (r.medium_index >= media.size()) throw std::invalid_argument("volume arena medium index out of range");
        const auto &m = media[r.medium_index];
        Medium transport = m;
        if (m.emission_grid) transport.emission = {};
        add_region(cursor, r, transport);
        if (m.emission_grid) {
            Medium source = m;
            source.kind = MediumKind::Grid;
            source.grid = m.emission_grid;
            source.sigma_a = {};
            source.sigma_s = {};
            source.material.reset();
            source.density_scale = 1.f;
            source.temperature_grid.reset();
            source.emission_grid.reset();
            add_region(cursor, r, source);
        }
    }
    encode_emitters(cursor);
    const auto rb = index(out.meta.size());
    out.meta.insert(out.meta.end(), region_rows.begin(), region_rows.end());
    const auto mb = index(out.meta.size());
    out.meta.insert(out.meta.end(), material_rows.begin(), material_rows.end());
    const auto ab = index(out.meta.size());
    out.meta.insert(out.meta.end(), asset_rows.begin(), asset_rows.end());
    const auto fb = index(out.meta.size());
    out.meta.insert(out.meta.end(), field_rows.begin(), field_rows.end());
    const auto eb = index(out.meta.size());
    out.meta.insert(out.meta.end(), emitter_rows.begin(), emitter_rows.end());
    std::uint32_t bb = invalid;
    if (blackbody) {
        bb = index(out.values.size());
        for (unsigned i = 0; i <= blackbody_lut_resolution; ++i)
            out.values.push_back(row(blackbody_rgb(maximum_blackbody_temperature * i / blackbody_lut_resolution)));
    }
    out.meta[0] = {rb, index(region_rows.size() / region_meta_stride), mb,
                   index(material_rows.size() / material_meta_stride)};
    out.meta[1] = {ab, index(asset_rows.size()), fb, index(field_rows.size())};
    out.meta[2] = {eb, index(emitter_rows.size()), bb, 0};
    if (out.words.empty()) out.words.push_back(0);
    if (out.values.empty()) out.values.push_back({});
    return std::move(out);
}

} // namespace

HostVolumeTables pack_volume_tables(std::span<const Medium> media, std::span<const Volume> regions,
                                    VolumeControlSettings control) {
    if (control.kind != VolumeControlKind::Constant || control.grid != VolumeControlGrid::Bounds)
        throw std::invalid_argument("volume upload only supports constant control with bounds cells");
    VolumeTableCursor cursor;
    return assemble_volume_tables(cursor, media, regions);
}
} // namespace sowilo
