#include "scene/volume_table_cursor.hpp"
#include "assets/asset_table.hpp"
#include "field/field_table.hpp"
#include "medium/material_table.hpp"
#include "medium/cell_table.hpp"
#include "light/emitter_table.hpp"
#include "medium/blackbody.hpp"
#include "scene/medium_color_mode.hpp"
#include "medium/validation.hpp"
#include "transport/residual_control.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

namespace sowilo {
namespace {
using namespace volume_table;

VolumeRegionPlan make_region_plan(const Volume &region, const Medium &m, Vec3 extinction, bool emissive, bool thermal) {
    VolumeRegionPlan v;
    v.world_to_local = inverse_affine(region.object_to_world);
    v.local_to_material = runes::identity_matrix<4>();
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
    if (!v.unbounded && (!finite(v.bounds.min) || !finite(v.bounds.max) || v.bounds.max[0] <= v.bounds.min[0] ||
                         v.bounds.max[1] <= v.bounds.min[1] || v.bounds.max[2] <= v.bounds.min[2]))
        throw std::invalid_argument("volume arena region bounds require finite bounds with positive extent");
    return v;
}

bool spatial_phase(const MediumMaterial &material) {
    if (!material.phase) return !material.anisotropy->constant();
    const auto &phase = *material.phase;
    if (phase.kind == PhaseKind::Rayleigh) return false;
    return !phase.g1->constant() ||
           (phase.kind == PhaseKind::DualHg && (!phase.g2->constant() || !phase.weight->constant()));
}

void encode_region_spectra(VolumeTableCursor &cursor, std::uint32_t region, std::uint32_t medium, const Medium &m) {
    auto &out = cursor.out;
    if (!medium_has_spectra(m)) {
        if (!out.spectral_coefficients.empty()) out.spectral_coefficients.emplace_back();
        return;
    }
    auto &encoded = cursor.spectral_media[medium];
    auto encode = [&](const std::optional<SpectralCurve> &curve, runes::uint2 &cached) -> runes::uint2 {
        if (!curve) return {};
        if (cached[1] == 0u) {
            const auto ref = append_spectral_curve(out.spectral_curves, *curve);
            cached = {ref.offset, ref.count};
        }
        return cached;
    };
    // The transport and independent-source records share authored knot data,
    // but each record contains only the roles that are active in its region.
    VolumeSpectralCoefficients record{encode(m.sigma_a_spectrum, encoded.sigma_a),
                                      encode(m.sigma_s_spectrum, encoded.sigma_s),
                                      encode(m.emission_spectrum, encoded.emission), {}, {}};
    if (m.material) {
        record.extinction = encode(m.material->extinction_spectrum, encoded.extinction);
        record.albedo = encode(m.material->albedo_spectrum, encoded.albedo);
    }
    if (out.spectral_coefficients.empty()) out.spectral_coefficients.resize(region);
    out.spectral_coefficients.push_back(record);
}

void add_region(VolumeTableCursor &cursor, const Volume &region, const Medium &m, ColorMode mode) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &total_bound = cursor.total_bound;
    auto &blackbody = cursor.blackbody;
    auto &proposals = cursor.proposals;
    if (m.kind == MediumKind::Vacuum) return;
    const bool spectral = mode == ColorMode::Spectral;
    auto extinction = m.material ? material_extinction_upper(*m.material) : m.sigma_a + m.sigma_s;
    const bool native_extinction = spectral && medium_has_native_extinction(m);
    if (native_extinction) {
        const float envelope = upper(native_extinction_envelope(m));
        extinction = {envelope, envelope, envelope};
    }
    const bool thermal = m.temperature_grid && m.emission_scale > 0.f &&
                         (spectral ? spectral_absorption_upper(m) > 0. : medium_absorbs(m));
    const bool emissive = medium_has_ordinary_emission(m) || thermal;
    if (!positive(extinction) && !emissive) return;
    if (!has_volume_density(m)) return;
    auto v = make_region_plan(region, m, extinction, emissive, thermal);
    if (native_extinction) v.extinction_lower = v.extinction_average = extinction;
    const auto local_to_world = inverse_affine(v.world_to_local);
    const auto world = world_bounds(inverse_double(v.world_to_local), v.bounds);
    const auto [ray_k, ray_bias] = ray_error(v.world_to_local);
    const auto density =
        v.grid ? encode_asset(cursor, *m.grid, std::array{m.grid->bounds().min, m.grid->bounds().max}) : invalid;
    const auto material = m.material ? encode_material(cursor, *m.material, v.local_to_material) : invalid;
    std::uint32_t temperature = invalid;
    if (thermal) {
        temperature = encode_asset(cursor, *m.temperature_grid,
                                   std::array{m.temperature_grid->bounds().min, m.temperature_grid->bounds().max});
        v.local_to_temperature =
            rounded(multiply(inverse_double(m.temperature_grid->index_to_object), double_matrix(v.local_to_material)));
        v.temperature_scale = m.temperature_scale;
        v.temperature_offset = m.temperature_offset;
        v.emission_scale = m.emission_scale;
        v.temperature_varying = !m.temperature_grid->empty();
        v.temperature_bounds = m.temperature_grid->bounds();
        v.emission_varying = v.temperature_varying || v.scattering_varying;
        blackbody |= !spectral;
    }
    const double control_diameter = v.grid ? diameter(local_to_world, v.control_bounds)
                                   : v.unbounded ? 1. : diameter(local_to_world, v.bounds);
    double bound = (native_extinction ? extinction[0] : maximum_extinction(m)) *
                   (v.grid ? double(m.grid->maximum()) * m.density_scale : 1.);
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
    const auto cell = v.grid ? encode_density_cells(cursor, m, v, control_diameter, residual_control, spectral)
                             : encode_homogeneous_cell(cursor, v, extinction, control_diameter, residual_control);
    const auto id = index(out.regions.size());
    const bool scattering = !spectral ? volume_has_scattering(v)
                            : m.material ? positive(extinction) &&
                                               maximum_medium_band(m.material->albedo_spectrum, v.albedo.upper) > 0.f
                                         : maximum_medium_band(m.sigma_s_spectrum, m.sigma_s) > 0.f;
    std::uint32_t flags =
        (v.grid ? Grid : 0u) | (v.material ? Material : 0u) | (v.unbounded ? Unbounded : 0u) |
        (emissive ? Emissive : 0u) | (thermal ? Thermal : 0u) | (v.extinction_varying ? ExtinctionVarying : 0u) |
        (v.scattering_varying ? ScatteringVarying : 0u) | (v.emission_varying ? EmissionVarying : 0u) |
        (v.temperature_varying ? TemperatureVarying : 0u) | (scattering ? ScatteringSupport : 0u);
    out.region_records.push_back({.medium_id = v.medium_id,
                                  .medium = {.flags = flags,
                                             .material = material,
                                             .density_asset = density,
                                             .cells = cell.first,
                                             .cell_count = cell.second,
                                             .temperature_asset = temperature,
                                             .support_lower = v.bounds.min,
                                             .support_upper = v.bounds.max,
                                             .density_scale = v.density_scale,
                                             .emission_sampling_rate = v.emission_sampling_rate,
                                             .control_lower = v.control_bounds.min,
                                             .control_upper = v.control_bounds.max,
                                             .sigma_a = v.sigma_a,
                                             .sigma_s = v.sigma_s,
                                             .emission = v.emission,
                                             .anisotropy = v.g,
                                             .to_temperature = v.local_to_temperature,
                                             .temperature_scale = v.temperature_scale,
                                             .temperature_offset = v.temperature_offset,
                                             .emission_scale = v.emission_scale},
                                  .world_to_local = v.world_to_local,
                                  .local_to_world = local_to_world});
    out.regions.push_back({world, v.medium_id, v.unbounded, id, ray_k, ray_bias});
    if (spectral) {
        encode_region_spectra(cursor, id, region.medium_index, m);
        out.spectral_spatial |= v.grid || v.extinction_varying || v.scattering_varying || v.emission_varying || thermal ||
                                (m.material && spatial_phase(*m.material));
        // The diagonal guides the residual control but does not bound the
        // coefficients. Keep a finite positive representation for the shader.
        out.spectral_diameters.push_back(static_cast<float>(std::clamp(
            control_diameter, double(std::numeric_limits<float>::min()), double(std::numeric_limits<float>::max()))));
    }
    if (emissive) proposals.emplace_back(id, make_volume_emission_proposal(v, m, v.world_to_local, spectral));
}

HostVolumeTables assemble_volume_tables(VolumeTableCursor &cursor, std::span<const Medium> media,
                                        std::span<const Volume> regions, ColorMode mode) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &blackbody = cursor.blackbody;
    std::vector<bool> validated_media(media.size());
    for (const auto &r : regions) {
        if (r.medium_index >= media.size()) throw std::invalid_argument("volume arena medium index out of range");
        const auto &m = media[r.medium_index];
        const bool first_use = !validated_media[r.medium_index];
        if (first_use) {
            validate_medium_color_mode(m, mode);
            if (m.kind != MediumKind::Vacuum) validate_medium(m);
            validated_media[r.medium_index] = true;
        }
        if (!m.emission_grid) {
            add_region(cursor, r, m, mode);
            continue;
        }
        Medium transport = m;
        transport.emission = {};
        transport.emission_spectrum.reset();
        add_region(cursor, r, transport, mode);
        Medium source = m;
        source.kind = MediumKind::Grid;
        source.grid = m.emission_grid;
        source.sigma_a = {};
        source.sigma_s = {};
        source.sigma_a_spectrum.reset();
        source.sigma_s_spectrum.reset();
        source.material.reset();
        source.density_scale = 1.f;
        source.temperature_grid.reset();
        source.emission_grid.reset();
        if (first_use) validate_medium(source);
        add_region(cursor, r, source, mode);
    }
    encode_emitters(
        static_cast<EmitterTableCursor>(cursor), [&](unsigned id, unsigned emitter, const Mat4 &world_to_unit) {
            const auto [ray_k, ray_bias] = ray_error(world_to_unit);
            out.emitter_regions.push_back({world_bounds(inverse_double(world_to_unit), {{0, 0, 0}, {1, 1, 1}}), 0u,
                                           false, emitter, ray_k, ray_bias});
            out.region_records[id].emitter = emitter;
        });
    if (blackbody)
        for (unsigned i = 0; i <= blackbody_lut_resolution; ++i)
            out.blackbody.push_back(blackbody_rgb(maximum_blackbody_temperature * i / blackbody_lut_resolution));
    if (!out.spectral_spatial) out.spectral_diameters.clear();
    return std::move(out);
}

} // namespace

HostVolumeTables pack_volume_tables(std::span<const Medium> media, std::span<const Volume> regions, ColorMode mode) {
    if (mode != ColorMode::Rgb && mode != ColorMode::Spectral) throw std::invalid_argument("invalid color mode");
    VolumeTableCursor cursor;
    if (mode == ColorMode::Spectral && std::any_of(media.begin(), media.end(), medium_has_spectra))
        cursor.spectral_media.resize(media.size());
    return assemble_volume_tables(cursor, media, regions, mode);
}
} // namespace sowilo
