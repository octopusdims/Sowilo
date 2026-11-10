#include "light/emitter_distribution.hpp"
#include "medium/blackbody.hpp"
#include "medium/spectral_validation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sowilo {
namespace {
double absorption_luminance(Vec3 extinction, Vec3 albedo, Vec3 rgb) {
    // Same weights as luminance(), kept in FP64 until density is applied.
    return .2126 * double(extinction[0]) * (1. - double(albedo[0])) * rgb[0] +
           .7152 * double(extinction[1]) * (1. - double(albedo[1])) * rgb[1] +
           .0722 * double(extinction[2]) * (1. - double(albedo[2])) * rgb[2];
}
VolumeBounds child_bounds(VolumeBounds b, unsigned child) {
    const auto mid = b.min * .5f + b.max * .5f;
    return {{child & 4 ? mid[0] : b.min[0], child & 2 ? mid[1] : b.min[1], child & 1 ? mid[2] : b.min[2]},
            {child & 4 ? b.max[0] : mid[0], child & 2 ? b.max[1] : mid[1], child & 1 ? b.max[2] : mid[2]}};
}
constexpr unsigned proposal_blackbody_resolution = 1024;
double spectral_thermal_luminance_upper(double kelvin_upper) {
    if (kelvin_upper <= minimum_blackbody_temperature) return 0.;
    double integral = 0.;
    for (std::size_t i = 0; i < cie.size(); ++i) {
        const double wavelength = spectral_lambda_min_nm + double(spectral_cie_step_nm) * i;
        // Maximize over the whole temperature range. Peak-normalized Planck
        // radiance at a fixed wavelength can fall as temperature increases.
        const double exponent = std::max(blackbody_peak_exponent,
                                         blackbody_radiation_nm_k / (wavelength * kelvin_upper));
        const double weight = (i == 0 || i + 1 == cie.size()) ? .5 : 1.;
        integral += weight * peak_normalized_planck(exponent) * cie[i][1];
    }
    // The CIE Y factors used by the thermal source and Film cancel here.
    return integral * spectral_cie_step_nm;
}
const auto &spectral_thermal_powers() {
    static const auto values = [] {
        std::array<double, proposal_blackbody_resolution + 1u> table{};
        for (unsigned i = 0; i < table.size(); ++i)
            table[i] = spectral_thermal_luminance_upper(maximum_blackbody_temperature * i /
                                                        proposal_blackbody_resolution);
        return table;
    }();
    return values;
}
double spectral_thermal_power(const Medium &medium) {
    const double upper = spectral_temperature_range(medium).upper;
    if (upper <= minimum_blackbody_temperature) return 0.;
    const double coordinate = upper * (double(proposal_blackbody_resolution) / maximum_blackbody_temperature);
    const auto bin = std::min(static_cast<unsigned>(std::ceil(coordinate)), proposal_blackbody_resolution);
    return spectral_absorption_upper(medium) * spectral_thermal_powers()[bin] * medium.emission_scale;
}
// A conservative temperature proxy over a density cell, including independently
// transformed temperature fields. No density or temperature voxels are expanded.
float temperature_max(const DensityGrid &grid, VolumeBounds query) {
    if (grid.empty()) return 0.f;
    auto visit = [&](auto &&self, unsigned index, VolumeBounds bounds) -> float {
        if (bounds.max[0] < query.min[0] || bounds.max[1] < query.min[1] || bounds.max[2] < query.min[2] ||
            bounds.min[0] > query.max[0] || bounds.min[1] > query.max[1] || bounds.min[2] > query.max[2])
            return 0.f;
        const auto &node = grid.hierarchy.majorants[index];
        if (!node.children ||
            (query.min[0] <= bounds.min[0] && query.min[1] <= bounds.min[1] && query.min[2] <= bounds.min[2] &&
             query.max[0] >= bounds.max[0] && query.max[1] >= bounds.max[1] && query.max[2] >= bounds.max[2]))
            return node.maximum;
        float result = 0.f;
        for (unsigned c = 0; c < octree_child_count; ++c)
            result = std::max(result, self(self, node.children + c, child_bounds(bounds, c)));
        return result;
    };
    return visit(visit, 0, grid.hierarchy.bounds);
}
} // namespace

VolumeEmissionProposal make_volume_emission_proposal(const MediumLocalPlan &v, const Medium &medium,
                                                     const Mat4 &world_to_local, bool spectral) {
    VolumeEmissionProposal result;
    const double emission_power = medium.emission_spectrum ? spectral_curve_luminance(*medium.emission_spectrum)
                                                            : luminance(v.emission);
    if (emission_power == 0. && !v.thermal) return result;
    const auto extent = v.bounds.max - v.bounds.min;
    // Unbounded boundary media can carry a finite proposal box supplied by the
    // scene. It affects only sampling, never the physical medium's support.
    if (!(extent[0] > 0.f && extent[1] > 0.f && extent[2] > 0.f) || !finite(extent)) return result;
    Mat4 unit_to_local = runes::identity_matrix<4>();
    unit_to_local(0, 0) = extent[0];
    unit_to_local(1, 1) = extent[1];
    unit_to_local(2, 2) = extent[2];
    unit_to_local(0, 3) = v.bounds.min[0];
    unit_to_local(1, 3) = v.bounds.min[1];
    unit_to_local(2, 3) = v.bounds.min[2];
    result.unit_to_world = inverse_affine(world_to_local) * unit_to_local;
    (void)inverse_affine(result.unit_to_world);
    const auto volume = std::abs(linear_determinant(result.unit_to_world));
    result.topology = v.grid ? medium.grid->hierarchy.majorants : std::vector<MajorantNode>{{1.f, 0u}};
    result.mass.resize(result.topology.size());
    // Tabulate the same relative blackbody spectrum used at runtime. The bound
    // is only a proposal: its accuracy cannot change the rendered expectation.
    std::vector<Vec3> thermal_table;
    const double thermal_power = v.thermal && spectral ? spectral_thermal_power(medium) : 0.;
    if (v.thermal && !spectral) {
        thermal_table.reserve(proposal_blackbody_resolution + 1u);
        for (unsigned i = 0; i <= proposal_blackbody_resolution; ++i)
            thermal_table.push_back(blackbody_rgb(maximum_blackbody_temperature * i / proposal_blackbody_resolution));
    }
    auto visit = [&](auto &&self, unsigned index, VolumeBounds bounds, double fraction) -> double {
        const auto &node = result.topology[index];
        double mass = 0.;
        if (node.children) {
            for (unsigned c = 0; c < octree_child_count; ++c)
                mass += self(self, node.children + c, child_bounds(bounds, c), fraction / double(octree_child_count));
        } else if (node.maximum > 0.f) {
            double source = emission_power;
            if (spectral) source += thermal_power;
            else if (v.thermal) {
                const auto inf = std::numeric_limits<float>::infinity();
                VolumeBounds query{{inf, inf, inf}, {-inf, -inf, -inf}};
                for (unsigned c = 0; c < 8; ++c) {
                    const auto p = transform_point(v.local_to_temperature, volume_corner(bounds, c));
                    query.min = min(query.min, p);
                    query.max = max(query.max, p);
                }
                const double kelvin =
                    std::clamp((double(temperature_max(*medium.temperature_grid, query)) - v.temperature_offset) *
                                   v.temperature_scale,
                               0., maximum_blackbody_temperature);
                if (kelvin > minimum_blackbody_temperature) {
                    const double x = kelvin * (double(proposal_blackbody_resolution) / maximum_blackbody_temperature);
                    const auto i = std::min(unsigned(x), proposal_blackbody_resolution - 1u);
                    const auto rgb = thermal_table[i] * float(1. - (x - i)) + thermal_table[i + 1] * float(x - i);
                    // Keep all coefficient factors in FP64 until density is
                    // included below. A per-unit FP32 absorption bound can
                    // round to zero while the physical grid source is nonzero.
                    const auto st = v.material ? v.sigma_t : v.sigma_a;
                    const auto a = v.material ? v.albedo.lower : Vec3{};
                    source += absorption_luminance(st, a, rgb) * v.emission_scale;
                }
            }
            mass = source * node.maximum * (v.grid ? v.density_scale : 1.f) * volume * fraction;
        }
        if (!std::isfinite(mass)) throw std::invalid_argument("volume emission proposal exceeds host numeric range");
        return result.mass[index] = mass;
    };
    visit(visit, 0, v.bounds, 1.);
    return result;
}

} // namespace sowilo
