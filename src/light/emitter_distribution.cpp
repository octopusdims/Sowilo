#include "light/emitter_distribution.hpp"
#include "medium/blackbody.hpp"
#include <algorithm>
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

VolumeEmissionProposal make_volume_emission_proposal(const MediumLocalPlan &v, const Medium &medium, const Mat4 &world_to_local) {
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
    if (v.thermal) {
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
            if (v.thermal) {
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
