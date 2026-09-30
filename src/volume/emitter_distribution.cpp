#include "volume/emitter_distribution.hpp"
#include "volume/blackbody.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace sowilo {
namespace {
double determinant(const Mat4 &m) {
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2), d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}
VolumeBounds child_bounds(VolumeBounds b, unsigned child) {
    const auto mid = b.min * .5f + b.max * .5f;
    return {{child & 4 ? mid.x : b.min.x, child & 2 ? mid.y : b.min.y, child & 1 ? mid.z : b.min.z},
            {child & 4 ? b.max.x : mid.x, child & 2 ? b.max.y : mid.y, child & 1 ? b.max.z : mid.z}};
}
// A conservative temperature proxy over a density cell, including independently
// transformed temperature fields. No density or temperature voxels are expanded.
float temperature_max(const DensityGrid &grid, VolumeBounds query) {
    if (grid.empty()) return 0.f;
    auto visit = [&](auto &&self, unsigned index, VolumeBounds bounds) -> float {
        if (bounds.max.x < query.min.x || bounds.max.y < query.min.y || bounds.max.z < query.min.z ||
            bounds.min.x > query.max.x || bounds.min.y > query.max.y || bounds.min.z > query.max.z)
            return 0.f;
        const auto &node = grid.hierarchy.majorants[index];
        if (!node.children ||
            (query.min.x <= bounds.min.x && query.min.y <= bounds.min.y && query.min.z <= bounds.min.z &&
             query.max.x >= bounds.max.x && query.max.y >= bounds.max.y && query.max.z >= bounds.max.z))
            return node.maximum;
        float result = 0.f;
        for (unsigned c = 0; c < 8; ++c)
            result = std::max(result, self(self, node.children + c, child_bounds(bounds, c)));
        return result;
    };
    return visit(visit, 0, grid.hierarchy.bounds);
}
} // namespace

VolumeEmissionProposal make_volume_emission_proposal(const GpuVolume &v, const Medium &medium) {
    VolumeEmissionProposal result;
    if (luminance(v.emission) == 0. && !v.thermal) return result;
    const auto extent = v.bounds.max - v.bounds.min;
    // Unbounded boundary media can carry a finite proposal box supplied by the
    // scene. It affects only sampling, never the physical medium's support.
    if (!(extent.x > 0.f && extent.y > 0.f && extent.z > 0.f) || !finite(extent)) return result;
    Mat4 unit_to_local;
    unit_to_local(0, 0) = extent.x;
    unit_to_local(1, 1) = extent.y;
    unit_to_local(2, 2) = extent.z;
    unit_to_local(0, 3) = v.bounds.min.x;
    unit_to_local(1, 3) = v.bounds.min.y;
    unit_to_local(2, 3) = v.bounds.min.z;
    result.unit_to_world = inverse_affine(v.world_to_local) * unit_to_local;
    (void)inverse_affine(result.unit_to_world);
    const auto volume = std::abs(determinant(result.unit_to_world));
    result.topology = v.grid ? medium.grid->hierarchy.majorants : std::vector<MajorantNode>{{1.f, 0u}};
    result.mass.resize(result.topology.size());
    // Tabulate the same relative blackbody spectrum used at runtime. The bound
    // is only a proposal: its accuracy cannot change the rendered expectation.
    std::vector<Vec3> thermal_table;
    if (v.thermal) {
        thermal_table.reserve(1025);
        for (unsigned i = 0; i <= 1024; ++i) thermal_table.push_back(blackbody_rgb(50000. * i / 1024.));
    }
    auto visit = [&](auto &&self, unsigned index, VolumeBounds bounds, double fraction) -> double {
        const auto &node = result.topology[index];
        double mass = 0.;
        if (node.children) {
            for (unsigned c = 0; c < 8; ++c)
                mass += self(self, node.children + c, child_bounds(bounds, c), fraction / 8.);
        } else if (node.maximum > 0.f) {
            double source = luminance(v.emission);
            if (v.thermal) {
                const auto inf = std::numeric_limits<float>::infinity();
                VolumeBounds query{{inf, inf, inf}, {-inf, -inf, -inf}};
                for (unsigned c = 0; c < 8; ++c) {
                    const auto p = transform_point(v.local_to_temperature, volume_corner(bounds, c));
                    query.min = {std::min(query.min.x, p.x), std::min(query.min.y, p.y), std::min(query.min.z, p.z)};
                    query.max = {std::max(query.max.x, p.x), std::max(query.max.y, p.y), std::max(query.max.z, p.z)};
                }
                const double kelvin =
                    std::clamp((double(temperature_max(*medium.temperature_grid, query)) - v.temperature_offset) *
                                   v.temperature_scale,
                               0., 50000.);
                if (kelvin > 100.) {
                    const double x = kelvin * (1024. / 50000.);
                    const auto i = std::min(unsigned(x), 1023u);
                    const auto rgb = thermal_table[i] * float(1. - (x - i)) + thermal_table[i + 1] * float(x - i);
                    // Keep all coefficient factors in FP64 until density is
                    // included below. A per-unit FP32 absorption bound can
                    // round to zero while the physical grid source is nonzero.
                    const auto st = v.material ? v.sigma_t : v.sigma_a;
                    const auto a = v.material ? v.albedo.lower : Vec3{};
                    source += (.2126 * double(st.x) * (1. - double(a.x)) * rgb.x +
                               .7152 * double(st.y) * (1. - double(a.y)) * rgb.y +
                               .0722 * double(st.z) * (1. - double(a.z)) * rgb.z) * v.emission_scale;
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

void upload_volume_emitters(const runes::Device &device, std::span<const VolumeEmissionProposal> proposals,
                            GpuVolumes &volumes) {
    double total = 0.;
    for (const auto &p : proposals)
        if (!p.mass.empty()) total += p.mass[0];
    if (!(total > 0.)) return;
    if (!std::isfinite(total)) throw std::invalid_argument("volume emission proposal sum exceeds host numeric range");
    double cumulative = 0.;
    float previous = 0.f;
    for (const auto &p : proposals) {
        if (p.mass.empty() || p.mass[0] == 0.) continue;
        const float begin = previous;
        cumulative += p.mass[0];
        const float end = std::min(float(cumulative / total), 1.f);
        previous = end;
        if (!(end > begin)) continue; // BSDF/phase sampling retains these sources.
        std::vector<runes::float4> nodes(1);
        auto visit = [&](auto &&self, unsigned index, unsigned output, float lo, float hi, double fraction) -> void {
            const auto child = p.topology[index].children;
            nodes[output] = {lo, hi, float((double(hi) - lo) / fraction), 0.f};
            if (child && hi > lo) {
                // Cold/empty subtrees need only one zero-density leaf. Do not
                // upload the density topology below a zero-probability cell.
                const auto first = static_cast<unsigned>(nodes.size());
                nodes.resize(nodes.size() + 8);
                nodes[output][3] = std::bit_cast<float>(first);
                double sum = 0.;
                float edge = lo;
                for (unsigned c = 0; c < 8; ++c) {
                    sum += p.mass[child + c];
                    const float next =
                        c == 7
                            ? hi
                            : (p.mass[index] > 0.
                                   ? std::clamp(float(double(lo) + (double(hi) - lo) * sum / p.mass[index]), edge, hi)
                                   : lo);
                    self(self, child + c, first + c, edge, next, fraction / 8.);
                    edge = next;
                }
            }
        };
        visit(visit, 0, 0, begin, end, 1.);
        volumes.emitter_bytes += nodes.size() * sizeof(runes::float4);
        volumes.emitters.push_back({p.unit_to_world, inverse_affine(p.unit_to_world),
                                    check_gpu(device.create_buffer<runes::float4>(nodes)), begin, end,
                                    float(std::cbrt(std::abs(determinant(p.unit_to_world))))});
    }
}
} // namespace sowilo
