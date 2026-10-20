#include "reference/emitter_distribution.hpp"
#include "scene/region_plan.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace sowilo {
namespace {
double determinant(const Mat4 &m) {
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2), d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}
} // namespace

VolumeEmissionProposal make_volume_emission_proposal(const ReferenceVolume &v, const Medium &medium) {
    VolumeRegionPlan plan;
    plan.world_to_local = v.world_to_local;
    plan.bounds = v.bounds;
    plan.sigma_a = v.sigma_a;
    plan.sigma_t = v.sigma_t;
    plan.grid = v.grid;
    plan.material = v.material;
    plan.emission = v.emission;
    plan.density_scale = v.density_scale;
    plan.local_to_temperature = v.local_to_temperature;
    plan.temperature_scale = v.temperature_scale;
    plan.temperature_offset = v.temperature_offset;
    plan.emission_scale = v.emission_scale;
    plan.thermal = v.thermal;
    plan.albedo.lower = v.albedo.lower;
    return make_volume_emission_proposal(plan, medium, plan.world_to_local);
}

void upload_volume_emitters(const runes::Device &device, std::span<const VolumeEmissionProposal> proposals,
                            ReferenceVolumes &volumes) {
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
                                    check_runes(device.create_buffer<runes::float4>(nodes)), begin, end,
                                    float(std::cbrt(std::abs(determinant(p.unit_to_world))))});
    }
}
} // namespace sowilo
