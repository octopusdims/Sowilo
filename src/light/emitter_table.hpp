#pragma once
#include "core/table_encoding.hpp"
#include "light/emitter_distribution.hpp"
#include "light/emitter_record.hpp"

namespace sowilo {
struct EmitterTableCursor {
    std::vector<VolumeEmitter> &emitters;
    std::vector<EmissionNode> &nodes;
    std::vector<std::pair<std::uint32_t, VolumeEmissionProposal>> &proposals;
    std::uint64_t &emitter_bytes;
};
template <class Bind> inline void encode_emitters(EmitterTableCursor cursor, Bind &&bind) {
    auto &proposals = cursor.proposals;
    auto &emitters = cursor.emitters;
    double total = 0.;
    for (const auto &[id, p] : proposals)
        if (!p.mass.empty()) total += p.mass[0];
    if (!std::isfinite(total)) throw std::invalid_argument("volume arena emitter mass exceeds FP64");
    if (!(total > 0.)) return;
    double cumulative = 0.;
    float previous = 0.f;
    for (const auto &[id, p] : proposals) {
        if (p.mass.empty() || !(p.mass[0] > 0.)) continue;
        const float begin = previous;
        cumulative += p.mass[0];
        const float end = std::min(float(cumulative / total), 1.f);
        previous = end;
        if (!(end > begin)) continue;
        std::vector<EmissionNode> nodes(1);
        auto visit = [&](auto &self, unsigned source, unsigned output, float lo, float hi, double fraction) -> void {
            nodes[output] = {lo, hi, float((double(hi) - lo) / fraction), 0};
            const auto child = p.topology[source].children;
            if (child && hi > lo) {
                const auto first = index(nodes.size());
                nodes.resize(nodes.size() + octree_child_count);
                nodes[output].children = first;
                double sum = 0.;
                float edge = lo;
                for (unsigned c = 0; c < octree_child_count; ++c) {
                    sum += p.mass[child + c];
                    const auto next =
                        c + 1u == octree_child_count
                            ? hi
                            : std::clamp(float(double(lo) + (double(hi) - lo) * sum / p.mass[source]), edge, hi);
                    self(self, child + c, first + c, edge, next, fraction / double(octree_child_count));
                    edge = next;
                }
            }
        };
        visit(visit, 0, 0, begin, end, 1.);
        const auto nodebase = index(cursor.nodes.size());
        cursor.nodes.insert(cursor.nodes.end(), nodes.begin(), nodes.end());
        const auto world_to_unit = inverse_affine(p.unit_to_world);
        // Determinant in double keeps emitter scaling independent of a
        // potentially overflowing FP32 product of transform axes.
        const auto &m = p.unit_to_world;
        const double d = linear_determinant(m);
        const auto emitter = index(emitters.size());
        emitters.push_back({nodebase, index(nodes.size()), id, p.unit_to_world, world_to_unit, begin, end,
                            float(std::cbrt(std::abs(d)))});
        bind(id, emitter, world_to_unit);
        cursor.emitter_bytes +=
            nodes.size() * runes::data_layout<EmissionNode>().size + runes::data_layout<VolumeEmitter>().size;
    }
}
} // namespace sowilo
