#pragma once
#include "core/table_encoding.hpp"
#include "light/emitter_distribution.hpp"
#include "light/emitter_record.hpp"
#include <bit>

namespace sowilo {
struct EmitterTableCursor {
    PackedTableStorage &out;
    std::vector<std::pair<std::uint32_t, VolumeEmissionProposal>> &proposals;
    std::vector<runes::uint4> &emitter_rows;
    std::uint64_t &emitter_bytes;
};
template<class Bind>
inline void encode_emitters(EmitterTableCursor cursor, Bind &&bind) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &proposals = cursor.proposals;
    auto &emitter_rows = cursor.emitter_rows;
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
        std::vector<runes::float4> nodes(1);
        auto visit = [&](auto &self, unsigned source, unsigned output, float lo, float hi,
                         double fraction) -> void {
            nodes[output] = {lo, hi, float((double(hi) - lo) / fraction), 0};
            const auto child = p.topology[source].children;
            if (child && hi > lo) {
                const auto first = index(nodes.size());
                nodes.resize(nodes.size() + octree_child_count);
                nodes[output][3] = std::bit_cast<float>(first);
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
        const auto nodebase = index(out.values.size());
        out.values.insert(out.values.end(), nodes.begin(), nodes.end());
        const auto value = index(out.values.size());
        add_matrix(out, p.unit_to_world);
        const auto world_to_unit = inverse_affine(p.unit_to_world);
        add_matrix(out, world_to_unit);
        // Determinant in double keeps emitter scaling independent of a
        // potentially overflowing FP32 product of transform axes.
        const auto &m = p.unit_to_world;
        const double d = linear_determinant(m);
        out.values.push_back({begin, end, float(std::cbrt(std::abs(d))), 0});
        const auto emitter = index(emitter_rows.size());
        emitter_rows.push_back({nodebase, index(nodes.size()), value, id});
        bind(id, emitter, world_to_unit);
        cursor.emitter_bytes += nodes.size() * sizeof(runes::float4) + emitter_value_stride * sizeof(runes::float4) +
                             sizeof(runes::uint4);
    }
}
} // namespace sowilo
