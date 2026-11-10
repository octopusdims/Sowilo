#pragma once
#include "medium/data_view.hpp"

namespace sowilo::dsl::volume {
struct RuntimeControlCell {
    Var<std::uint32_t> index = 0u;
    Var<runes::float3> lower = runes::float3{}, upper = runes::float3{};
};
inline Float runtime_forward(F p, F d) {
    Var<float> q = p;
    if_(d > 0.f, [&] {
        q.store(next_float_up(q.load()));
        if_(q.load() == 0.f, [&] { q.store(0x1p-126f); });
    });
    if_(d < 0.f, [&] {
        q.store(next_float_down(q.load()));
        if_(q.load() == 0.f, [&] { q.store(-0x1p-126f); });
    });
    return q.load();
}
inline RuntimeControlCell runtime_control_cell(const MediumDataView &region, V3 origin, V3 direction, F t,
                                               Var<std::uint32_t> *depth = nullptr) {
    RuntimeControlCell result;
    result.lower.store(region.medium.control_lower);
    result.upper.store(region.medium.control_upper);
    const auto p = origin + scale(direction, t);
    const auto q = make_float3(runtime_forward(extract<0>(p), extract<0>(direction)),
                               runtime_forward(extract<1>(p), extract<1>(direction)),
                               runtime_forward(extract<2>(p), extract<2>(direction)));
    Var<MediumCell> node = region.cell(result.index.load());
    while_([&] { return node.children != 0u; },
           [&] {
               const auto mid = scale(result.lower.load() + result.upper.load(), .5f);
               Var<std::uint32_t> child = 0u;
               Var<float> lx = extract<0>(result.lower.load()), ly = extract<1>(result.lower.load()),
                          lz = extract<2>(result.lower.load());
               Var<float> hx = extract<0>(result.upper.load()), hy = extract<1>(result.upper.load()),
                          hz = extract<2>(result.upper.load());
               if_else(
                   extract<0>(q) >= extract<0>(mid),
                   [&] {
                       child.store(child.load() + (4u));
                       lx.store(extract<0>(mid));
                   },
                   [&] { hx.store(extract<0>(mid)); });
               if_else(
                   extract<1>(q) >= extract<1>(mid),
                   [&] {
                       child.store(child.load() + (2u));
                       ly.store(extract<1>(mid));
                   },
                   [&] { hy.store(extract<1>(mid)); });
               if_else(
                   extract<2>(q) >= extract<2>(mid),
                   [&] {
                       child.store(child.load() + (1u));
                       lz.store(extract<2>(mid));
                   },
                   [&] { hz.store(extract<2>(mid)); });
               result.lower.store(make_float3(lx.load(), ly.load(), lz.load()));
               result.upper.store(make_float3(hx.load(), hy.load(), hz.load()));
               result.index.store(node.children + child.load());
               node.store(region.cell(result.index.load()));
               if (depth) depth->store(depth->load() + 1u);
           });
    return result;
}

// Find the first represented t after begin whose strict FP32 ray coordinate
// lies outside this closed, outward-expanded forward face. Before that t,
// every point sample is covered by the selected cell's trilinear stencil.
inline Float certified_spectral_cell_exit(F origin, F direction, F face, F begin, F limit,
                                          Var<std::uint32_t> *fallbacks = nullptr) {
    const auto crosses = [&](F t) {
        const auto position = origin + direction * t;
        return ((direction > 0.f) & (position > face)) | ((direction < 0.f) & (position < face));
    };
    Var<float> result = limit;
    if_((limit > begin) & crosses(limit), [&] {
        const auto estimate = clamp((face - origin) / direction, next_float_up(begin), limit);
        const auto estimate_crosses = crosses(estimate);
        if_else(
            estimate_crosses & !crosses(next_float_down(estimate)), [&] { result.store(estimate); },
            [&] {
                if (fallbacks) fallbacks->store(fallbacks->load() + 1u);
                // Nonnegative finite floats are ordered by their unsigned bits.
                // The limit is already known to cross, even if the quotient rounded early.
                Var<std::uint32_t> lo = bitcast<std::uint32_t>(begin) & 0x7fffffffu;
                Var<std::uint32_t> hi = bitcast<std::uint32_t>(limit);
                const auto estimate_bits = bitcast<std::uint32_t>(estimate) & 0x7fffffffu;
                if_else(estimate_crosses, [&] { hi.store(estimate_bits); }, [&] { lo.store(estimate_bits); });
                while_([&] { return hi.load() - lo.load() > 1u; },
                       [&] {
                           const auto mid = lo.load() + (hi.load() - lo.load()) / 2u;
                           if_else(crosses(bitcast<float>(mid)), [&] { hi.store(mid); }, [&] { lo.store(mid); });
                       });
                result.store(bitcast<float>(hi.load()));
            });
    });
    return result.load();
}
} // namespace sowilo::dsl::volume
