#pragma once
#include "medium/data_view.hpp"

namespace sowilo::gpu::volume {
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
inline RuntimeControlCell runtime_control_cell(const MediumDataView &region, V3 origin, V3 direction, F t) {
    RuntimeControlCell result;
    result.lower.store(xyz(region.control_min()));
    result.upper.store(xyz(region.control_max()));
    const auto p = origin + scale(direction, t);
    const auto q = make_float3(runtime_forward(extract<0>(p), extract<0>(direction)),
                               runtime_forward(extract<1>(p), extract<1>(direction)),
                               runtime_forward(extract<2>(p), extract<2>(direction)));
    Var<runes::uint4> node = region.cell(result.index.load());
    while_([&] { return extract<0>(node.load()) != 0u; },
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
               result.index.store(extract<0>(node.load()) + child.load());
               node.store(region.cell(result.index.load()));
           });
    return result;
}
} // namespace sowilo::gpu::volume
