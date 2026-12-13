#pragma once
#include "core/shader.hpp"
#include "medium/data_view.hpp"

namespace sowilo::dsl::volume {
struct RuntimeControlCell {
    Var<std::uint32_t> index = 0u;
    Var<runes::float3> lower = runes::float3{}, upper = runes::float3{};
};
inline Float runtime_forward(Float p, Float d) {
    Var q = p;
    $if (d > 0.f) {
        q = next_float_up(q);
        $if (q == 0.f) {
            q = 0x1p-126f;
        };
    };
    $if (d < 0.f) {
        q = next_float_down(q);
        $if (q == 0.f) {
            q = -0x1p-126f;
        };
    };
    return q;
}
inline RuntimeControlCell runtime_control_cell(const MediumDataView &region, Float3 origin, Float3 direction, Float t,
                                               Var<std::uint32_t> *depth = nullptr) {
    RuntimeControlCell result;
    result.lower = region.medium.control_lower;
    result.upper = region.medium.control_upper;
    const auto p = origin + direction * t;
    const auto q = make_float3(runtime_forward(p.x, direction.x), runtime_forward(p.y, direction.y),
                               runtime_forward(p.z, direction.z));
    Var node = region.cell(result.index);
    $while (node.children != 0u) {
        const auto mid = (result.lower + result.upper) * .5f;
        Var child = 0u;
        Var lx = result.lower.x, ly = result.lower.y, lz = result.lower.z;
        Var hx = result.upper.x, hy = result.upper.y, hz = result.upper.z;
        $if (q.x >= mid.x) {
            child += 4u;
            lx = mid.x;
        } $else {
            hx = mid.x;
        };
        $if (q.y >= mid.y) {
            child += 2u;
            ly = mid.y;
        } $else {
            hy = mid.y;
        };
        $if (q.z >= mid.z) {
            child += 1u;
            lz = mid.z;
        } $else {
            hz = mid.z;
        };
        result.lower = make_float3(lx, ly, lz);
        result.upper = make_float3(hx, hy, hz);
        result.index = node.children + child;
        node = region.cell(result.index);
        if (depth) *depth += 1u;
    };
    return result;
}

// Find the first represented t after begin whose strict FP32 ray coordinate
// lies outside this closed, outward-expanded forward face. Before that t,
// every point sample is covered by the selected cell's trilinear stencil.
inline Float certified_spectral_cell_exit(Float origin, Float direction, Float face, Float begin, Float limit,
                                          Var<std::uint32_t> *fallbacks = nullptr) {
    const auto crosses = [&](Float t) {
        const auto position = origin + direction * t;
        return any(all(direction > 0.f, position > face), all(direction < 0.f, position < face));
    };
    Var result = limit;
    $if (all(limit > begin, crosses(limit))) {
        const auto estimate = clamp((face - origin) / direction, next_float_up(begin), limit);
        const auto estimate_crosses = crosses(estimate);
        $if (all(estimate_crosses, !crosses(next_float_down(estimate)))) {
            result = estimate;
        } $else {
            if (fallbacks) *fallbacks += 1u;
            // Nonnegative finite floats are ordered by their unsigned bits.
            // The limit is already known to cross, even if the quotient rounded early.
            Var<std::uint32_t> lo = bitcast<std::uint32_t>(begin) & 0x7fffffffu;
            Var hi = bitcast<std::uint32_t>(limit);
            const auto estimate_bits = bitcast<std::uint32_t>(estimate) & 0x7fffffffu;
            $if (estimate_crosses) {
                hi = estimate_bits;
            } $else {
                lo = estimate_bits;
            };
            $while (hi - lo > 1u) {
                const auto mid = lo + (hi - lo) / 2u;
                $if (crosses(bitcast<float>(mid))) {
                    hi = mid;
                } $else {
                    lo = mid;
                };
            };
            result = bitcast<float>(hi);
        };
    };
    return result;
}
} // namespace sowilo::dsl::volume
