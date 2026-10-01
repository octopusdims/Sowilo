#pragma once
#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "volume/bounds.hpp"
#include <limits>
#include <span>
#include <vector>

namespace sowilo {
// IDs index the runtime region table, including independent source regions.
struct AggregateRegion {
    VolumeBounds world_bounds;
    std::uint32_t medium_id{};
    bool unbounded{};
    std::uint32_t id{};
    // World-space enclosure error is k*(maxabs(origin)+t*maxabs(direction))
    // + bias for the exact FP32 local ray frame. A FLT_MAX bias means that the
    // numerical enclosure is unusable and broad traversal must not cull it.
    float k{}, bias{};
};
struct HostVolumeAggregate {
    // Header: roots base/count, nodes base/count. Root rows: node begin/end,
    // unbounded-ID row begin/end. Node rows: region ID (invalid=branch), escape,
    // bounds row, reserved. Bounds rows' w lanes hold the subtree's maximum k
    // and bias respectively. Unbounded-ID rows use x; indices are absolute.
    std::vector<runes::uint4> meta;
    std::vector<runes::float4> bounds;
    std::uint32_t region_count{}, node_count{}, maximum_depth{};
};
struct GpuVolumeAggregate {
    runes::Buffer<runes::uint4> meta;
    runes::Buffer<runes::float4> bounds;
    std::uint64_t bytes{};
};
[[nodiscard]] HostVolumeAggregate make_volume_aggregate(std::span<const AggregateRegion>, std::uint32_t medium_count);
[[nodiscard]] GpuVolumeAggregate upload_volume_aggregate(const runes::Device &, const HostVolumeAggregate &);
} // namespace sowilo

namespace sowilo::gpu::volume {
struct AggregateInterval {
    Float begin = 0.f, end = 0.f;
    Bool hit = false;
};
inline AggregateInterval aggregate_interval(V3 origin, V3 direction, F limit, V3 lower, V3 upper,
                                            F begin = Float{0.f}, F k = Float{0.f}, F bias = Float{0.f}) {
    AggregateInterval result;
    result.begin = begin;
    result.end = limit;
    result.hit = finite3(origin) & finite3(direction) & isfinite(limit) & isfinite(begin) & (begin >= 0.f) & (limit >= begin);
    auto axis = [&](F o, F d, F lo, F hi) {
        if_else(d == 0.f, [&] { result.hit = result.hit & (o >= lo) & (o <= hi); }, [&] {
            const auto a = (lo - o) / d, b = (hi - o) / d;
            result.begin = maximum(result.begin, minimum(a, b));
            result.end = minimum(result.end, maximum(a, b));
        });
    };
    if_else((k == 0.f) & (bias == 0.f), [&] {
        // Preserve the generic AABB-only API's arithmetic and closed support.
        axis(extract<0>(origin), extract<0>(direction), extract<0>(lower), extract<0>(upper));
        axis(extract<1>(origin), extract<1>(direction), extract<1>(lower), extract<1>(upper));
        axis(extract<2>(origin), extract<2>(direction), extract<2>(lower), extract<2>(upper));
        result.hit = result.hit & (result.begin <= result.end);
    }, [&] {
        const Bool valid = result.hit;
        Bool uncertain = (bias == std::numeric_limits<float>::max()) | !isfinite(k) | !isfinite(bias);
        auto norm = [](V3 v) {
            return maximum_component(make_float3(absolute(extract<0>(v)), absolute(extract<1>(v)), absolute(extract<2>(v))));
        };
        // Directed rounding remains conservative when native arithmetic flushes
        // a subnormal endpoint: round towards a normal value or zero instead.
        auto outward = [](F value, bool up) {
            Float rounded = up ? next_float_up(value) : next_float_down(value);
            const auto bits = bitcast<std::uint32_t>(rounded);
            if_((bits & 0x7fffffffu) < 0x00800000u, [&] {
                if (up)
                    if_else((bits & 0x80000000u) == 0u,
                            [&] { rounded = std::numeric_limits<float>::min(); }, [&] { rounded = 0.f; });
                else
                    if_else((bits & 0x80000000u) != 0u,
                            [&] { rounded = -std::numeric_limits<float>::min(); }, [&] { rounded = 0.f; });
            });
            return rounded;
        };
        const auto origin_norm = norm(origin), direction_norm = norm(direction);
        const auto e_origin = outward(outward(k * origin_norm, true) + bias, true);
        Float e_direction = 0.f;
        if_(k > 0.f, [&] { e_direction = outward(k * direction_norm, true); });
        uncertain = uncertain | !isfinite(e_origin) | !isfinite(e_direction);
        auto cone_axis = [&](F o, F d, F lo, F hi) {
            if_(!uncertain, [&] {
                if_else(direction_norm == 0.f, [&] {
                    const auto a = outward(lo - e_origin, false), b = outward(hi + e_origin, true);
                    if_else(!isfinite(a) | !isfinite(b), [&] { uncertain = true; },
                            [&] { result.hit = result.hit & (o >= a) & (o <= b); });
                }, [&] {
                    // Solve the widening cone's two signed halfspaces, rather
                    // than expanding by limit (which may be FLT_MAX).
                    auto halfspace = [&](bool lower_side) {
                        const auto a = lower_side ? outward(d + e_direction, true)
                                                  : outward(d - e_direction, false);
                        const auto b = lower_side ? outward(outward(lo - o, false) - e_origin, false)
                                                  : outward(outward(hi - o, true) + e_origin, true);
                        if_else(!isfinite(a) | !isfinite(b), [&] { uncertain = true; }, [&] {
                            if_else(a == 0.f, [&] {
                                result.hit = result.hit & (lower_side ? (b <= 0.f) : (b >= 0.f));
                            }, [&] {
                                const auto quotient = b / a;
                                if_else(!isfinite(quotient), [&] { uncertain = true; }, [&] {
                                    const auto entering = lower_side ? (a > 0.f) : (a < 0.f);
                                    const auto enter = outward(quotient, false), exit = outward(quotient, true);
                                    if_else(!isfinite(enter) | !isfinite(exit), [&] { uncertain = true; }, [&] {
                                        if_else(entering, [&] { result.begin = maximum(result.begin, enter); },
                                                [&] { result.end = minimum(result.end, exit); });
                                    });
                                });
                            });
                        });
                    };
                    halfspace(true);
                    if_(!uncertain, [&] { halfspace(false); });
                });
            });
        };
        cone_axis(extract<0>(origin), extract<0>(direction), extract<0>(lower), extract<0>(upper));
        cone_axis(extract<1>(origin), extract<1>(direction), extract<1>(lower), extract<1>(upper));
        cone_axis(extract<2>(origin), extract<2>(direction), extract<2>(lower), extract<2>(upper));
        if_else(uncertain, [&] { result.begin = begin; result.end = limit; result.hit = valid; },
                [&] { result.hit = result.hit & (result.begin <= result.end); });
    });
    return result;
}
// Stackless preorder traversal has no compile-time loop over scene instances.
// The broad phase is closed and rounded outwards; the region query retains its
// original local-frame arithmetic and half-open physical support contract.
template <class Visitor>
void visit_aggregate_ray(const GpuVolumeAggregate &aggregate, V3 origin, V3 direction, F limit, U medium,
                         Visitor &&visitor, UInt *bounds_tests = nullptr, UInt *leaf_visits = nullptr,
                         F begin = Float{0.f}, const Float *nearest = nullptr) {
    if (aggregate.meta.empty()) return;
    const auto header = aggregate.meta->read(0u);
    auto group = [&](U identity) {
        const auto root = aggregate.meta->read(extract<0>(header) + identity);
        UInt node = extract<0>(root);
        // Closest-entry queries visit nearer children first. Escape ordering
        // alone would scan every leaf when a ray reverses the build order.
        // The median host builder's uint32-sized tree has at most 33 levels;
        // upload validation also bounds depth before this private stack is used.
        if (nearest) {
            Array<std::uint32_t, 64> pending;
            UInt pending_count = 0u;
            Bool remaining = node < extract<1>(root);
            auto hit_node = [&](U index) {
                const auto row = extract<2>(aggregate.meta->read(index));
                if (bounds_tests) *bounds_tests += 1u;
                const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
                return aggregate_interval(origin, direction, *nearest,
                    xyz(lo), xyz(hi), begin, extract<3>(lo), extract<3>(hi));
            };
            while_([&] { return remaining; }, [&] {
                const auto entry = aggregate.meta->read(node);
                const auto interval = hit_node(node);
                Bool moved = false;
                if_(interval.hit, [&] {
                    if_else(extract<0>(entry) == ~0u, [&] {
                        const auto left = node + 1u;
                        const auto right = extract<1>(aggregate.meta->read(left));
                        const auto a = hit_node(left), b = hit_node(right);
                        if_else(a.hit & b.hit, [&] {
                            UInt near = left, far = right;
                            if_(b.begin < a.begin, [&] { near = right; far = left; });
                            pending.write(pending_count, far);
                            pending_count += 1u;
                            node = near;
                            moved = true;
                        }, [&] {
                            if_(a.hit, [&] { node = left; moved = true; });
                            if_(b.hit, [&] { node = right; moved = true; });
                        });
                    }, [&] {
                        if (leaf_visits) *leaf_visits += 1u;
                        visitor(UInt{extract<0>(entry)}, interval.begin, interval.end);
                    });
                });
                if_(!moved, [&] {
                    if_else(pending_count > 0u, [&] {
                        pending_count -= 1u;
                        node = pending.read(pending_count);
                    }, [&] { remaining = false; });
                });
            });
        } else {
        while_([&] { return node < extract<1>(root); }, [&] {
            const auto entry = aggregate.meta->read(node);
            const auto row = extract<2>(entry);
            const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
            const auto interval = aggregate_interval(origin, direction, nearest ? F{*nearest} : limit,
                                                     xyz(lo), xyz(hi), begin, extract<3>(lo), extract<3>(hi));
            if (bounds_tests) *bounds_tests += 1u;
            if_else(interval.hit, [&] {
                if_else(extract<0>(entry) == ~0u, [&] { node += 1u; }, [&] {
                    if (leaf_visits) *leaf_visits += 1u;
                    visitor(UInt{extract<0>(entry)}, interval.begin, interval.end);
                    node = extract<1>(entry);
                });
            }, [&] { node = extract<1>(entry); });
        });
        }
        UInt item = extract<2>(root);
        while_([&] { return item < extract<3>(root); }, [&] {
            if (leaf_visits) *leaf_visits += 1u;
            visitor(UInt{extract<0>(aggregate.meta->read(item))}, begin, nearest ? F{*nearest} : limit);
            item += 1u;
        });
    };
    // Record the visitor once for both activation groups. Root zero precedes
    // the active identity, including each root's finite and unbounded records.
    // A zero/invalid identity must not visit the additive root a second time.
    for_(2u, [&](UInt group_index) {
        UInt identity = 0u;
        Bool enabled = true;
        if_(group_index != 0u, [&] {
            identity = medium;
            enabled = (medium > 0u) & (medium < extract<1>(header));
        });
        if_(enabled, [&] { group(identity); });
    });
}
template <class Visitor>
void visit_aggregate_point(const GpuVolumeAggregate &aggregate, V3 position, U medium, Visitor &&visitor,
                           UInt *bounds_tests = nullptr, UInt *leaf_visits = nullptr) {
    visit_aggregate_ray(aggregate, position, Float3{runes::float3{}}, Float{0.f}, medium,
                        [&](UInt id, F, F) { visitor(id); }, bounds_tests, leaf_visits);
}
} // namespace sowilo::gpu::volume
