#pragma once
#include "core/shader.hpp"
#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "medium/bounds.hpp"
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
struct VolumeAggregateResources {
    runes::ImmutableBuffer<runes::uint4> meta;
    runes::ImmutableBuffer<runes::float4> bounds;
    std::uint64_t bytes{};
};
[[nodiscard]] HostVolumeAggregate make_volume_aggregate(std::span<const AggregateRegion>, std::uint32_t medium_count);
[[nodiscard]] VolumeAggregateResources upload_volume_aggregate(const runes::Device &, const HostVolumeAggregate &);
// Branch nodes store this sentinel instead of a region id. It is also the uint32 index limit.
inline constexpr std::uint32_t aggregate_branch = ~std::uint32_t{0};
// Near-first traversal keeps one pending far child per level. Upload rejects deeper trees.
inline constexpr unsigned aggregate_pending_limit = 64;
inline constexpr float uncullable_ray_bias = std::numeric_limits<float>::max();
} // namespace sowilo

namespace sowilo::dsl::volume {
struct AggregateInterval {
    Var<float> begin = 0.f, end = 0.f;
    Var<bool> hit = false;
};
namespace detail {
inline void clip_closed_slab(AggregateInterval &result, Float o, Float d, Float lo, Float hi) {
    $if (d == 0.f) {
        result.hit = all(result.hit, o >= lo, o <= hi);
    } $else {
        const auto a = (lo - o) / d, b = (hi - o) / d;
        result.begin = maximum(result.begin, minimum(a, b));
        result.end = minimum(result.end, maximum(a, b));
    };
}
inline void clip_closed_aabb(AggregateInterval &result, Float3 origin, Float3 direction, Float3 lower, Float3 upper) {
    // Preserve the generic AABB-only API's arithmetic and closed support.
    clip_closed_slab(result, origin.x, direction.x, lower.x, upper.x);
    clip_closed_slab(result, origin.y, direction.y, lower.y, upper.y);
    clip_closed_slab(result, origin.z, direction.z, lower.z, upper.z);
    result.hit = all(result.hit, result.begin <= result.end);
}
inline Float component_abs_max(Float3 v) {
    return maximum_component(make_float3(absolute(v.x), absolute(v.y), absolute(v.z)));
}
// Directed rounding remains conservative when native arithmetic flushes a
// subnormal endpoint: round towards a normal value or zero instead.
inline Float round_flushed_outward(Float value, bool up) {
    Var rounded = up ? next_float_up(value) : next_float_down(value);
    constexpr std::uint32_t magnitude_mask = 0x7fffffffu;
    constexpr std::uint32_t sign_mask = 0x80000000u;
    constexpr std::uint32_t smallest_normal = 0x00800000u;
    const auto bits = bitcast<std::uint32_t>(rounded);
    $if ((bits & magnitude_mask) < smallest_normal) {
        if (up)
            $if ((bits & sign_mask) == 0u) {
                rounded = std::numeric_limits<float>::min();
            } $else {
                rounded = 0.f;
            };
        else $if ((bits & sign_mask) != 0u) {
            rounded = -std::numeric_limits<float>::min();
        } $else {
            rounded = 0.f;
        };
    };
    return rounded;
}
inline void clip_cone_halfspace(AggregateInterval &result, Var<bool> &uncertain, bool lower_side, Float d,
                                Float boundary, Float o, Float e_origin, Float e_direction) {
    const auto slope =
        lower_side ? round_flushed_outward(d + e_direction, true) : round_flushed_outward(d - e_direction, false);
    const auto offset = lower_side ? round_flushed_outward(round_flushed_outward(boundary - o, false) - e_origin, false)
                                   : round_flushed_outward(round_flushed_outward(boundary - o, true) + e_origin, true);
    $if (any(!isfinite(slope), !isfinite(offset))) {
        uncertain = true;
    } $else {
        $if (slope == 0.f) {
            result.hit = all(result.hit, lower_side ? (offset <= 0.f) : (offset >= 0.f));
        } $else {
            const auto quotient = offset / slope;
            $if (!isfinite(quotient)) {
                uncertain = true;
            } $else {
                const auto entering = lower_side ? (slope > 0.f) : (slope < 0.f);
                const auto enter = round_flushed_outward(quotient, false), exit = round_flushed_outward(quotient, true);
                $if (any(!isfinite(enter), !isfinite(exit))) {
                    uncertain = true;
                } $else {
                    $if (entering) {
                        result.begin = maximum(result.begin, enter);
                    } $else {
                        result.end = minimum(result.end, exit);
                    };
                };
            };
        };
    };
}
inline void clip_cone_axis(AggregateInterval &result, Var<bool> &uncertain, Float o, Float d, Float lo, Float hi,
                           Float e_origin, Float e_direction, Float direction_norm) {
    $if (!uncertain) {
        $if (direction_norm == 0.f) {
            const auto a = round_flushed_outward(lo - e_origin, false);
            const auto b = round_flushed_outward(hi + e_origin, true);
            $if (any(!isfinite(a), !isfinite(b))) {
                uncertain = true;
            } $else {
                result.hit = all(result.hit, o >= a, o <= b);
            };
        } $else {
            // Solve the widening cone's two signed halfspaces, rather than
            // expanding by limit (which may be FLT_MAX).
            clip_cone_halfspace(result, uncertain, true, d, lo, o, e_origin, e_direction);
            $if (!uncertain) {
                clip_cone_halfspace(result, uncertain, false, d, hi, o, e_origin, e_direction);
            };
        };
    };
}
inline void clip_widening_cone(AggregateInterval &result, Float3 origin, Float3 direction, Float3 lower, Float3 upper,
                               Float begin, Float limit, Float k, Float bias) {
    const Bool valid = result.hit;
    Var uncertain = any(bias == uncullable_ray_bias, !isfinite(k), !isfinite(bias));
    const auto origin_norm = component_abs_max(origin), direction_norm = component_abs_max(direction);
    const auto e_origin = round_flushed_outward(round_flushed_outward(k * origin_norm, true) + bias, true);
    Var e_direction = 0.f;
    $if (k > 0.f) {
        e_direction = round_flushed_outward(k * direction_norm, true);
    };
    uncertain = any(uncertain, !isfinite(e_origin), !isfinite(e_direction));
    // Record the conservative clip once; each axis retains its original
    // arithmetic and x/y/z order, including the sticky uncertain state.
    $for (axis_index, 3u) {
        Var o = origin.x, d = direction.x, lo = lower.x, hi = upper.x;
        $if (axis_index == 1u) {
            o = origin.y;
            d = direction.y;
            lo = lower.y;
            hi = upper.y;
        };
        $if (axis_index == 2u) {
            o = origin.z;
            d = direction.z;
            lo = lower.z;
            hi = upper.z;
        };
        clip_cone_axis(result, uncertain, o, d, lo, hi, e_origin, e_direction, direction_norm);
    };
    $if (uncertain) {
        result.begin = begin;
        result.end = limit;
        result.hit = valid;
    } $else {
        result.hit = all(result.hit, result.begin <= result.end);
    };
}
} // namespace detail
inline AggregateInterval aggregate_interval(Float3 origin, Float3 direction, Float limit, Float3 lower, Float3 upper,
                                            Float begin = Float{0.f}, Float k = Float{0.f}, Float bias = Float{0.f}) {
    AggregateInterval result;
    result.begin = begin;
    result.end = limit;
    result.hit =
        all(finite3(origin), finite3(direction), isfinite(limit), isfinite(begin), begin >= 0.f, limit >= begin);
    $if (all(k == 0.f, bias == 0.f)) {
        detail::clip_closed_aabb(result, origin, direction, lower, upper);
    } $else {
        detail::clip_widening_cone(result, origin, direction, lower, upper, begin, limit, k, bias);
    };
    return result;
}
// Stackless preorder traversal has no compile-time loop over scene instances.
// The broad phase is closed and rounded outwards; the region query retains its
// original local-frame arithmetic and half-open physical support contract.
template <class Visitor>
void visit_aggregate_ray(const VolumeAggregateResources &aggregate, Float3 origin, Float3 direction, Float limit,
                         UInt medium, Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                         Var<std::uint32_t> *leaf_visits = nullptr, Float begin = Float{0.f},
                         const Var<float> *nearest = nullptr) {
    if (aggregate.meta.empty()) return;
    const auto header = aggregate.meta->read(0u);
    auto group = [&](UInt identity) {
        const auto root = aggregate.meta->read(header.x + identity);
        Var node = root.x;
        // Closest-entry queries visit nearer children first. Escape ordering
        // alone would scan every leaf when a ray reverses the build order.
        // The median host builder's uint32-sized tree has at most 33 levels;
        // upload validation also bounds depth before this private stack is used.
        if (nearest) {
            Array<std::uint32_t, aggregate_pending_limit> pending;
            Var pending_count = 0u;
            Var remaining = node < root.y;
            auto hit_node = [&](UInt index) {
                const auto row = aggregate.meta->read(index).z;
                if (bounds_tests) *bounds_tests += 1u;
                const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
                return aggregate_interval(origin, direction, *nearest, xyz(lo), xyz(hi), begin, lo.w, hi.w);
            };
            $while (remaining) {
                const auto entry = aggregate.meta->read(node);
                const auto interval = hit_node(node);
                Var moved = false;
                $if (interval.hit) {
                    $if (entry.x == aggregate_branch) {
                        const auto left = node + 1u;
                        const auto right = aggregate.meta->read(left).y;
                        const auto a = hit_node(left), b = hit_node(right);
                        $if (all(a.hit, b.hit)) {
                            Var near = left, far = right;
                            $if (b.begin < a.begin) {
                                near = right;
                                far = left;
                            };
                            pending.write(pending_count, far);
                            pending_count += 1u;
                            node = near;
                            moved = true;
                        } $else {
                            $if (a.hit) {
                                node = left;
                                moved = true;
                            };
                            $if (b.hit) {
                                node = right;
                                moved = true;
                            };
                        };
                    } $else {
                        if (leaf_visits) *leaf_visits += 1u;
                        visitor(UInt{entry.x}, interval.begin, interval.end);
                    };
                };
                $if (!moved) {
                    $if (pending_count > 0u) {
                        pending_count -= 1u;
                        node = pending.read(pending_count);
                    } $else {
                        remaining = false;
                    };
                };
            };
        } else {
            $while (node < root.y) {
                const auto entry = aggregate.meta->read(node);
                const auto row = entry.z;
                const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
                const auto interval = aggregate_interval(origin, direction, nearest ? Float{*nearest} : limit, xyz(lo),
                                                         xyz(hi), begin, lo.w, hi.w);
                if (bounds_tests) *bounds_tests += 1u;
                $if (interval.hit) {
                    $if (entry.x == aggregate_branch) {
                        node += 1u;
                    } $else {
                        if (leaf_visits) *leaf_visits += 1u;
                        visitor(UInt{entry.x}, interval.begin, interval.end);
                        node = entry.y;
                    };
                } $else {
                    node = entry.y;
                };
            };
        }
        Var item = root.z;
        $while (item < root.w) {
            if (leaf_visits) *leaf_visits += 1u;
            visitor(UInt{aggregate.meta->read(item).x}, begin, nearest ? Float{*nearest} : limit);
            item += 1u;
        };
    };
    // Record the visitor once for both activation groups. Root zero precedes
    // the active identity, including each root's finite and unbounded records.
    // A zero/invalid identity must not visit the additive root a second time.
    $for (group_index, 2u) {
        Var identity = 0u;
        Var enabled = true;
        $if (group_index != 0u) {
            identity = medium;
            enabled = all(medium > 0u, medium < header.y);
        };
        $if (enabled) {
            group(identity);
        };
    };
}
template <class Visitor>
void visit_aggregate_point(const VolumeAggregateResources &aggregate, Float3 position, UInt medium, Visitor &&visitor,
                           Var<std::uint32_t> *bounds_tests = nullptr, Var<std::uint32_t> *leaf_visits = nullptr) {
    visit_aggregate_ray(
        aggregate, position, Float3{runes::float3{}}, Float{0.f}, medium, [&](UInt id, Float, Float) { visitor(id); },
        bounds_tests, leaf_visits);
}
} // namespace sowilo::dsl::volume
