#pragma once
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
inline void clip_closed_slab(AggregateInterval &result, F o, F d, F lo, F hi) {
    if_else(
        d == 0.f, [&] { result.hit.store(result.hit.load() & (o >= lo) & (o <= hi)); },
        [&] {
            const auto a = (lo - o) / d, b = (hi - o) / d;
            result.begin.store(maximum(result.begin.load(), minimum(a, b)));
            result.end.store(minimum(result.end.load(), maximum(a, b)));
        });
}
inline void clip_closed_aabb(AggregateInterval &result, V3 origin, V3 direction, V3 lower, V3 upper) {
    // Preserve the generic AABB-only API's arithmetic and closed support.
    clip_closed_slab(result, extract<0>(origin), extract<0>(direction), extract<0>(lower), extract<0>(upper));
    clip_closed_slab(result, extract<1>(origin), extract<1>(direction), extract<1>(lower), extract<1>(upper));
    clip_closed_slab(result, extract<2>(origin), extract<2>(direction), extract<2>(lower), extract<2>(upper));
    result.hit.store(result.hit.load() & (result.begin.load() <= result.end.load()));
}
inline Float component_abs_max(V3 v) {
    return maximum_component(make_float3(absolute(extract<0>(v)), absolute(extract<1>(v)), absolute(extract<2>(v))));
}
// Directed rounding remains conservative when native arithmetic flushes a
// subnormal endpoint: round towards a normal value or zero instead.
inline Float round_flushed_outward(F value, bool up) {
    Var<float> rounded = up ? next_float_up(value) : next_float_down(value);
    constexpr std::uint32_t magnitude_mask = 0x7fffffffu;
    constexpr std::uint32_t sign_mask = 0x80000000u;
    constexpr std::uint32_t smallest_normal = 0x00800000u;
    const auto bits = bitcast<std::uint32_t>(rounded.load());
    if_((bits & magnitude_mask) < smallest_normal, [&] {
        if (up)
            if_else((bits & sign_mask) == 0u, [&] { rounded.store(std::numeric_limits<float>::min()); },
                    [&] { rounded.store(0.f); });
        else
            if_else((bits & sign_mask) != 0u, [&] { rounded.store(-std::numeric_limits<float>::min()); },
                    [&] { rounded.store(0.f); });
    });
    return rounded.load();
}
inline void clip_cone_halfspace(AggregateInterval &result, Var<bool> &uncertain, bool lower_side, F d, F boundary, F o,
                                F e_origin, F e_direction) {
    const auto slope =
        lower_side ? round_flushed_outward(d + e_direction, true) : round_flushed_outward(d - e_direction, false);
    const auto offset = lower_side ? round_flushed_outward(round_flushed_outward(boundary - o, false) - e_origin, false)
                                   : round_flushed_outward(round_flushed_outward(boundary - o, true) + e_origin, true);
    if_else(
        !isfinite(slope) | !isfinite(offset), [&] { uncertain.store(true); },
        [&] {
            if_else(
                slope == 0.f,
                [&] { result.hit.store(result.hit.load() & (lower_side ? (offset <= 0.f) : (offset >= 0.f))); },
                [&] {
                    const auto quotient = offset / slope;
                    if_else(
                        !isfinite(quotient), [&] { uncertain.store(true); },
                        [&] {
                            const auto entering = lower_side ? (slope > 0.f) : (slope < 0.f);
                            const auto enter = round_flushed_outward(quotient, false),
                                       exit = round_flushed_outward(quotient, true);
                            if_else(
                                !isfinite(enter) | !isfinite(exit), [&] { uncertain.store(true); },
                                [&] {
                                    if_else(
                                        entering, [&] { result.begin.store(maximum(result.begin.load(), enter)); },
                                        [&] { result.end.store(minimum(result.end.load(), exit)); });
                                });
                        });
                });
        });
}
inline void clip_cone_axis(AggregateInterval &result, Var<bool> &uncertain, F o, F d, F lo, F hi, F e_origin,
                           F e_direction, F direction_norm) {
    if_(!uncertain.load(), [&] {
        if_else(
            direction_norm == 0.f,
            [&] {
                const auto a = round_flushed_outward(lo - e_origin, false);
                const auto b = round_flushed_outward(hi + e_origin, true);
                if_else(
                    !isfinite(a) | !isfinite(b), [&] { uncertain.store(true); },
                    [&] { result.hit.store(result.hit.load() & (o >= a) & (o <= b)); });
            },
            [&] {
                // Solve the widening cone's two signed halfspaces, rather than
                // expanding by limit (which may be FLT_MAX).
                clip_cone_halfspace(result, uncertain, true, d, lo, o, e_origin, e_direction);
                if_(!uncertain.load(),
                    [&] { clip_cone_halfspace(result, uncertain, false, d, hi, o, e_origin, e_direction); });
            });
    });
}
inline void clip_widening_cone(AggregateInterval &result, V3 origin, V3 direction, V3 lower, V3 upper, F begin, F limit,
                               F k, F bias) {
    const Bool valid = result.hit.load();
    Var<bool> uncertain = (bias == uncullable_ray_bias) | !isfinite(k) | !isfinite(bias);
    const auto origin_norm = component_abs_max(origin), direction_norm = component_abs_max(direction);
    const auto e_origin = round_flushed_outward(round_flushed_outward(k * origin_norm, true) + bias, true);
    Var<float> e_direction = 0.f;
    if_(k > 0.f, [&] { e_direction.store(round_flushed_outward(k * direction_norm, true)); });
    uncertain.store(uncertain.load() | !isfinite(e_origin) | !isfinite(e_direction.load()));
    // Record the conservative clip once; each axis retains its original
    // arithmetic and x/y/z order, including the sticky uncertain state.
    for_(3u, [&](UInt axis_index) {
        Var<float> o = extract<0>(origin), d = extract<0>(direction), lo = extract<0>(lower), hi = extract<0>(upper);
        if_(axis_index == 1u, [&] {
            o.store(extract<1>(origin));
            d.store(extract<1>(direction));
            lo.store(extract<1>(lower));
            hi.store(extract<1>(upper));
        });
        if_(axis_index == 2u, [&] {
            o.store(extract<2>(origin));
            d.store(extract<2>(direction));
            lo.store(extract<2>(lower));
            hi.store(extract<2>(upper));
        });
        clip_cone_axis(result, uncertain, o.load(), d.load(), lo.load(), hi.load(), e_origin, e_direction.load(),
                       direction_norm);
    });
    if_else(
        uncertain.load(),
        [&] {
            result.begin.store(begin);
            result.end.store(limit);
            result.hit.store(valid);
        },
        [&] { result.hit.store(result.hit.load() & (result.begin.load() <= result.end.load())); });
}
} // namespace detail
inline AggregateInterval aggregate_interval(V3 origin, V3 direction, F limit, V3 lower, V3 upper, F begin = Float{0.f},
                                            F k = Float{0.f}, F bias = Float{0.f}) {
    AggregateInterval result;
    result.begin.store(begin);
    result.end.store(limit);
    result.hit.store(finite3(origin) & finite3(direction) & isfinite(limit) & isfinite(begin) & (begin >= 0.f) &
                     (limit >= begin));
    if_else((k == 0.f) & (bias == 0.f), [&] { detail::clip_closed_aabb(result, origin, direction, lower, upper); },
            [&] { detail::clip_widening_cone(result, origin, direction, lower, upper, begin, limit, k, bias); });
    return result;
}
// Stackless preorder traversal has no compile-time loop over scene instances.
// The broad phase is closed and rounded outwards; the region query retains its
// original local-frame arithmetic and half-open physical support contract.
template <class Visitor>
void visit_aggregate_ray(const VolumeAggregateResources &aggregate, V3 origin, V3 direction, F limit, U medium,
                         Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                         Var<std::uint32_t> *leaf_visits = nullptr, F begin = Float{0.f},
                         const Var<float> *nearest = nullptr) {
    if (aggregate.meta.empty()) return;
    const auto header = aggregate.meta->read(0u);
    auto group = [&](U identity) {
        const auto root = aggregate.meta->read(extract<0>(header) + identity);
        Var<std::uint32_t> node = extract<0>(root);
        // Closest-entry queries visit nearer children first. Escape ordering
        // alone would scan every leaf when a ray reverses the build order.
        // The median host builder's uint32-sized tree has at most 33 levels;
        // upload validation also bounds depth before this private stack is used.
        if (nearest) {
            Array<std::uint32_t, aggregate_pending_limit> pending;
            Var<std::uint32_t> pending_count = 0u;
            Var<bool> remaining = node.load() < extract<1>(root);
            auto hit_node = [&](U index) {
                const auto row = extract<2>(aggregate.meta->read(index));
                if (bounds_tests) bounds_tests->store(bounds_tests->load() + 1u);
                const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
                return aggregate_interval(origin, direction, nearest->load(), xyz(lo), xyz(hi), begin, extract<3>(lo),
                                          extract<3>(hi));
            };
            while_([&] { return remaining.load(); },
                   [&] {
                       const auto entry = aggregate.meta->read(node.load());
                       const auto interval = hit_node(node.load());
                       Var<bool> moved = false;
                       if_(interval.hit.load(), [&] {
                           if_else(
                               extract<0>(entry) == aggregate_branch,
                               [&] {
                                   const auto left = node.load() + 1u;
                                   const auto right = extract<1>(aggregate.meta->read(left));
                                   const auto a = hit_node(left), b = hit_node(right);
                                   if_else(
                                       a.hit.load() & b.hit.load(),
                                       [&] {
                                           Var<std::uint32_t> near = left, far = right;
                                           if_(b.begin.load() < a.begin.load(), [&] {
                                               near.store(right);
                                               far.store(left);
                                           });
                                           pending.write(pending_count.load(), far.load());
                                           pending_count.store(pending_count.load() + (1u));
                                           node.store(near.load());
                                           moved.store(true);
                                       },
                                       [&] {
                                           if_(a.hit.load(), [&] {
                                               node.store(left);
                                               moved.store(true);
                                           });
                                           if_(b.hit.load(), [&] {
                                               node.store(right);
                                               moved.store(true);
                                           });
                                       });
                               },
                               [&] {
                                   if (leaf_visits) leaf_visits->store(leaf_visits->load() + 1u);
                                   visitor(UInt{extract<0>(entry)}, interval.begin.load(), interval.end.load());
                               });
                       });
                       if_(!moved.load(), [&] {
                           if_else(
                               pending_count.load() > 0u,
                               [&] {
                                   pending_count.store(pending_count.load() - (1u));
                                   node.store(pending.read(pending_count.load()));
                               },
                               [&] { remaining.store(false); });
                       });
                   });
        } else {
            while_([&] { return node.load() < extract<1>(root); },
                   [&] {
                       const auto entry = aggregate.meta->read(node.load());
                       const auto row = extract<2>(entry);
                       const auto lo = aggregate.bounds->read(row), hi = aggregate.bounds->read(row + 1u);
                       const auto interval =
                           aggregate_interval(origin, direction, nearest ? F{nearest->load()} : limit, xyz(lo), xyz(hi),
                                              begin, extract<3>(lo), extract<3>(hi));
                       if (bounds_tests) bounds_tests->store(bounds_tests->load() + 1u);
                       if_else(
                           interval.hit.load(),
                           [&] {
                               if_else(
                                   extract<0>(entry) == aggregate_branch, [&] { node.store(node.load() + (1u)); },
                                   [&] {
                                       if (leaf_visits) leaf_visits->store(leaf_visits->load() + 1u);
                                       visitor(UInt{extract<0>(entry)}, interval.begin.load(), interval.end.load());
                                       node.store(extract<1>(entry));
                                   });
                           },
                           [&] { node.store(extract<1>(entry)); });
                   });
        }
        Var<std::uint32_t> item = extract<2>(root);
        while_([&] { return item.load() < extract<3>(root); },
               [&] {
                   if (leaf_visits) leaf_visits->store(leaf_visits->load() + 1u);
                   visitor(UInt{extract<0>(aggregate.meta->read(item.load()))}, begin,
                           nearest ? F{nearest->load()} : limit);
                   item.store(item.load() + (1u));
               });
    };
    // Record the visitor once for both activation groups. Root zero precedes
    // the active identity, including each root's finite and unbounded records.
    // A zero/invalid identity must not visit the additive root a second time.
    for_(2u, [&](UInt group_index) {
        Var<std::uint32_t> identity = 0u;
        Var<bool> enabled = true;
        if_(group_index != 0u, [&] {
            identity.store(medium);
            enabled.store((medium > 0u) & (medium < extract<1>(header)));
        });
        if_(enabled.load(), [&] { group(identity.load()); });
    });
}
template <class Visitor>
void visit_aggregate_point(const VolumeAggregateResources &aggregate, V3 position, U medium, Visitor &&visitor,
                           Var<std::uint32_t> *bounds_tests = nullptr, Var<std::uint32_t> *leaf_visits = nullptr) {
    visit_aggregate_ray(
        aggregate, position, Float3{runes::float3{}}, Float{0.f}, medium, [&](UInt id, F, F) { visitor(id); },
        bounds_tests, leaf_visits);
}
} // namespace sowilo::dsl::volume
