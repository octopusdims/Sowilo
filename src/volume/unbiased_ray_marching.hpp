#pragma once
#include "volume/optical_depth.hpp"
#include "volume/tracking_options.hpp"

namespace sowilo::gpu::volume {
inline Float3 urm_exp(V3 negative_optical_depth) {
    return exponential(scale(negative_optical_depth, -1.f), Float{1.f});
}
inline UInt urm_tuple_size(F control, bool biased) {
    const auto count = -floor(-pow((.015f + control) * (.65f + control) * (60.3f + control), 1.f / 3.f));
    Var<std::uint32_t> taps = cast<unsigned>(count);
    if (!biased) {
        taps.store(cast<unsigned>(floor(count / 1.3194528f + .5f)));
        if_(taps.load() < 1u, [&] { taps.store(1u); });
    }
    return taps.load();
}
// Rejection gives a uniform integer residue, retaining the rational roulette
// probabilities without converting the random words to a finite float lattice.
template <class RandomBits> Bool urm_continue(RandomBits &&next, U numerator, U denominator) {
    const auto threshold = (0u - denominator) % denominator;
    Var<std::uint32_t> bits = next();
    while_([&] { return bits.load() < threshold; }, [&] { bits.store(next()); });
    return bits.load() % denominator < numerator;
}
template <class RandomBits> UInt urm_order_from_bits(RandomBits &&next) {
    Var<std::uint32_t> order = 0u;
    const auto start = urm_continue(next, UInt{1u}, UInt{10u});
    if_(start, [&] {
        order.store(2u);
        Var<std::uint32_t> k = 3u;
        Var<bool> running = true;
        while_([&] { return running.load(); },
               [&] {
                   if_else(
                       urm_continue(next, UInt{2u}, k.load()),
                       [&] {
                           order.store(k.load());
                           k.store(k.load() + (1u));
                       },
                       [&] { running.store(false); });
               });
    });
    return order.load();
}
inline UInt urm_order(Var<std::uint32_t> &state) {
    return urm_order_from_bits([&] { return sampling::pcg_step(state); });
}
inline void urm_update_means(UrmWorkspace &workspace, U base, U n, V3 residual) {
    for_(n, [&](UInt reverse) {
        const auto k = n - reverse;
        const auto current = workspace.means.read(base + k);
        const auto previous = workspace.means.read(base + k - 1u);
        workspace.means.write(base + k,
                              current + scale(previous * residual - current, cast<float>(k) / cast<float>(n)));
    });
}
inline Float3 urm_series(UrmWorkspace &workspace, U order) {
    const auto base = workspace.pixel * workspace.capacity, needed = order + 1u;
    Var<runes::float3> total = runes::float3{};
    for_(needed, [&](UInt pivot_index) {
        Float3 pivot = workspace.samples.read(base + pivot_index);
        workspace.means.write(base, Float3{runes::float3{1, 1, 1}});
        for_(order, [&](UInt k) { workspace.means.write(base + k + 1u, Float3{runes::float3{}}); });
        Var<std::uint32_t> n = 0u;
        for_(needed, [&](UInt i) {
            if_(i != pivot_index, [&] {
                n.store(n.load() + (1u));
                const auto residual = workspace.samples.read(base + i) - pivot;
                urm_update_means(workspace, base, n.load(), residual);
            });
        });
        Var<runes::float3> series = runes::float3{1, 1, 1};
        // 1/(k! Q_k) = 10 * 2^(1-k), k>=1.
        Var<float> coefficient = 10.f;
        for_(order, [&](UInt previous) {
            series.store(series.load() + (scale(workspace.means.read(base + previous + 1u), coefficient.load())));
            coefficient.store(coefficient.load() * (.5f));
        });
        total.store(total.load() + (scale(urm_exp(pivot) * series.load(), 1.f / cast<float>(needed))));
    });
    return total.load();
}
// Evaluate the one-sided endpoints of the warped integrand directly. Inverting
// u=nextafter(1,0) can stop far from the physical endpoint in a low-mass cell.
// Trilinear grid support is continuous and zero at any endpoint preceded or
// followed by vacuum; only endpoints clipped by the ray need density queries.
inline Float3 urm_endpoint_difference(Walker &walker, F limit, F guide_mass, Var<std::uint32_t> &invalid) {
    Var<float> t = 0.f, last = 0.f, last_rate = 0.f;
    Var<runes::float3> first = runes::float3{}, end = runes::float3{};
    while_([&] { return (t.load() < limit) & (invalid.load() == 0u); },
           [&] {
               const auto segment = walker.interval(t.load(), limit, false);
               check_interval(t.load(), segment.end.load(), invalid);
               if_(invalid.load() != 0u, [&] { break_(); });
               if_(maximum_component(segment.heterogeneous_extinction_bound.load()) > 0.f, [&] {
                   const auto rate = optical_depth_mean_rate(segment);
                   if_(t.load() == 0.f, [&] {
                       const auto value = walker.heterogeneous_extinction(t.load());
                       check_extinction(value, segment.heterogeneous_extinction_minimum.load(),
                                        segment.heterogeneous_extinction_bound.load(), invalid);
                       first.store(scale(value, guide_mass / rate));
                   });
                   last.store(segment.end.load());
                   last_rate.store(rate);
               });
               t.store(segment.end.load());
           });
    if_((last_rate.load() > 0.f) & (last.load() == limit), [&] {
        end.store(scale(walker.heterogeneous_extinction(next_float_down(limit)), guide_mass / last_rate.load()));
    });
    return end.load() - first.load();
}
inline Float3 urm_tuple(Walker &walker, F limit, F guide_mass, UInt taps, Var<std::uint32_t> &state,
                        Var<std::uint32_t> &invalid, V3 endpoint_difference) {
    const auto offset = open_random(state);
    Var<runes::float3> estimate = runes::float3{};
    OpticalDepthCursor cursor;
    for_(taps, [&](UInt j) {
        const auto u = (offset + cast<float>(j)) / cast<float>(taps);
        const auto sample = cursor.sample(walker, limit, guide_mass, u, OpticalDepthMeasure::Mean, invalid);
        estimate.store(estimate.load() - (scale(sample, 1.f / cast<float>(taps))));
    });
    if_(taps >= 6u,
        [&] { estimate.store(estimate.load() - (scale(endpoint_difference, (.5f - offset) / cast<float>(taps)))); });
    return estimate.load();
}
inline Float3 unbiased_ray_marching(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                    Var<std::uint32_t> &invalid, UInt medium, bool biased, UrmWorkspace *workspace,
                                    TrackingStatistics *statistics = nullptr,
                                    const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false, QueryRole::Extinction);
    const auto ray = prepared ? prepared->clone() : measure_optical_depth(walker, limit, invalid);
    Var<runes::float3> estimate = runes::float3{1, 1, 1};
    // A supplied optical-depth object has no table/ray provenance certificate,
    // so retain its original stochastic path. Only depth measured by this call
    // can use the complete-table zero heterogeneous-extinction certificate.
    if (prepared || require_runtime_volumes(volumes).tables.recording.may_have_positive_heterogeneous_extinction) {
        if_(ray.majorant.load() > 0.f, [&] {
            const auto control = ray.residual_mass.load();
            const auto taps = urm_tuple_size(control, biased);
            Var<std::uint32_t> state = seed;
            Var<std::uint32_t> order = 0u;
            if (!biased) order.store(urm_order(state));
            const auto needed = order.load() + 1u;
            auto evaluate = [&] {
                Var<runes::float3> endpoint_difference = runes::float3{};
                if_(taps >= 6u, [&] {
                    endpoint_difference.store(urm_endpoint_difference(walker, limit, ray.mean_mass.load(), invalid));
                });
                if (biased) {
                    estimate.store(urm_exp(urm_tuple(walker, limit, ray.mean_mass.load(), taps, state, invalid,
                                                     endpoint_difference.load())));
                } else {
                    const auto base = workspace->pixel * workspace->capacity;
                    for_(needed, [&](UInt i) {
                        const auto tuple = urm_tuple(walker, limit, ray.mean_mass.load(), taps, state, invalid,
                                                     endpoint_difference.load());
                        if_else(
                            order.load() == 0u, [&] { estimate.store(urm_exp(tuple)); },
                            [&] { workspace->samples.write(base + i, tuple); });
                    });
                    if_(order.load() != 0u, [&] { estimate.store(urm_series(*workspace, order.load())); });
                }
            };
            if (biased)
                evaluate();
            else
                if_else(
                    needed > workspace->capacity,
                    [&] {
                        const auto previous = workspace->required.read(workspace->pixel);
                        if_(needed > previous, [&] { workspace->required.write(workspace->pixel, needed); });
                    },
                    evaluate);
        });
    }
    const auto result = estimate.load() * exponential(ray.homogeneous.load(), Float{1.f});
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
