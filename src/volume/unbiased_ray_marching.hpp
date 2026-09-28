#pragma once
#include "volume/optical_depth.hpp"
#include "volume/tracking_options.hpp"

namespace sowilo::gpu::volume {
inline Float3 urm_exp(V3 negative_optical_depth) {
    return exponential(scale(negative_optical_depth, -1.f), Float{1.f});
}
inline UInt urm_tuple_size(F control, bool biased) {
    const auto count = -floor(-pow((.015f + control) * (.65f + control) * (60.3f + control), 1.f / 3.f));
    UInt taps = cast<unsigned>(count);
    if (!biased) {
        taps = cast<unsigned>(floor(count / 1.3194528f + .5f));
        if_(taps < 1u, [&] { taps = 1u; });
    }
    return taps;
}
// Rejection gives a uniform integer residue, retaining the rational roulette
// probabilities without converting the random words to a finite float lattice.
template <class RandomBits> Bool urm_continue(RandomBits &&next, U numerator, U denominator) {
    const auto threshold = (0u - denominator) % denominator;
    UInt bits = next();
    while_([&] { return bits < threshold; }, [&] { bits = next(); });
    return bits % denominator < numerator;
}
template <class RandomBits> UInt urm_order_from_bits(RandomBits &&next) {
    UInt order = 0u;
    const auto start = urm_continue(next, UInt{1u}, UInt{10u});
    if_(start, [&] {
        order = 2u;
        UInt k = 3u;
        Bool running = true;
        while_([&] { return running; },
               [&] {
                   if_else(
                       urm_continue(next, UInt{2u}, k),
                       [&] {
                           order = k;
                           k += 1u;
                       },
                       [&] { running = false; });
               });
    });
    return order;
}
inline UInt urm_order(UInt &state) {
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
    Float3 total = runes::float3{};
    for_(needed, [&](UInt pivot_index) {
        Float3 pivot = workspace.samples.read(base + pivot_index);
        workspace.means.write(base, Float3{runes::float3{1, 1, 1}});
        for_(order, [&](UInt k) { workspace.means.write(base + k + 1u, Float3{runes::float3{}}); });
        UInt n = 0u;
        for_(needed, [&](UInt i) {
            if_(i != pivot_index, [&] {
                n += 1u;
                const auto residual = workspace.samples.read(base + i) - pivot;
                urm_update_means(workspace, base, n, residual);
            });
        });
        Float3 series = runes::float3{1, 1, 1};
        // 1/(k! Q_k) = 10 * 2^(1-k), k>=1.
        Float coefficient = 10.f;
        for_(order, [&](UInt previous) {
            series += scale(workspace.means.read(base + previous + 1u), coefficient);
            coefficient *= .5f;
        });
        total += scale(urm_exp(pivot) * series, 1.f / cast<float>(needed));
    });
    return total;
}
// Evaluate the one-sided endpoints of the warped integrand directly. Inverting
// u=nextafter(1,0) can stop far from the physical endpoint in a low-mass cell.
// Trilinear grid support is continuous and zero at any endpoint preceded or
// followed by vacuum; only endpoints clipped by the ray need density queries.
inline Float3 urm_endpoint_difference(Walker &walker, F limit, F guide_mass, UInt &invalid) {
    Float t = 0.f, last = 0.f, last_rate = 0.f;
    Float3 first = runes::float3{}, end = runes::float3{};
    while_([&] { return (t < limit) & (invalid == 0u); },
           [&] {
               const auto segment = walker.interval(t, limit, false);
               check_interval(t, segment.end, invalid);
               if_(invalid != 0u, [&] { break_(); });
               if_(maximum_component(segment.heterogeneous_extinction_bound) > 0.f, [&] {
                   const auto rate = optical_depth_mean_rate(segment);
                   if_(t == 0.f, [&] {
                       const auto value = walker.heterogeneous_extinction(t);
                       check_extinction(value, segment.heterogeneous_extinction_minimum,
                                        segment.heterogeneous_extinction_bound, invalid);
                       first = scale(value, guide_mass / rate);
                   });
                   last = segment.end;
                   last_rate = rate;
               });
               t = segment.end;
           });
    if_((last_rate > 0.f) & (last == limit),
        [&] { end = scale(walker.heterogeneous_extinction(next_float_down(limit)), guide_mass / last_rate); });
    return end - first;
}
inline Float3 urm_tuple(Walker &walker, F limit, F guide_mass, UInt taps, UInt &state, UInt &invalid,
                        V3 endpoint_difference) {
    const auto offset = open_random(state);
    Float3 estimate = runes::float3{};
    OpticalDepthCursor cursor;
    for_(taps, [&](UInt j) {
        const auto u = (offset + cast<float>(j)) / cast<float>(taps);
        const auto sample = cursor.sample(walker, limit, guide_mass, u, OpticalDepthMeasure::Mean, invalid);
        estimate -= scale(sample, 1.f / cast<float>(taps));
    });
    if_(taps >= 6u, [&] { estimate -= scale(endpoint_difference, (.5f - offset) / cast<float>(taps)); });
    return estimate;
}
inline Float3 unbiased_ray_marching(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                    UInt &invalid, UInt medium, bool biased, UrmWorkspace *workspace,
                                    TrackingStatistics *statistics = nullptr,
                                    const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false);
    const auto ray = prepared ? *prepared : measure_optical_depth(walker, limit, invalid);
    Float3 estimate = runes::float3{1, 1, 1};
    if_(ray.majorant > 0.f, [&] {
        const auto control = ray.residual_mass;
        const auto taps = urm_tuple_size(control, biased);
        UInt state = seed;
        UInt order = 0u;
        if (!biased) order = urm_order(state);
        const auto needed = order + 1u;
        auto evaluate = [&] {
            Float3 endpoint_difference = runes::float3{};
            if_(taps >= 6u,
                [&] { endpoint_difference = urm_endpoint_difference(walker, limit, ray.mean_mass, invalid); });
            if (biased) {
                estimate = urm_exp(urm_tuple(walker, limit, ray.mean_mass, taps, state, invalid, endpoint_difference));
            } else {
                if_else(
                    order == 0u,
                    [&] {
                        estimate =
                            urm_exp(urm_tuple(walker, limit, ray.mean_mass, taps, state, invalid, endpoint_difference));
                    },
                    [&] {
                        const auto base = workspace->pixel * workspace->capacity;
                        for_(needed, [&](UInt i) {
                            workspace->samples.write(base + i, urm_tuple(walker, limit, ray.mean_mass, taps, state,
                                                                         invalid, endpoint_difference));
                        });
                        estimate = urm_series(*workspace, order);
                    });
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
    const auto result = estimate * exponential(ray.homogeneous, Float{1.f});
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
