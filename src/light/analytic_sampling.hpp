#pragma once
#include "light/analytic.hpp"
#include "core/dsl_math.hpp"
#include "core/pdf.hpp"

namespace sowilo::gpu {
// Borrowed output avoids allocating a second state when composing a path sample.
struct AnalyticSampleOutput {
    Var<bool> &valid, &finite;
    Var<runes::float3> &wi, &radiance;
};
inline Pdf analytic_light_pdf() { return discrete_pdf(Float{1.f}); }
// Packed position.w stores kind, direction.w/ intensity.w store cone cosines.
// Endpoint callbacks allow callers to attach visibility without coupling light
// physics to surface offsets, scene queries or path diagnostics.
template<class Position, class DistanceCheck, class InfiniteEndpoint, class FiniteEndpoint>
inline void sample_analytic_light(F kind, V4 p, V4 d, V4 intensity, Position &&position,
                                  AnalyticSampleOutput result, DistanceCheck &&check_distance,
                                  InfiniteEndpoint &&infinite_endpoint, FiniteEndpoint &&finite_endpoint) {
    if_else(
        kind == float(AnalyticLightKind::Directional),
        [&] {
            result.valid.store(true);
            result.wi.store(-xyz(d));
            result.radiance.store(xyz(intensity));
            infinite_endpoint();
        },
        [&] {
            result.finite.store(true);
            const auto delta = xyz(p) - position();
            const auto distance2 = dot3(delta, delta);
            check_distance(distance2);
            if_((distance2 > 0.f) & isfinite(distance2), [&] {
                result.wi.store(scale(delta, 1.f / sqrt(distance2)));
                Var<float> falloff = 1.f;
                if_(kind == float(AnalyticLightKind::Spot), [&] {
                    const auto cosine = dot3(-result.wi.load(), xyz(d));
                    if_else(
                        extract<3>(intensity) == extract<3>(d),
                        [&] {
                            falloff.store(0.f);
                            if_(cosine >= extract<3>(d), [&] { falloff.store(1.f); });
                        },
                        [&] {
                            const auto t = clamp(
                                (cosine - extract<3>(d)) / (extract<3>(intensity) - extract<3>(d)), 0.f, 1.f);
                            falloff.store(t * t * t * t);
                        });
                });
                result.valid.store(falloff.load() > 0.f);
                result.radiance.store(scale(xyz(intensity), falloff.load() / distance2));
                finite_endpoint();
            });
        });
}
} // namespace sowilo::gpu
