#pragma once
#include "core/shader.hpp"
#include "light/analytic.hpp"
#include "core/dsl_math.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl {
// Borrowed output avoids allocating a second state when composing a path sample.
struct AnalyticSampleOutput {
    Var<bool> &valid, &finite;
    Var<runes::float3> &wi, &radiance;
};
inline Pdf analytic_light_pdf() { return discrete_pdf(Float{1.f}); }
// Packed position.w stores kind, direction.w/ intensity.w store cone cosines.
// Endpoint callbacks allow callers to attach visibility without coupling light
// physics to surface offsets, scene queries or path diagnostics.
template <class Position, class DistanceCheck, class InfiniteEndpoint, class FiniteEndpoint>
inline void sample_analytic_light(Float kind, Float4 p, Float4 d, Float4 intensity, Position &&position,
                                  AnalyticSampleOutput result, DistanceCheck &&check_distance,
                                  InfiniteEndpoint &&infinite_endpoint, FiniteEndpoint &&finite_endpoint) {
    $if (kind == float(AnalyticLightKind::Directional)) {
        result.valid = true;
        result.wi = -xyz(d);
        result.radiance = xyz(intensity);
        infinite_endpoint();
    } $else {
        result.finite = true;
        const auto delta = xyz(p) - position();
        const auto distance2 = dot3(delta, delta);
        check_distance(distance2);
        $if (all(distance2 > 0.f, isfinite(distance2))) {
            result.wi = delta * (1.f / sqrt(distance2));
            Var falloff = 1.f;
            $if (kind == float(AnalyticLightKind::Spot)) {
                const auto cosine = dot3(-result.wi, xyz(d));
                $if (intensity.w == d.w) {
                    falloff = 0.f;
                    $if (cosine >= d.w) {
                        falloff = 1.f;
                    };
                } $else {
                    const auto t = clamp((cosine - d.w) / (intensity.w - d.w), 0.f, 1.f);
                    falloff = t * t * t * t;
                };
            };
            result.valid = falloff > 0.f;
            result.radiance = xyz(intensity) * (falloff / distance2);
            finite_endpoint();
        };
    };
}
} // namespace sowilo::dsl
