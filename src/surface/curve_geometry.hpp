#pragma once
#include "core/dsl_math.hpp"
#include <array>

namespace sowilo::dsl {
struct CurveEvaluation {
    Float4 value, derivative, second;
};

inline CurveEvaluation bspline_geometry(const std::array<Float4, 4> &p, F u) {
    const auto t = 1.f - u;
    return {scale(p[0], t * t * t / 6.f) + scale(p[1], (4.f + u * u * (3.f * u - 6.f)) / 6.f) +
                scale(p[2], (4.f + t * t * (3.f * t - 6.f)) / 6.f) + scale(p[3], u * u * u / 6.f),
            scale(p[1] - p[0], .5f * t * t) + scale(p[2] - p[1], .5f + u * t) + scale(p[3] - p[2], .5f * u * u),
            scale(p[0] - scale(p[1], 2.f) + p[2], t) + scale(p[1] - scale(p[2], 2.f) + p[3], u)};
}

// The tube is a family of normal-plane circles, not a union of spheres.
// Differentiate dot(Q-P,P')=0 and |Q-P|^2=r^2 to obtain its surface normal.
inline Float3 round_curve_normal(const CurveEvaluation &curve, V3 position) {
    const auto radial = position - xyz(curve.value), tangent = xyz(curve.derivative);
    const auto denominator = dot3(tangent, tangent) - dot3(radial, xyz(curve.second));
    Var<runes::float3> normal = radial;
    if_(absolute(denominator) > 1e-20f, [&] {
        normal.store(radial - scale(tangent, extract<3>(curve.value) * extract<3>(curve.derivative) / denominator));
    });
    return normal.load();
}

struct RibbonEvaluation {
    Float3 width, derivative;
};

// Embree normal-oriented B-splines use a cubic Hermite width field. Its
// endpoint derivatives include N' and r', but omit P'' in the source model.
// Reconstruct that same surface here, independently of the tracing backend.
inline RibbonEvaluation ribbon_geometry(const std::array<Float4, 4> &p, const std::array<Float4, 4> &n, F u) {
    auto endpoint = [&](float parameter) {
        const auto c = bspline_geometry(p, Float{parameter}), normal = bspline_geometry(n, Float{parameter});
        const auto side = cross3(xyz(normal.value), xyz(c.derivative));
        const auto ds = cross3(xyz(normal.derivative), xyz(c.derivative));
        const auto length2 = maximum(dot3(side, side), 1e-30f);
        const auto inverse_length = 1.f / sqrt(length2);
        const auto axis = scale(side, inverse_length);
        const auto da = scale(ds - scale(side, dot3(side, ds) / length2), inverse_length);
        return RibbonEvaluation{scale(axis, extract<3>(c.value)),
                                scale(axis, extract<3>(c.derivative)) + scale(da, extract<3>(c.value))};
    };
    const auto a = endpoint(0.f), b = endpoint(1.f);
    const auto t = 1.f - u;
    const auto width = scale(a.width, (1.f + 2.f * u) * t * t) + scale(a.derivative, u * t * t) +
                       scale(b.width, u * u * (3.f - 2.f * u)) - scale(b.derivative, u * u * t);
    const auto derivative = scale(b.width - a.width, 6.f * u * t) + scale(a.derivative, t * (1.f - 3.f * u)) +
                            scale(b.derivative, u * (3.f * u - 2.f));
    return {width, derivative};
}
} // namespace sowilo::dsl
