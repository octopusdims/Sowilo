#pragma once
#include "core/shader.hpp"
#include "phasefunction/phase.hpp"
#include "phasefunction/model.hpp"

namespace sowilo::dsl::volume {
// A local physical lobe. Dual HG expands into two HG closures; mixture masses
// belong to the prepared event, independently of this angular distribution.
struct PhaseClosure {
    UInt kind;
    Float g;
};
struct PhaseFirstMoment {
    Float3 direction;
    Bool valid;
};
inline Float rayleigh_phase(Float3 incoming, Float3 outgoing) {
    const auto c = clamp(dot(incoming, outgoing), -1.f, 1.f);
    return (3.f / (16.f * pi)) * (1.f + c * c);
}
inline Float3 sample_rayleigh(Float3 incoming, Float u, Float v) {
    // Invert c^3+3c=8u-4. Using |2u-1| avoids subtracting close
    // positive terms inside the cube root, including the CDF endpoints.
    const auto t = 2.f * u - 1.f;
    const auto x = 2.f * abs_preserve_negative_zero(t);
    const auto a = pow(x + sqrt(x * x + 1.f), 1.f / 3.f);
    Var cosine = a - 1.f / a;
    $if (t < 0.f) {
        cosine = -cosine;
    };
    const auto c = clamp(cosine, -1.f, 1.f);
    const auto s = sqrt(max(1.f - c * c, 0.f)), phi = 2.f * pi * v;
    return normalize_safe(Frame{incoming}.world(make_float3(s * cos(phi), s * sin(phi), c)), 1e-30f);
}
inline Float evaluate_phase(const PhaseClosure &closure, Float3 incoming, Float3 outgoing) {
    return dispatch(
        closure.kind, [&] { return phase(incoming, outgoing, closure.g); },
        dispatch_case(unsigned(PhaseKind::Rayleigh), [&] { return rayleigh_phase(incoming, outgoing); }));
}
inline Float3 sample_phase(const PhaseClosure &closure, Float3 incoming, Float u, Float v) {
    return dispatch(
        closure.kind, [&] { return sample_phase(incoming, closure.g, u, v); },
        dispatch_case(unsigned(PhaseKind::Rayleigh), [&] { return sample_rayleigh(incoming, u, v); }));
}
inline PhaseFirstMoment phase_first_moment(const PhaseClosure &closure, Float3 incoming) {
    Var mean = closure.g;
    $if (closure.kind == unsigned(PhaseKind::Rayleigh)) {
        mean = 0.f;
    };
    const auto known = any(closure.kind == unsigned(PhaseKind::Hg), closure.kind == unsigned(PhaseKind::Rayleigh));
    return {incoming * mean, known};
}
} // namespace sowilo::dsl::volume
