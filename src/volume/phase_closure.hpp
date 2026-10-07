#pragma once
#include "volume/phase_function.hpp"
#include "volume/phase_descriptor.hpp"

namespace sowilo::gpu::volume {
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
inline Float rayleigh_phase(V3 incoming, V3 outgoing) {
    const auto c = clamp(dot3(incoming, outgoing), -1.f, 1.f);
    return (3.f / (16.f * pi)) * (1.f + c * c);
}
inline Float3 sample_rayleigh(V3 incoming, F u, F v) {
    // Invert c^3+3c=8u-4. Using |2u-1| avoids subtracting close
    // positive terms inside the cube root, including the CDF endpoints.
    const auto t = 2.f * u - 1.f;
    const auto x = 2.f * absolute(t);
    const auto a = pow(x + sqrt(x * x + 1.f), 1.f / 3.f);
    Var<float> cosine = a - 1.f / a;
    if_(t < 0.f, [&] { cosine.store(-cosine.load()); });
    const auto c = clamp(cosine.load(), -1.f, 1.f);
    const auto s = sqrt(maximum(1.f - c * c, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{incoming}.world(make_float3(s * cos(phi), s * sin(phi), c)));
}
inline Float evaluate_phase(const PhaseClosure &closure, V3 incoming, V3 outgoing, bool may_rayleigh) {
    if (!may_rayleigh) return phase(incoming, outgoing, closure.g);
    Var<float> result = 0.f;
    if_else(
        closure.kind == unsigned(PhaseKind::Rayleigh), [&] { result.store(rayleigh_phase(incoming, outgoing)); },
        [&] { result.store(phase(incoming, outgoing, closure.g)); });
    return result.load();
}
inline Float3 sample_phase(const PhaseClosure &closure, V3 incoming, F u, F v, bool may_rayleigh) {
    if (!may_rayleigh) return sample_phase(incoming, closure.g, u, v);
    Var<runes::float3> result = runes::float3{};
    if_else(
        closure.kind == unsigned(PhaseKind::Rayleigh), [&] { result.store(sample_rayleigh(incoming, u, v)); },
        [&] { result.store(sample_phase(incoming, closure.g, u, v)); });
    return result.load();
}
inline PhaseFirstMoment phase_first_moment(const PhaseClosure &closure, V3 incoming, bool may_rayleigh) {
    Var<float> mean = closure.g;
    if (may_rayleigh) if_(closure.kind == unsigned(PhaseKind::Rayleigh), [&] { mean.store(0.f); });
    const auto known = (closure.kind == unsigned(PhaseKind::Hg)) | (closure.kind == unsigned(PhaseKind::Rayleigh));
    return {scale(incoming, mean.load()), known};
}
} // namespace sowilo::gpu::volume
