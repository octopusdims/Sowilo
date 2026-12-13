#pragma once
#include "core/shader.hpp"
#include "phasefunction/phase_closure.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume {
// Evaluated local angular parameters. No fields, regions or physical coefficients.
struct PhaseParameters {
    UInt kind;
    Float g1, g2, weight;
};
template <class Visitor> void for_each_phase_lobe(const PhaseParameters &p, Visitor &&visitor) {
    auto single = [&] { visitor(PhaseClosure{p.kind, p.g1}, Float{1.f}); };
    $if (p.kind == unsigned(PhaseKind::DualHg)) {
        visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g1}, p.weight);
        visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g2}, 1.f - p.weight);
    } $else {
        single();
    };
}
inline Float evaluate_phase(const PhaseParameters &p, Float3 incoming, Float3 outgoing) {
    Var result = 0.f;
    for_each_phase_lobe(p, [&](const PhaseClosure &lobe, Float weight) {
        result += weight * evaluate_phase(lobe, incoming, outgoing);
    });
    return result;
}
inline Pdf phase_pdf(const PhaseParameters &p, Float3 incoming, Float3 outgoing) {
    return solid_angle_pdf(evaluate_phase(p, incoming, outgoing));
}
// component, u and v are external independent uniforms in [0,1). Selecting a
// lobe never advances an RNG; the returned direction uses the full mixture PDF.
inline Float3 sample_phase(const PhaseParameters &p, Float3 incoming, Float component, Float u, Float v) {
    Var selection = component, g = p.g1;
    Var kind = p.kind;
    Var chosen = false;
    for_each_phase_lobe(p, [&](const PhaseClosure &lobe, Float weight) {
        $if (all(!chosen, weight > 0.f)) {
            g = lobe.g;
            kind = lobe.kind;
            $if (selection < weight) {
                chosen = true;
            };
            selection -= weight;
        };
    });
    return sample_phase(PhaseClosure{kind, g}, incoming, u, v);
}
inline PhaseFirstMoment phase_first_moment(const PhaseParameters &p, Float3 incoming) {
    Var mean = runes::float3{};
    Var valid = true;
    for_each_phase_lobe(p, [&](const PhaseClosure &lobe, Float weight) {
        const auto moment = phase_first_moment(lobe, incoming);
        mean += moment.direction * weight;
        valid = all(valid, any(weight == 0.f, moment.valid));
    });
    return {mean, valid};
}
} // namespace sowilo::dsl::volume
