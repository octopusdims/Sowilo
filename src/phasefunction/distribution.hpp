#pragma once
#include "phasefunction/phase_closure.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume {
// Evaluated local angular parameters. No fields, regions or physical coefficients.
struct PhaseParameters {
    UInt kind;
    Float g1, g2, weight;
};
template <class Visitor>
void for_each_phase_lobe(const PhaseParameters &p, bool dual_hg, Visitor &&visitor) {
    auto single = [&] { visitor(PhaseClosure{p.kind, p.g1}, Float{1.f}); };
    if (dual_hg)
        if_else(
            p.kind == unsigned(PhaseKind::DualHg),
            [&] {
                visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g1}, p.weight);
                visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g2}, 1.f - p.weight);
            }, single);
    else
        single();
}
inline Float evaluate_phase(const PhaseParameters &p, V3 incoming, V3 outgoing) {
    Var<float> result = 0.f;
    for_each_phase_lobe(p, true, [&](const PhaseClosure &lobe, F weight) {
        result.store(result.load() + weight * evaluate_phase(lobe, incoming, outgoing, true));
    });
    return result.load();
}
inline Pdf phase_pdf(const PhaseParameters &p, V3 incoming, V3 outgoing) {
    return solid_angle_pdf(evaluate_phase(p, incoming, outgoing));
}
// component, u and v are external independent uniforms in [0,1). Selecting a
// lobe never advances an RNG; the returned direction uses the full mixture PDF.
inline Float3 sample_phase(const PhaseParameters &p, V3 incoming, F component, F u, F v) {
    Var<float> selection = component, g = p.g1;
    Var<std::uint32_t> kind = p.kind;
    Var<bool> chosen = false;
    for_each_phase_lobe(p, true, [&](const PhaseClosure &lobe, F weight) {
        if_(!chosen.load() & (weight > 0.f), [&] {
            g.store(lobe.g);
            kind.store(lobe.kind);
            if_(selection.load() < weight, [&] { chosen.store(true); });
            selection.store(selection.load() - weight);
        });
    });
    return sample_phase(PhaseClosure{kind.load(), g.load()}, incoming, u, v, true);
}
inline PhaseFirstMoment phase_first_moment(const PhaseParameters &p, V3 incoming) {
    Var<runes::float3> mean = runes::float3{};
    Var<bool> valid = true;
    for_each_phase_lobe(p, true, [&](const PhaseClosure &lobe, F weight) {
        const auto moment = phase_first_moment(lobe, incoming, true);
        mean.store(mean.load() + scale(moment.direction, weight));
        valid.store(valid.load() & ((weight == 0.f) | moment.valid));
    });
    return {mean.load(), valid.load()};
}
} // namespace sowilo::dsl::volume
