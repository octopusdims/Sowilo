#pragma once
#include "surface/scattering.hpp"
#include "sampling/warp.hpp"

namespace sowilo::gpu {
inline Float diffuse_reflection_probability(const BsdfParameters &m) {
    const auto r = maximum_component(m.color.load()), t = maximum_component(m.transmittance.load());
    Var<float> probability = 0.f;
    if_(r + t > 0.f, [&] { probability.store(r / (r + t)); });
    return probability.load();
}
inline Evaluation evaluate_diffuse_transmission(const BsdfParameters &m, const Surface &surface, V3 wi,
                                                TransportMode mode = TransportMode::Radiance) {
    const auto frame = shading_frame(surface);
    const auto co = dot3(surface.wo.load(), frame.normal), ci = dot3(wi, frame.normal);
    const auto pr = diffuse_reflection_probability(m);
    Var<runes::float3> f = runes::float3{};
    Var<float> pdf = 0.f;
    if_((co > 0.f) & (maximum_component(m.color.load()) + maximum_component(m.transmittance.load()) > 0.f), [&] {
        if_((ci > 0.f) & reflection_hemisphere(surface, wi), [&] {
            f.store(scale(m.color.load(), shading_correction(surface, wi, mode) / pi));
            pdf.store(pr * ci / pi);
        });
        if_((ci < 0.f) & transmission_hemisphere(surface, wi), [&] {
            f.store(scale(m.transmittance.load(), shading_correction(surface, wi, mode) / pi));
            pdf.store((1.f - pr) * -ci / pi);
        });
    });
    return {f.load(), solid_angle_pdf(pdf.load())};
}
inline Scatter sample_diffuse_transmission(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                           TransportMode mode = TransportMode::Radiance) {
    auto result = null_scatter();
    if_(maximum_component(m.color.load()) + maximum_component(m.transmittance.load()) > 0.f, [&] {
        const auto reflection = component < diffuse_reflection_probability(m);
        Var<runes::float3> local = cosine_hemisphere(u, v);
        if_(!reflection, [&] {
            local.store(make_float3(extract<0>(local.load()), extract<1>(local.load()), -extract<2>(local.load())));
        });
        const auto wi = normalized(shading_frame(surface).world(local.load()));
        const auto evaluation = evaluate_diffuse_transmission(m, surface, wi, mode);
        result.store(continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection));
        if_(!reflection & (result.pdf.value.load() > 0.f),
            [&] { result.flags.store(static_cast<unsigned>(ScatterFlags::Transmission)); });
    });
    return result;
}
} // namespace sowilo::gpu
