#pragma once
#include "surface/scattering.hpp"
#include "sampling/warp.hpp"

namespace sowilo::gpu {
inline Float diffuse_reflection_probability(const BsdfParameters &m) {
    const auto r = maximum_component(m.color), t = maximum_component(m.transmittance);
    Float probability = 0.f;
    if_(r + t > 0.f, [&] { probability = r / (r + t); });
    return probability;
}
inline Evaluation evaluate_diffuse_transmission(const BsdfParameters &m, const Surface &surface, V3 wi,
                                                TransportMode mode = TransportMode::Radiance) {
    const auto frame = shading_frame(surface);
    const auto co = dot3(surface.wo, frame.normal), ci = dot3(wi, frame.normal);
    const auto pr = diffuse_reflection_probability(m);
    Float3 f = runes::float3{};
    Float pdf = 0.f;
    if_((co > 0.f) & (maximum_component(m.color) + maximum_component(m.transmittance) > 0.f), [&] {
        if_((ci > 0.f) & reflection_hemisphere(surface, wi), [&] {
            f = scale(m.color, shading_correction(surface, wi, mode) / pi);
            pdf = pr * ci / pi;
        });
        if_((ci < 0.f) & transmission_hemisphere(surface, wi), [&] {
            f = scale(m.transmittance, shading_correction(surface, wi, mode) / pi);
            pdf = (1.f - pr) * -ci / pi;
        });
    });
    return {f, solid_angle_pdf(pdf)};
}
inline Scatter sample_diffuse_transmission(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                           TransportMode mode = TransportMode::Radiance) {
    auto result = null_scatter();
    if_(maximum_component(m.color) + maximum_component(m.transmittance) > 0.f, [&] {
        const auto reflection = component < diffuse_reflection_probability(m);
        auto local = cosine_hemisphere(u, v);
        if_(!reflection, [&] { local = make_float3(extract<0>(local), extract<1>(local), -extract<2>(local)); });
        const auto wi = normalized(shading_frame(surface).world(local));
        const auto evaluation = evaluate_diffuse_transmission(m, surface, wi, mode);
        result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection);
        if_(!reflection & (result.pdf.value > 0.f),
            [&] { result.flags = static_cast<unsigned>(ScatterFlags::Transmission); });
    });
    return result;
}
} // namespace sowilo::gpu
