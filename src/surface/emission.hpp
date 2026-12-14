#pragma once
#include "core/shader.hpp"
#include "surface/emission_resources.hpp"
#include "core/spectral_sampling.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::dsl {
inline Float emission_spectrum(const EmissionSpectrumResources &spectra, UInt id, Float3 rgb,
                               const SpectralContext &spectral) {
    const auto reconstruct = [&] { return reconstruct_illuminant(spectral.resources, rgb, spectral.wavelength); };
    if (spectra.ranges.empty()) return reconstruct();
    const auto range = spectra.ranges->read(id);
    const auto count = range.y;
    Var value = 0.f;
    $if (count != 0u) {
        value = evaluate_spectral_curve(spectra.knots, range.x, count, spectral.wavelength);
    } $else {
        value = reconstruct();
    };
    return value;
}

inline UInt area_id(const SurfaceEmissionResources &lights, const Hit &hit) {
    Var result = ~0u;
    if (lights.count) {
        const auto first = lights.instance_offsets->read(hit.instance_index);
        $if (first != ~0u) {
            result = first + hit.primitive_index;
        };
    }
    return result;
}
inline Float3 area_emission(const SurfaceEmissionResources &lights, const GeometryResources &scene, const Hit &hit,
                            Float3 toward, const runes::Float *shutter = nullptr,
                            const SpectralContext *spectral = nullptr, const UInt *receiver_links = nullptr) {
    Var radiance = runes::float3{};
    if (!lights.count) return radiance;
    const auto id = area_id(lights, hit);
    $if (id != ~0u) {
        const auto value = lights.emission->read(id);
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
        const auto ng = geometric_normal(scene, hit.instance_index, triangle, hit.barycentrics.x, hit.barycentrics.y);
        Var linked = true;
        if (receiver_links && !lights.light_links.empty()) {
            const auto group = lights.light_links->read(id);
            linked = any(group == 0u, (group & *receiver_links) != 0u);
        }
        $if (all(linked, any(value.w != 0.f, dot(ng, toward) > 0.f))) {
            if (spectral)
                radiance = Float3{emission_spectrum(lights.spectra, id, value.xyz(), *spectral)};
            else
                radiance = value.xyz();
        };
    };
    return radiance;
}

} // namespace sowilo::dsl
