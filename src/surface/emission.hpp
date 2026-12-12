#pragma once
#include "surface/emission_resources.hpp"
#include "core/spectral_sampling.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::dsl {
inline Float emission_spectrum(const EmissionSpectrumResources &spectra, U id, V3 rgb,
                               const SpectralContext &spectral) {
    const auto reconstruct = [&] { return reconstruct_illuminant(spectral.resources, rgb, spectral.wavelength); };
    if (spectra.ranges.empty()) return reconstruct();
    const auto range = spectra.ranges->read(id);
    const auto count = extract<1>(range);
    Var<float> value = 0.f;
    if_else(
        count != 0u,
        [&] { value.store(evaluate_spectral_curve(spectra.knots, extract<0>(range), count, spectral.wavelength)); },
        [&] { value.store(reconstruct()); });
    return value.load();
}

inline UInt area_id(const SurfaceEmissionResources &lights, const Hit &hit) {
    Var<std::uint32_t> result = ~0u;
    if (lights.count) {
        const auto first = lights.instance_offsets->read(hit.instance_index);
        if_(first != ~0u, [&] { result.store(first + hit.primitive_index); });
    }
    return result.load();
}
inline Float3 area_emission(const SurfaceEmissionResources &lights, const GeometryResources &scene, const Hit &hit,
                            V3 toward, const runes::Float *shutter = nullptr,
                            const SpectralContext *spectral = nullptr, const UInt *receiver_links = nullptr) {
    Var<runes::float3> radiance = runes::float3{};
    if (!lights.count) return radiance.load();
    const auto id = area_id(lights, hit);
    if_(id != ~0u, [&] {
        const auto value = lights.emission->read(id);
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
        const auto ng = geometric_normal(scene, hit.instance_index, triangle, extract<0>(hit.barycentrics),
                                         extract<1>(hit.barycentrics));
        Var<bool> linked = true;
        if (receiver_links && !lights.light_links.empty()) {
            const auto group = lights.light_links->read(id);
            linked = (group == 0u) | ((group & *receiver_links) != 0u);
        }
        if_(linked & ((extract<3>(value) != 0.f) | (dot3(ng, toward) > 0.f)), [&] {
            if (spectral)
                radiance.store(splat(emission_spectrum(lights.spectra, id, xyz(value), *spectral)));
            else
                radiance.store(xyz(value));
        });
    });
    return radiance.load();
}

} // namespace sowilo::dsl
