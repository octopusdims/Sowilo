#pragma once

#include "core/spectral_sampling.hpp"
#include "scene/volume_tables.hpp"
#include <optional>

namespace sowilo::dsl::volume {

struct SpectralMediumSample {
    Float extinction, scattering, absorption, emission;
};

// Spectral volumes use homogeneous density and constant material fields. This
// lookup is per region so products and source reconstruction precede summation.
inline SpectralMediumSample spectral_medium_sample(const VolumeTables &tables, const TableRegion &region,
                                                   const SpectralContext &spectral, bool transport,
                                                   bool include_emission = false) {
    std::optional<Value<VolumeSpectralCoefficients>> curves;
    if (!tables.spectral_coefficients.empty()) curves.emplace(tables.spectral_coefficients->read(region.id));
    const auto lookup = [&](auto range, auto fallback) -> Float {
        if (!curves) return fallback();
        const auto ref = range(*curves);
        const auto count = extract<1>(ref);
        Var<float> value = 0.f;
        if_else(
            count != 0u,
            [&] {
                value.store(
                    evaluate_spectral_curve(tables.spectral_curves, extract<0>(ref), count, spectral.wavelength));
            },
            [&] { value.store(fallback()); });
        return value.load();
    };
    const auto optical = [&](V3 rgb) { return coefficient(spectral.resources, rgb, spectral.wavelength); };
    Var<float> extinction = 0.f, scattering = 0.f, absorption = 0.f, emission = 0.f;
    if_else(
        region.has(volume_table::Material),
        [&] {
            const auto material = region.material();
            extinction.store(lookup([](const auto &c) { return c.extinction; },
                                    [&] { return optical(table_field(region.tables, material.extinction).lower); }));
            if (transport) {
                const auto albedo = lookup([](const auto &c) { return c.albedo; },
                                           [&] { return optical(table_field(region.tables, material.albedo).lower); });
                scattering.store(extinction.load() * albedo);
                absorption.store(extinction.load() * (1.f - albedo));
            }
        },
        [&] {
            const auto a =
                lookup([](const auto &c) { return c.sigma_a; }, [&] { return optical(region.medium.sigma_a); });
            const auto s =
                lookup([](const auto &c) { return c.sigma_s; }, [&] { return optical(region.medium.sigma_s); });
            extinction.store(a + s);
            if (transport) {
                scattering.store(s);
                absorption.store(a);
            }
        });
    if (include_emission)
        if_(region.has(volume_table::Emissive), [&] {
            emission.store(lookup([](const auto &c) { return c.emission; },
                                  [&] {
                                      return reconstruct_illuminant(spectral.resources, region.medium.emission,
                                                                    spectral.wavelength);
                                  }));
        });
    return {extinction.load(), scattering.load(), absorption.load(), emission.load()};
}

} // namespace sowilo::dsl::volume
