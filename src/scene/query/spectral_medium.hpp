#pragma once

#include "core/spectral_sampling.hpp"
#include "medium/density_runtime.hpp"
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

class SpatialSpectralLookup {
    const VolumeTables &tables_;
    const SpectralContext &spectral_;
    std::optional<Value<VolumeSpectralCoefficients>> curves_;

  public:
    SpatialSpectralLookup(const VolumeTables &tables, const TableRegion &region, const SpectralContext &spectral)
        : tables_(tables), spectral_(spectral) {
        if (!tables.spectral_coefficients.empty()) curves_.emplace(tables.spectral_coefficients->read(region.id));
    }

    template <class Range, class Native, class Legacy> void visit(Range range, Native &&native, Legacy &&legacy) const {
        if (!curves_) {
            legacy();
            return;
        }
        const auto ref = range(*curves_);
        const auto count = extract<1>(ref);
        if_else(
            count != 0u,
            [&] {
                native(evaluate_spectral_curve(tables_.spectral_curves, extract<0>(ref), count, spectral_.wavelength));
            },
            [&] { legacy(); });
    }

    template <class Range, class Legacy> Float value(Range range, Legacy &&legacy) const {
        if (!curves_) return legacy();
        Var<float> result = 0.f;
        visit(range, [&](F value) { result.store(value); }, [&] { result.store(legacy()); });
        return result.load();
    }

    Float optical(V3 rgb) const { return coefficient(spectral_.resources, rgb, spectral_.wavelength); }
    Float3 material_field(U field, V3 local) const {
        if (tables_.recording.max_field_nodes == 0u) return table_field(tables_, field).lower;
        return runtime_material_field_value(tables_, field, local);
    }
    Float material_albedo(const TableRegion &region, V3 local) const {
        return value([](const auto &c) { return c.albedo; },
                     [&] { return optical(material_field(region.material().albedo, local)); });
    }
    Float legacy_a(const TableRegion &region) const {
        return value([](const auto &c) { return c.sigma_a; }, [&] { return optical(region.medium.sigma_a); });
    }
    Float legacy_s(const TableRegion &region) const {
        return value([](const auto &c) { return c.sigma_s; }, [&] { return optical(region.medium.sigma_s); });
    }
    Float ordinary_emission(const TableRegion &region) const {
        return value(
            [](const auto &c) { return c.emission; },
            [&] { return reconstruct_illuminant(spectral_.resources, region.medium.emission, spectral_.wavelength); });
    }
};

struct SpectralExtinctionBounds {
    Float lower, upper, mean;
};

// Verified field bounds project monotonically through the optical anchor
// interpolation. A native curve and legacy coefficients are constant per unit density.
inline SpectralExtinctionBounds spectral_extinction_bounds(const SpatialSpectralLookup &lookup,
                                                           const TableRegion &region) {
    Var<float> lower = 0.f, upper = 0.f, mean = 0.f;
    auto constant = [&](F value) {
        lower.store(value);
        upper.store(value);
        mean.store(value);
    };
    if_else(
        region.has(volume_table::Material),
        [&] {
            lookup.visit([](const auto &c) { return c.extinction; }, constant,
                         [&] {
                             const auto material = region.material();
                             lower.store(lookup.optical(material.extinction_lower));
                             upper.store(lookup.optical(material.extinction_upper));
                             mean.store(lookup.optical(material.extinction_mean));
                         });
        },
        [&] { constant(lookup.legacy_a(region) + lookup.legacy_s(region)); });
    return {lower.load(), upper.load(), mean.load()};
}

inline SpectralMediumSample spatial_spectral_medium_sample(const VolumeTables &tables, const TableRegion &region,
                                                           const SpectralContext &spectral, V3 local, F density,
                                                           bool transport, bool include_emission = false) {
    const SpatialSpectralLookup lookup(tables, region, spectral);
    Var<float> extinction = 0.f, scattering = 0.f, absorption = 0.f, emission = 0.f;
    if_else(
        region.has(volume_table::Material),
        [&] {
            const auto material = region.material();
            const auto coefficient =
                lookup.value([](const auto &c) { return c.extinction; },
                             [&] { return lookup.optical(lookup.material_field(material.extinction, local)); });
            extinction.store(coefficient * density);
            if (transport) {
                const auto albedo = lookup.material_albedo(region, local);
                scattering.store(extinction.load() * albedo);
                absorption.store(extinction.load() * (1.f - albedo));
            }
        },
        [&] {
            const auto a = lookup.legacy_a(region), s = lookup.legacy_s(region);
            extinction.store((a + s) * density);
            if (transport) {
                scattering.store(s * density);
                absorption.store(a * density);
            }
        });
    if (include_emission)
        if_(region.has(volume_table::Emissive), [&] { emission.store(lookup.ordinary_emission(region) * density); });
    return {extinction.load(), scattering.load(), absorption.load(), emission.load()};
}

} // namespace sowilo::dsl::volume
