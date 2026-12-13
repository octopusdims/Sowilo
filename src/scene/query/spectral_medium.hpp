#pragma once
#include "core/spectral_sampling.hpp"
#include "medium/material_runtime.hpp"
#include "scene/volume_tables.hpp"
#include "core/shader.hpp"
#include <cmath>
#include <functional>
#include <numbers>
#include <optional>

namespace sowilo::dsl::volume {

struct SpectralMediumSample {
    Float extinction, scattering, absorption, emission;
};

struct SpectralExtinctionBounds {
    Float lower, upper, mean;
};

inline Float positive_log2(Float value, UInt bits) {
    Var result = 0.f;
    // Decode positive subnormals without relying on hardware FP32 denormal support.
    $if (bits < 0x00800000u) {
        result = log2(cast<float>(bits)) - 149.f;
    } $else {
        result = log2(value);
    };
    return result;
}

inline Float spectral_thermal_source(const TableRegion &region, const SpectralContext &spectral, Float absorption,
                                     const auto &temperature) {
    const auto scale = region.medium.emission_scale;
    const auto absorption_bits = bitcast<std::uint32_t>(absorption) & 0x7fffffffu;
    const auto scale_bits = bitcast<std::uint32_t>(scale) & 0x7fffffffu;

    Var source = 0.f;
    $if (all(region.has(volume_table::Thermal), absorption_bits != 0u, scale_bits != 0u)) {
        const auto kelvin = minimum(temperature(), float(maximum_blackbody_temperature));
        $if (kelvin > float(minimum_blackbody_temperature)) {
            // Keep the Wien tail and products representable until the final exp2.
            // CIE Y normalization cancels the spectral film integration divisor.
            static const float normalization =
                static_cast<float>(std::log2(std::expm1(blackbody_peak_exponent) * spectral_cie_y_integral));
            const auto x = (float(blackbody_radiation_nm_k) / spectral.wavelength.nm) / kelvin;
            const auto log_planck = 5.f * log2(x / float(blackbody_peak_exponent)) - std::numbers::log2e_v<float> * x -
                                    log2(1.f - exp(-x)) + normalization;
            source = exp2(log_planck + positive_log2(absorption, absorption_bits) + positive_log2(scale, scale_bits));
        };
    };
    return source;
}

class SpatialSpectralLookup {
    using Curves = Value<VolumeSpectralCoefficients>;
    const VolumeTables &tables_;
    const SpectralContext &spectral_;
    std::optional<Curves> curves_;

    Float sample(UInt2 range) const {
        return evaluate_spectral_curve(tables_.spectral_curves, range.x, range.y, spectral_.wavelength);
    }

  public:
    SpatialSpectralLookup(const VolumeTables &tables, const TableRegion &region, const SpectralContext &spectral)
        : tables_(tables), spectral_(spectral) {
        if (!tables.spectral_coefficients.empty()) curves_.emplace(tables.spectral_coefficients->read(region.id));
    }

    // Select the fallback at recording time for scenes without curves, and per region otherwise.
    Float value(auto member, const auto &fallback) const {
        if (!curves_) return fallback();
        const auto range = std::invoke(member, *curves_);
        Var result = 0.f;
        $if (range.y != 0u) {
            result = sample(range);
        } $else {
            result = fallback();
        };
        return result;
    }

    Float optical(Float3 rgb) const { return coefficient(spectral_.resources, rgb, spectral_.wavelength); }
    Float material_coefficient(auto member, UInt field, const Float3 *local) const {
        return value(member, [&] {
            if (local && tables_.recording.max_field_nodes != 0u)
                return optical(runtime_material_field_value(tables_, field, *local));
            return optical(table_field(tables_, field).lower);
        });
    }
    Float extinction(UInt field, const Float3 *local) const {
        return material_coefficient(&Curves::extinction, field, local);
    }
    Float albedo(UInt field, const Float3 *local) const { return material_coefficient(&Curves::albedo, field, local); }
    Float legacy_a(const TableRegion &region) const {
        return value(&Curves::sigma_a, [&] { return optical(region.medium.sigma_a); });
    }
    Float legacy_s(const TableRegion &region) const {
        return value(&Curves::sigma_s, [&] { return optical(region.medium.sigma_s); });
    }
    Float ordinary_emission(const TableRegion &region) const {
        return value(&Curves::emission, [&] {
            return reconstruct_illuminant(spectral_.resources, region.medium.emission, spectral_.wavelength);
        });
    }
    Float thermal_emission(const TableRegion &region, Float3 local, Float absorption) const {
        return spectral_thermal_source(region, spectral_, absorption,
                                       [&] { return runtime_temperature_kelvin(region, local, true); });
    }

    // Native spectra are constant per unit density. Interpolate the verified
    // field bounds through the optical anchors only for the RGB fallback.
    SpectralExtinctionBounds bounds(const TableRegion &region) const {
        Var lower = 0.f, upper = 0.f, mean = 0.f;
        const auto use_material_bounds = [&] {
            const auto material = region.material();
            lower = optical(material.extinction_lower);
            upper = optical(material.extinction_upper);
            mean = optical(material.extinction_mean);
        };
        $if (region.has(volume_table::Material)) {
            if (curves_) {
                $if (curves_->extinction.y != 0u) {
                    lower = upper = mean = sample(curves_->extinction);
                } $else {
                    use_material_bounds();
                };
            } else {
                use_material_bounds();
            }
        } $else {
            lower = upper = mean = legacy_a(region) + legacy_s(region);
        };
        return {lower, upper, mean};
    }
};

inline SpectralExtinctionBounds spectral_extinction_bounds(const SpatialSpectralLookup &lookup,
                                                           const TableRegion &region) {
    return lookup.bounds(region);
}

// A homogeneous region needs neither a coordinate nor a density multiplier.
struct MediumPoint {
    Float3 local;
    Float density;
};

inline SpectralMediumSample sample_coefficients(const VolumeTables &tables, const TableRegion &region,
                                                const SpectralContext &spectral, const MediumPoint *point,
                                                bool transport, bool include_emission) {
    const SpatialSpectralLookup lookup(tables, region, spectral);
    const auto local = point ? &point->local : nullptr;
    const auto at_density = [point](Float coefficient) { return point ? coefficient * point->density : coefficient; };
    const bool thermal = point && include_emission && tables.recording.spectral_thermal;

    Var extinction = 0.f, scattering = 0.f, absorption = 0.f, emission = 0.f;
    $if (region.has(volume_table::Material)) {
        const auto material = region.material();
        extinction = at_density(lookup.extinction(material.extinction, local));
        if (transport || thermal) {
            const auto albedo = lookup.albedo(material.albedo, local);
            if (transport) scattering = extinction * albedo;
            absorption = extinction * (1.f - albedo);
        }
    } $else {
        const auto a = lookup.legacy_a(region);
        const auto s = lookup.legacy_s(region);
        extinction = at_density(a + s);
        if (transport) scattering = at_density(s);
        if (transport || thermal) absorption = at_density(a);
    };

    if (include_emission) {
        $if (region.has(volume_table::Emissive)) {
            emission = at_density(lookup.ordinary_emission(region));
            if (thermal) emission += lookup.thermal_emission(region, point->local, absorption);
        };
    }
    return {extinction, scattering, absorption, emission};
}

inline SpectralMediumSample spectral_medium_sample(const VolumeTables &tables, const TableRegion &region,
                                                   const SpectralContext &spectral, bool transport,
                                                   bool include_emission = false) {
    return sample_coefficients(tables, region, spectral, nullptr, transport, include_emission);
}

inline SpectralMediumSample spatial_spectral_medium_sample(const VolumeTables &tables, const TableRegion &region,
                                                           const SpectralContext &spectral, Float3 local, Float density,
                                                           bool transport, bool include_emission = false) {
    const MediumPoint point{local, density};
    return sample_coefficients(tables, region, spectral, &point, transport, include_emission);
}

} // namespace sowilo::dsl::volume
