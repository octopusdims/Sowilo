#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::gpu {

enum class PdfMeasure : std::uint32_t { None, SolidAngle, Area, Discrete };

// A density must retain its measure through sampling and MIS. Read value only
// after checking the relevant measure, or for the final f*cos/pdf throughput.
struct Pdf {
    Float value;
    UInt measure;
};

inline Pdf measured_pdf(F value, PdfMeasure measure) {
    Float density = 0.f;
    UInt unit = static_cast<std::uint32_t>(PdfMeasure::None);
    if_((value > 0.f) & isfinite(value), [&] {
        density = value;
        unit = static_cast<std::uint32_t>(measure);
    });
    return {density, unit};
}
inline Pdf solid_angle_pdf(F value) { return measured_pdf(value, PdfMeasure::SolidAngle); }
inline Pdf area_pdf(F value) { return measured_pdf(value, PdfMeasure::Area); }
inline Pdf discrete_pdf(F value) { return measured_pdf(value, PdfMeasure::Discrete); }
inline Bool has_measure(const Pdf &pdf, PdfMeasure measure) {
    return (pdf.measure == static_cast<std::uint32_t>(measure)) & (pdf.value > 0.f) & isfinite(pdf.value);
}

inline Pdf area_to_solid_angle(const Pdf &area, F distance_squared, F abs_light_cosine) {
    Float value = 0.f;
    if_(has_measure(area, PdfMeasure::Area) & (distance_squared > 0.f) & (abs_light_cosine > 0.f),
        [&] { value = area.value * distance_squared / abs_light_cosine; });
    return solid_angle_pdf(value);
}

// Incompatible measures do not compete. In particular a discrete event never
// competes with a continuous directional proposal. Scaling avoids pdf^2 overflow.
inline Float power_heuristic(const Pdf &sampled, const Pdf &other) {
    Float weight = 0.f;
    if_((sampled.measure != static_cast<std::uint32_t>(PdfMeasure::None)) & (sampled.value > 0.f) &
            isfinite(sampled.value),
        [&] {
            weight = 1.f;
            if_((other.measure == sampled.measure) & (other.value > 0.f) & isfinite(other.value), [&] {
                auto scale = maximum(sampled.value, other.value);
                auto a = sampled.value / scale;
                auto b = other.value / scale;
                weight = a * a / (a * a + b * b);
            });
        });
    return weight;
}

} // namespace sowilo::gpu
