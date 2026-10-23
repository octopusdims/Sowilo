#pragma once

#include "core/dsl_math.hpp"
#include "core/pdf_types.hpp"

namespace sowilo::dsl {

using ::sowilo::PdfMeasure;

// A density must retain its measure through sampling and MIS. Read value only
// after checking the relevant measure, or for the final f*cos/pdf throughput.
using Pdf = Value<sowilo::Pdf>;
using PdfState = Var<sowilo::Pdf>;

inline Pdf measured_pdf(F value, PdfMeasure measure) {
    Var<sowilo::Pdf> result;
    if_((value > 0.f) & isfinite(value), [&] { result.store(Pdf{value, static_cast<std::uint32_t>(measure)}); });
    return result.load();
}
inline Pdf solid_angle_pdf(F value) { return measured_pdf(value, PdfMeasure::SolidAngle); }
inline Pdf area_pdf(F value) { return measured_pdf(value, PdfMeasure::Area); }
inline Pdf discrete_pdf(F value) { return measured_pdf(value, PdfMeasure::Discrete); }
inline Bool has_measure(const Pdf &pdf, PdfMeasure measure) {
    return (pdf.measure == static_cast<std::uint32_t>(measure)) & (pdf.value > 0.f) & isfinite(pdf.value);
}

inline Pdf area_to_solid_angle(const Pdf &area, F distance_squared, F abs_light_cosine) {
    Var<float> value = 0.f;
    if_(has_measure(area, PdfMeasure::Area) & (distance_squared > 0.f) & (abs_light_cosine > 0.f),
        [&] { value.store(area.value * distance_squared / abs_light_cosine); });
    return solid_angle_pdf(value.load());
}

// Incompatible measures do not compete. In particular a discrete event never
// competes with a continuous directional proposal. Scaling avoids pdf^2 overflow.
inline Float power_heuristic(const Pdf &sampled, const Pdf &other) {
    Var<float> weight = 0.f;
    if_((sampled.measure != static_cast<std::uint32_t>(PdfMeasure::None)) & (sampled.value > 0.f) &
            isfinite(sampled.value),
        [&] {
            weight.store(1.f);
            if_((other.measure == sampled.measure) & (other.value > 0.f) & isfinite(other.value), [&] {
                auto scale = maximum(sampled.value, other.value);
                auto a = sampled.value / scale;
                auto b = other.value / scale;
                weight.store(a * a / (a * a + b * b));
            });
        });
    return weight.load();
}

} // namespace sowilo::dsl
