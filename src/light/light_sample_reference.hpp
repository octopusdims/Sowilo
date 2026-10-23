#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::dsl {
// Receiver adapters borrow existing variables/values. Construction performs no
// DSL loads, arithmetic, private allocations or random draws.
template <class Position, class Normal, class Error> struct LightSampleReference {
    Position position;
    Normal ng;
    Error position_error;
};
template <class SurfaceValue> auto surface_light_reference(const SurfaceValue &surface) {
    return LightSampleReference<const decltype(surface.position) &, const decltype(surface.ng) &,
                                const decltype(surface.position_error) &>{surface.position, surface.ng,
                                                                          surface.position_error};
}
// A borrowed view must not retain fields of a temporary surface snapshot.
template <class SurfaceValue> auto surface_light_reference(const SurfaceValue &&) = delete;
inline auto volume_light_reference(const Float3 &position) {
    return LightSampleReference<const Float3 &, runes::float3, runes::float3>{position, {}, {}};
}
// A receiver view must not outlive its position snapshot.
auto volume_light_reference(Float3 &&) = delete;

// Borrows an existing light sample. It does not construct DSL values and it
// does not load them; the caller decides when a field is read.
template <class Wi, class Pdf, class Valid> struct BorrowedLightSample {
    Wi wi;
    Pdf pdf;
    Valid valid;
    BorrowedLightSample(Wi wi, Pdf pdf, Valid valid) : wi(wi), pdf(pdf), valid(valid) {}
};

template <class Sample> auto borrow_light_sample(Sample &sample) {
    return BorrowedLightSample<decltype((sample.wi)), decltype((sample.pdf)), decltype((sample.valid))>{
        sample.wi, sample.pdf, sample.valid};
}
} // namespace sowilo::dsl
