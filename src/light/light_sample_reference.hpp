#pragma once

namespace sowilo::gpu {
// Borrows an existing light sample. It does not construct DSL values and it
// does not load them; the caller decides when a field is read.
template <class Wi, class Pdf, class Valid>
struct LightSampleReference {
    Wi wi;
    Pdf pdf;
    Valid valid;
    LightSampleReference(Wi wi, Pdf pdf, Valid valid) : wi(wi), pdf(pdf), valid(valid) {}
};

template <class Sample>
auto borrow_light_sample(Sample &sample) {
    return LightSampleReference<decltype((sample.wi)), decltype((sample.pdf)), decltype((sample.valid))>{
        sample.wi, sample.pdf, sample.valid};
}
} // namespace sowilo::gpu
