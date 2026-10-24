#pragma once
#include "film/filter.hpp"
#include "core/runes.hpp"
#include <numbers>

namespace sowilo {
struct FilterDistribution {
    FilterSettings settings;
    // Unit interval CDF on the positive half of an even kernel.
    runes::ImmutableBuffer<float> cdf;
    float integral{1.f};
    static constexpr unsigned bins = 1024;
};
inline FilterDistribution prepare_filter(const runes::Device &device, const FilterSettings &settings) {
    validate_filter(settings);
    FilterDistribution result{settings};
    if (settings.kind == FilterKind::Box || settings.kind == FilterKind::Tent) return result;
    const double r = settings.radius;
    const double integral = filter_integral(settings);
    result.integral = static_cast<float>(integral);
    std::vector<float> cdf(FilterDistribution::bins + 1);
    double sum = 0;
    for (unsigned i = 0; i < FilterDistribution::bins; ++i) {
        // A small uniform mixture maintains support around negative-lobe zeros.
        sum += std::abs(filter_value(settings, (i + .5) * r / FilterDistribution::bins)) + integral / r * 1e-4;
        cdf[i + 1] = static_cast<float>(sum);
    }
    for (auto &value : cdf) value = static_cast<float>(value / sum);
    cdf.back() = 1.f;
    result.cdf = check_runes(device.create_immutable_buffer<float>(cdf));
    return result;
}
} // namespace sowilo
