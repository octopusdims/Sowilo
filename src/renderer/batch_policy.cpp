#include "renderer/batch_policy.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace sowilo {
AutoBatchPolicy::AutoBatchPolicy(double budget_ms) : budget_ms_(budget_ms) {
    if (!std::isfinite(budget_ms) || budget_ms <= 0.)
        throw std::invalid_argument("batch budget must be finite and positive");
}
void AutoBatchPolicy::observe(const BatchStatistics &batch) {
    previous_ = std::clamp(batch.sample_count, 1u, max_samples);
    const auto milliseconds_per_sample = batch.sample_count ? batch.elapsed_ms / batch.sample_count : 0.;
    if (!batch.sample_count || !std::isfinite(milliseconds_per_sample) || milliseconds_per_sample <= 0.) {
        sample_ms_.reset();
        return;
    }
    sample_ms_ =
        sample_ms_ ? (1. - smoothing) * *sample_ms_ + smoothing * milliseconds_per_sample : milliseconds_per_sample;
}
std::uint32_t AutoBatchPolicy::next(std::uint32_t remaining) const {
    if (!remaining) return 0;
    if (!sample_ms_) return 1;
    const auto estimate = static_cast<std::uint32_t>(
        std::clamp(std::floor(budget_ms_ / *sample_ms_), 1., static_cast<double>(max_samples)));
    return std::min({estimate, remaining, previous_ * 2u});
}
} // namespace sowilo
