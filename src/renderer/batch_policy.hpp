#pragma once
#include "renderer/batch_statistics.hpp"
#include <optional>
#include <cstdint>
namespace sowilo {
class AutoBatchPolicy {
    std::optional<double> sample_ms_;
    std::uint32_t previous_{1};
    double budget_ms_;

  public:
    static constexpr std::uint32_t max_samples = 64;
    static constexpr double smoothing = .25;
    explicit AutoBatchPolicy(double budget_ms);
    void observe(const BatchStatistics &);
    [[nodiscard]] std::uint32_t next(std::uint32_t remaining) const;
};
} // namespace sowilo
