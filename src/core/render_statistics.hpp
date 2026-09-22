#pragma once
#include <cstdint>
#include <optional>

namespace sowilo {
struct VolumeStatistics {
    std::uint64_t coefficient_queries{}, emission_queries{}, intervals{};
};
struct BatchStatistics {
    std::uint32_t first_sample{}, sample_count{}, completed_spp{};
    double cpu_ms{};
    // One sampling submission, including uniform upload; no numerical readback.
    std::optional<double> gpu_ms;
    // Backend enqueue-to-completion time, excluding UI polling and validation.
    double elapsed_ms{};
};
} // namespace sowilo
