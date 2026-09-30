#pragma once
#include <cstdint>
#include <optional>

namespace sowilo {
struct VolumeStatistics {
    std::uint64_t coefficient_queries{}, emission_queries{}, intervals{};
    std::uint64_t direct_attempts{}, direct_tracking_events{}, direct_connections{};
};
struct BatchStatistics {
    std::uint32_t first_sample{}, sample_count{}, completed_spp{};
    double cpu_ms{};
    // Sampling attempts and result publication, including URM scratch readback.
    std::optional<double> gpu_ms;
    // Backend enqueue-to-completion time, excluding UI polling and validation.
    double elapsed_ms{};
};
} // namespace sowilo
