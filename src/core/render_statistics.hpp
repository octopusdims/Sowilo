#pragma once
#include <cstdint>
#include <optional>

namespace sowilo {
struct BatchStatistics {
    std::uint32_t first_sample{}, sample_count{}, completed_spp{};
    double cpu_ms{};
    // One sampling submission, including uniform upload and finite-status readback.
    std::optional<double> gpu_ms;
    // Backend enqueue-to-completion time, excluding UI polling and validation.
    double elapsed_ms{};
};
} // namespace sowilo
