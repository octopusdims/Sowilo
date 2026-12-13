#pragma once
#include <cstdint>
#include <cstddef>
#include <optional>

namespace sowilo {
struct BatchStatistics {
    std::uint32_t first_sample{}, sample_count{}, completed_spp{};
    double cpu_ms{};
    // Sampling submission and result publication.
    std::optional<double> gpu_ms;
    // Backend enqueue-to-completion time, excluding UI polling and validation.
    double elapsed_ms{};
    // Host wall time in Device::submit, excluding encoding and publication.
    double submit_cpu_ms{};
    std::size_t dispatch_count{}, dependency_count{};
};
} // namespace sowilo
