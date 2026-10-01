#pragma once
#include "volume/gpu_volumes.hpp"
#include <cstddef>
#include <stdexcept>

#ifndef SOWILO_TEST_COMPACT_VOLUMES
#define SOWILO_TEST_COMPACT_VOLUMES 0
#endif

namespace sowilo {
// Compile the same transport contracts against either upload implementation.
// Descriptor-only fixtures deliberately call upload_volumes directly instead.
[[nodiscard]] inline GpuVolumes test_upload_volumes(const runes::Device &device,
                                                    std::span<const Medium> media,
                                                    std::span<const Volume> regions,
                                                    StartupMetrics *metrics = nullptr,
                                                    VolumeControlSettings control = {}) {
#if SOWILO_TEST_COMPACT_VOLUMES
    auto result = upload_compact_volumes(device, media, regions, metrics, control);
    // Use a runtime check so Release tests cannot silently accept a legacy
    // upload when assertions are disabled.
    if (!result.runtime || !result.regions.empty() || !result.emitters.empty())
        throw std::runtime_error("compact volume test requires runtime tables and empty legacy descriptors");
    return result;
#else
    return upload_volumes(device, media, regions, metrics, control);
#endif
}

[[nodiscard]] inline std::size_t test_volume_region_count(const GpuVolumes &volumes) {
    // Renderer preparation uses compact resources even when this target keeps
    // the legacy upload implementation for direct unit-test fixtures.
    return volumes.region_count();
}

[[nodiscard]] inline std::size_t test_volume_emitter_count(const GpuVolumes &volumes) {
    return volumes.emitter_count();
}
} // namespace sowilo
