#pragma once
#include "volume/gpu_volumes.hpp"
#include <cstddef>
#include <stdexcept>

namespace sowilo {
template<class T> inline constexpr bool test_has_legacy_volume_descriptors =
    requires(T value) { value.regions; } || requires(T value) { value.emitters; };
// Production transport contracts always consume the runtime table representation.
// Descriptor-only fixtures deliberately call upload_volumes directly instead.
[[nodiscard]] inline GpuVolumes test_upload_volumes(const runes::Device &device,
                                                    std::span<const Medium> media,
                                                    std::span<const Volume> regions,
                                                    StartupMetrics *metrics = nullptr,
                                                    VolumeControlSettings control = {}) {
    auto result = upload_compact_volumes(device, media, regions, metrics, control);
    if (!result.runtime) throw std::runtime_error("volume test requires runtime tables");
    return result;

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
