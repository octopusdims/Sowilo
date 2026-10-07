#pragma once
#include "volume/runtime_volumes.hpp"
#include "volume/medium.hpp"
#include "core/render_settings.hpp"
#include <runes/runtime.hpp>
#include <cstddef>
#include <memory>
#include <span>

namespace sowilo {
class StartupMetrics;

// Production resource handle: only the runtime table representation is admitted.
struct GpuVolumes {
    std::shared_ptr<const RuntimeVolumes> runtime;
    bool emissive{}, scattering{}, trilinear{};
    [[nodiscard]] std::size_t region_count() const { return runtime ? runtime->region_count : 0; }
    [[nodiscard]] std::size_t emitter_count() const { return runtime ? runtime->emitter_count : 0; }
    [[nodiscard]] bool empty() const { return region_count() == 0; }
    [[nodiscard]] bool has_emitters() const { return emitter_count() != 0; }
};
// Runtime tables and aggregates capture a fixed resource count.
[[nodiscard]] GpuVolumes upload_compact_volumes(const runes::Device &, std::span<const Medium>, std::span<const Volume>,
                                                StartupMetrics * = nullptr, VolumeControlSettings = {});

} // namespace sowilo
