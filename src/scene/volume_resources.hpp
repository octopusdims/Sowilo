#pragma once
#include "scene/volumes_runtime.hpp"
#include "scene/placed_volume.hpp"
#include "scene/render_settings.hpp"
#include <runes/runtime.hpp>
#include <cstddef>
#include <memory>
#include <span>

namespace sowilo {
class StartupMetrics;

// Production resource handle: only the runtime table representation is admitted.
struct VolumeResources {
    std::shared_ptr<const RuntimeVolumes> runtime;
    [[nodiscard]] bool emissive() const { return runtime && runtime->emissive; }
    [[nodiscard]] bool scattering() const { return runtime && runtime->scattering; }
    [[nodiscard]] bool spectral_spatial() const { return runtime && runtime->tables.recording.spectral_spatial; }
    [[nodiscard]] std::size_t region_count() const { return runtime ? runtime->region_count : 0; }
    [[nodiscard]] std::size_t emitter_count() const { return runtime ? runtime->emitter_count : 0; }
    [[nodiscard]] bool empty() const { return region_count() == 0; }
    [[nodiscard]] bool has_emitters() const { return emitter_count() != 0; }
};
// Runtime tables and aggregates capture a fixed resource count.
[[nodiscard]] VolumeResources upload_compact_volumes(const runes::Device &, std::span<const Medium>,
                                                     std::span<const Volume>, StartupMetrics * = nullptr,
                                                     ColorMode = ColorMode::Rgb);

} // namespace sowilo
