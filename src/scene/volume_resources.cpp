#include "scene/volume_resources.hpp"

namespace sowilo {
VolumeResources upload_compact_volumes(const runes::Device &device, std::span<const Medium> media,
                                       std::span<const Volume> regions, StartupMetrics *metrics,
                                       VolumeControlSettings settings) {
    VolumeResources result;
    result.runtime =
        std::make_shared<RuntimeVolumes>(upload_runtime_volumes(device, media, regions, settings, metrics));
    return result;
}
} // namespace sowilo
