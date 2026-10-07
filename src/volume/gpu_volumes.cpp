#include "volume/gpu_volumes.hpp"

namespace sowilo {
GpuVolumes upload_compact_volumes(const runes::Device &device, std::span<const Medium> media,
                                  std::span<const Volume> regions, StartupMetrics *metrics,
                                  VolumeControlSettings settings) {
    GpuVolumes result;
    result.runtime =
        std::make_shared<RuntimeVolumes>(upload_runtime_volumes(device, media, regions, settings, metrics));
    result.scattering = result.runtime->scattering;
    result.emissive = result.runtime->emissive;
    result.trilinear = result.runtime->trilinear;
    return result;
}
} // namespace sowilo
