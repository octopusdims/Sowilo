#pragma once
#include "volume/gpu_volumes.hpp"
#include "volume/runtime_medium_query.hpp"
#include <stdexcept>

namespace sowilo::gpu::volume {
// The production renderer has one resource representation. Descriptor-based
// GPU implementations live in tests/reference and cannot be selected here.
inline const RuntimeVolumes &require_runtime_volumes(const GpuVolumes &volumes) {
    if (!volumes.runtime)
        throw std::invalid_argument("production volume queries require compact runtime tables");
    return *volumes.runtime;
}
class MediumRayQuery : public RuntimeMediumRayQuery {
  public:
    MediumRayQuery(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                   U medium = UInt{0u}, bool emission = false)
        : RuntimeMediumRayQuery(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate,
                                origin, direction, limit, medium, emission, volumes.trilinear) {}
};
} // namespace sowilo::gpu::volume
