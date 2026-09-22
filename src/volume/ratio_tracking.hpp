#pragma once
#include "volume/residual_ratio_tracking.hpp"

namespace sowilo::gpu::volume {
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                           UInt medium = UInt{0u}) {
    return residual_ratio_transmittance(volumes,origin,direction,limit,seed,invalid,medium);
}
} // namespace sowilo::gpu::volume
