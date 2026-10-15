#pragma once
#include "scene/query/medium_ray_query.hpp"
#include "light/emitter_sampling_runtime.hpp"

namespace sowilo::gpu::volume {
inline Pdf emission_direction_pdf(const GpuVolumes &volumes, V3 reference, V3 wi, Var<std::uint32_t> &invalid) {
    const auto &runtime = require_runtime_volumes(volumes);
    return runtime_emission_direction_pdf(runtime.tables, runtime.emitter_aggregate, reference, wi, invalid);
}
inline EmissionDirectionSample sample_emission_direction(const GpuVolumes &volumes, V3 reference,
                                                         Var<std::uint32_t> &state, Var<std::uint32_t> &invalid) {
    const auto &runtime = require_runtime_volumes(volumes);
    return runtime_sample_emission_direction(runtime.tables, runtime.emitter_aggregate, reference, state, invalid);
}
} // namespace sowilo::gpu::volume
