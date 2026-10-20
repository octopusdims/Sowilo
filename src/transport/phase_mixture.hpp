#pragma once
#include "scene/query/medium_ray_query.hpp"
#include "transport/prepared_scattering_event.hpp"

namespace sowilo::dsl::volume {
// Production uses runtime tables exclusively. The descriptor implementation
// is retained in tests/reference/volume_phase.hpp as an independent oracle.
class PhaseMixture : public PreparedScatteringEvent {
  public:
    PhaseMixture(const VolumeResources &volumes, const RayPoint &point, U medium = UInt{0u}, bool moment = false)
        : PreparedScatteringEvent(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate,
                                  point, medium, nullptr, moment) {}
    PhaseMixture(const VolumeResources &volumes, V3 position, U medium = UInt{0u}, bool moment = false)
        : PreparedScatteringEvent(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate,
                                  position, medium, nullptr, moment) {}
};
} // namespace sowilo::dsl::volume
