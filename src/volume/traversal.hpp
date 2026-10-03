#pragma once
#include "volume/medium_ray_query.hpp"
#include "volume/runtime_traversal.hpp"

namespace sowilo::gpu::volume {
using MediumTraversalCursor = RuntimeTraversalCursor;

// One immutable physical ray and one privately owned traversal state.
class Walker {
    MediumRayQuery query_;
    MediumTraversalCursor cursor_;
  public:
    Walker(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, U medium = UInt{0u},
           bool emission = false, TrackingStatistics *statistics = nullptr, bool control = true,
           QueryRole role = QueryRole::Transport)
        : query_(volumes, origin, direction, limit, medium, emission), cursor_(query_, statistics, control, role) {}
    Walker(const Walker &) = delete;
    Walker &operator=(const Walker &) = delete;
    Walker(Walker &&) = delete;
    Walker &operator=(Walker &&) = delete;
    const MediumRayQuery &query() const { return query_; }
    RuntimeRayQueryState &state() { return cursor_.state(); }
    const RuntimeRayQueryState &state() const { return cursor_.state(); }
    void reset() { cursor_.reset(); }
    Interval interval(F t, F limit, bool control = true) { return cursor_.interval(t, limit, control); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
    Float3 scattering(F t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(F t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(F t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::gpu::volume
