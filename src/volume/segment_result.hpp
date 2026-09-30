#pragma once
#include "volume/delta_tracking.hpp"

namespace sowilo::gpu::volume {
enum class MediumEvent : unsigned { Escape, Scatter, Terminated };
struct MediumContinuation {
    UInt event = static_cast<unsigned>(MediumEvent::Escape);
    Collision collision;
    Float3 throughput = runes::float3{};
};
struct DirectDistanceSample {
    Bool valid = false;
    Float distance = 0.f;
    // Includes incident throughput, scattering, and distance MIS, but no light
    // selection, angular MIS, or shadow transmittance factor.
    Float3 scattering_weight = runes::float3{};
};
struct MediumSegmentResult {
    MediumContinuation continuation;
    // Incident-throughput weighted; the caller owns angular emission MIS.
    Float3 source_radiance = runes::float3{};
    DirectDistanceSample direct_sample;
};
inline MediumContinuation medium_continuation(const Collision &collision, V3 beta) {
    MediumContinuation result;
    result.collision = collision;
    result.throughput = beta;
    if_else(
        collision.scattered, [&] { result.event = static_cast<unsigned>(MediumEvent::Scatter); },
        [&] {
            if_(absolute_max_component(beta) == 0.f,
                [&] { result.event = static_cast<unsigned>(MediumEvent::Terminated); });
        });
    return result;
}
inline MediumSegmentResult sample_collision_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                    V3 incident, UInt seed, UInt &invalid, UInt medium,
                                                    TrackingStatistics *statistics = nullptr) {
    MediumSegmentResult result;
    Float3 beta = incident;
    const auto collision =
        sample(volumes, origin, direction, limit, beta, seed, invalid, medium, &result.source_radiance, statistics);
    result.continuation = medium_continuation(collision, beta);
    return result;
}
} // namespace sowilo::gpu::volume
