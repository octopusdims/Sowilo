#pragma once
#include "volume/delta_tracking.hpp"

namespace sowilo::gpu::volume {
enum class MediumEvent : unsigned { Escape, Scatter, Terminated };
struct MediumContinuation {
    Var<std::uint32_t> event = static_cast<unsigned>(MediumEvent::Escape);
    Collision collision;
    Var<runes::float3> throughput = runes::float3{};
    void store(const MediumContinuation &other) {
        event.store(other.event.load());
        collision.store(other.collision);
        throughput.store(other.throughput.load());
    }
};
struct DirectDistanceSample {
    Var<bool> valid = false;
    Var<float> distance = 0.f;
    // Includes incident throughput, scattering, and distance MIS, but no light
    // selection, angular MIS, or shadow transmittance factor.
    Var<runes::float3> scattering_weight = runes::float3{};
};
struct MediumSegmentResult {
    MediumContinuation continuation;
    // Incident-throughput weighted; the caller owns angular emission MIS.
    Var<runes::float3> source_radiance = runes::float3{};
    DirectDistanceSample direct_sample;
};
inline MediumContinuation medium_continuation(const Collision &collision, V3 beta) {
    MediumContinuation result;
    result.collision.store(collision);
    result.throughput.store(beta);
    if_else(
        collision.scattered.load(), [&] { result.event.store(static_cast<unsigned>(MediumEvent::Scatter)); },
        [&] {
            if_(absolute_max_component(beta) == 0.f,
                [&] { result.event.store(static_cast<unsigned>(MediumEvent::Terminated)); });
        });
    return result;
}
inline MediumSegmentResult sample_collision_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                    V3 incident, UInt seed, Var<std::uint32_t> &invalid, UInt medium,
                                                    TrackingStatistics *statistics = nullptr,
                                                    bool stratified_first = false) {
    MediumSegmentResult result;
    Var<runes::float3> beta = incident;
    const auto collision = sample(volumes, origin, direction, limit, beta, seed, invalid, medium,
                                  &result.source_radiance, statistics, stratified_first);
    result.continuation.store(medium_continuation(collision, beta.load()));
    return result;
}
} // namespace sowilo::gpu::volume
