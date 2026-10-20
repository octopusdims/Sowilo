#pragma once
#include "transport/delta_tracking.hpp"
#include "transport/statistics.hpp"

namespace sowilo::dsl::volume {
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
struct MediumSegmentResult {
    MediumContinuation continuation;
    // Incident-throughput weighted; the caller owns angular emission MIS.
    Var<runes::float3> source_radiance = runes::float3{};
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
inline MediumSegmentResult sample_collision_segment(const VolumeResources &volumes, V3 origin, V3 direction, F limit,
                                                    V3 incident, UInt seed, Var<std::uint32_t> &invalid, UInt medium,
                                                    QueryStatistics *queries = nullptr,
                                                    TrackingEventStatistics *events = nullptr,
                                                    bool stratified_first = false) {
    MediumSegmentResult result;
    Var<runes::float3> beta = incident;
    const auto collision = sample(volumes, origin, direction, limit, beta, seed, invalid, medium,
                                  &result.source_radiance, queries, events, stratified_first);
    result.continuation.store(medium_continuation(collision, beta.load()));
    return result;
}
} // namespace sowilo::dsl::volume
