#pragma once
#include "core/shader.hpp"
#include "transport/delta_tracking.hpp"
#include "transport/statistics.hpp"

namespace sowilo::dsl::volume {
enum class MediumEvent : unsigned { Escape, Scatter, Terminated };
struct MediumContinuation {
    Var<std::uint32_t> event = static_cast<unsigned>(MediumEvent::Escape);
    Collision collision;
    // Weighted scattering/escape contribution, not transmittance or a distance PDF.
    Var<runes::float3> throughput = runes::float3{};
};
struct MediumSegmentResult {
    MediumContinuation continuation;
    // Incident-throughput weighted; the caller owns angular emission MIS.
    Var<runes::float3> source_radiance = runes::float3{};
};
inline MediumContinuation medium_continuation(const Collision &collision, Float3 beta) {
    MediumContinuation result;
    result.collision = collision;
    result.throughput = beta;
    $if (collision.scattered) {
        result.event = static_cast<unsigned>(MediumEvent::Scatter);
    } $else {
        $if (absolute_max_component(beta) == 0.f) {
            result.event = static_cast<unsigned>(MediumEvent::Terminated);
        };
    };
    return result;
}
inline MediumSegmentResult
sample_collision_segment(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit, Float3 incident,
                         UInt seed, Var<std::uint32_t> &invalid, UInt medium, QueryStatistics *queries = nullptr,
                         TrackingEventStatistics *events = nullptr, bool stratified_first = false,
                         const SpectralContext *spectral = nullptr) {
    MediumSegmentResult result;
    Var beta = incident;
    const auto collision = sample(volumes, origin, direction, limit, beta, seed, invalid, medium,
                                  &result.source_radiance, queries, events, stratified_first, spectral);
    result.continuation = medium_continuation(collision, beta);
    return result;
}
} // namespace sowilo::dsl::volume
