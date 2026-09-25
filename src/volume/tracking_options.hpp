#pragma once
#include "core/runes.hpp"
#include "core/render_settings.hpp"

namespace sowilo::gpu::volume {
struct RayOpticalDepth;
enum class ResidualControl { Paper, Minimum, Average };
struct TrackingStatistics {
    runes::UInt extinction_queries = 0u;
    runes::UInt intervals = 0u;
    runes::UInt emission_queries = 0u;
};
struct UrmWorkspace {
    runes::BufferReadWrite<runes::float3> *samples{};
    runes::BufferReadWrite<runes::float3> *means{};
    runes::BufferReadWrite<std::uint32_t> *required{};
    runes::UInt pixel=0u;
    runes::UInt capacity=0u;
};
struct TransmittanceOptions {
    ResidualControl control = ResidualControl::Paper;
    bool roulette = true;
    TrackingStatistics *statistics = nullptr;
    unsigned ray_marching_steps = 16;
    SeriesOrderDistribution series_order = SeriesOrderDistribution::Poisson;
    UrmWorkspace *urm_workspace = nullptr;
    const RayOpticalDepth *optical_depth = nullptr;
};
} // namespace sowilo::gpu::volume
