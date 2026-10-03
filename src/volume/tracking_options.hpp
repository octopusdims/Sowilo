#pragma once
#include "core/runes.hpp"
#include "core/render_settings.hpp"
#include <stdexcept>

namespace sowilo::gpu::volume {
struct RayOpticalDepth;
enum class ResidualControl { Paper, Minimum, Average };
struct TrackingStatistics {
    runes::Var<std::uint32_t> extinction_queries = 0u;
    runes::Var<std::uint32_t> intervals = 0u;
    runes::Var<std::uint32_t> emission_queries = 0u;
    // Distance candidates: collision continuation plus any forced-null MIS tail.
    // Independent connection-transmittance events are excluded.
    runes::Var<std::uint32_t> direct_attempts = 0u, direct_tracking_events = 0u, direct_connections = 0u;
};
struct UrmWorkspace {
    runes::BufferReadWrite<runes::float3> &samples;
    runes::BufferReadWrite<runes::float3> &means;
    runes::BufferReadWrite<std::uint32_t> &required;
    runes::UInt pixel = 0u;
    runes::UInt capacity = 0u;
};
// Resolve resource requirements once when recording a kernel. An unbiased
// marching method can only be constructed with its scratch workspace.
class TransmittanceMethod {
    TransmittanceKind kind_;
    UrmWorkspace *workspace_{};

  public:
    TransmittanceMethod(TransmittanceKind kind = TransmittanceKind::ResidualRatio) : kind_(kind) {
        if (kind == TransmittanceKind::UnbiasedRayMarching)
            throw std::invalid_argument("URM requires a workspace; construct TransmittanceMethod from UrmWorkspace");
    }
    TransmittanceMethod(UrmWorkspace &workspace)
        : kind_(TransmittanceKind::UnbiasedRayMarching), workspace_(&workspace) {}
    TransmittanceKind kind() const { return kind_; }
    UrmWorkspace &workspace() const { return *workspace_; } // UnbiasedRayMarching only.
};
struct TransmittanceOptions {
    ResidualControl control = ResidualControl::Paper;
    bool roulette = true;
    TrackingStatistics *statistics = nullptr;
    unsigned ray_marching_steps = 16;
    SeriesOrderDistribution series_order = SeriesOrderDistribution::Poisson;
    const RayOpticalDepth *optical_depth = nullptr;
};
} // namespace sowilo::gpu::volume
