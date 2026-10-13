#pragma once
#include "core/runes.hpp"
#include "core/render_settings.hpp"
#include <stdexcept>

namespace sowilo::gpu::volume {
enum class ResidualControl { Paper, Minimum, Average };
struct TrackingStatistics {
    runes::Var<std::uint32_t> extinction_queries = 0u;
    runes::Var<std::uint32_t> intervals = 0u;
    runes::Var<std::uint32_t> emission_queries = 0u;
    // Distance candidates: collision continuation plus any forced-null MIS tail.
    // Independent connection-transmittance events are excluded.
    runes::Var<std::uint32_t> direct_tracking_events = 0u, direct_connections = 0u;
};
class TransmittanceMethod {
    TransmittanceKind kind_;

  public:
    TransmittanceMethod(TransmittanceKind kind = TransmittanceKind::ResidualRatio) : kind_(kind) {
        if (kind != TransmittanceKind::Delta && kind != TransmittanceKind::Ratio &&
            kind != TransmittanceKind::ResidualRatio)
            throw std::invalid_argument("unsupported transmittance estimator");
    }
    TransmittanceKind kind() const { return kind_; }
};
struct TransmittanceOptions {
    ResidualControl control = ResidualControl::Paper;
    bool roulette = true;
    TrackingStatistics *statistics = nullptr;
};
} // namespace sowilo::gpu::volume
