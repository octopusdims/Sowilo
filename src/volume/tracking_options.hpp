#pragma once
#include "core/runes.hpp"

namespace sowilo::gpu::volume {
enum class ResidualControl { Paper, Minimum, Average };
struct TrackingStatistics {
    runes::UInt extinction_queries = 0u;
    runes::UInt intervals = 0u;
    runes::UInt emission_queries = 0u;
};
struct TransmittanceOptions {
    ResidualControl control = ResidualControl::Paper;
    bool roulette = true;
    TrackingStatistics *statistics = nullptr;
};
} // namespace sowilo::gpu::volume
