#pragma once
#include "core/runes.hpp"
#include <cstdint>

namespace sowilo {
struct TrackingCounters {
    std::uint64_t direct_tracking_events{};
};
} // namespace sowilo

namespace sowilo::dsl::volume {
// Distance candidates only. Independent connection transmittance is not included.
struct TrackingEventStatistics {
    runes::Var<std::uint32_t> direct_tracking_events = 0u;
};
} // namespace sowilo::dsl::volume
