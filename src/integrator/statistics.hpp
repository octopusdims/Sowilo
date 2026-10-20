#pragma once
#include "scene/query_statistics.hpp"
#include "transport/statistics.hpp"
#include <cstdint>

namespace sowilo {
struct ConnectionCounters {
    std::uint64_t direct_connections{};
};
// Host snapshot assembled by the integrator. JSON keeps the flat field names.
struct VolumeStatistics {
    QueryCounters queries;
    TrackingCounters tracking;
    ConnectionCounters connections;
};
} // namespace sowilo

namespace sowilo::dsl::volume {
struct ConnectionStatistics {
    runes::Var<std::uint32_t> direct_connections = 0u;
};
// Path-owned bundle. Member order matches the previous single statistics object
// so private Var construction stays in the same sequence.
struct VolumeRecords {
    QueryStatistics query;
    TrackingEventStatistics events;
    ConnectionStatistics connections;
};
} // namespace sowilo::dsl::volume
