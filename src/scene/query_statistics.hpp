#pragma once
#include "core/runes.hpp"
#include <cstdint>

namespace sowilo {
struct QueryCounters {
    std::uint64_t coefficient_queries{};
    std::uint64_t emission_queries{};
    std::uint64_t intervals{};
};
} // namespace sowilo

namespace sowilo::dsl::volume {
// Scene query counts. Extinction, interval, and emission reads stay distinct.
struct QueryStatistics {
    runes::Var<std::uint32_t> extinction_queries = 0u;
    runes::Var<std::uint32_t> intervals = 0u;
    runes::Var<std::uint32_t> emission_queries = 0u;
};
} // namespace sowilo::dsl::volume
