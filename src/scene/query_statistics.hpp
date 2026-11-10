#pragma once
#include "core/runes.hpp"
#include <cstdint>
#include <optional>

namespace sowilo {
struct QueryCounters {
    std::uint64_t coefficient_queries{};
    std::uint64_t emission_queries{};
    std::uint64_t intervals{};
    std::uint64_t cell_fallbacks{};
    std::uint64_t candidate_events{};
};
} // namespace sowilo

namespace sowilo::dsl::volume {
// Scene query counts. Extinction, interval, and emission reads stay distinct.
struct QueryStatistics {
    runes::Var<std::uint32_t> extinction_queries = 0u;
    runes::Var<std::uint32_t> intervals = 0u;
    runes::Var<std::uint32_t> emission_queries = 0u;
    std::optional<runes::Var<std::uint32_t>> cell_fallbacks;
    std::optional<runes::Var<std::uint32_t>> candidate_events;
};
inline void record_spatial_candidate(QueryStatistics *statistics) {
    if (statistics && statistics->candidate_events)
        statistics->candidate_events->store(statistics->candidate_events->load() + 1u);
}
} // namespace sowilo::dsl::volume
