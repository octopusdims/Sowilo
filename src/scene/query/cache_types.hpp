#pragma once

#include <runes/struct.hpp>

namespace sowilo {
// One active region's ray frame. Stable region-ID insertion order determines
// overlapping sums; the cache's owner controls invalidation and overflow.
struct CachedMediumRay {
    std::uint32_t region{};
    runes::float3 origin{};
    runes::float3 direction{};
    float enter{};
    float exit{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::CachedMediumRay, region, origin, direction, enter, exit);
