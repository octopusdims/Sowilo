#pragma once
#include "scene/query/traversal_cursor.hpp"

namespace sowilo::dsl::volume {
class MediumTraversal {
    MediumRayQuery query_;
    MediumTraversalCursor cursor_;
  public:
    MediumTraversal(const VolumeResources &volumes, V3 origin, V3 direction, F limit, U medium = UInt{0u},
                    bool emission = false, QueryStatistics *statistics = nullptr, QueryRole role = QueryRole::Transport)
        : query_(volumes, origin, direction, limit, medium, emission), cursor_(query_, statistics, true, role) {}
    const MediumRayQuery &query() const { return query_; }
    MediumTraversalCursor &cursor() { return cursor_; }
};
} // namespace sowilo::dsl::volume
