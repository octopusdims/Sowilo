#pragma once
#include "scene/region_record.hpp"
#include "scene/gpu_volume_tables.hpp"
#include <utility>

namespace sowilo::dsl::volume {
// These wrappers remove only flags absent from every uploaded region.
// Conservative manual summaries record the original runtime branch.
template <class Visitor>
inline void runtime_if_region_capability(const TableRegion &region, unsigned mask, Visitor &&visitor) {
    if (region.tables.recording.may_have_region(mask)) if_(region.has(mask), std::forward<Visitor>(visitor));
}
template <class Visitor, class Fallback>
inline void runtime_region_capability_branch(const TableRegion &region, unsigned mask, Visitor &&visitor,
                                             Fallback &&fallback) {
    if (region.tables.recording.may_have_region(mask))
        if_else(region.has(mask), std::forward<Visitor>(visitor), std::forward<Fallback>(fallback));
    else
        fallback();
}
} // namespace sowilo::dsl::volume
