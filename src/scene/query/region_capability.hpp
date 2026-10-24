#pragma once
#include "scene/region_record.hpp"
#include "scene/volume_tables.hpp"
#include <utility>

namespace sowilo::dsl::volume {
// Physical predicates stay in the DSL. Immutable region records allow the
// compiler to remove impossible cases without renderer-side summaries.
template <class Visitor>
inline void runtime_if_region_capability(const TableRegion &region, unsigned mask, Visitor &&visitor) {
    if_(region.has(mask), std::forward<Visitor>(visitor));
}
template <class Visitor, class Fallback>
inline void runtime_region_capability_branch(const TableRegion &region, unsigned mask, Visitor &&visitor,
                                             Fallback &&fallback) {
    if_else(region.has(mask), std::forward<Visitor>(visitor), std::forward<Fallback>(fallback));
}
} // namespace sowilo::dsl::volume
