#pragma once
#include "core/shader.hpp"
#include "medium/cell_record.hpp"
#include "medium/extinction_interval.hpp"

namespace sowilo::dsl::volume {
inline Float3 runtime_add_upper(Float3 a, Float3 b) {
    auto component = [](Float x, Float y) {
        Var result = x;
        $if (y > 0.f) {
            result = next_float_up(x + y);
        };
        return def(result);
    };
    return make_float3(component(a.x, b.x), component(a.y, b.y), component(a.z, b.z));
}
inline Float3 runtime_add_lower(Float3 a, Float3 b) {
    return make_float3(maximum(next_float_down(a.x + b.x), 0.f), maximum(next_float_down(a.y + b.y), 0.f),
                       maximum(next_float_down(a.z + b.z), 0.f));
}
// Local extinction bounds. Residual control and proposal rates stay with transport.
template <class Value>
inline void add_grid_extinction_bounds(GridExtinctionBounds &result, const Value &hi, const Value &lo,
                                       const Value &mean) {
    result.heterogeneous_extinction_bound = runtime_add_upper(result.heterogeneous_extinction_bound, hi);
    result.heterogeneous_extinction_minimum = runtime_add_lower(result.heterogeneous_extinction_minimum, lo);
    result.heterogeneous_extinction_average += mean;
}
template <class Region, class Upper>
inline void add_uniform_varying_extinction(GridExtinctionBounds &result, const Region &region, const Upper &upper) {
    result.heterogeneous_extinction_bound = runtime_add_upper(result.heterogeneous_extinction_bound, upper);
    result.heterogeneous_extinction_minimum =
        runtime_add_lower(result.heterogeneous_extinction_minimum, region.extinction_lower());
    result.heterogeneous_extinction_average += region.cell(UInt{0u}).extinction_mean;
}
template <class Region> inline void add_homogeneous_extinction(HomogeneousExtinction &result, const Region &region) {
    result.homogeneous_extinction += region.extinction_proxy();
}
} // namespace sowilo::dsl::volume
