#pragma once
#include "medium/cell_record.hpp"
#include "medium/extinction_interval.hpp"

namespace sowilo::gpu::volume {
inline Float3 runtime_add_upper(V3 a, V3 b) {
    auto component = [](F x, F y) {
        Var<float> result = x;
        if_(y > 0.f, [&] { result.store(next_float_up(x + y)); });
        return result.load();
    };
    return make_float3(component(extract<0>(a), extract<0>(b)), component(extract<1>(a), extract<1>(b)),
                       component(extract<2>(a), extract<2>(b)));
}
inline Float3 runtime_add_lower(V3 a, V3 b) {
    return make_float3(maximum(next_float_down(extract<0>(a) + extract<0>(b)), 0.f),
                       maximum(next_float_down(extract<1>(a) + extract<1>(b)), 0.f),
                       maximum(next_float_down(extract<2>(a) + extract<2>(b)), 0.f));
}
inline Float3 runtime_add_signed(V3 a, V3 b, bool upper) {
    const auto sum = a + b;
    if (upper)
        return make_float3(next_float_up(extract<0>(sum)), next_float_up(extract<1>(sum)),
                           next_float_up(extract<2>(sum)));
    return make_float3(next_float_down(extract<0>(sum)), next_float_down(extract<1>(sum)),
                       next_float_down(extract<2>(sum)));
}

// Local extinction bounds. Residual control and proposal rates stay with transport.
template <class Value>
inline void add_grid_extinction_bounds(GridExtinctionBounds &result, const Value &hi, const Value &lo,
                                       const Value &mean) {
    result.heterogeneous_extinction_bound.store(runtime_add_upper(result.heterogeneous_extinction_bound.load(), xyz(hi)));
    result.heterogeneous_extinction_minimum.store(
        runtime_add_lower(result.heterogeneous_extinction_minimum.load(), xyz(lo)));
    result.heterogeneous_extinction_average.store(result.heterogeneous_extinction_average.load() + (xyz(mean)));
}
template <class Region, class Upper>
inline void add_uniform_varying_extinction(GridExtinctionBounds &result, const Region &region, const Upper &upper) {
    result.heterogeneous_extinction_bound.store(runtime_add_upper(result.heterogeneous_extinction_bound.load(), upper));
    result.heterogeneous_extinction_minimum.store(
        runtime_add_lower(result.heterogeneous_extinction_minimum.load(), region.extinction_lower()));
    result.heterogeneous_extinction_average.store(
        result.heterogeneous_extinction_average.load() +
        (xyz(region.cell_value(UInt{0u}, volume_table::cell_extinction_mean))));
}
template <class Region>
inline void add_homogeneous_extinction(HomogeneousExtinction &result, const Region &region) {
    result.homogeneous_extinction.store(result.homogeneous_extinction.load() + (region.extinction_proxy()));
}
} // namespace sowilo::gpu::volume
