#pragma once

#include "core/numerical_checks.hpp"
#include "film/aov.hpp"
#include <runes/runtime/buffer.hpp>
#include <array>
#include <cstdint>

namespace sowilo::path_tracing {

// The two fixed Film planes are explicit PathArgs. These optional planes
// use the same typed fields in the kernel and in the capture binding table.
struct PathOutputBuffers {
    std::array<runes::Buffer<runes::float3>, aov_choices.size()> aovs, aov_residuals;
    runes::Buffer<runes::uint3> counts;
    runes::Buffer<runes::uint2> direct_counts;
    runes::Buffer<std::uint32_t> invalid_pixels;
    runes::Buffer<runes::uint2> spatial_counts;
};

struct PathOutputLayout {
    std::uint32_t aovs{};
    bool statistics{}, spatial{};
    bool operator==(const PathOutputLayout &) const = default;

    // A single order for allocating, checking and binding all enabled slots.
    void visit(auto &buffers, auto visit_slot) const {
        for (unsigned i = 0; i < buffers.aovs.size(); ++i) {
            if (!(aovs & (1u << i))) continue;
            visit_slot(buffers.aovs[i]);
            visit_slot(buffers.aov_residuals[i]);
        }
        if (statistics) {
            visit_slot(buffers.counts);
            visit_slot(buffers.direct_counts);
        }
        if constexpr (numerical_checks) visit_slot(buffers.invalid_pixels);
        if (spatial) visit_slot(buffers.spatial_counts);
    }
};

} // namespace sowilo::path_tracing
