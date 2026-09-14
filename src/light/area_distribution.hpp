#pragma once
#include "scene/scene.hpp"
#include <runes/runtime.hpp>

namespace sowilo {
struct GpuAreaLights {
    std::uint32_t count{};
    // Emitters are sampled uniformly by triangle. IDs index GpuScene's flattened
    // world triangles; emission and inverse_area are indexed by global triangle.
    runes::Buffer<std::uint32_t> triangles;
    runes::Buffer<runes::float4> emission; // XYZ radiance, W two-sided flag.
    runes::Buffer<float> inverse_area;
};
struct LightSourceSelection {
    std::uint32_t count{};
    float probability{};
};
// Every nonblack emitting triangle is one source; an enabled environment is
// one additional source, including an enabled black environment.
[[nodiscard]] LightSourceSelection make_light_source_selection(std::uint32_t area_count, bool environment_enabled);
[[nodiscard]] GpuAreaLights upload_area_lights(const runes::Device &, const HostScene &);
} // namespace sowilo
