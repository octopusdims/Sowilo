#pragma once
#include "light/environment.hpp"
#include <string>
#include <optional>

namespace sowilo {
struct ImageTexture {
    std::string name;
    ImageRgb image;
    Vec2 uv_scale{1, 1};
    Vec2 uv_offset{};
    // A view can reuse another entry's decoded pixels while keeping its own UV
    // mapping. The owner has no shared_pixels reference; programmatic scenes
    // can continue to populate image directly.
    std::optional<std::uint32_t> shared_pixels;
};
} // namespace sowilo
