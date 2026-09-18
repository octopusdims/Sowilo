#pragma once
#include "light/environment.hpp"
#include "texture/encoding.hpp"
#include <string>
#include <optional>

namespace sowilo {
struct ImageTexture {
    std::string name;
    ImageRgb image;
    // Coverage plane in [0,1], empty when the source has no alpha. Kept linear
    // even for sRGB PNGs; shared together with the RGB pixels.
    std::vector<float> alpha;
    Vec2 uv_scale{1, 1};
    Vec2 uv_offset{};
    // A view can reuse another entry's decoded pixels while keeping its own UV
    // mapping. The owner has no shared_pixels reference; programmatic scenes
    // can continue to populate image directly.
    std::optional<std::uint32_t> shared_pixels;
    // 8-bit PNG source texels stay byte-exact on the host and GPU. Programmatic,
    // PFM and EXR images continue to use floating-point image/alpha storage.
    std::vector<std::uint32_t> rgba8;
    bool srgb{}, packed_alpha{};

    [[nodiscard]] std::size_t pixel_count() const { return rgba8.empty() ? image.pixels.size() : rgba8.size(); }
    [[nodiscard]] bool has_alpha() const { return rgba8.empty() ? !alpha.empty() : packed_alpha; }
    [[nodiscard]] Vec3 pixel(std::size_t i) const {
        if (rgba8.empty()) return image.pixels[i];
        const auto p = rgba8[i];
        return {decode_byte(p, srgb), decode_byte(p >> 8u, srgb), decode_byte(p >> 16u, srgb)};
    }
    [[nodiscard]] float coverage(std::size_t i) const {
        if (!rgba8.empty()) return packed_alpha ? decode_byte(rgba8[i] >> 24u, false) : 1.f;
        return alpha.empty() ? 1.f : alpha[i];
    }
};
} // namespace sowilo
