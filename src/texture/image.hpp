#pragma once
#include "texture/image_rgb.hpp"
#include "texture/encoding.hpp"
#include "texture/image_asset.hpp"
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
    // Mutable storage for programmatic images. File-loaded pixels live in asset;
    // use the accessors below for either representation. PNG texels stay exact.
    std::vector<std::uint32_t> rgba8;
    bool srgb{}, packed_alpha{};
    std::shared_ptr<const ImageAsset> asset;

    [[nodiscard]] std::span<const std::uint32_t> packed_pixels() const {
        return asset ? asset->packed() : std::span<const std::uint32_t>{rgba8};
    }
    [[nodiscard]] std::span<const Vec3> float_pixels() const {
        return asset ? std::span<const Vec3>{asset->image().pixels} : std::span<const Vec3>{image.pixels};
    }
    [[nodiscard]] std::span<const float> alpha_pixels() const {
        return asset ? asset->alpha() : std::span<const float>{alpha};
    }
    [[nodiscard]] std::size_t pixel_count() const {
        return packed_pixels().empty() ? float_pixels().size() : packed_pixels().size();
    }
    [[nodiscard]] bool has_alpha() const { return packed_pixels().empty() ? !alpha_pixels().empty() : packed_alpha; }
    [[nodiscard]] Vec3 pixel(std::size_t i) const {
        if (packed_pixels().empty()) return float_pixels()[i];
        const auto p = packed_pixels()[i];
        return {decode_byte(p, srgb), decode_byte(p >> 8u, srgb), decode_byte(p >> 16u, srgb)};
    }
    [[nodiscard]] float coverage(std::size_t i) const {
        if (!packed_pixels().empty()) return packed_alpha ? decode_byte(packed_pixels()[i] >> 24u, false) : 1.f;
        return alpha_pixels().empty() ? 1.f : alpha_pixels()[i];
    }
};

inline ImageStatistics image_statistics(const ImageTexture &texture) {
    const auto &image = texture.image;
    if (texture.asset && (!image.pixels.empty() || !texture.rgba8.empty() || !texture.alpha.empty()))
        throw std::invalid_argument("image has both immutable and mutable pixels");
    if (!image.width || !image.height || texture.pixel_count() != std::uint64_t(image.width) * image.height)
        throw std::invalid_argument("invalid image dimensions");
    if (!texture.packed_pixels().empty() && (!texture.float_pixels().empty() || !texture.alpha_pixels().empty()))
        throw std::invalid_argument("image has both packed and floating-point pixels");
    if (!texture.alpha_pixels().empty() && texture.alpha_pixels().size() != texture.pixel_count())
        throw std::invalid_argument("image alpha dimensions do not match");
    if (texture.asset) {
        if (image.width != texture.asset->image().width || image.height != texture.asset->image().height)
            throw std::invalid_argument("immutable image dimensions do not match");
        return texture.asset->statistics(texture.srgb, texture.packed_alpha);
    }
    ImageStatistics s;
    if (texture.has_alpha()) s.alpha_upper = 0.f;
    for (std::size_t i = 0; i < texture.pixel_count(); ++i) {
        const auto v = texture.pixel(i);
        const auto a = texture.coverage(i);
        if (!finite(v) || v.x < 0 || v.y < 0 || v.z < 0 || v.x > 1 || v.y > 1 || v.z > 1)
            throw std::invalid_argument("image reflectance must be in [0,1]");
        if (!std::isfinite(a) || a < 0 || a > 1) throw std::invalid_argument("image alpha must be in [0,1]");
        s.lower = {std::min(s.lower.x, v.x), std::min(s.lower.y, v.y), std::min(s.lower.z, v.z)};
        s.upper = {std::max(s.upper.x, v.x), std::max(s.upper.y, v.y), std::max(s.upper.z, v.z)};
        s.alpha_lower = std::min(s.alpha_lower, a);
        s.alpha_upper = std::max(s.alpha_upper, a);
    }
    return s;
}
} // namespace sowilo
