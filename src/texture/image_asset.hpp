#pragma once
#include "texture/image_rgb.hpp"
#include "texture/encoding.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <span>
#include <stdexcept>

namespace sowilo {
struct ImageStatistics {
    Vec3 lower{1, 1, 1}, upper{};
    float alpha_lower{1}, alpha_upper{1};
};

// File assets own immutable pixels and statistics. Mutable programmatic images
// remain supported by ImageTexture and never reuse a stale validation flag.
class ImageAsset {
    ImageRgb image_;
    std::vector<float> alpha_;
    std::vector<std::uint32_t> rgba8_;
    ImageStatistics statistics_;
    std::array<std::uint32_t, 3> byte_low_{255, 255, 255}, byte_high_{};
    ImageAsset() = default;

  public:
    [[nodiscard]] const ImageRgb &image() const { return image_; }
    [[nodiscard]] std::span<const float> alpha() const { return alpha_; }
    [[nodiscard]] std::span<const std::uint32_t> packed() const { return rgba8_; }
    [[nodiscard]] ImageStatistics statistics(bool srgb, bool packed_alpha) const {
        auto result = statistics_;
        if (!rgba8_.empty()) {
            result.lower = {decode_byte(byte_low_[0], srgb), decode_byte(byte_low_[1], srgb),
                            decode_byte(byte_low_[2], srgb)};
            result.upper = {decode_byte(byte_high_[0], srgb), decode_byte(byte_high_[1], srgb),
                            decode_byte(byte_high_[2], srgb)};
            if (!packed_alpha) result.alpha_lower = result.alpha_upper = 1.f;
        }
        return result;
    }
    static std::shared_ptr<const ImageAsset> png(std::uint32_t width, std::uint32_t height,
                                                 std::span<const unsigned char> bytes) {
        if (!width || !height || bytes.size() % 4 || std::uint64_t(width) * height != bytes.size() / 4)
            throw std::invalid_argument("invalid PNG dimensions");
        auto result = std::shared_ptr<ImageAsset>(new ImageAsset);
        result->image_.width = width;
        result->image_.height = height;
        result->rgba8_.resize(bytes.size() / 4);
        unsigned alpha_low = 255, alpha_high = 0;
        for (std::size_t i = 0; i < result->rgba8_.size(); ++i) {
            const auto *p = bytes.data() + i * 4;
            result->rgba8_[i] = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8u) | (std::uint32_t(p[2]) << 16u) |
                                (std::uint32_t(p[3]) << 24u);
            for (unsigned c = 0; c < 3; ++c) {
                result->byte_low_[c] = std::min(result->byte_low_[c], unsigned(p[c]));
                result->byte_high_[c] = std::max(result->byte_high_[c], unsigned(p[c]));
            }
            alpha_low = std::min(alpha_low, unsigned(p[3]));
            alpha_high = std::max(alpha_high, unsigned(p[3]));
        }
        result->statistics_.alpha_lower = alpha_low / 255.f;
        result->statistics_.alpha_upper = alpha_high / 255.f;
        return result;
    }
    static std::shared_ptr<const ImageAsset> linear(ImageRgb image, std::vector<float> alpha) {
        if (!image.width || !image.height || image.pixels.size() != std::uint64_t(image.width) * image.height)
            throw std::invalid_argument("invalid image dimensions");
        if (!alpha.empty() && alpha.size() != image.pixels.size())
            throw std::invalid_argument("image alpha dimensions do not match");
        auto result = std::shared_ptr<ImageAsset>(new ImageAsset);
        result->image_ = std::move(image);
        result->alpha_ = std::move(alpha);
        auto &s = result->statistics_;
        if (!result->alpha_.empty()) s.alpha_upper = 0;
        for (std::size_t i = 0; i < result->image_.pixels.size(); ++i) {
            const auto v = result->image_.pixels[i];
            if (!finite(v) || v.x < 0 || v.y < 0 || v.z < 0 || v.x > 1 || v.y > 1 || v.z > 1)
                throw std::invalid_argument("image reflectance must be in [0,1]");
            s.lower = {std::min(s.lower.x, v.x), std::min(s.lower.y, v.y), std::min(s.lower.z, v.z)};
            s.upper = {std::max(s.upper.x, v.x), std::max(s.upper.y, v.y), std::max(s.upper.z, v.z)};
            if (!result->alpha_.empty()) {
                const auto a = result->alpha_[i];
                if (!std::isfinite(a) || a < 0 || a > 1) throw std::invalid_argument("image alpha must be in [0,1]");
                s.alpha_lower = std::min(s.alpha_lower, a);
                s.alpha_upper = std::max(s.alpha_upper, a);
            }
        }
        return result;
    }
};
} // namespace sowilo
