#pragma once
#include "assets/image_rgb.hpp"
#include "core/math.hpp"
#include "texture/encoding.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace sowilo {
struct ImageStatistics {
    Vec3 lower{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
               std::numeric_limits<float>::infinity()}, upper{};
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

  public:
    class Passkey {
        friend class ImageAsset;
        Passkey() = default;
    };
    // Factories validate their inputs, then this constructor publishes one immutable asset.
    ImageAsset(Passkey, ImageRgb image, std::vector<float> alpha, std::vector<std::uint32_t> rgba8,
               ImageStatistics statistics, std::array<std::uint32_t, 3> byte_low,
               std::array<std::uint32_t, 3> byte_high)
        : image_(std::move(image)), alpha_(std::move(alpha)), rgba8_(std::move(rgba8)), statistics_(statistics),
          byte_low_(byte_low), byte_high_(byte_high) {}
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
        std::vector<std::uint32_t> rgba8(bytes.size() / 4);
        std::array<std::uint32_t, 3> byte_low{255, 255, 255}, byte_high{};
        unsigned alpha_low = 255, alpha_high = 0;
        for (std::size_t i = 0; i < rgba8.size(); ++i) {
            const auto *p = bytes.data() + i * 4;
            rgba8[i] = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8u) | (std::uint32_t(p[2]) << 16u) |
                       (std::uint32_t(p[3]) << 24u);
            for (unsigned c = 0; c < 3; ++c) {
                byte_low[c] = std::min(byte_low[c], unsigned(p[c]));
                byte_high[c] = std::max(byte_high[c], unsigned(p[c]));
            }
            alpha_low = std::min(alpha_low, unsigned(p[3]));
            alpha_high = std::max(alpha_high, unsigned(p[3]));
        }
        ImageRgb image;
        image.width = width;
        image.height = height;
        ImageStatistics statistics;
        statistics.alpha_lower = decode_byte(alpha_low, false);
        statistics.alpha_upper = decode_byte(alpha_high, false);
        return std::make_shared<ImageAsset>(Passkey{}, std::move(image), std::vector<float>{}, std::move(rgba8),
                                            statistics, byte_low, byte_high);
    }
    static std::shared_ptr<const ImageAsset> linear(ImageRgb image, std::vector<float> alpha) {
        if (!image.width || !image.height || image.pixels.size() != std::uint64_t(image.width) * image.height)
            throw std::invalid_argument("invalid image dimensions");
        if (!alpha.empty() && alpha.size() != image.pixels.size())
            throw std::invalid_argument("image alpha dimensions do not match");
        ImageStatistics statistics;
        if (!alpha.empty()) statistics.alpha_upper = 0;
        for (std::size_t i = 0; i < image.pixels.size(); ++i) {
            const auto v = image.pixels[i];
            if (!nonnegative(v))
                throw std::invalid_argument("image values must be finite and nonnegative");
            statistics.lower = min(statistics.lower, v);
            statistics.upper = max(statistics.upper, v);
            if (!alpha.empty()) {
                const auto a = alpha[i];
                if (!std::isfinite(a) || a < 0 || a > 1) throw std::invalid_argument("image alpha must be in [0,1]");
                statistics.alpha_lower = std::min(statistics.alpha_lower, a);
                statistics.alpha_upper = std::max(statistics.alpha_upper, a);
            }
        }
        return std::make_shared<ImageAsset>(Passkey{}, std::move(image), std::move(alpha), std::vector<std::uint32_t>{},
                                            statistics, std::array<std::uint32_t, 3>{255, 255, 255},
                                            std::array<std::uint32_t, 3>{});
    }
};
} // namespace sowilo
