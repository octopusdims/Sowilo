#pragma once
#include "texture/ranges.hpp"
#include <runes/math/types.hpp>
#include <unordered_map>

namespace sowilo {
// Borrowed for one synchronous preparation/upload. Inputs must remain alive
// and unchanged until the builder and its uploads have finished.
struct TextureInputs {
    const std::vector<TextureNode> &nodes;
    const std::vector<ImageTexture> &images;
    const std::vector<Checker> &checkers;
};

class TexturePrograms {
    TextureInputs inputs_;
    std::vector<std::uint32_t> topology_;
    std::vector<TextureRange> bounds_;
    std::vector<ImageStatistics> image_statistics_;
    std::vector<runes::uint4> nodes_;
    std::vector<runes::float3> values_;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> roots_;
public:
    explicit TexturePrograms(TextureInputs, StartupMetrics * = nullptr);
    [[nodiscard]] const TextureInputs &inputs() const noexcept { return inputs_; }
    [[nodiscard]] const TextureRange &bounds(std::uint32_t root) const { return bounds_.at(root); }
    [[nodiscard]] const ImageStatistics &image_bounds(std::uint32_t image) const {
        return image_statistics_.at(image_pixel_owner(inputs_.images, image));
    }
    [[nodiscard]] const auto &nodes() const noexcept { return nodes_; }
    [[nodiscard]] const auto &values() const noexcept { return values_; }
    // Only graph/type constraints live here; reflectance and other use-site
    // bounds belong to the material or other consumer of the texture result.
    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> compile(std::uint32_t root, TextureValue type,
                                                                  const std::string &context = "textures");
};
} // namespace sowilo
