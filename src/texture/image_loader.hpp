#pragma once

#include "light/environment.hpp"
#include "texture/image.hpp"
#include "core/error.hpp"

#include <filesystem>

namespace sowilo {

struct DecodedImage {
    ImageRgb image;
    // Coverage plane in [0,1]; empty when the source has no alpha channel.
    std::vector<float> alpha;
};

// Linear RGB reflectance in [0,1], top-to-bottom. PNG is decoded from sRGB;
// PFM and EXR are linear. Unsupported extensions are errors.
[[nodiscard]] DecodedImage load_reflectance_image(const std::filesystem::path &path, bool decode_srgb = true);
// Linear nonnegative HDR radiance from PFM or EXR, without a reflectance bound.
[[nodiscard]] ImageRgb load_radiance_image(const std::filesystem::path &path);
// Compact storage for texture assets; PNG channels are decoded when sampled.
[[nodiscard]] ImageTexture load_texture_image(const std::filesystem::path &path, bool decode_srgb = true);

} // namespace sowilo
