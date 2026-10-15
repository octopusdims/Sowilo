#include "texture/adopt_image.hpp"

namespace sowilo {
ImageTexture adopt_reflectance_image(ImageFile file, bool srgb, StartupMetrics *metrics) {
    ImageTexture result;
    result.image.width = file.width;
    result.image.height = file.height;
    StartupTimer range{metrics, "texture_pack_and_range"};
    if (!file.rgba8.empty()) {
        if (!file.pixels.empty() || !file.alpha.empty())
            throw std::invalid_argument("image has both packed and floating-point pixels");
        result.srgb = srgb;
        result.packed_alpha = file.source_has_alpha;
        result.asset = ImageAsset::png(file.width, file.height, file.rgba8);
    } else {
        ImageRgb image{file.width, file.height, std::move(file.pixels)};
        result.asset = ImageAsset::linear(std::move(image), std::move(file.alpha));
    }
    range.finish();
    if (metrics) {
        metrics->count("decoded_images");
        metrics->count("decoded_image_pixels", result.pixel_count());
    }
    return result;
}

} // namespace sowilo
