#pragma once
#include "assets/image_file.hpp"
#include "texture/image.hpp"
#include "core/startup_metrics.hpp"

namespace sowilo {
// Reflectance in [0,1]. sRGB applies only to packed PNG bytes.
[[nodiscard]] ImageTexture adopt_reflectance_image(ImageFile file, bool srgb, StartupMetrics *metrics = nullptr);
} // namespace sowilo
