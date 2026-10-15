#pragma once
#include "assets/image_file.hpp"
#include "texture/image.hpp"
#include "core/startup_metrics.hpp"

namespace sowilo {
// Finite nonnegative RGB, including HDR. sRGB applies only to packed PNG bytes.
[[nodiscard]] ImageTexture adopt_image(ImageFile file, bool srgb, StartupMetrics *metrics = nullptr);
} // namespace sowilo
