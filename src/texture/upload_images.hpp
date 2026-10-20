#pragma once
#include "texture/image_resources.hpp"
#include "texture/image.hpp"
#include "texture/upload_options.hpp"
#include "core/startup_metrics.hpp"
namespace sowilo {
[[nodiscard]] ImageResources upload_images(const runes::Device &, const std::vector<ImageTexture> &,
                                           std::uint32_t bank_size = 1u << 27, StartupMetrics *metrics = nullptr,
                                           UploadBatchOptions = {});
namespace detail {
// Used after surface preparation has validated the same immutable input.
ImageResources upload_validated_images(const runes::Device &, const std::vector<ImageTexture> &,
                                       std::uint32_t bank_size, StartupMetrics *metrics, UploadBatchOptions = {});
}
} // namespace sowilo
