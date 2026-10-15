#pragma once
#include "texture/gpu_images.hpp"
#include "texture/image.hpp"
#include "texture/upload_options.hpp"
#include "core/startup_metrics.hpp"
namespace sowilo {
[[nodiscard]] GpuImages upload_images(const runes::Device &, const std::vector<ImageTexture> &,
    std::uint32_t bank_size = 1u << 27, StartupMetrics *metrics = nullptr, UploadBatchOptions = {});
namespace detail {
// Used after surface preparation has validated the same immutable input.
GpuImages upload_validated_images(const runes::Device &, const std::vector<ImageTexture> &,
    std::uint32_t bank_size, StartupMetrics *metrics, UploadBatchOptions = {});
}
} // namespace sowilo
