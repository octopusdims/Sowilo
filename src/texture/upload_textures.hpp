#pragma once
#include "texture/gpu_textures.hpp"
#include "texture/program.hpp"

namespace sowilo {
[[nodiscard]] GpuTextures upload_textures(const runes::Device &, const TexturePrograms &,
                                          StartupMetrics * = nullptr);
} // namespace sowilo
