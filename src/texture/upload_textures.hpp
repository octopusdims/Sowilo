#pragma once
#include "texture/resources.hpp"
#include "texture/program.hpp"

namespace sowilo {
[[nodiscard]] TextureResources upload_textures(const runes::Device &, const TexturePrograms &,
                                               StartupMetrics * = nullptr);
} // namespace sowilo
