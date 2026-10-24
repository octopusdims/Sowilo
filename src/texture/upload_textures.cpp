#include "texture/upload_textures.hpp"
#include "texture/upload_images.hpp"

namespace sowilo {
TextureResources upload_textures(const runes::Device &device, const TexturePrograms &programs,
                                 StartupMetrics *metrics) {
    TextureResources result;
    const auto &input = programs.inputs();
    std::vector<CheckerParameters> checkers;
    for (const auto &checker : input.checkers) {
        if (!finite(checker.even) || !finite(checker.odd) || !finite(checker.uv_scale) || !finite(checker.uv_offset))
            throw std::invalid_argument("textures: checker values and UV transform must be finite");
        checkers.push_back({checker.even, checker.odd, checker.uv_scale, checker.uv_offset});
    }
    if (!checkers.empty()) result.checkers = check_runes(device.create_immutable_buffer<CheckerParameters>(checkers));
    if (!input.images.empty()) result.images = detail::upload_validated_images(device, input.images, 1u << 27, metrics);
    if (!programs.instructions().empty())
        result.instructions = check_runes(device.create_immutable_buffer<TextureInstruction>(programs.instructions()));
    return result;
}
} // namespace sowilo
