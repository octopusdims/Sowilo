#include "texture/upload_textures.hpp"
#include "texture/upload_images.hpp"

namespace sowilo {
TextureResources upload_textures(const runes::Device &device, const TexturePrograms &programs,
                                 StartupMetrics *metrics) {
    TextureResources result;
    const auto &input = programs.inputs();
    std::vector<runes::float3> even, odd;
    std::vector<runes::float4> transforms;
    for (const auto &checker : input.checkers) {
        if (!finite(checker.even) || !finite(checker.odd) ||
            !finite(checker.uv_scale) || !finite(checker.uv_offset))
            throw std::invalid_argument("textures: checker values and UV transform must be finite");
        even.push_back((checker.even));
        odd.push_back((checker.odd));
        transforms.push_back({checker.uv_scale[0], checker.uv_scale[1], checker.uv_offset[0], checker.uv_offset[1]});
    }
    if (even.empty()) {
        even.push_back({});
        odd.push_back({});
        transforms.push_back({1, 1, 0, 0});
    }
    result.checker_even = check_runes(device.create_buffer<runes::float3>(even));
    result.checker_odd = check_runes(device.create_buffer<runes::float3>(odd));
    result.checker_transforms = check_runes(device.create_buffer<runes::float4>(transforms));
    result.has_checkers = !input.checkers.empty();
    result.has_images = !input.images.empty();
    if (result.has_images)
        result.images = detail::upload_validated_images(device, input.images, 1u << 27, metrics);
    if (!programs.nodes().empty()) {
        result.nodes = check_runes(device.create_buffer<runes::uint4>(programs.nodes()));
        result.values = check_runes(device.create_buffer<runes::float3>(programs.values()));
    }
    return result;
}
} // namespace sowilo
