#include "renderer/aov.hpp"
#include "integrator/aov.hpp"
#include "core/runes.hpp"
#include <utility>
namespace sowilo {
AovImage render_aovs(const runes::Device &device, const GeometryResources &scene, const Camera &camera, std::uint32_t width,
                     std::uint32_t height) {
    const auto count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("AOV dimensions must be positive and fit 32-bit pixel addressing");
    const auto camera_data = perspective_data(camera);
    const auto camera_buffer = check_runes(device.create_buffer<runes::float4>(std::span{camera_data}));
    auto positions = device.create_buffer<runes::float4>(count);
    auto geometric_normals = device.create_buffer<runes::float3>(count);
    auto shading_normals = device.create_buffer<runes::float3>(count);
    auto texcoords = device.create_buffer<runes::float2>(count);
    auto identifiers = device.create_buffer<runes::uint2>(count);
    const auto kernel = record_primary_aov_kernel(scene, camera_buffer, camera, width, height);
    const auto shader = check_runes(device.compile(kernel));
    runes::CommandEncoder commands;
    check_runes(commands.dispatch(shader(positions, geometric_normals, shading_normals, texcoords, identifiers),
                                  static_cast<std::uint32_t>(count), 64u));
    const auto p_readback = check_runes(commands.download(positions));
    const auto ng_readback = check_runes(commands.download(geometric_normals));
    const auto ns_readback = check_runes(commands.download(shading_normals));
    const auto uv_readback = check_runes(commands.download(texcoords));
    const auto id_readback = check_runes(commands.download(identifiers));
    {
        const auto submission = check_runes(device.submit(std::move(commands)));
        check_runes(submission.wait());
        check_runes(submission.profile());
    }
    const auto p = check_runes(p_readback.wait());
    const auto ng = check_runes(ng_readback.wait());
    const auto ns = check_runes(ns_readback.wait());
    const auto uv = check_runes(uv_readback.wait());
    const auto ids = check_runes(id_readback.wait());
    AovImage image{width, height, std::vector<AovPixel>(count)};
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        image.pixels[i] = {ids[i][0] != ~0u,
                           {p[i][0], p[i][1], p[i][2]},
                           (ng[i]),
                           (ns[i]),
                           {uv[i][0], uv[i][1]},
                           p[i][3],
                           ids[i][0],
                           ids[i][1]};
    }
    return image;
}
} // namespace sowilo
