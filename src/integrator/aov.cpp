#include "integrator/aov.hpp"
#include "camera/perspective.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "renderer/device_execution.hpp"
#include "surface/surface_interaction.hpp"
#include <runes/compute.hpp>
#include <runes/raytracing/trace.hpp>
#include <limits>
#include <optional>

namespace sowilo {
namespace {
auto record_primary_aov_kernel(const GpuScene &scene, const runes::Buffer<runes::float4> &camera_buffer,
                               const Camera &settings, std::uint32_t width, std::uint32_t height) {
    using namespace gpu;
    return Kernel1D{[scene_template = scene, camera_buffer, settings, width,
                     height](BufferWrite<runes::float4> positions, BufferWrite<runes::float3> geometric_normals,
                             BufferWrite<runes::float3> shading_normals, BufferWrite<runes::float2> texcoords,
                             BufferWrite<runes::uint2> identifiers) {
        const auto index = dispatch_id().x;
        const float time = settings.shutter_open + (settings.shutter_close - settings.shutter_open) * .5f;
        std::optional<Float> shutter_value;
        const Float *shutter = nullptr;
        if (!scene_template.moving.empty()) {
            shutter_value.emplace(time);
            shutter = &*shutter_value;
        }
        auto sample = camera_ray(settings.kind, camera_buffer, index % width, index / width, UInt{width}, UInt{height},
                                 Float{.5f}, Float{.5f});
        const Ray ray{sample.ray.origin + Float3{to_runes(settings.velocity * time)}, sample.ray.direction,
                      sample.ray.t_min, sample.ray.t_max};
        const auto hit = trace_scene(scene_template, ray, shutter);
        positions.write(index, pack(Float3{runes::float3{}}, hit.t));
        geometric_normals.write(index, runes::float3{});
        shading_normals.write(index, runes::float3{});
        texcoords.write(index, runes::float2{});
        identifiers.write(index, make_uint2(hit.instance_index, hit.primitive_index));
        if_(hit.hit, [&] {
            const auto surface = surface_interaction(scene_template, hit, -ray.direction, Float{0.f}, false, shutter);
            positions.write(index, pack(surface.position.load(), hit.t));
            geometric_normals.write(index, surface.ng.load());
            shading_normals.write(index, surface.ns.load());
            texcoords.write(index, surface.uv.load());
        });
    }};
}
} // namespace

AovImage render_aovs(const runes::Device &device, const GpuScene &scene, const Camera &camera, std::uint32_t width,
                     std::uint32_t height) {
    const auto count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("AOV dimensions must be positive and fit 32-bit pixel addressing");
    const auto camera_data = perspective_data(camera);
    const auto camera_buffer = check_gpu(device.create_buffer<runes::float4>(std::span{camera_data}));
    auto positions = device.create_buffer<runes::float4>(count);
    auto geometric_normals = device.create_buffer<runes::float3>(count);
    auto shading_normals = device.create_buffer<runes::float3>(count);
    auto texcoords = device.create_buffer<runes::float2>(count);
    auto identifiers = device.create_buffer<runes::uint2>(count);
    const auto kernel = record_primary_aov_kernel(scene, camera_buffer, camera, width, height);
    const auto shader = render_device::compile_recorded(device, kernel);
    runes::CommandEncoder commands;
    check_gpu(commands.dispatch(shader(positions, geometric_normals, shading_normals, texcoords, identifiers),
                                static_cast<std::uint32_t>(count), 64u));
    const auto p_readback = check_gpu(commands.download(positions));
    const auto ng_readback = check_gpu(commands.download(geometric_normals));
    const auto ns_readback = check_gpu(commands.download(shading_normals));
    const auto uv_readback = check_gpu(commands.download(texcoords));
    const auto id_readback = check_gpu(commands.download(identifiers));
    render_device::require_success(render_device::submit_commands(device, std::move(commands)));
    const auto p = check_gpu(p_readback.wait());
    const auto ng = check_gpu(ng_readback.wait());
    const auto ns = check_gpu(ns_readback.wait());
    const auto uv = check_gpu(uv_readback.wait());
    const auto ids = check_gpu(id_readback.wait());
    AovImage image{width, height, std::vector<AovPixel>(count)};
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        image.pixels[i] = {ids[i][0] != ~0u,
                           {p[i][0], p[i][1], p[i][2]},
                           from_runes(ng[i]),
                           from_runes(ns[i]),
                           {uv[i][0], uv[i][1]},
                           p[i][3],
                           ids[i][0],
                           ids[i][1]};
    }
    return image;
}
} // namespace sowilo
