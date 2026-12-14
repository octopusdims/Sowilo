#include <runes/runtime/diagnostics.hpp>
#include "camera/perspective.hpp"
#include "light/environment_sampling.hpp"
#include "sampler/light/bvh.hpp"
#include "surface/matte.hpp"
#include "texture/upload_images.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <string>

namespace {
using namespace runes;
using sowilo::test::require;
void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
template <class Kernel>
void compare(const Device &device, std::string_view name, const Kernel &kernel, std::span<const float4> samples) {
    const auto input = require(device.create_buffer<float4>(samples));
    const auto output = device.create_buffer<float4>(samples.size() * 2);
    std::array<std::vector<float4>, 2> results;
    std::array<CompilationDiagnostics, 2> diagnostics;
    std::array<std::size_t, 2> reads{};
    for (unsigned mode = 0; mode != 2; ++mode) {
        const auto pipeline = require(
            device.compile(kernel, {.fast_math = false, .optimize_ir = mode != 0, .diagnostics = &diagnostics[mode]}));
        const auto prepared = pipeline.prepared_ir();
        reads[mode] = std::count_if(prepared->nodes.begin(), prepared->nodes.end(),
                                    [](const auto &node) { return node.kind == ir::NodeKind::buffer_read; });
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), unsigned(samples.size())));
        require(require(device.submit(std::move(commands))).wait());
        results[mode] = require(output.download());
    }
    for (std::size_t i = 0; i < results[0].size(); ++i)
        for (unsigned lane = 0; lane != 4; ++lane)
            check(std::bit_cast<unsigned>(results[0][i][lane]) == std::bit_cast<unsigned>(results[1][i][lane]),
                  std::string{name} + ": strict optimization changed output bits");
    const auto &optimized = diagnostics[1].preparation;
    const auto reused = optimized.optimizations.expressions_reused + optimized.optimizations.immutable_reads_reused;
    check(reused > 0, std::string{name} + ": production expression reuse was not observed");
    check(optimized.optimized.nodes < diagnostics[0].preparation.optimized.nodes,
          std::string{name} + ": production IR did not shrink");
    std::cout << name << ": nodes " << diagnostics[0].preparation.optimized.nodes << " -> " << optimized.optimized.nodes
              << ", buffer reads " << reads[0] << " -> " << reads[1] << ", reused expressions "
              << optimized.optimizations.expressions_reused << ", reused immutable reads "
              << optimized.optimizations.immutable_reads_reused << '\n';
}
void camera(const Device &device, std::span<const float4> samples) {
    using namespace sowilo::dsl;
    const auto data = sowilo::perspective_data({{1, 2, 3}, {1, 2, 4}, {0, 1, 0}, 45.f});
    const auto table = require(device.create_immutable_buffer<float4>(std::span{data}));
    Kernel1D kernel = [table](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const auto random = in.read(id);
        const auto first =
            perspective_ray(table, id % 4u, id / 4u, UInt{4u}, UInt{4u}, extract<0>(random), extract<1>(random));
        const auto second =
            perspective_ray(table, id % 4u, id / 4u, UInt{4u}, UInt{4u}, extract<0>(random), extract<1>(random));
        out.write(id * 2u, pack(first.ray.direction, first.cone_spread));
        out.write(id * 2u + 1u, pack(second.ray.direction, second.cone_spread));
    };
    compare(device, "camera repeated ray", kernel, samples);
}
void environment(const Device &device, std::span<const float4> samples) {
    using namespace sowilo::dsl;
    sowilo::Environment source;
    source.image.width = 4;
    source.image.height = 2;
    for (unsigned i = 0; i != 8; ++i) source.image.pixels.push_back({.1f + i, .2f + i * .5f, .3f});
    for (auto projection : {sowilo::EnvironmentProjection::LatLong, sowilo::EnvironmentProjection::EqualArea}) {
        source.projection = projection;
        const auto env = sowilo::upload_environment(device, sowilo::make_environment_distribution(source));
        Kernel1D kernel = [env](BufferRead<float4> in, BufferWrite<float4> out) {
            const auto id = dispatch_id().x;
            const auto random = in.read(id);
            const auto direction = normalize_safe(make_float3(extract<0>(random) - .5f, extract<1>(random) - .5f, .75f), 1e-30f);
            // These public entry points independently reconstruct the same
            // image coordinates and bilinear texels in the renderer.
            const auto radiance = environment_eval(env, direction);
            const auto density = environment_pdf(env, direction);
            const auto combined = environment_detail::lookup(env, direction);
            out.write(id * 2u, pack(radiance, density.value));
            out.write(id * 2u + 1u, combined);
        };
        compare(device,
                projection == sowilo::EnvironmentProjection::LatLong ? "environment latlong eval/pdf"
                                                                     : "environment equal-area eval/pdf",
                kernel, samples);
    }
}
void bsdf(const Device &device, std::span<const float4> samples) {
    using namespace sowilo::dsl;
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const auto random = in.read(id);
        Var<sowilo::Surface> surface;
        surface.ng.store(float3{0, 0, 1});
        surface.ns.store(normalize_safe(make_float3(.05f, .1f, 1.f), 1e-30f));
        surface.wo.store(normalize_safe(make_float3(extract<2>(random) - .5f, .25f, 1.f), 1e-30f));
        Var<sowilo::BsdfParameters> material;
        material.color.store(float3{.2f, .4f, .8f});
        const auto scatter = sample_matte(material.load(), surface.load(), extract<0>(random), extract<1>(random));
        const auto evaluated = evaluate_matte(material.load(), surface.load(), scatter.wi);
        out.write(id * 2u, pack(scatter.weight, scatter.pdf.value));
        out.write(id * 2u + 1u, pack(evaluated.f, evaluated.pdf.value));
    };
    compare(device, "BSDF sample then evaluate", kernel, samples);
}
void bvh(const Device &device, std::span<const float4> samples) {
    using namespace sowilo::dsl;
    sowilo::BvhLightDistribution tree;
    tree.lower_power = require(device.create_immutable_buffer<float4>(
        std::array{float4{-1, -1, -1, 3}, float4{-1, -1, -1, 1}, float4{1, 1, 1, 2}}));
    tree.upper = require(
        device.create_immutable_buffer<float4>(std::array{float4{2, 2, 2, 0}, float4{0, 0, 0, 0}, float4{2, 2, 2, 0}}));
    tree.links = require(
        device.create_immutable_buffer<uint4>(std::array{uint4{1, 2, 0, ~0u}, uint4{0, 0, 0, 0}, uint4{0, 0, 0, 1}}));
    tree.leaves = require(device.create_immutable_buffer<unsigned>(std::array{1u, 2u}));
    Kernel1D kernel = [tree](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const auto random = in.read(id);
        const auto position = make_float3(extract<0>(random) * 3.f, extract<1>(random) * 3.f, .5f);
        const auto first = light_sampler_detail::bvh_left_probability(tree, UInt{0u}, position);
        const auto second = light_sampler_detail::bvh_left_probability(tree, UInt{0u}, position);
        const auto importance = light_sampler_detail::bvh_importance(tree, UInt{1u}, position);
        out.write(id * 2u, make_float4(first, second, importance, 0.f));
        out.write(id * 2u + 1u, make_float4(first, second, importance, 0.f));
    };
    compare(device, "BVH probability and importance", kernel, samples);
}
void mip(const Device &device, std::span<const float4> samples) {
    using namespace sowilo::dsl;
    sowilo::ImageTexture image;
    image.image.width = image.image.height = 4;
    for (unsigned i = 0; i != 16; ++i) {
        image.image.pixels.push_back({.1f * i, .2f, .3f});
        image.alpha.push_back(float(i) / 15.f);
    }
    const auto images = sowilo::upload_images(device, {image});
    Kernel1D kernel = [images](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const auto random = in.read(id);
        const auto uv = make_float2(extract<0>(random), extract<1>(random));
        const auto color = image_color(images, UInt{0u}, uv, Float{.25f}, Float{.25f});
        const auto rgba = image_sample(images, UInt{0u}, uv, Float{.25f}, Float{.25f});
        out.write(id * 2u, pack(color, extract<3>(rgba)));
        out.write(id * 2u + 1u, rgba);
    };
    compare(device, "mip color and alpha", kernel, samples);
}
} // namespace
int main(int argc, char **argv) {
    try {
        const auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        std::array<float4, 16> samples{};
        for (unsigned i = 0; i != samples.size(); ++i)
            samples[i] = {(.5f + i) / 16.f, (.5f + (i * 7u) % 16u) / 16.f, (.5f + (i * 3u) % 16u) / 16.f, 0.f};
        camera(device, samples);
        environment(device, samples);
        bsdf(device, samples);
        bvh(device, samples);
        mip(device, samples);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
