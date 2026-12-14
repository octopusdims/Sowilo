#include "mip_reference.hpp"
#include "texture/upload_images.hpp"
#include <runes/backends/interpreter.hpp>
#include <cmath>
#include <iostream>

namespace {
using namespace runes;
using sowilo::check_runes;

// Build an independent pyramid from exactly the same linear HDR inputs as
// the renderer. Both orientations have max(width, height) == 7.
Texture2D<float4> upload_reference(Device &device, const sowilo::ImageTexture &image) {
    sowilo::RgbaPixels base{image.image.width, image.image.height, {}};
    for (std::size_t i = 0; i < image.pixel_count(); ++i) {
        const auto color = image.pixel(i);
        base.pixels.insert(base.pixels.end(), {color[0], color[1], color[2], image.coverage(i)});
    }
    const auto levels = sowilo::build_mip_chain(std::move(base));
    auto texture = device.create_texture2d<float4>(image.image.width, image.image.height,
                                                   static_cast<unsigned>(levels.size()));
    for (unsigned level = 0; level < levels.size(); ++level) {
        const auto &source = levels[level].pixels;
        std::vector<float4> pixels;
        for (std::size_t i = 0; i < source.size(); i += 4)
            pixels.push_back({source[i], source[i + 1], source[i + 2], source[i + 3]});
        check_runes(texture.upload_level(level, pixels));
    }
    return texture;
}
} // namespace

int main() try {
    auto device = interpreter::create_device();
    std::vector<sowilo::ImageTexture> images(2);
    std::vector<Texture2D<float4>> textures;
    for (unsigned id = 0; id < images.size(); ++id) {
        auto &image = images[id];
        image.name = "linear-" + std::to_string(id);
        image.image.width = id == 0u ? 7u : 5u;
        image.image.height = id == 0u ? 5u : 7u;
        for (unsigned p = 0; p < 35; ++p) {
            image.image.pixels.push_back({.25f * (p % 11) + id, .125f * (p % 7), .03125f * p});
            image.alpha.push_back((p % 9) / 8.f);
        }
        textures.push_back(upload_reference(device, image));
    }
    const auto atlas = sowilo::upload_images(device, images);
    const auto table = check_runes(device.create_texture_table(textures));
    const auto sampler = device.create_sampler({.filter = TextureFilter::linear,
                                               .address_u = TextureAddressMode::repeat,
                                               .address_v = TextureAddressMode::repeat,
                                               .mip_filter = TextureFilter::linear});
    std::vector<float4> queries;
    for (const auto uv : {float2{0.f, 0.f}, float2{.375f, .625f}, float2{-.25f, 1.875f}, float2{.5f, .5f}})
        for (float fp : {0.f, 1.f / 7, .2f, 2.f / 7, .45f, 1.f, 4.f})
            for (unsigned id : {0u, 1u}) queries.push_back({float(id), uv[0], uv[1], fp});
    const auto input = check_runes(device.create_buffer<float4>(queries));
    auto output = device.create_buffer<float4>(queries.size() * 3u);
    Kernel1D compare = [&](BufferRead<float4> requests, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto q = requests.read(i);
        const auto id = cast<unsigned>(q.x);
        const auto fp = q.w;
        const auto uv = make_float2(q.y, q.z);
        // Sowilo maps PBRT bottom-left UVs to top-down image rows.
        const auto coords = make_float2(uv.x, 1.f - uv.y);
        const auto lod = log2(max(fp * 7.f, 1.f));
        out.write(i * 3u, sowilo::dsl::image_sample(atlas, id, uv, fp, fp));
        out.write(i * 3u + 1u, if_value(id == 0u,
            [&] { return textures[0]->sample_level(sampler, coords, lod); },
            [&] { return textures[1]->sample_level(sampler, coords, lod); }));
        out.write(i * 3u + 2u, table->sample_level(id, sampler, coords, lod));
    };
    const auto pipeline = check_runes(device.compile(compare));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(input, output), static_cast<unsigned>(queries.size())));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto actual = check_runes(output.download());
    for (unsigned i = 0; i < queries.size(); ++i)
        for (unsigned path : {1u, 2u})
            for (unsigned c = 0; c < 4; ++c) {
                const auto delta = std::abs(actual[3 * i][c] - actual[3 * i + path][c]);
                if (!(delta <= 2e-5f))
                    throw std::runtime_error(std::string(path == 1 ? "Texture2D" : "TextureTable") +
                                             " differs from image_sample for query " + std::to_string(i) +
                                             ", channel " + std::to_string(c) + ", delta " + std::to_string(delta));
            }
    std::cout << queries.size() << " linear RGBA atlas, texture and table samples agree\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
