#pragma once

#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "texture/mipmap.hpp"
#include "texture/ranges.hpp"
#include <limits>
#include <unordered_map>

namespace sowilo {

struct GpuImages {
    // Views: {base width, base height, first level, level count}.
    // Levels: {width, height, first texel, encoding: 0=float, 1=linear8, 2=sRGB8;
    // bit 2 marks a packed alpha plane, otherwise coverage is one}.
    runes::Buffer<runes::uint4> info, levels;
    runes::Buffer<runes::float4> transforms, pixels;
    std::vector<runes::Buffer<std::uint32_t>> packed;
    runes::Buffer<float> srgb;
    std::uint32_t bank_size{1u << 27}; // 512 MiB per bank; no multi-GiB descriptor ranges.
};

inline GpuImages upload_images(const runes::Device &device, const std::vector<ImageTexture> &textures,
                               std::uint32_t bank_size = 1u << 27) {
    GpuImages result;
    if (textures.empty()) return result;
    auto valid = [](bool ok, const char *message) {
        if (!ok) throw std::invalid_argument(std::string{"GPU images: "} + message);
    };
    valid(bank_size && bank_size <= (1u << 27), "invalid packed bank size");
    result.bank_size = bank_size;
    std::uint64_t packed_count = 0;
    for (std::uint32_t i = 0; i < textures.size(); ++i) {
        if (image_pixel_owner(textures, i) != i) continue;
        const auto &texture = textures[i];
        const auto &image = texture.image;
        valid(image.width && image.height && texture.pixel_count() == std::uint64_t(image.width) * image.height,
              "invalid image dimensions");
        valid(texture.rgba8.empty() || (image.pixels.empty() && texture.alpha.empty()),
              "image has both packed and floating-point pixels");
        valid(texture.alpha.empty() || texture.alpha.size() == texture.pixel_count(), "image alpha dimensions do not match");
        if (texture.rgba8.empty()) continue;
        auto w = image.width, h = image.height;
        for (;;) {
            packed_count += std::uint64_t(w) * h;
            if (w == 1 && h == 1) break;
            w = std::max(w / 2, 1u); h = std::max(h / 2, 1u);
        }
    }
    valid(packed_count <= std::numeric_limits<std::uint32_t>::max(), "packed atlas exceeds uint32 indexing");
    for (std::uint64_t i = 0; i < packed_count; i += bank_size)
        result.packed.push_back(device.create_buffer<std::uint32_t>(std::min<std::uint64_t>(bank_size, packed_count-i)));
    if (packed_count) result.srgb = check_gpu(device.create_buffer<float>(std::span{srgb_decode_table()}));

    // Bound staging allocations independently of the atlas and largest image.
    auto upload_packed = [&](std::uint32_t offset, std::span<const std::uint32_t> data) {
        while (!data.empty()) {
            const auto bank = offset / bank_size, local = offset % bank_size;
            const auto count = std::min<std::size_t>({data.size(), bank_size-local, 1u << 22});
            runes::CommandEncoder commands;
            check_gpu(commands.upload(result.packed[bank], data.first(count), local));
            check_gpu(check_gpu(device.submit(std::move(commands))).wait());
            offset += static_cast<std::uint32_t>(count); data = data.subspan(count);
        }
    };
    std::vector<runes::uint4> info, levels;
    std::vector<runes::float4> transforms, pixels;
    std::unordered_map<std::uint32_t, runes::uint4> records;
    std::uint32_t packed_offset = 0;
    for (std::uint32_t i = 0; i < textures.size(); ++i) {
        const auto owner = image_pixel_owner(textures, i);
        if (records.contains(owner)) continue;
        const auto &texture = textures[owner];
        const auto &image = texture.image;
        RgbaPixels source{image.width, image.height, std::vector<float>(texture.pixel_count() * 4)};
        for (std::size_t p = 0; p < texture.pixel_count(); ++p) {
            const auto color = texture.pixel(p);
            const auto alpha = texture.coverage(p);
            valid(finite(color) && color.x >= 0 && color.x <= 1 && color.y >= 0 && color.y <= 1 &&
                  color.z >= 0 && color.z <= 1, "image reflectance must be in [0,1]");
            valid(std::isfinite(alpha) && alpha >= 0 && alpha <= 1, "image alpha must be in [0,1]");
            source.pixels[p*4] = color.x; source.pixels[p*4+1] = color.y;
            source.pixels[p*4+2] = color.z; source.pixels[p*4+3] = alpha;
        }
        const auto chain = build_mip_chain(std::move(source));
        valid(levels.size() <= std::numeric_limits<std::uint32_t>::max() - chain.size(), "too many mip levels");
        records.emplace(owner, runes::uint4{image.width, image.height, static_cast<std::uint32_t>(levels.size()),
                                            static_cast<std::uint32_t>(chain.size())});
        for (std::size_t level = 0; level < chain.size(); ++level) {
            const auto &mip = chain[level];
            if (!texture.rgba8.empty()) {
                levels.push_back({mip.width, mip.height, packed_offset,
                    (texture.srgb ? 2u : 1u) | (texture.packed_alpha ? 4u : 0u)});
                if (level == 0) upload_packed(packed_offset, texture.rgba8);
                else {
                    std::vector<std::uint32_t> encoded(mip.pixels.size()/4);
                    for (std::size_t p = 0; p < encoded.size(); ++p) {
                        const auto *v = mip.pixels.data() + 4*p;
                        encoded[p] = encode_byte(v[0], texture.srgb) | (encode_byte(v[1], texture.srgb) << 8u) |
                            (encode_byte(v[2], texture.srgb) << 16u) | (encode_byte(v[3], false) << 24u);
                    }
                    upload_packed(packed_offset, encoded);
                }
                packed_offset += static_cast<std::uint32_t>(mip.pixels.size()/4);
            } else {
                valid(mip.pixels.size()/4 <= std::numeric_limits<std::uint32_t>::max() - pixels.size(), "float atlas too large");
                levels.push_back({mip.width, mip.height, static_cast<std::uint32_t>(pixels.size()), 0u});
                for (std::size_t p = 0; p < mip.pixels.size(); p += 4)
                    pixels.push_back({mip.pixels[p], mip.pixels[p+1], mip.pixels[p+2], mip.pixels[p+3]});
            }
        }
    }
    for (std::uint32_t i = 0; i < textures.size(); ++i) {
        const auto &texture = textures[i];
        valid(std::isfinite(texture.uv_scale.x) && std::isfinite(texture.uv_scale.y) &&
              std::isfinite(texture.uv_offset.x) && std::isfinite(texture.uv_offset.y), "invalid image UV transform");
        info.push_back(records.at(image_pixel_owner(textures, i)));
        transforms.push_back({texture.uv_scale.x, texture.uv_scale.y, texture.uv_offset.x, texture.uv_offset.y});
    }
    result.info = check_gpu(device.create_buffer<runes::uint4>(info));
    result.levels = check_gpu(device.create_buffer<runes::uint4>(levels));
    result.transforms = check_gpu(device.create_buffer<runes::float4>(transforms));
    if (!pixels.empty()) result.pixels = check_gpu(device.create_buffer<runes::float4>(pixels));
    return result;
}

} // namespace sowilo

namespace sowilo::gpu {

inline Float4 image_texel(const GpuImages &images, U offset, U encoding) {
    Float4 result = runes::float4{};
    if (!images.pixels.empty())
        if_(encoding == 0u, [&] { result = images.pixels->read(offset); });
    if (!images.packed.empty()) if_(encoding != 0u, [&] {
        UInt packed = 0u;
        const auto bank = offset / images.bank_size, local = offset % images.bank_size;
        for (unsigned i = 0; i < images.packed.size(); ++i)
            if_(bank == i, [&] { packed = images.packed[i]->read(local); });
        auto decode = [&](U byte) {
            Float value = cast<float>(byte) / 255.f;
            if_((encoding & 3u) == 2u, [&] { value = images.srgb->read(byte); });
            return value;
        };
        Float alpha = 1.f;
        if_((encoding & 4u) != 0u, [&] { alpha = cast<float>(packed >> 24u) / 255.f; });
        result = make_float4(decode(packed & 255u), decode((packed >> 8u) & 255u),
            decode((packed >> 16u) & 255u), alpha);
    });
    return result;
}

// Repeat addressing, bilinear reconstruction, trilinear across the mip chain.
// Image rows are top-down; PBRT UV coordinates put (0,0) at the bottom-left
// corner. The ray-cone footprints select the LOD: a footprint of one source
// texel lands on level 0, doubling per level.
inline Float4 image_level_sample(const GpuImages &images, UInt offset,
                                 UInt width, UInt height, U encoding, F u, F v) {
    const auto x = (u - floor(u)) * cast<float>(width) - .5f;
    const auto y = (v - floor(v)) * cast<float>(height) - .5f;
    const auto fx = x - floor(x), fy = y - floor(y);
    const auto x0 = cast<std::uint32_t>(floor(x) + cast<float>(width)) % width;
    const auto y0 = cast<std::uint32_t>(floor(y) + cast<float>(height)) % height;
    const auto x1 = (x0 + 1u) % width, y1 = (y0 + 1u) % height;
    const auto a = image_texel(images, offset + y0 * width + x0, encoding);
    const auto b = image_texel(images, offset + y0 * width + x1, encoding);
    const auto c = image_texel(images, offset + y1 * width + x0, encoding);
    const auto d = image_texel(images, offset + y1 * width + x1, encoding);
    return scale(scale(a, 1.f - fx) + scale(b, fx), 1.f - fy) + scale(scale(c, 1.f - fx) + scale(d, fx), fy);
}
inline Float4 image_sample(const GpuImages &images, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto info = images.info->read(index);
    const auto transform = images.transforms->read(index);
    const auto width = extract<0>(info), height = extract<1>(info);
    const auto mip_count = extract<3>(info);
    const auto u = extract<0>(uv) * extract<0>(transform) + extract<2>(transform);
    const auto v = 1.f - (extract<1>(uv) * extract<1>(transform) + extract<3>(transform));
    const auto texel_u = maximum(footprint_u * absolute(extract<0>(transform)) * cast<float>(width), 1.f);
    const auto texel_v = maximum(footprint_v * absolute(extract<1>(transform)) * cast<float>(height), 1.f);
    const auto lod = clamp(log2(maximum(texel_u, texel_v)), 0.f, cast<float>(mip_count - 1u));
    const auto lod0 = floor(lod);
    const auto level0 = cast<std::uint32_t>(lod0);
    const auto level1 = cast<std::uint32_t>(minimum(lod0 + 1.f, cast<float>(mip_count - 1u)));
    const auto first = extract<2>(info);
    const auto a = images.levels->read(first + level0);
    const auto b = images.levels->read(first + level1);
    const auto sample0 = image_level_sample(images, extract<2>(a), extract<0>(a), extract<1>(a), extract<3>(a), u, v);
    const auto sample1 = image_level_sample(images, extract<2>(b), extract<0>(b), extract<1>(b), extract<3>(b), u, v);
    return scale(sample0, 1.f - (lod - lod0)) + scale(sample1, lod - lod0);
}
inline Float3 image_color(const GpuImages &images, U index, V2 uv, F footprint_u, F footprint_v) {
    return xyz(image_sample(images, index, uv, footprint_u, footprint_v));
}

} // namespace sowilo::gpu
