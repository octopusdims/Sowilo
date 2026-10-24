#pragma once

#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include <limits>

namespace sowilo {

struct ImageResources {
    // Views: {base width, base height, first level, level count}.
    // Levels: {width, height, first texel, encoding: 0=float, 1=linear8, 2=sRGB8;
    // bit 2 marks a packed alpha plane, otherwise coverage is one}.
    runes::ImmutableBuffer<runes::uint4> info, levels;
    runes::ImmutableBuffer<runes::float4> transforms;
    // Pixel banks are initialized through bounded asynchronous upload batches.
    // Shader consumers bind them read-only; their contents are not compiler facts.
    runes::Buffer<runes::float4> pixels;
    std::vector<runes::Buffer<std::uint32_t>> packed;
    runes::ImmutableBuffer<float> srgb;
    std::uint32_t bank_size{1u << 27}; // 512 MiB per bank; no multi-GiB descriptor ranges.
};

} // namespace sowilo

namespace sowilo::dsl {

inline Float4 image_texel(const ImageResources &images, U offset, U encoding) {
    Var<runes::float4> result = runes::float4{};
    if (!images.pixels.empty()) if_(encoding == 0u, [&] { result.store(images.pixels->read(offset)); });
    if (!images.packed.empty())
        if_(encoding != 0u, [&] {
            const auto bank = offset / images.bank_size, local = offset % images.bank_size;
            auto read_bank = [&](unsigned i) { return [&, i] { return images.packed[i]->read(local); }; };
            using Candidate = decltype(dispatch_case(0u, read_bank(0u)));
            std::vector<Candidate> banks;
            banks.reserve(images.packed.size());
            for (unsigned i = 0; i < images.packed.size(); ++i) banks.push_back(dispatch_case(i, read_bank(i)));
            const auto packed = dispatch(bank, [] { return UInt{0u}; }, std::span<const Candidate>{banks});
            auto decode = [&](U byte) {
                Var<float> value = cast<float>(byte) / 255.f;
                if_((encoding & 3u) == 2u, [&] { value.store(images.srgb->read(byte)); });
                return value.load();
            };
            Var<float> alpha = 1.f;
            if_((encoding & 4u) != 0u, [&] { alpha.store(cast<float>(packed >> 24u) / 255.f); });
            result.store(make_float4(decode(packed & 255u), decode((packed >> 8u) & 255u),
                                     decode((packed >> 16u) & 255u), alpha.load()));
        });
    return result.load();
}

// Repeat addressing, bilinear reconstruction, trilinear across the mip chain.
// Image rows are top-down; PBRT UV coordinates put (0,0) at the bottom-left
// corner. The ray-cone footprints select the LOD: a footprint of one source
// texel lands on level 0, doubling per level.
inline Float4 image_level_sample(const ImageResources &images, UInt offset, UInt width, UInt height, U encoding, F u,
                                 F v) {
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
inline Float4 image_sample(const ImageResources &images, U index, V2 uv, F footprint_u, F footprint_v) {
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
inline Float3 image_color(const ImageResources &images, U index, V2 uv, F footprint_u, F footprint_v) {
    return xyz(image_sample(images, index, uv, footprint_u, footprint_v));
}

} // namespace sowilo::dsl
