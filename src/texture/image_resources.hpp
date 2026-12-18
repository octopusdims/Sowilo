#pragma once
#include "core/shader.hpp"

#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include <limits>

namespace sowilo {

struct ImageResources {
    bool anisotropic{};
    // Views: {width, height, first level, level count | ((tap limit - 1) << 8)}.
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

inline Float4 image_texel(const ImageResources &images, UInt offset, UInt encoding) {
    Var result = runes::float4{};
    if (!images.pixels.empty())
        $if (encoding == 0u) {
            result = images.pixels->read(offset);
        };
    if (!images.packed.empty())
        $if (encoding != 0u) {
            const auto bank = offset / images.bank_size, local = offset % images.bank_size;
            auto read_bank = [&](unsigned i) { return [&, i] { return images.packed[i]->read(local); }; };
            using Candidate = decltype(dispatch_case(0u, read_bank(0u)));
            std::vector<Candidate> banks;
            banks.reserve(images.packed.size());
            for (unsigned i = 0; i < images.packed.size(); ++i) banks.push_back(dispatch_case(i, read_bank(i)));
            const auto packed = dispatch(bank, []() -> UInt { return 0u; }, std::span<const Candidate>{banks});
            auto decode = [&](UInt byte) -> Float {
                Var value = cast<float>(byte) / 255.f;
                $if ((encoding & 3u) == 2u) {
                    value = images.srgb->read(byte);
                };
                return value;
            };
            Var alpha = 1.f;
            $if ((encoding & 4u) != 0u) {
                alpha = cast<float>(packed >> 24u) / 255.f;
            };
            result = make_float4(decode(packed & 255u), decode((packed >> 8u) & 255u), decode((packed >> 16u) & 255u),
                                 alpha);
        };
    return result;
}

// Repeat addressing, bilinear reconstruction, trilinear across the mip chain.
// Image rows are top-down; PBRT UV coordinates put (0,0) at the bottom-left
// corner. The ray-cone footprints select the LOD: a footprint of one source
// texel lands on level 0, doubling per level.
inline Float4 image_level_sample(const ImageResources &images, UInt offset, UInt width, UInt height, UInt encoding,
                                 Float u, Float v) {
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
    return (a * (1.f - fx) + b * fx) * (1.f - fy) + (c * (1.f - fx) + d * fx) * fy;
}
// Approximate the projected ellipse with a line of trilinear samples along
// its major axis. Widen the minor diameter when capped to prevent undersampling.
inline Float4 image_sample(const ImageResources &images, UInt index, Float2 uv, Float footprint_u, Float footprint_v,
                           Float3 metric = Float3{0.f}) {
    const auto info = images.info->read(index);
    const auto transform = images.transforms->read(index);
    const auto width = info.x, height = info.y;
    const auto mip_count = info.w & 255u;
    const auto u = uv.x * transform.x + transform.z;
    const auto v = 1.f - (uv.y * transform.y + transform.w);
    const auto texel_u = max(footprint_u * abs(transform.x) * cast<float>(width), 1.f);
    const auto texel_v = max(footprint_v * abs(transform.y) * cast<float>(height), 1.f);
    Var diameter = max(texel_u, texel_v);
    Var ratio = 1.f;
    Var step_uv = runes::float2{};
    if (images.anisotropic) {
        const auto limit = (info.w >> 8u) + 1u;
        $if(limit > 1u) {
            const auto sx = transform.x * cast<float>(width);
            const auto sy = -transform.y * cast<float>(height);
            // Curves and standalone UV queries have only axis-aligned widths.
            Var gram = metric;
            $if(metric.x + metric.z <= 0.f) {
                gram = make_float3(footprint_u * footprint_u, 0.f, footprint_v * footprint_v);
            };
            const auto a = gram.x * sx * sx, b = gram.y * sx * sy, d = gram.z * sy * sy;
            const auto scale = max(1.f, max(a, d));
            const auto x = a / scale, y = b / scale, z = d / scale;
            const auto root = sqrt((x - z) * (x - z) + 4.f * y * y);
            const auto major2 = .5f * (x + z + root);
            const auto minor2 = max((x * z - y * y) / max(major2, 1e-30f), 0.f);
            const auto major = sqrt(major2 * scale);
            diameter = max(1.f, max(sqrt(minor2 * scale), major / cast<float>(limit)));
            $if(major > diameter) {
                // Choose the longer eigenvector form to handle axis-aligned footprints.
                Var axis = make_float2(major2 - z, y);
                $if(z > x) { axis = make_float2(y, major2 - x); };
                const auto dir = axis / sqrt(max(dot(axis, axis), 1e-30f));
                step_uv = make_float2(dir.x / cast<float>(width), dir.y / cast<float>(height)) * diameter;
                ratio = min(major / diameter, cast<float>(limit));
            };
        };
    }
    const auto lod = clamp(log2(diameter), 0.f, cast<float>(mip_count - 1u));
    const auto lod0 = floor(lod);
    const auto level0 = cast<std::uint32_t>(lod0);
    const auto level1 = cast<std::uint32_t>(min(lod0 + 1.f, cast<float>(mip_count - 1u)));
    const auto first = info.z;
    const auto a = images.levels->read(first + level0);
    const auto b = images.levels->read(first + level1);
    auto trilinear = [&](Float s, Float t) {
        const auto sample0 = image_level_sample(images, a.z, a.x, a.y, a.w, s, t);
        const auto sample1 = image_level_sample(images, b.z, b.x, b.y, b.w, s, t);
        return sample0 * (1.f - (lod - lod0)) + sample1 * (lod - lod0);
    };
    if (!images.anisotropic) return trilinear(u, v);
    // Keep the outer taps half a step inside the footprint. As the ratio
    // grows from N-1 to N, fade in the center tap for odd N or split the
    // previous center tap for even N. The weights sum to the ratio.
    const auto count = -floor(-ratio);
    const auto taps = cast<std::uint32_t>(count);
    const auto slack = count - ratio;
    Var sum = runes::float4{};
    $for(i, taps) {
        const auto center = cast<float>(i) + .5f - .5f * count;
        const auto offset = center - .5f * slack * clamp(2.f * center, -1.f, 1.f);
        const auto weight = 1.f - slack * max(1.f - abs(center), 0.f);
        sum += trilinear(u + step_uv.x * offset, v + step_uv.y * offset) * weight;
    };
    return sum * (1.f / ratio);
}
inline Float3 image_color(const ImageResources &images, UInt index, Float2 uv, Float footprint_u, Float footprint_v,
                          Float3 metric = Float3{0.f}) {
    return image_sample(images, index, uv, footprint_u, footprint_v, metric).xyz();
}

} // namespace sowilo::dsl
