#pragma once

#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "texture/prepare_images.hpp"
#include "texture/ranges.hpp"
#include "texture/upload_batch.hpp"
#include <limits>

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

namespace detail {
// Internal entry point: callers validate pixels before reaching here, and keep
// the scene unchanged until all preparation tasks and uploads have joined.
inline GpuImages upload_validated_images(const runes::Device &device, const std::vector<ImageTexture> &textures,
                                         std::uint32_t bank_size, StartupMetrics *metrics,
                                         UploadBatchOptions options = {}) {
    GpuImages result;
    if (textures.empty()) return result;
    auto valid = [](bool ok, const char *message) {
        if (!ok) throw std::invalid_argument(std::string{"GPU images: "} + message);
    };
    valid(bank_size && bank_size <= (1u << 27), "invalid packed bank size");
    result.bank_size = bank_size;
    // Fix every atlas address before dispatching preparation tasks.
    std::vector<runes::uint4> info(textures.size()), levels;
    std::vector<runes::float4> transforms(textures.size());
    std::vector<ImagePreparationJob> jobs;
    std::uint64_t packed_count = 0, float_count = 0;
    valid(options.batch_bytes >= sizeof(runes::float4), "upload batch is smaller than one float texel");
    valid(options.max_in_flight > 0 && options.max_in_flight <= 2, "upload requires one or two batch slots");
    valid(options.preparation_tasks > 0 && options.preparation_tasks <= 2, "preparation requires one or two tasks");
    const auto chunk_bytes = std::min(std::size_t{1u << 20}, options.batch_bytes);
    for (std::uint32_t owner = 0; owner < textures.size(); ++owner) {
        if (image_pixel_owner(textures, owner) != owner) continue;
        const auto &image = textures[owner];
        const auto first = levels.size();
        for (auto w = image.image.width, h = image.image.height;;) {
            auto &offset = image.packed_pixels().empty() ? float_count : packed_count;
            const auto encoding =
                image.packed_pixels().empty() ? 0u : (image.srgb ? 2u : 1u) | (image.packed_alpha ? 4u : 0u);
            valid(levels.size() < std::numeric_limits<std::uint32_t>::max(), "too many mip levels");
            const auto size = std::uint64_t(w) * h;
            valid(size <= std::numeric_limits<std::uint32_t>::max() - offset, "atlas exceeds uint32 indexing");
            levels.push_back({w, h, static_cast<std::uint32_t>(offset), encoding});
            offset += size;
            if (w == 1 && h == 1) break;
            w = std::max(w / 2, 1u);
            h = std::max(h / 2, 1u);
        }
        const auto count = static_cast<std::uint32_t>(levels.size() - first);
        info[owner] = {image.image.width, image.image.height, static_cast<std::uint32_t>(first), count};
        jobs.push_back({owner, static_cast<std::uint32_t>(first), count,
                        image_workspace(std::span{levels}.subspan(first, count), chunk_bytes)});
    }
    for (std::uint32_t i = 0; i < textures.size(); ++i) {
        const auto &texture = textures[i];
        valid(std::isfinite(texture.uv_scale.x) && std::isfinite(texture.uv_scale.y) &&
                  std::isfinite(texture.uv_offset.x) && std::isfinite(texture.uv_offset.y),
              "invalid image UV transform");
        info[i] = info[image_pixel_owner(textures, i)];
        transforms[i] = {texture.uv_scale.x, texture.uv_scale.y, texture.uv_offset.x, texture.uv_offset.y};
    }
    TextureUploadBatch uploads{device, metrics, options};
    // Fixed allowance includes queue nodes, command objects, alignment and the
    // process-wide quantization tables. Image source assets and GPU destination
    // atlases are persistent scene memory, not preparation temporaries.
    const auto metadata_bytes = (info.capacity() + levels.capacity()) * sizeof(runes::uint4) +
                                transforms.capacity() * sizeof(runes::float4) +
                                jobs.capacity() * sizeof(ImagePreparationJob) + (2u << 20);
    // Vulkan's serial completion worker signals readiness just before releasing
    // its command/staging storage. Reserve one retiring batch as well: public
    // Submission::wait() guarantees completion, not allocator retirement.
    const auto queue_bytes = std::min(std::size_t{16u << 20}, chunk_bytes * 4);
    valid(metadata_bytes <= options.transient_bytes && queue_bytes <= options.transient_bytes - metadata_bytes,
          "minimum texture upload block exceeds transient budget");
    const auto available = options.transient_bytes - metadata_bytes - queue_bytes;
    const auto copies = 2 * (options.max_in_flight + 1);
    valid(options.batch_bytes <= available / copies, "minimum texture upload block exceeds transient budget");
    const auto retirement_reservation = 2 * options.batch_bytes;
    const auto workspace_limit = available - copies * options.batch_bytes;
    std::size_t largest = 0, second = 0;
    for (const auto &job : jobs) {
        valid(job.workspace <= workspace_limit, "texture row workspace exceeds transient budget");
        if (job.workspace >= largest) {
            second = largest;
            largest = job.workspace;
        } else
            second = std::max(second, job.workspace);
    }
    const auto workspace_reservation =
        std::min(workspace_limit, largest + (options.preparation_tasks == 2 ? second : 0));
    ImagePreparationQueue queue(workspace_reservation, queue_bytes);
    uploads.working_set(metadata_bytes + queue_bytes + workspace_reservation + retirement_reservation);
    if (metrics) metrics->peak("texture_upload_retirement_reserve_bytes", retirement_reservation);
    StartupTimer allocate{metrics, "texture_buffer_allocate"};
    for (std::uint64_t i = 0; i < packed_count; i += bank_size)
        result.packed.push_back(
            device.create_buffer<std::uint32_t>(std::min<std::uint64_t>(bank_size, packed_count - i)));
    if (packed_count) result.srgb = device.create_buffer<float>(srgb_decode_table().size());
    if (float_count) result.pixels = device.create_buffer<runes::float4>(float_count);
    result.info = device.create_buffer<runes::uint4>(info.size());
    result.levels = device.create_buffer<runes::uint4>(levels.size());
    result.transforms = device.create_buffer<runes::float4>(transforms.size());
    allocate.finish();
    queue.run(
        jobs, options.preparation_tasks,
        [&](const ImagePreparationJob &job, auto emit) {
            prepare_image(textures[job.owner], std::span{levels}.subspan(job.first, job.count), chunk_bytes, emit,
                          metrics);
        },
        [&](const ImageUploadChunk &chunk) {
            if (chunk.is_packed) {
                auto offset = chunk.offset;
                auto data = std::span<const std::uint32_t>{chunk.base ? chunk.base : chunk.packed.get(), chunk.size};
                while (!data.empty()) {
                    const auto bank = offset / bank_size, local = offset % bank_size;
                    const auto count = std::min<std::size_t>(data.size(), bank_size - local);
                    uploads.append(result.packed[bank], data.first(count), local);
                    offset += static_cast<std::uint32_t>(count);
                    data = data.subspan(count);
                }
            } else
                uploads.upload(result.pixels, std::span<const runes::float4>{chunk.floating.get(), chunk.size},
                               chunk.offset);
        },
        metrics);
    uploads.working_set(metadata_bytes + retirement_reservation);
    uploads.upload(result.info, std::span<const runes::uint4>{info});
    uploads.upload(result.levels, std::span<const runes::uint4>{levels});
    uploads.upload(result.transforms, std::span<const runes::float4>{transforms});
    if (packed_count) uploads.upload(result.srgb, std::span<const float>{srgb_decode_table()});
    uploads.finish(); // Check every completion before callers can use these buffers.
    return result;
}
} // namespace detail

inline GpuImages upload_images(const runes::Device &device, const std::vector<ImageTexture> &textures,
                               std::uint32_t bank_size = 1u << 27, StartupMetrics *metrics = nullptr,
                               UploadBatchOptions options = {}) {
    (void)prepare_image_statistics(textures, metrics);
    return detail::upload_validated_images(device, textures, bank_size, metrics, options);
}

} // namespace sowilo

namespace sowilo::gpu {

inline Float4 image_texel(const GpuImages &images, U offset, U encoding) {
    Var<runes::float4> result = runes::float4{};
    if (!images.pixels.empty()) if_(encoding == 0u, [&] { result.store(images.pixels->read(offset)); });
    if (!images.packed.empty())
        if_(encoding != 0u, [&] {
            Var<std::uint32_t> packed = 0u;
            const auto bank = offset / images.bank_size, local = offset % images.bank_size;
            for (unsigned i = 0; i < images.packed.size(); ++i)
                if_(bank == i, [&] { packed.store(images.packed[i]->read(local)); });
            auto decode = [&](U byte) {
                Var<float> value = cast<float>(byte) / 255.f;
                if_((encoding & 3u) == 2u, [&] { value.store(images.srgb->read(byte)); });
                return value.load();
            };
            Var<float> alpha = 1.f;
            if_((encoding & 4u) != 0u, [&] { alpha.store(cast<float>(packed.load() >> 24u) / 255.f); });
            result.store(make_float4(decode(packed.load() & 255u), decode((packed.load() >> 8u) & 255u),
                                     decode((packed.load() >> 16u) & 255u), alpha.load()));
        });
    return result.load();
}

// Repeat addressing, bilinear reconstruction, trilinear across the mip chain.
// Image rows are top-down; PBRT UV coordinates put (0,0) at the bottom-left
// corner. The ray-cone footprints select the LOD: a footprint of one source
// texel lands on level 0, doubling per level.
inline Float4 image_level_sample(const GpuImages &images, UInt offset, UInt width, UInt height, U encoding, F u, F v) {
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
