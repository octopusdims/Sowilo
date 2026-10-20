#include "texture/upload_images.hpp"
#include "texture/prepare_images.hpp"
#include "texture/ranges.hpp"
#include "texture/upload_batch.hpp"

namespace sowilo {
namespace detail {
// Internal entry point: callers validate pixels before reaching here, and keep
// the scene unchanged until all preparation tasks and uploads have joined.
ImageResources upload_validated_images(const runes::Device &device, const std::vector<ImageTexture> &textures,
                                         std::uint32_t bank_size, StartupMetrics *metrics,
                                         UploadBatchOptions options) {
    ImageResources result;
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
        valid(finite(texture.uv_scale) && finite(texture.uv_offset), "invalid image UV transform");
        info[i] = info[image_pixel_owner(textures, i)];
        transforms[i] = {texture.uv_scale[0], texture.uv_scale[1], texture.uv_offset[0], texture.uv_offset[1]};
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

ImageResources upload_images(const runes::Device &device, const std::vector<ImageTexture> &textures,
                               std::uint32_t bank_size, StartupMetrics *metrics,
                               UploadBatchOptions options) {
    (void)prepare_image_statistics(textures, metrics);
    return detail::upload_validated_images(device, textures, bank_size, metrics, options);
}

} // namespace sowilo
