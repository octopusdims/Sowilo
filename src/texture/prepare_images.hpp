#pragma once

#include "core/runes.hpp"
#include "core/startup_metrics.hpp"
#include "texture/image.hpp"
#include "texture/mip_rows.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>

namespace sowilo::detail {

struct ImageUploadChunk {
    std::uint32_t offset{};
    std::size_t size{}, capacity{};
    bool is_packed{};
    std::unique_ptr<std::uint32_t[]> packed;
    std::unique_ptr<runes::float4[]> floating;
    // A base-level view references scene storage, which outlives the joined
    // preparation call. All generated mip chunks own their data.
    const std::uint32_t *base{};
    std::size_t bytes() const { return capacity * (is_packed ? 4 : sizeof(runes::float4)); }
};

struct ImagePreparationJob {
    std::uint32_t owner{}, first{}, count{};
    std::size_t workspace{};
};

inline std::size_t image_chunk_capacity(const runes::uint4 &level, std::size_t chunk_bytes) {
    const auto stride = level[3] ? sizeof(std::uint32_t) : sizeof(runes::float4);
    return std::min(std::size_t(level[0]) * level[1], chunk_bytes / stride);
}

inline std::size_t image_workspace(std::span<const runes::uint4> levels, std::size_t chunk_bytes) {
    std::size_t bytes = MipRows::storage_bytes(levels[0][0], levels[0][1]) + sizeof(ImageUploadChunk) * 33;
    for (unsigned i = levels[0][3] ? 1 : 0; i < levels.size(); ++i)
        bytes += image_chunk_capacity(levels[i], chunk_bytes) * (levels[i][3] ? 4 : sizeof(runes::float4));
    return bytes;
}

template <class Emit>
void prepare_image(const ImageTexture &image, std::span<const runes::uint4> levels, std::size_t chunk_bytes, Emit emit,
                   StartupMetrics *metrics) {
    const auto packed = image.packed_pixels();
    const auto colors = image.float_pixels();
    const auto alpha = image.alpha_pixels();
    const auto &decode = srgb_decode_table();
    const auto &rgb_encoder = byte_quantizer(image.srgb), &alpha_encoder = byte_quantizer(false);
    std::array<ImageUploadChunk, 33> chunks;
    for (unsigned i = 0; i < levels.size(); ++i) {
        chunks[i].offset = levels[i][2];
        chunks[i].is_packed = !packed.empty();
    }
    if (!packed.empty())
        emit(ImageUploadChunk{.offset = levels[0][2], .size = packed.size(), .is_packed = true, .base = packed.data()});
    double encode_ms = 0;
    auto flush = [&](unsigned i) {
        auto &chunk = chunks[i];
        if (!chunk.size) return;
        const auto offset = chunk.offset + static_cast<std::uint32_t>(chunk.size);
        emit(std::move(chunk));
        chunk = {.offset = offset, .is_packed = !packed.empty()};
    };
    MipRows rows(image.image.width, image.image.height);
    auto times = rows.run(
        [&](std::uint32_t y, std::span<float> row) {
            const auto first = std::size_t(y) * image.image.width;
            if (!packed.empty()) {
                for (std::size_t x = 0; x < image.image.width; ++x) {
                    const auto value = packed[first + x];
                    row[x * 4] = image.srgb ? decode[value & 255] : (value & 255) / 255.f;
                    row[x * 4 + 1] = image.srgb ? decode[(value >> 8) & 255] : ((value >> 8) & 255) / 255.f;
                    row[x * 4 + 2] = image.srgb ? decode[(value >> 16) & 255] : ((value >> 16) & 255) / 255.f;
                    row[x * 4 + 3] = image.packed_alpha ? (value >> 24) / 255.f : 1.f;
                }
            } else {
                for (std::size_t x = 0; x < image.image.width; ++x) {
                    const auto v = colors[first + x];
                    row[x * 4] = v[0];
                    row[x * 4 + 1] = v[1];
                    row[x * 4 + 2] = v[2];
                    row[x * 4 + 3] = alpha.empty() ? 1.f : alpha[first + x];
                }
            }
        },
        [&](unsigned i, std::uint32_t, std::span<const float> row) {
            if (!i && !packed.empty()) return;
            auto &chunk = chunks[i];
            while (!row.empty()) {
                const auto start = std::chrono::steady_clock::now();
                if (!chunk.capacity) {
                    chunk.capacity = image_chunk_capacity(levels[i], chunk_bytes);
                    if (chunk.is_packed)
                        chunk.packed = std::make_unique_for_overwrite<std::uint32_t[]>(chunk.capacity);
                    else
                        chunk.floating = std::make_unique_for_overwrite<runes::float4[]>(chunk.capacity);
                }
                const auto count = std::min(row.size() / 4, chunk.capacity - chunk.size);
                if (chunk.is_packed) {
                    for (std::size_t p = 0; p < count; ++p) {
                        const auto *v = row.data() + p * 4;
                        chunk.packed[chunk.size + p] = rgb_encoder(v[0]) | (rgb_encoder(v[1]) << 8) |
                                                       (rgb_encoder(v[2]) << 16) | (alpha_encoder(v[3]) << 24);
                    }
                } else {
                    for (std::size_t p = 0; p < count; ++p) {
                        const auto *v = row.data() + p * 4;
                        chunk.floating[chunk.size + p] = {v[0], v[1], v[2], v[3]};
                    }
                }
                chunk.size += count;
                row = row.subspan(count * 4);
                encode_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                if (chunk.size == chunk.capacity) flush(i);
            }
        });
    for (unsigned i = 0; i < levels.size(); ++i) flush(i);
    if (metrics) {
        metrics->cpu("texture_linear_unpack", times.decode_ms);
        metrics->cpu("mip_filter", times.filter_ms);
        metrics->cpu("mip_encode", encode_ms);
    }
}

// Two producer tasks feed one device-owning consumer. Workspace admission and
// queued/consumer-held data have separate fixed budgets, so producers holding
// row caches can always publish their next chunk. Neither budget grows to fit
// a texture. Cancellation wakes both admission and queue waits before joining.
class ImagePreparationQueue {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<ImageUploadChunk> queue_;
    const std::size_t workspace_limit_, queue_limit_;
    std::size_t workspace_{}, queued_{}, next_{}, alive_{}, active_{};
    std::size_t workspace_peak_{}, queued_peak_{}, active_peak_{};
    double admission_ms_{}, producer_wait_ms_{};
    std::exception_ptr error_;
    bool cancelled_{};
    std::array<std::jthread, 2> threads_;
    void fail(std::exception_ptr error) {
        std::lock_guard lock(mutex_);
        if (!error_) error_ = error;
        cancelled_ = true;
        changed_.notify_all();
    }
    std::optional<ImagePreparationJob> take_job(std::span<const ImagePreparationJob> jobs) {
        std::unique_lock lock(mutex_);
        if (cancelled_ || next_ == jobs.size()) return std::nullopt;
        const auto job = jobs[next_++];
        const auto start = std::chrono::steady_clock::now();
        changed_.wait(lock, [&] { return cancelled_ || job.workspace <= workspace_limit_ - workspace_; });
        admission_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (cancelled_) return std::nullopt;
        workspace_ += job.workspace;
        ++active_;
        workspace_peak_ = std::max(workspace_peak_, workspace_);
        active_peak_ = std::max(active_peak_, active_);
        return job;
    }
    std::optional<ImageUploadChunk> pop() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return error_ || !queue_.empty() || !alive_; });
        if (error_) std::rethrow_exception(error_);
        if (queue_.empty()) return std::nullopt;
        auto chunk = std::move(queue_.front());
        queue_.pop_front();
        return chunk;
    }

  public:
    ImagePreparationQueue(std::size_t workspace_limit, std::size_t queue_limit)
        : workspace_limit_(workspace_limit), queue_limit_(queue_limit) {}
    ImagePreparationQueue(const ImagePreparationQueue &) = delete;
    ImagePreparationQueue &operator=(const ImagePreparationQueue &) = delete;
    ImagePreparationQueue(ImagePreparationQueue &&) = delete;
    ImagePreparationQueue &operator=(ImagePreparationQueue &&) = delete;
    ~ImagePreparationQueue() { cancel(); }
    void cancel() {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
            changed_.notify_all();
        }
        for (auto &thread : threads_)
            if (thread.joinable()) thread.join();
    }
    void push(ImageUploadChunk chunk) {
        const auto start = std::chrono::steady_clock::now();
        const auto bytes = chunk.bytes();
        std::unique_lock lock(mutex_);
        if (bytes > queue_limit_) throw std::invalid_argument("texture chunk exceeds queue budget");
        changed_.wait(lock, [&] { return cancelled_ || (bytes <= queue_limit_ - queued_ && queue_.size() < 64); });
        producer_wait_ms_ +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (cancelled_) throw std::runtime_error("texture preparation cancelled");
        queued_ += bytes;
        queued_peak_ = std::max(queued_peak_, queued_);
        queue_.push_back(std::move(chunk));
        changed_.notify_all();
    }
    template <class Prepare, class Consume>
    void run(std::span<const ImagePreparationJob> jobs, std::size_t tasks, Prepare prepare, Consume consume,
             StartupMetrics *metrics) {
        if (!tasks || tasks > 2) throw std::invalid_argument("texture preparation requires one or two tasks");
        for (const auto &job : jobs)
            if (job.workspace > workspace_limit_)
                throw std::invalid_argument("texture row workspace exceeds transient budget");
        alive_ = std::min(tasks, jobs.size());
        try {
            for (std::size_t t = 0; t < std::min(tasks, jobs.size()); ++t)
                threads_[t] = std::jthread([&] {
                    try {
                        while (const auto job = take_job(jobs)) {
                            prepare(*job, [&](ImageUploadChunk chunk) { push(std::move(chunk)); });
                            std::lock_guard lock(mutex_);
                            workspace_ -= job->workspace;
                            --active_;
                            changed_.notify_all();
                        }
                    } catch (...) {
                        fail(std::current_exception());
                    }
                    std::lock_guard lock(mutex_);
                    --alive_;
                    changed_.notify_all();
                });
            while (auto chunk = pop()) {
                const auto bytes = chunk->bytes();
                consume(*chunk);
                chunk.reset(); // Free before releasing the consumer-held reservation.
                std::lock_guard lock(mutex_);
                queued_ -= bytes;
                changed_.notify_all();
            }
        } catch (...) {
            cancel();
            throw;
        }
        for (auto &thread : threads_)
            if (thread.joinable()) thread.join();
        if (metrics) {
            metrics->peak("texture_mip_working_peak_bytes", workspace_peak_);
            metrics->peak("texture_preparation_queue_peak_bytes", queued_peak_);
            metrics->peak("texture_preparation_tasks_peak", active_peak_);
            metrics->cpu("texture_preparation_admission_wait", admission_ms_);
            metrics->cpu("texture_preparation_queue_wait", producer_wait_ms_);
        }
    }
};

} // namespace sowilo::detail
