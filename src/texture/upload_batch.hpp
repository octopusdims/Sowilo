#pragma once

#include "core/runes.hpp"
#include "core/startup_metrics.hpp"
#include <algorithm>
#include <deque>
#include <limits>

namespace sowilo {

struct UploadBatchOptions {
    std::size_t batch_bytes{32u << 20};
    std::size_t max_in_flight{2};
    std::size_t transient_bytes{256u << 20};
    std::size_t max_commands{256};
    std::size_t preparation_tasks{2};
};

// Uses only the public Runes transfer API. CommandEncoder owns one copy and the
// native backend needs a staging copy. Reserve both before recording a batch.
class TextureUploadBatch {
    struct Flight {
        runes::Submission submission;
        std::size_t bytes;
    };
    const runes::Device &device_;
    StartupMetrics *metrics_;
    UploadBatchOptions options_;
    runes::CommandEncoder commands_;
    std::deque<Flight> flights_;
    runes::Buffer<std::uint32_t> target_;
    std::vector<std::uint32_t> pending_;
    std::size_t offset_{}, recorded_{}, command_count_{}, flight_bytes_{}, working_bytes_{};
    bool finished_{};

    [[nodiscard]] std::size_t payload() const { return recorded_ + pending_.size() * 4; }
    void peaks(std::size_t recording) {
        if (!metrics_) return;
        metrics_->peak("texture_upload_payload_peak_bytes", flight_bytes_);
        metrics_->peak("texture_upload_in_flight_peak", flights_.size());
        metrics_->peak("texture_upload_transient_peak_bytes", 2 * flight_bytes_ + recording);
        metrics_->peak("texture_preparation_peak_bytes", working_bytes_ + 2 * flight_bytes_ + recording);
        metrics_->peak("texture_preparation_reservation_peak_bytes", working_bytes_);
        metrics_->peak("texture_preparation_budget_bytes", options_.transient_bytes);
    }
    void complete_oldest(bool budget) {
        const auto &flight = flights_.front();
        const auto blocking = !flight.submission.ready();
        if (metrics_) {
            metrics_->count("texture_upload_completion_checks");
            if (blocking) {
                metrics_->count("texture_upload_waits");
                if (budget) metrics_->count("texture_upload_budget_waits");
            }
        }
        StartupTimer wait{metrics_, "texture_upload_wait"};
        auto profile = flight.submission.profile();
        wait.finish();
        flight_bytes_ -= flight.bytes;
        flights_.pop_front();
        const auto completed = check_gpu(std::move(profile));
        if (metrics_ && completed.gpu_ms) metrics_->gpu("texture_upload", *completed.gpu_ms);
    }
    void reap() {
        while (!flights_.empty() && flights_.front().submission.ready()) complete_oldest(false);
    }
    void reserve_batch() {
        if (payload()) return;
        reap();
        // A recording batch occupies a slot too, including both copies that
        // will coexist during submit. Never record a third batch behind two.
        const auto flight_budget = (options_.transient_bytes - working_bytes_) / 2 - options_.batch_bytes;
        while (!flights_.empty() && (flights_.size() >= options_.max_in_flight || flight_bytes_ > flight_budget))
            complete_oldest(true);
    }
    void flush_pending() {
        if (pending_.empty()) return;
        StartupTimer record{metrics_, "texture_upload_record"};
        check_gpu(commands_.upload(target_, std::span<const std::uint32_t>{pending_}, offset_));
        recorded_ += pending_.size() * 4;
        ++command_count_;
        if (metrics_) metrics_->count("texture_upload_commands");
        peaks(recorded_ + pending_.capacity() * 4);
        std::vector<std::uint32_t>{}.swap(pending_);
        target_ = {};
    }
    template <runes::DslPrimitive T>
    void validate(const runes::Buffer<T> &target, std::span<const T> values, std::size_t offset) const {
        if (finished_) throw std::logic_error("texture upload batch is already finished");
        if (!target.state() || target.state()->device_id != device_.id())
            throw std::invalid_argument("texture upload requires a buffer from this device");
        if (offset > target.size() || values.size() > target.size() - offset)
            throw std::out_of_range("texture upload range is out of bounds");
        if (options_.batch_bytes < sizeof(T))
            throw std::invalid_argument("texture upload batch is smaller than one element");
    }

  public:
    explicit TextureUploadBatch(const runes::Device &device, StartupMetrics *metrics = nullptr,
                                UploadBatchOptions options = {})
        : device_{device}, metrics_{metrics}, options_{options} {
        if (!options.batch_bytes || options.batch_bytes % 4 || !options.max_in_flight || !options.max_commands ||
            options.batch_bytes > std::numeric_limits<std::size_t>::max() / 4 ||
            options.transient_bytes < 2 * options.batch_bytes)
            throw std::invalid_argument("invalid texture upload budget");
    }
    TextureUploadBatch(const TextureUploadBatch &) = delete;
    TextureUploadBatch &operator=(const TextureUploadBatch &) = delete;
    TextureUploadBatch(TextureUploadBatch &&) = delete;
    TextureUploadBatch &operator=(TextureUploadBatch &&) = delete;
    ~TextureUploadBatch() {
        // Unsubmitted commands can be discarded. Submitted resources must stay
        // alive even when preparation fails; finish() is the error-reporting join.
        for (const auto &flight : flights_) (void)flight.submission.wait();
    }
    void working_set(std::size_t bytes) {
        if (bytes > options_.transient_bytes - 2 * options_.batch_bytes)
            throw std::invalid_argument("texture preparation exceeds the transient budget");
        working_bytes_ = bytes;
        reap();
        const auto flight_budget =
            (options_.transient_bytes - working_bytes_) / 2 - (payload() ? options_.batch_bytes : 0);
        while (!flights_.empty() && flight_bytes_ > flight_budget) complete_oldest(true);
        peaks(recorded_ + pending_.capacity() * 4);
    }
    // Adjacent packed intervals (including small mip levels) become one copy.
    void append(runes::Buffer<std::uint32_t> &target, std::span<const std::uint32_t> values, std::size_t offset = 0) {
        validate(target, values, offset);
        while (!values.empty()) {
            if (!pending_.empty() && (target_.state() != target.state() || offset != offset_ + pending_.size())) {
                flush_pending();
                if (command_count_ >= options_.max_commands) submit();
            }
            reserve_batch();
            const auto count = std::min(values.size(), (options_.batch_bytes - payload()) / 4);
            if (pending_.empty() && count * 4 == options_.batch_bytes - recorded_) {
                // Large spans already fill a batch: avoid a coalescing copy.
                upload(target, values.first(count), offset);
            } else {
                StartupTimer record{metrics_, "texture_upload_record"};
                if (pending_.empty()) {
                    target_ = target;
                    offset_ = offset;
                    pending_.reserve((options_.batch_bytes - recorded_) / 4);
                }
                pending_.insert(pending_.end(), values.begin(), values.begin() + count);
                peaks(recorded_ + pending_.capacity() * 4);
                record.finish();
                if (payload() == options_.batch_bytes) submit();
            }
            offset += count;
            values = values.subspan(count);
        }
    }
    // Metadata and float atlases share the same budget, queue and completion join.
    template <runes::DslPrimitive T>
    void upload(runes::Buffer<T> &target, std::span<const T> values, std::size_t offset = 0) {
        validate(target, values, offset);
        if (values.empty()) return;
        flush_pending();
        while (!values.empty()) {
            if (command_count_ >= options_.max_commands || options_.batch_bytes - recorded_ < sizeof(T)) submit();
            reserve_batch();
            const auto count = std::min(values.size(), (options_.batch_bytes - recorded_) / sizeof(T));
            StartupTimer record{metrics_, "texture_upload_record"};
            check_gpu(commands_.upload(target, values.first(count), offset));
            recorded_ += count * sizeof(T);
            ++command_count_;
            if (metrics_) metrics_->count("texture_upload_commands");
            peaks(recorded_);
            record.finish();
            offset += count;
            values = values.subspan(count);
            if (recorded_ == options_.batch_bytes || command_count_ >= options_.max_commands) submit();
        }
    }
    void submit() {
        flush_pending();
        if (!recorded_) return;
        peaks(2 * recorded_);
        // Allocate tracking storage before native submission. Once accepted,
        // the batch must be drained even if timing/accounting later throws.
        flights_.push_back({{}, recorded_});
        StartupTimer submit{metrics_, "texture_upload_submit"};
        try {
            flights_.back().submission = check_gpu(device_.submit(std::move(commands_)));
        } catch (...) {
            flights_.pop_back();
            throw;
        }
        flight_bytes_ += recorded_;
        const auto bytes = std::exchange(recorded_, 0);
        command_count_ = 0;
        commands_ = {};
        submit.finish();
        if (metrics_) {
            metrics_->count("texture_upload_bytes", bytes);
            metrics_->count("texture_upload_submissions");
        }
        peaks(0);
    }
    void finish() {
        submit();
        while (!flights_.empty()) complete_oldest(false);
        finished_ = true;
    }
};

} // namespace sowilo
