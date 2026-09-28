#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace sowilo {

struct MipRowTimes {
    double decode_ms{}, filter_ms{};
};

// Pulling the last 1x1 row visits every source row in increasing order. Odd
// reductions overlap by one row; three rows per level suffice without ever
// reading quantized output back into the filter. The caller consumes each row
// synchronously and may retain an encoded copy, but not a reference to the row.
class MipRows {
    struct Level {
        std::uint32_t width{}, height{};
        std::array<std::uint32_t, 3> tags{~0u, ~0u, ~0u};
        std::unique_ptr<float[]> rows;
    };
    std::array<Level, 33> levels_;
    unsigned count_{};
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    template <class Read, class Emit>
    const float *row(unsigned index, std::uint32_t y, Read &read, Emit &emit, MipRowTimes &times) {
        auto &level = levels_[index];
        auto *target = level.rows.get() + std::size_t(y % 3) * level.width * 4;
        if (level.tags[y % 3] == y) return target;
        if (!index) {
            const auto start = Clock::now();
            read(y, std::span<float>{target, std::size_t(level.width) * 4});
            times.decode_ms += elapsed(start);
        } else {
            const auto &src = levels_[index - 1];
            const auto width = level.width, height = level.height;
            const double y0 = double(y) * src.height / height, y1 = double(y + 1) * src.height / height;
            const auto first_y = static_cast<std::uint32_t>(y0);
            std::array<const float *, 3> inputs{};
            for (auto sy = first_y; sy < std::ceil(y1); ++sy)
                inputs[sy - first_y] = row(index - 1, sy, read, emit, times);
            const auto start = Clock::now();
            std::fill_n(target, std::size_t(width) * 4, 0.f);
            for (std::uint32_t x = 0; x < width; ++x) {
                const double x0 = double(x) * src.width / width, x1 = double(x + 1) * src.width / width;
                auto *pixel_out = target + std::size_t(x) * 4;
                // Keep these expressions and the sy/sx/channel accumulation
                // order identical to build_mip_chain, including double weights.
                for (auto sy = first_y; sy < std::ceil(y1); ++sy)
                    for (auto sx = static_cast<std::uint32_t>(x0); sx < std::ceil(x1); ++sx) {
                        const auto overlap_x = std::min(x1, double(sx + 1)) - std::max(x0, double(sx));
                        const auto overlap_y = std::min(y1, double(sy + 1)) - std::max(y0, double(sy));
                        const auto weight = static_cast<float>(overlap_x * overlap_y / ((x1 - x0) * (y1 - y0)));
                        const auto *pixel = inputs[sy - first_y] + std::size_t(sx) * 4;
                        for (unsigned c = 0; c < 4; ++c) pixel_out[c] += weight * pixel[c];
                    }
            }
            times.filter_ms += elapsed(start);
        }
        level.tags[y % 3] = y;
        emit(index, y, std::span<const float>{target, std::size_t(level.width) * 4});
        return target;
    }

  public:
    static std::size_t storage_bytes(std::uint32_t width, std::uint32_t height) {
        if (!width || !height) throw std::invalid_argument("invalid mip source dimensions");
        std::size_t bytes = sizeof(MipRows);
        for (;;) {
            bytes += std::size_t(width) * std::min(height, 3u) * 4 * sizeof(float);
            if (width == 1 && height == 1) return bytes;
            width = std::max(width / 2, 1u);
            height = std::max(height / 2, 1u);
        }
    }
    MipRows(std::uint32_t width, std::uint32_t height) {
        (void)storage_bytes(width, height);
        for (;;) {
            auto &level = levels_[count_++];
            level.width = width;
            level.height = height;
            level.rows = std::make_unique_for_overwrite<float[]>(std::size_t(width) * std::min(height, 3u) * 4);
            if (width == 1 && height == 1) break;
            width = std::max(width / 2, 1u);
            height = std::max(height / 2, 1u);
        }
    }
    template <class Read, class Emit> MipRowTimes run(Read read, Emit emit) {
        MipRowTimes times;
        row(count_ - 1, 0, read, emit, times);
        return times;
    }
};

} // namespace sowilo
