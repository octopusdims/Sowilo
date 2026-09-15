#pragma once
#include "film/gpu_film.hpp"
#include <optional>

namespace sowilo {
struct DisplayStatistics {
    double cpu_ms{};
    std::optional<double> gpu_ms;
    std::size_t downloaded_bytes{}, uploaded_bytes{};
};
// Converts validated linear sums to quantized sRGB in a reusable RGBA32F image.
// Calls complete synchronously; the returned texture is overwritten next time.
class Display {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Display(const runes::Device &, std::uint32_t width, std::uint32_t height);
    ~Display();
    Display(const Display &) = delete;
    Display &operator=(const Display &) = delete;
    [[nodiscard]] const runes::Texture2D<runes::float4> &convert(const GpuFilmView &, float exposure_ev = 0.f);
    [[nodiscard]] DisplayStatistics statistics() const;
};
} // namespace sowilo
