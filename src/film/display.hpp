#pragma once
#include "film/device_film.hpp"
#include <optional>

namespace sowilo {
struct DisplayStatistics {
    double cpu_ms{};
    std::optional<double> gpu_ms;
    std::size_t downloaded_bytes{}, uploaded_bytes{};
};
// Converts completed linear sums to quantized sRGB in a reusable RGBA32F image.
// The returned texture is overwritten by the next conversion.
class Display {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    Display(const runes::Device &, std::uint32_t width, std::uint32_t height);
    ~Display();
    Display(const Display &) = delete;
    Display &operator=(const Display &) = delete;
    Display(Display &&) = delete;
    Display &operator=(Display &&) = delete;
    // Submit these commands before updating the film; wait or order subsequent
    // reads/writes in the same stream. Discarding the encoder is also safe.
    [[nodiscard]] const runes::Texture2D<runes::float4> &record(runes::CommandEncoder &, const DeviceFilmView &,
                                                                ToneSettings = {});
    // Synchronous convenience for standalone display and download callers.
    [[nodiscard]] const runes::Texture2D<runes::float4> &convert(const DeviceFilmView &, ToneSettings = {});
    [[nodiscard]] DisplayStatistics statistics() const;
};
} // namespace sowilo
