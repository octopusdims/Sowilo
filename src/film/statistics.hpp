#pragma once
#include "film/device_film.hpp"
#include <runes/algorithms.hpp>

namespace sowilo {
// Explicitly allocated by the caller. Concurrent encodings require separate
// workspace and outputs; the prepared object retains these buffer bindings.
struct FilmStatisticsWorkspace {
    runes::Buffer<float> luminance, luminance_scratch, luminance_sum;
    runes::Buffer<std::uint32_t> invalid, invalid_scratch, invalid_count;
    static FilmStatisticsWorkspace create(const runes::Device &, std::size_t pixels);
};
class FilmStatistics {
    DeviceFilmView view_;
    runes::algorithms::Prepared map_, luminance_, invalid_;

  public:
    FilmStatistics(const runes::Device &, DeviceFilmView, const FilmStatisticsWorkspace &);
    [[nodiscard]] std::expected<void, runes::Error> encode(runes::CommandEncoder &) const;
};
} // namespace sowilo
