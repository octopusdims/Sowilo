#pragma once

#include "core/math.hpp"
#include "film/filter.hpp"
#include <cstdint>
#include <limits>
#include <optional>

namespace sowilo {

struct FilmSettings {
    std::optional<std::array<std::uint32_t, 2>> resolution;
    float iso{100.f};
    // Zero disables adaptation; otherwise a daylight white point in kelvin.
    float white_balance{};
    float max_component{std::numeric_limits<float>::infinity()};
    FilterSettings filter;
};

// stb_image_write and tinyexr take signed width/height and a row stride of width * image_rgb_channels.
inline constexpr unsigned image_rgb_channels = 3;

[[nodiscard]] inline constexpr bool within_image_encoder_limits(std::uint32_t width, std::uint32_t height) noexcept {
    constexpr auto signed_limit = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    return width <= signed_limit / image_rgb_channels && height <= signed_limit;
}
// Pixel indices and device buffer sizes are addressed with uint32.
[[nodiscard]] inline constexpr bool within_pixel_index_limits(std::uint32_t width, std::uint32_t height) noexcept {
    return std::uint64_t{width} * height <= std::numeric_limits<std::uint32_t>::max();
}

inline void validate_film(const FilmSettings &film) {
    validate_filter(film.filter);
    if (!std::isfinite(film.iso) || !(film.iso / 100.f > 0.f))
        throw std::invalid_argument("film ISO must produce a finite positive scale");
    if (film.white_balance != 0.f &&
        (!std::isfinite(film.white_balance) || film.white_balance < 4000.f || film.white_balance > 25000.f))
        throw std::invalid_argument("film daylight white balance must be zero or in [4000,25000] kelvin");
    if (std::isnan(film.max_component) || film.max_component < 0.f)
        throw std::invalid_argument("film max component must be nonnegative");
    if (film.resolution) {
        const auto [w, h] = *film.resolution;
        if (!w || !h || !within_image_encoder_limits(w, h) || !within_pixel_index_limits(w, h))
            throw std::invalid_argument("film resolution must be positive and fit image/pixel addressing limits");
    }
}

// Linear sRGB primaries with D65 white, in XYZ with Y=1 for white.
inline constexpr std::array<float, 9> xyz_from_rgb{.4123908f,  .35758434f, .18048079f, .212639f,  .71516868f,
                                                   .07219232f, .01933082f, .11919478f, .95053215f};
inline constexpr std::array<double, 9> rgb_from_xyz{3.2409699419,   -1.53738317757, -.498610760293,
                                                    -.969243636281, 1.87596750151,  .0415550574072,
                                                    .055630079697,  -.203976958889, 1.05697151424};

struct FilmResponse {
    float scale{1.f}, max_component{std::numeric_limits<float>::infinity()};
    std::optional<std::array<float, 9>> white_balance;
};
[[nodiscard]] FilmResponse prepare_film_response(const FilmSettings &);

} // namespace sowilo
