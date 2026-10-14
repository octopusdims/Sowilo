#pragma once
#include "film/film.hpp"
#include <cstdint>
#include <vector>

namespace sowilo {
[[nodiscard]] std::vector<std::uint8_t> diagnostic_pixels(const Film &film);
}
