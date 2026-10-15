#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sowilo {
// Scene files and --depth share these bounds. The CLI help text states the same numbers.
inline constexpr std::uint32_t default_path_depth = 4;
inline constexpr std::uint32_t max_path_depth = 1024;
inline constexpr float roulette_min_survival = .05f;
inline constexpr float roulette_full_survival_threshold = .5f;
inline void validate_configured_path_depth(std::uint32_t depth) {
    if (depth > max_path_depth)
        throw std::invalid_argument("must not exceed " + std::to_string(max_path_depth));
}
} // namespace sowilo
