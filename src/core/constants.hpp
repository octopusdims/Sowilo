#pragma once

namespace sowilo {
inline constexpr float ray_max = 0x1.fffffep127f;
inline constexpr float roulette_min_survival = .05f;
inline constexpr float roulette_max_survival = .95f;
// Standard FP32 error bound after n rounded operations.
constexpr float gamma(unsigned n) { return (n * 0x1p-24f) / (1.f - n * 0x1p-24f); }
} // namespace sowilo
