#pragma once

namespace sowilo {
inline constexpr float ray_max = 0x1.fffffep127f;
// Standard FP32 error bound after n rounded operations.
constexpr float gamma(unsigned n) { return (n * 0x1p-24f) / (1.f - n * 0x1p-24f); }
} // namespace sowilo
