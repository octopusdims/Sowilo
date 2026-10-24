#pragma once
#include "core/runes.hpp"
#include <cstdint>

namespace sowilo::dsl::volume {
// Preserve the volume algorithm's bounded cache and overflow policy. Runes
// records this exact host extent, so no template bucket rounding is necessary.
inline unsigned runtime_storage_capacity(std::uint32_t count) { return count == 0u ? 1u : count < 64u ? count : 64u; }
} // namespace sowilo::dsl::volume
