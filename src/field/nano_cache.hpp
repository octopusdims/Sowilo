#pragma once

#include <array>
#include <runes/struct.hpp>

namespace sowilo {
// Traversal cache for the three NanoVDB node levels. This is local query state,
// independent of the file format's offsets and the immutable grid bytes.
struct NanoCacheLevel {
    runes::uint3 key{};
    std::uint32_t node_byte{};
};
struct NanoAccessorState {
    std::array<NanoCacheLevel, 3> levels{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::NanoCacheLevel, key, node_byte);
RUNES_STRUCT(sowilo::NanoAccessorState, levels);
