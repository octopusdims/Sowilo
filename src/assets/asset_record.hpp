#pragma once
#include <runes/struct.hpp>
#include <vector>

namespace sowilo {
// NanoVDB retains its binary addressing at the asset boundary.
struct GridStorage {
    std::uint32_t base_byte{}, root_byte{}, word_count{};
    float background{}, minimum{}, maximum{};
    runes::float3 support_lower{}, support_upper{};
};
struct HostAssetTables {
    std::vector<std::uint32_t> words;
    std::vector<GridStorage> assets;
};
} // namespace sowilo
RUNES_STRUCT(sowilo::GridStorage, base_byte, root_byte, word_count, background, minimum, maximum, support_lower,
             support_upper);
