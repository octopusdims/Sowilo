#pragma once
#include <cstdint>
#include <vector>

namespace sowilo {

// Device-ready FP32 scalar serialization; fields retain background and tiles.
struct NanoGridData {
    std::vector<std::uint32_t> words;
    std::uint32_t root_byte{};
};

} // namespace sowilo
