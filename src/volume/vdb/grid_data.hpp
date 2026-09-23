#pragma once
#include <cstdint>
#include <vector>

namespace sowilo {

// Device-ready FP32 density serialization with zero background.
struct NanoGridData {
    std::vector<std::uint32_t> words;
    std::uint32_t root_byte{};
};

} // namespace sowilo
