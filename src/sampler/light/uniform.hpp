#pragma once
#include "core/discrete.hpp"
namespace sowilo::gpu {
inline UInt select_uniform_light(std::uint32_t count, U raw) { return sample_uniform_index(count, raw); }
} // namespace sowilo::gpu
