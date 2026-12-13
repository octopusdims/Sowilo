#pragma once
#include "core/discrete.hpp"
namespace sowilo::dsl {
inline UInt select_uniform_light(std::uint32_t count, UInt raw) { return sample_uniform_index(count, raw); }
} // namespace sowilo::dsl
