#pragma once
#include "core/math.hpp"
#include <runes/runtime.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sowilo {
template <typename T> T check_gpu(std::expected<T, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
inline void check_gpu(std::expected<void, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
template <typename T> T check_gpu(std::expected<T, runes::Error> value, std::string_view operation) {
    if (!value) throw std::runtime_error(std::string(operation) + ": " + value.error().describe());
    return std::move(*value);
}
inline void check_gpu(std::expected<void, runes::Error> value, std::string_view operation) {
    if (!value) throw std::runtime_error(std::string(operation) + ": " + value.error().describe());
}
inline runes::float3 to_runes(Vec3 v) { return {v.x, v.y, v.z}; }
inline Vec3 from_runes(runes::float3 v) { return {v[0], v[1], v[2]}; }
} // namespace sowilo
