#pragma once
#include "core/math.hpp"
#include <runes/runtime.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sowilo {
template <typename T> T check_runes(std::expected<T, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
inline void check_runes(std::expected<void, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
template <typename T> T check_runes(std::expected<T, runes::Error> value, std::string_view operation) {
    if (!value) throw std::runtime_error(std::string(operation) + ": " + value.error().describe());
    return std::move(*value);
}
inline void check_runes(std::expected<void, runes::Error> value, std::string_view operation) {
    if (!value) throw std::runtime_error(std::string(operation) + ": " + value.error().describe());
}
} // namespace sowilo
