#pragma once
#include <runes/interpreter.hpp>
#ifdef SOWILO_TEST_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_TEST_METAL
#include <runes/metal.hpp>
#endif
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace sowilo::test {
template<typename T> T require(std::expected<T, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
inline void require(std::expected<void, runes::Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
inline runes::Device device(std::string_view backend) {
    if (backend == "interpreter") return runes::interpreter::create_device();
#ifdef SOWILO_TEST_VULKAN
    if (backend == "vulkan") return require(runes::vulkan::create_device({
        .validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr}));
#endif
#ifdef SOWILO_TEST_METAL
    if (backend == "metal") return require(runes::metal::create_device());
#endif
    throw std::invalid_argument("test backend unavailable");
}
} // namespace sowilo::test
