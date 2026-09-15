#pragma once
#include <runes/interpreter.hpp>
#include "app/device.hpp"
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
    runes::Context context;
    register_native_backends(context);
    require(context.register_backend("interpreter", [] {
        return std::expected<runes::Device, runes::Error>{runes::interpreter::create_device()};
    }));
    return require(create_backend_device(context, backend));
}
} // namespace sowilo::test
