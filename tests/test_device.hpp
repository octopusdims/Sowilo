#pragma once
#include <runes/backends/interpreter.hpp>
#include "app/device.hpp"
#include "core/runes.hpp"
#include <string_view>

namespace sowilo::test {
template <typename T> T require(std::expected<T, runes::Error> value) { return check_runes(std::move(value)); }
inline void require(std::expected<void, runes::Error> value) { check_runes(std::move(value)); }
template <typename Kernel> runes::Kernel inspect_kernel(const Kernel &kernel) {
    if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
    return require(runes::Kernel::create(kernel.recording()));
}
template <typename Kernel> runes::ir::Function executable(const Kernel &kernel) {
    return inspect_kernel(kernel).ir_function();
}
template <typename Kernel> std::vector<runes::CaptureBinding> capture_bindings(const Kernel &kernel) {
    return inspect_kernel(kernel).captures();
}
inline runes::Device device(std::string_view backend) {
    runes::Context context;
    register_native_backends(context);
    require(context.register_backend(
        "interpreter", [] { return std::expected<runes::Device, runes::Error>{runes::interpreter::create_device()}; }));
    return require(create_backend_device(context, backend));
}
} // namespace sowilo::test
