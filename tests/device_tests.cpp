#include "app/device.hpp"
#include <runes/interpreter.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <typename F> void rejects(F f, const char *expected) {
    try {
        f();
    } catch (const std::exception &e) {
        check(std::string(e.what()) == expected, "device policy changed its diagnostic");
        return;
    }
    throw std::runtime_error("device policy accepted unavailable capabilities");
}
} // namespace
int main() {
    try {
        using namespace sowilo;
        runes::Context context;
        rejects([&] { (void)select_backend(context, "auto"); },
                "no rendering backend was built; enable Metal, Vulkan or CPU");
        auto missing = create_backend_device(context, "metal");
        check(!missing && missing.error().code == runes::ErrorCode::backend_unavailable &&
                  missing.error().message == "requested backend was not built: metal",
              "missing factory diagnostic changed");
        check(select_backend(context, "metal") == "metal", "explicit backend was replaced");
        unsigned calls = 0;
        check(context
                  .register_backend("vulkan",
                                    [&] {
                                        ++calls;
                                        return std::expected<runes::Device, runes::Error>{
                                            runes::interpreter::create_device()};
                                    })
                  .has_value(),
              "register vulkan");
        check(select_backend(context, "auto") == "vulkan" && calls == 0, "selection created a device");
        check(context
                  .register_backend("metal",
                                    [] {
                                        return std::expected<runes::Device, runes::Error>{std::unexpected(runes::Error{
                                            .code = runes::ErrorCode::unsupported, .message = "test factory failure"})};
                                    })
                  .has_value(),
              "register metal");
        check(select_backend(context, "auto") == "metal", "native preference changed");
        auto failure = create_backend_device(context, "metal");
        check(!failure && failure.error().message == "test factory failure" && calls == 0,
              "failed selection fell back or lost its error");
        check(create_backend_device(context, "vulkan").has_value() && calls == 1, "explicit factory was not used");
        unsigned cpu_calls = 0;
        check(context
                  .register_backend("cpu",
                                    [&] {
                                        ++cpu_calls;
                                        return std::expected<runes::Device, runes::Error>{
                                            std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
                                                                         .message = "CPU test unavailable"})};
                                    })
                  .has_value(),
              "register CPU fallback");
        const auto unavailable = create_backend_device(context, "auto");
        check(!unavailable && calls == 2 && cpu_calls == 1 &&
                  unavailable.error().message.find("ray tracing unavailable") != std::string::npos &&
                  unavailable.error().message.find("CPU test unavailable") != std::string::npos,
              "automatic selection tries CPU after unsupported or incapable GPUs");
        runes::Context broken;
        check(broken
                  .register_backend("vulkan",
                                    [] {
                                        return std::expected<runes::Device, runes::Error>{
                                            std::unexpected(runes::Error{.code = runes::ErrorCode::execution_failed,
                                                                         .message = "device initialization failed"})};
                                    })
                  .has_value(),
              "register broken device");
        check(broken
                  .register_backend("cpu",
                                    [&] {
                                        ++cpu_calls;
                                        return std::expected<runes::Device, runes::Error>{
                                            runes::interpreter::create_device()};
                                    })
                  .has_value(),
              "register fallback after broken device");
        const auto broken_result = create_backend_device(broken, "auto");
        check(!broken_result && broken_result.error().code == runes::ErrorCode::execution_failed && cpu_calls == 1,
              "unexpected backend errors must retain their diagnostic");
        runes::DeviceCapabilities caps{};
        rejects([&] { require_render_capabilities(caps, false); }, "backend/device lacks ray tracing");
        require_render_capabilities(caps, false, false);
        rejects([&] { require_render_capabilities(caps, true, false); },
                "the selected Runes device does not support window presentation");
        caps.ray_tracing = true;
        require_render_capabilities(caps, false);
        require_render_capabilities(caps, true, true, true);
        rejects([&] { require_render_capabilities(caps, true); },
                "the selected Runes device does not support window presentation");
        caps.presentation = true;
        require_render_capabilities(caps, true);
        runes::Context native;
        register_native_backends(native);
        const auto registered = native.registered_backends();
        check(std::find(registered.begin(), registered.end(), "interpreter") == registered.end(),
              "application registered a test backend");
        std::cout << "Backend registration, selection, failures and render requirements passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
