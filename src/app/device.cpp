#include "app/device.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#ifdef SOWILO_HAS_CPU
#include <runes/cpu.hpp>
#endif
#ifdef SOWILO_HAS_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_HAS_METAL
#include <runes/metal.hpp>
#endif

namespace sowilo {
namespace {
constexpr std::array backend_preference{"metal", "vulkan", "cpu"};

bool allows_backend_fallback(runes::ErrorCode code) {
    return code == runes::ErrorCode::backend_unavailable || code == runes::ErrorCode::unsupported;
}
}
void register_native_backends(runes::Context &context, unsigned cpu_threads,
                              const std::filesystem::path &cpu_cache, unsigned cpu_vector_width) {
    const auto add = [&](const char *name, runes::Context::DeviceFactory factory) {
        const auto result = context.register_backend(name, std::move(factory));
        if (!result) throw std::logic_error(result.error().describe());
    };
#ifdef SOWILO_HAS_VULKAN
    const bool validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr;
    add("vulkan", [validation] { return runes::vulkan::create_device({.validation = validation}); });
#endif
#ifdef SOWILO_HAS_METAL
    add("metal", [] { return runes::metal::create_device(); });
#endif
    (void)add;
#ifdef SOWILO_HAS_CPU
    add("cpu", [cpu_threads, cpu_cache, cpu_vector_width] {
        return runes::cpu::create_device({.worker_threads = cpu_threads, .cache_directory = cpu_cache,
                                          .vector_width = cpu_vector_width});
    });
#endif
    (void)cpu_threads;
    (void)cpu_cache;
    (void)cpu_vector_width;
}
std::string_view backend_name(const runes::Device &device) {
    switch (device.implementation()->kind()) {
    case runes::detail::BackendKind::cpu:
        return "cpu";
    case runes::detail::BackendKind::metal:
        return "metal";
    case runes::detail::BackendKind::vulkan:
        return "vulkan";
    default:
        throw std::logic_error("application received an unexpected rendering backend");
    }
}
std::string select_backend(const runes::Context &context, std::string_view requested) {
    if (requested != "auto") return std::string(requested);
    const auto names = context.registered_backends();
    for (const auto name : backend_preference)
        if (std::find(names.begin(), names.end(), name) != names.end()) return name;
    throw std::runtime_error("no rendering backend was built; enable Metal, Vulkan or CPU");
}
std::expected<runes::Device, runes::Error> create_backend_device(const runes::Context &context,
                                                                 std::string_view selected) {
    const auto names = context.registered_backends();
    if (selected == "auto") {
        std::string failures;
        for (const auto name : backend_preference) {
            if (std::find(names.begin(), names.end(), name) == names.end()) continue;
            auto created = context.create_device(name);
            if (created && created->capabilities().ray_tracing) return created;
            if (!created && !allows_backend_fallback(created.error().code))
                return created;
            failures +=
                std::string(name) + ": " + (created ? "ray tracing unavailable" : created.error().describe()) + "; ";
        }
        return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
                                            .message = "no usable rendering backend: " + failures});
    }
    if (std::find(names.begin(), names.end(), selected) == names.end())
        return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
                                            .message = "requested backend was not built: " + std::string(selected)});
    return context.create_device(selected);
}
void require_render_capabilities(const runes::DeviceCapabilities &caps, bool preview, bool trace_surfaces) {
    if (trace_surfaces && !caps.ray_tracing) throw std::runtime_error("backend/device lacks ray tracing");
    if (preview && !caps.presentation)
        throw std::invalid_argument("the selected Runes device does not support window presentation");
}
} // namespace sowilo
