#include "app/device.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#ifdef SOWILO_HAS_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_HAS_METAL
#include <runes/metal.hpp>
#endif

namespace sowilo {
void register_native_backends(runes::Context &context) {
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
}
std::string select_backend(const runes::Context &context, std::string_view requested) {
    if (requested != "auto") return std::string(requested);
    const auto names = context.registered_backends();
    for (const auto name : {"metal", "vulkan"})
        if (std::find(names.begin(), names.end(), name) != names.end()) return name;
    throw std::runtime_error("no rendering backend was built; enable Metal or Vulkan");
}
std::expected<runes::Device, runes::Error> create_backend_device(const runes::Context &context,
                                                                 std::string_view selected) {
    const auto names = context.registered_backends();
    if (std::find(names.begin(), names.end(), selected) == names.end())
        return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
                                            .message = "requested backend was not built: " + std::string(selected)});
    return context.create_device(selected);
}
void require_render_capabilities(const runes::DeviceCapabilities &caps, bool preview, bool trace_surfaces) {
    if (trace_surfaces && !caps.ray_tracing) throw std::runtime_error("backend/device lacks hardware ray tracing");
    if (preview && !caps.presentation)
        throw std::invalid_argument("the selected Runes device does not support window presentation");
}
} // namespace sowilo
