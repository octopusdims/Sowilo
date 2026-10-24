#pragma once

#include <runes/runtime/context.hpp>

namespace sowilo {
// Registers compiled factories without creating a device. Interpreter is a
// test concern and is deliberately not registered by the application.
void register_native_backends(runes::Context &, unsigned cpu_threads = 0);
[[nodiscard]] std::string_view backend_name(const runes::Device &);
[[nodiscard]] std::string select_backend(const runes::Context &, std::string_view requested);
[[nodiscard]] std::expected<runes::Device, runes::Error> create_backend_device(const runes::Context &,
                                                                               std::string_view selected);
void require_render_capabilities(const runes::DeviceCapabilities &, bool preview, bool trace_surfaces = true);
} // namespace sowilo
