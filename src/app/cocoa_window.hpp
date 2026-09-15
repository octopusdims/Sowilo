#pragma once

#include <runes/presentation/surface.hpp>
#include <memory>
#include <utility>

namespace sowilo {
// AppKit stays behind this bridge; Runes owns the Metal layer and presentation.
// All methods and destruction must run on the main thread.
class CocoaWindow {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    CocoaWindow(std::uint32_t width, std::uint32_t height);
    ~CocoaWindow();
    CocoaWindow(const CocoaWindow &) = delete;
    CocoaWindow &operator=(const CocoaWindow &) = delete;
    [[nodiscard]] runes::NativeSurface surface() const;
    [[nodiscard]] bool open() const;
    [[nodiscard]] bool poll();
    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> framebuffer_size() const;
    void close();
    void resize(std::uint32_t width, std::uint32_t height);
};
} // namespace sowilo
