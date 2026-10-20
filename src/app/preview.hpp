#pragma once

#include "film/display.hpp"
#include <runes/runtime/device.hpp>
#include <memory>

namespace sowilo {

// All operations, including destruction, run on the window's UI thread.
// Window resizing changes display size only; Film dimensions remain fixed.
class Preview {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    [[nodiscard]] static bool available() noexcept;
    Preview(const runes::Device &, std::uint32_t width, std::uint32_t height);
    ~Preview();
    Preview(const Preview &) = delete;
    Preview &operator=(const Preview &) = delete;
    Preview(Preview &&) = delete;
    Preview &operator=(Preview &&) = delete;
    [[nodiscard]] bool open() const;
    [[nodiscard]] bool poll();
    // True only for an open window with a nonzero framebuffer; UI-thread calls.
    [[nodiscard]] bool drawable_available() const;
    // False means the window is closed/minimized or a drawable is temporarily
    // unavailable. A successful frame is complete before this call returns.
    [[nodiscard]] bool present(const DeviceFilmView &, ToneSettings = {});
    void close();
    void resize(std::uint32_t window_width, std::uint32_t window_height);
};

} // namespace sowilo
