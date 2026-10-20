#include "app/preview.hpp"
#include "core/runes.hpp"
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef SOWILO_PREVIEW_WINDOW
#include <runes/gui/window.hpp>
#endif

namespace sowilo {
namespace {
void valid_size(std::uint32_t width, std::uint32_t height) {
    if (!width || !height || width > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
        height > static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("preview dimensions must be positive and fit the native window size");
}
} // namespace

#ifdef SOWILO_PREVIEW_WINDOW
struct Preview::Impl {
    // Declaration order keeps the native window alive until every Runes
    // presentation resource has been destroyed.
    runes::Window window;
    runes::Stream stream;
    runes::Swapchain swapchain;
    std::unique_ptr<Display> display;
    std::uint32_t width, height;

    Impl(const runes::Device &device, std::uint32_t w, std::uint32_t h)
        : window{{.title = "Sowilo", .size = {w, h}}}, stream{check_runes(device.default_stream())},
          swapchain{check_runes(device.create_swapchain(window.surface(), {.width = w, .height = h}))}, width{w},
          height{h} {
        // Paint the initial software frame and map Wayland before compilation.
        runes::Window::poll_events();
        display = std::make_unique<Display>(device, w, h);
    }
};

bool Preview::available() noexcept { return true; }
Preview::Preview(const runes::Device &device, std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    if (!device.valid() || !device.capabilities().presentation)
        throw std::invalid_argument("the selected Runes device does not support window presentation");
    impl_ = std::make_unique<Impl>(device, width, height);
}
Preview::~Preview() = default;
bool Preview::open() const { return impl_ && !impl_->window.should_close(); }
bool Preview::poll() {
    if (!impl_) return false;
    runes::Window::poll_events();
    if (impl_->window.key_pressed(runes::WindowKey::escape)) impl_->window.request_close();
    return open();
}
bool Preview::drawable_available() const {
    if (!open()) return false;
    const auto [width, height] = impl_->window.framebuffer_size();
    return width && height;
}
bool Preview::present(const DeviceFilmView &film, ToneSettings settings) {
    if (!open()) return false;
    if (film.width() != impl_->width || film.height() != impl_->height)
        throw std::invalid_argument("preview Film dimensions differ from the fixed render resolution");
    const auto [width, height] = impl_->window.framebuffer_size();
    if (!width || !height) return false;
    if (impl_->swapchain.options().width != width || impl_->swapchain.options().height != height)
        check_runes(impl_->swapchain.resize(width, height));

    runes::CommandEncoder commands;
    const auto &image = impl_->display->record(commands, film, settings);
    // A missing drawable discards the unsubmitted conversion as well.
    if (!check_runes(commands.present(impl_->swapchain, image))) return false;
    check_runes(check_runes(impl_->stream.submit(std::move(commands))).wait());
    return true;
}
void Preview::close() {
    if (impl_) impl_->window.request_close();
}
void Preview::resize(std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    if (open()) impl_->window.resize({width, height});
}
#else
struct Preview::Impl {};
bool Preview::available() noexcept { return false; }
Preview::Preview(const runes::Device &, std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    throw std::runtime_error("window preview is unavailable in this build; enable SOWILO_BUILD_PREVIEW "
                             "with Metal on macOS or CPU/Vulkan and GLFW on Windows/Linux.");
}
Preview::~Preview() = default;
bool Preview::open() const { return false; }
bool Preview::poll() { return false; }
bool Preview::drawable_available() const { return false; }
bool Preview::present(const DeviceFilmView &, ToneSettings) { return false; }
void Preview::close() {}
void Preview::resize(std::uint32_t width, std::uint32_t height) { valid_size(width, height); }
#endif
} // namespace sowilo
