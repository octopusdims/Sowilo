#include "app/preview.hpp"
#include "core/runes.hpp"
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef SOWILO_PREVIEW_WINDOW
#include <runes/window.hpp>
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
    std::optional<runes::Stream> stream;
    std::optional<runes::Swapchain> swapchain;
    std::unique_ptr<Display> display;
    bool software;
    std::vector<std::uint8_t> pixels;
    std::uint32_t width, height;

    Impl(const runes::Device &device, std::uint32_t w, std::uint32_t h)
        : window{{.title = "Sowilo", .size = {w, h}}},
          software{device.implementation()->kind() == runes::detail::BackendKind::cpu}, width{w}, height{h} {
        if (software) {
            pixels.resize(std::size_t(w) * h * 4, 0);
            // Map a software Wayland window before the first render batch.
            (void)check_gpu(window.present_rgba8(pixels, {w, h}));
        } else {
            stream = check_gpu(device.default_stream());
            swapchain = check_gpu(device.create_swapchain(window.surface(), {.width = w, .height = h}));
            display = std::make_unique<Display>(device, w, h);
        }
    }
};

bool Preview::available() noexcept { return true; }
Preview::Preview(const runes::Device &device, std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    if (!device.valid() ||
        (!device.capabilities().presentation && device.implementation()->kind() != runes::detail::BackendKind::cpu))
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
bool Preview::present(const GpuFilmView &film, ToneSettings settings) {
    if (!open()) return false;
    if (film.width() != impl_->width || film.height() != impl_->height)
        throw std::invalid_argument("preview Film dimensions differ from the fixed render resolution");
    const auto [width, height] = impl_->window.framebuffer_size();
    if (!width || !height) return false;
    if (impl_->software) {
        const auto rgb = display_pixels(film.download(), settings);
        for (std::size_t i = 0; i < rgb.size() / 3; ++i) {
            std::copy_n(rgb.data() + i * 3, 3, impl_->pixels.data() + i * 4);
            impl_->pixels[i * 4 + 3] = 255;
        }
        return check_gpu(impl_->window.present_rgba8(impl_->pixels, {impl_->width, impl_->height}));
    }
    if (impl_->swapchain->options().width != width || impl_->swapchain->options().height != height)
        check_gpu(impl_->swapchain->resize(width, height));

    runes::CommandEncoder commands;
    const auto &image = impl_->display->record(commands, film, settings);
    // A missing drawable discards the unsubmitted conversion as well.
    if (!check_gpu(commands.present(*impl_->swapchain, image))) return false;
    check_gpu(check_gpu(impl_->stream->submit(std::move(commands))).wait());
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
bool Preview::present(const GpuFilmView &, ToneSettings) { return false; }
void Preview::close() {}
void Preview::resize(std::uint32_t width, std::uint32_t height) { valid_size(width, height); }
#endif
} // namespace sowilo
