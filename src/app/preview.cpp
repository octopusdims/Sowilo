#include "app/preview.hpp"
#include "core/runes.hpp"
#include <limits>
#include <stdexcept>
#ifdef SOWILO_PREVIEW_GLFW
#include "runes/examples/platform/glfw_window.hpp"
#endif

namespace sowilo {
namespace {
void valid_size(std::uint32_t width, std::uint32_t height) {
    if (!width || !height || width > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
        height > static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("preview dimensions must be positive and fit the native window size");
}
} // namespace

#ifdef SOWILO_PREVIEW_GLFW
struct Preview::Impl {
    // Declaration order keeps the native window alive until every Runes
    // presentation resource has been destroyed.
    runes::examples::GlfwWindow window;
    runes::Stream stream;
    runes::Swapchain swapchain;
    runes::Texture2D<runes::float4> image;
    std::uint32_t width, height;

    Impl(const runes::Device &device, std::uint32_t w, std::uint32_t h)
        : window{static_cast<int>(w), static_cast<int>(h), "Sowilo"},
          stream{check_gpu(device.create_stream())},
          swapchain{check_gpu(device.create_swapchain(window.surface(), {.width = w, .height = h}))},
          image{device.create_texture2d<runes::float4>(w, h)}, width{w}, height{h} {
        glfwSetKeyCallback(window.get(), [](GLFWwindow *window, int key, int, int action, int) {
            if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) glfwSetWindowShouldClose(window, GLFW_TRUE);
        });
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
bool Preview::open() const { return impl_ && !glfwWindowShouldClose(impl_->window.get()); }
bool Preview::poll() {
    glfwPollEvents();
    return open();
}
bool Preview::present(const Film &film, float exposure_ev) {
    if (!open()) return false;
    if (film.width() != impl_->width || film.height() != impl_->height)
        throw std::invalid_argument("preview Film dimensions differ from the fixed render resolution");
    int width{}, height{};
    glfwGetFramebufferSize(impl_->window.get(), &width, &height);
    if (width <= 0 || height <= 0) return false;
    if (impl_->swapchain.options().width != static_cast<unsigned>(width) ||
        impl_->swapchain.options().height != static_cast<unsigned>(height))
        check_gpu(impl_->swapchain.resize(static_cast<unsigned>(width), static_cast<unsigned>(height)));

    // PNG and preview share the exact exposure/tonemap/sRGB/8-bit quantization.
    // Runes presents this texture directly into an UNORM swapchain attachment;
    // it does not apply another linear-to-sRGB transfer.
    const auto bytes = display_pixels(film, exposure_ev);
    std::vector<runes::float4> pixels(bytes.size() / 3);
    for (std::size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = {bytes[i * 3] / 255.f, bytes[i * 3 + 1] / 255.f, bytes[i * 3 + 2] / 255.f, 1.f};
    runes::CommandEncoder commands;
    check_gpu(commands.upload(impl_->image, std::span<const runes::float4>{pixels}));
    if (!check_gpu(commands.present(impl_->swapchain, impl_->image))) return false;
    check_gpu(check_gpu(impl_->stream.submit(std::move(commands))).wait());
    return true;
}
void Preview::close() { if (impl_) glfwSetWindowShouldClose(impl_->window.get(), GLFW_TRUE); }
void Preview::resize(std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    if (open()) glfwSetWindowSize(impl_->window.get(), static_cast<int>(width), static_cast<int>(height));
}
#else
struct Preview::Impl {};
bool Preview::available() noexcept { return false; }
Preview::Preview(const runes::Device &, std::uint32_t width, std::uint32_t height) {
    valid_size(width, height);
    throw std::runtime_error("window preview is unavailable in this build; use headless rendering. "
                             "The current preview requires GLFW and the Runes Vulkan backend; Cocoa/Metal is not implemented.");
}
Preview::~Preview() = default;
bool Preview::open() const { return false; }
bool Preview::poll() { return false; }
bool Preview::present(const Film &, float) { return false; }
void Preview::close() {}
void Preview::resize(std::uint32_t width, std::uint32_t height) { valid_size(width, height); }
#endif
} // namespace sowilo
