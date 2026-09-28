#include "film/display.hpp"
#include "core/runes.hpp"
#include <runes/dsl.hpp>
#include <chrono>
#include <cmath>

namespace sowilo {
namespace {
auto channel(runes::Float sum, runes::Float spp, runes::Float exposure, runes::Bool reinhard) {
    using namespace runes;
    Float result = 0.f;
    const auto average = sum / spp;
    if_(average > 0.f, [&] {
        // Log space avoids overflowing the exposure scale or the HDR product.
        // Values outside this range already quantize to black or white.
        const auto z = log2(average) + exposure;
        Float mapped = 0.f;
        if_else(
            reinhard, [&] { mapped = 1.f / (1.f + exp2(-clamp(z, -32.f, 32.f))); },
            [&] { mapped = exp2(clamp(z, -32.f, 0.f)); });
        Float srgb = 0.f;
        if_else(
            mapped <= .0031308f, [&] { srgb = mapped * 12.92f; },
            [&] { srgb = 1.055f * pow(mapped, 1.f / 2.4f) - .055f; });
        result = floor(clamp(srgb, 0.f, 1.f) * 255.f + .5f) / 255.f;
    });
    return result;
}
} // namespace
struct Display::Impl {
    using Pipeline =
        runes::ComputePipeline<2, std::tuple<runes::BufferRead<runes::float3>, runes::TextureWrite<runes::float4>,
                                             runes::Uniform<runes::float4>>>;
    runes::Stream stream;
    runes::Texture2D<runes::float4> image;
    runes::UniformValue<runes::float4> settings;
    Pipeline pipeline;
    DisplayStatistics statistics;
    Impl(const runes::Device &d, std::uint32_t width, std::uint32_t height)
        : stream{check_gpu(d.default_stream())}, image{d.create_texture2d<runes::float4>(width, height)},
          settings{d.create_uniform(runes::float4{1.f, 0.f, 0.f, 0.f})} {
        using namespace runes;
        Kernel2D kernel = [width, height](BufferRead<float3> sums, TextureWrite<float4> image,
                                          Uniform<float4> settings) {
            const auto x = dispatch_id().x, y = dispatch_id().y;
            if_((x < width) & (y < height), [&] {
                const auto sum = sums.read(y * width + x);
                const auto options = settings.value();
                const auto spp = dsl::extract<0>(options), ev = dsl::extract<1>(options);
                const auto reinhard = dsl::extract<2>(options) != 0.f;
                image.write(dsl::make_uint2(x, y),
                            dsl::make_float4(channel(dsl::extract<0>(sum), spp, ev, reinhard),
                                             channel(dsl::extract<1>(sum), spp, ev, reinhard),
                                             channel(dsl::extract<2>(sum), spp, ev, reinhard), 1.f));
            });
        };
        pipeline = check_gpu(d.compile(kernel, {.initial_threadgroup = {8, 8, 1}}));
    }
};
Display::Display(const runes::Device &device, std::uint32_t width, std::uint32_t height)
    : impl_{std::make_unique<Impl>(device, width, height)} {}
Display::~Display() = default;
const runes::Texture2D<runes::float4> &Display::convert(const GpuFilmView &film, ToneSettings settings) {
    const auto start = std::chrono::steady_clock::now();
    runes::CommandEncoder commands;
    (void)record(commands, film, settings);
    const auto submission = check_gpu(impl_->stream.submit(std::move(commands)));
    check_gpu(submission.wait());
    impl_->statistics.gpu_ms = check_gpu(submission.profile()).gpu_ms;
    impl_->statistics.cpu_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return impl_->image;
}
const runes::Texture2D<runes::float4> &Display::record(runes::CommandEncoder &commands, const GpuFilmView &film,
                                                       ToneSettings settings) {
    film.require_valid();
    if (film.width() != impl_->image.width() || film.height() != impl_->image.height())
        throw std::invalid_argument("display Film dimensions differ from the fixed render resolution");
    // Reuse the CPU contract's complete exposure domain without changing files.
    (void)ToneMapper{settings};
    const auto start = std::chrono::steady_clock::now();
    impl_->statistics = {};
    if (settings.exposure_ev > 100.f) {
        // GPUs may flush subnormal averages to zero. At EV <= 100 their display
        // contribution is < 1 code value; above it preserve the CPU semantics.
        const auto bytes = display_pixels(film.download(), settings);
        std::vector<runes::float4> pixels(bytes.size() / 3);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = {bytes[i * 3] / 255.f, bytes[i * 3 + 1] / 255.f, bytes[i * 3 + 2] / 255.f, 1.f};
        check_gpu(commands.upload(impl_->image, std::span<const runes::float4>{pixels}));
        impl_->statistics.downloaded_bytes = pixels.size() * sizeof(runes::float3);
        impl_->statistics.uploaded_bytes = pixels.size() * sizeof(runes::float4);
    } else {
        check_gpu(commands.update(impl_->settings,
                                  runes::float4{static_cast<float>(film.spp_), settings.exposure_ev,
                                                settings.mapping == ToneMapping::Reinhard ? 1.f : 0.f, 0.f}));
        check_gpu(commands.dispatch(impl_->pipeline(film.sums_, impl_->image, impl_->settings),
                                    runes::DispatchSize::two(film.width(), film.height()), {8, 8, 1}));
        impl_->statistics.uploaded_bytes = sizeof(runes::float4);
    }
    impl_->statistics.cpu_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return impl_->image;
}
DisplayStatistics Display::statistics() const { return impl_->statistics; }
} // namespace sowilo
