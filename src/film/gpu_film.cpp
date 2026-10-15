#include "film/gpu_film.hpp"
#include "film/response.hpp"
#include "core/runes.hpp"
#include "core/numerical_status.hpp"

namespace sowilo {
GpuFilmView::GpuFilmView(runes::Buffer<runes::float3> sums, std::shared_ptr<Validity> validity, std::uint32_t width,
                         std::uint32_t height, std::uint32_t spp, runes::Buffer<std::uint32_t> status,
                         runes::Buffer<runes::float3> residuals)
    : sums_{std::move(sums)}, residuals_{std::move(residuals)}, numerical_status_{std::move(status)},
      validity_{std::move(validity)}, width_{width}, height_{height}, spp_{spp} {}
void GpuFilmView::require_valid() const {
    if (!valid()) throw std::logic_error("GPU film view is empty or invalidated by a later batch");
}
GpuFilmView GpuFilmView::upload(const runes::Device &device, const Film &film) {
    std::vector<runes::float3> sums;
    sums.reserve(film.sums().size());
    for (const auto v : film.sums()) sums.push_back(to_runes(v));
    std::vector<runes::float3> residuals(sums.size());
    for (std::size_t i = 0; i < residuals.size(); ++i) residuals[i] = to_runes(film.residual(i));
    return {check_gpu(device.create_buffer<runes::float3>(std::span<const runes::float3>{sums})),
            std::make_shared<Validity>(),
            film.width(),
            film.height(),
            film.samples_per_pixel(),
            {},
            check_gpu(device.create_buffer<runes::float3>(std::span<const runes::float3>{residuals}))};
}
void GpuFilmView::validate_numerics() const {
    require_valid();
    if (numerical_status_.empty()) return;
    const auto status = check_gpu(numerical_status_.download());
    for (std::size_t i = 0; i < status.size(); ++i)
        if (status[i])
            throw std::runtime_error(numerical_failure_description(status[i]) + " at pixel " + std::to_string(i));
}
Film GpuFilmView::download() const {
    validate_numerics();
    const auto sums = check_gpu(sums_.download());
    const auto residuals = residuals_.empty() ? std::vector<runes::float3>{} : check_gpu(residuals_.download());
    std::vector<Vec3> pixels;
    std::vector<Vec3> low;
    pixels.reserve(sums.size());
    for (const auto v : sums) pixels.push_back(from_runes(v));
    low.reserve(residuals.size());
    for (const auto v : residuals) low.push_back(from_runes(v));
    return Film{width_, height_, std::move(pixels), spp_, std::move(low)};
}
GpuFilmPublication::GpuFilmPublication(runes::Buffer<runes::float3> sums, runes::Buffer<runes::float3> residuals,
                                       std::uint32_t width, std::uint32_t height, runes::Buffer<std::uint32_t> status)
    : film_(std::move(sums), {}, width, height, 0, std::move(status), std::move(residuals)) {
    const auto count = std::uint64_t(width) * height;
    if (!width || !height || !within_image_encoder_limits(width, height) || film_.sums_.size() != count ||
        film_.residuals_.size() != count ||
        (!film_.numerical_status_.empty() && film_.numerical_status_.size() != count))
        throw std::invalid_argument("GPU film buffers must match positive image dimensions");
}
void GpuFilmPublication::invalidate() noexcept {
    if (film_.validity_) film_.validity_->valid = false;
    film_.validity_.reset();
}
void GpuFilmPublication::publish_completed(std::uint32_t samples_per_pixel) {
    if (!samples_per_pixel || film_.sums_.empty())
        throw std::invalid_argument("GPU film publication requires storage and completed samples");
    auto validity = std::make_shared<GpuFilmView::Validity>();
    invalidate();
    film_.spp_ = samples_per_pixel;
    film_.validity_ = std::move(validity);
}
GpuFilmView GpuFilmPublication::view() const {
    film_.require_valid();
    return film_;
}
} // namespace sowilo
