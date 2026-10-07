#include "film/gpu_film.hpp"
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
    const auto residuals = check_gpu(residuals_.download());
    std::vector<Vec3> pixels;
    std::vector<Vec3> low;
    pixels.reserve(sums.size());
    for (const auto v : sums) pixels.push_back(from_runes(v));
    low.reserve(residuals.size());
    for (const auto v : residuals) low.push_back(from_runes(v));
    return Film{width_, height_, std::move(pixels), spp_, std::move(low)};
}
} // namespace sowilo
