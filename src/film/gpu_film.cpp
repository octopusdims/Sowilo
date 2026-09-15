#include "film/gpu_film.hpp"
#include "core/runes.hpp"

namespace sowilo {
GpuFilmView::GpuFilmView(runes::Buffer<runes::float3> sums, std::shared_ptr<Validity> validity,
                         std::uint32_t width, std::uint32_t height, std::uint32_t spp)
    : sums_{std::move(sums)}, validity_{std::move(validity)}, width_{width}, height_{height}, spp_{spp} {}
void GpuFilmView::require_valid() const {
    if (!valid()) throw std::logic_error("GPU film view is empty or invalidated by a later batch");
}
GpuFilmView GpuFilmView::upload(const runes::Device &device, const Film &film) {
    std::vector<runes::float3> sums; sums.reserve(film.sums().size());
    for (const auto v : film.sums()) sums.push_back(to_runes(v));
    return {check_gpu(device.create_buffer<runes::float3>(std::span<const runes::float3>{sums})),
        std::make_shared<Validity>(), film.width(), film.height(), film.samples_per_pixel()};
}
Film GpuFilmView::download() const {
    require_valid();
    const auto sums = check_gpu(sums_.download());
    std::vector<Vec3> pixels; pixels.reserve(sums.size());
    for (const auto v : sums) pixels.push_back(from_runes(v));
    return Film{width_, height_, std::move(pixels), spp_};
}
} // namespace sowilo
