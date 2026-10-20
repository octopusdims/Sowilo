#include "film/device_film.hpp"
#include "film/response.hpp"
#include "core/runes.hpp"
#include "core/numerical_status.hpp"

namespace sowilo {
DeviceFilmView::DeviceFilmView(runes::Buffer<runes::float3> sums, std::shared_ptr<Validity> validity,
                               std::uint32_t width, std::uint32_t height, std::uint32_t spp,
                               runes::Buffer<std::uint32_t> status, runes::Buffer<runes::float3> residuals)
    : sums_{std::move(sums)}, residuals_{std::move(residuals)}, numerical_status_{std::move(status)},
      validity_{std::move(validity)}, width_{width}, height_{height}, spp_{spp} {}
void DeviceFilmView::require_valid() const {
    if (!valid()) throw std::logic_error("device film view is empty or invalidated by a later batch");
}
DeviceFilmView DeviceFilmView::upload(const runes::Device &device, const Film &film) {
    auto sums = check_runes(device.create_buffer<runes::float3>(film.sums()));
    auto residuals = film.residuals().empty() ? device.create_buffer<runes::float3>(film.sums().size())
                                              : check_runes(device.create_buffer<runes::float3>(film.residuals()));
    return {std::move(sums), std::make_shared<Validity>(), film.width(), film.height(),
            film.samples_per_pixel(), {}, std::move(residuals)};
}

void DeviceFilmView::validate_numerics() const {
    require_valid();
    if (numerical_status_.empty()) return;
    const auto status = check_runes(numerical_status_.download());
    for (std::size_t i = 0; i < status.size(); ++i)
        if (status[i])
            throw std::runtime_error(numerical_failure_description(status[i]) + " at pixel " + std::to_string(i));
}
Film DeviceFilmView::download() const {
    validate_numerics();
    auto sums = check_runes(sums_.download());
    auto residuals = residuals_.empty() ? std::vector<runes::float3>{} : check_runes(residuals_.download());
    return Film{width_, height_, std::move(sums), spp_, std::move(residuals)};
}

FilmPublication::FilmPublication(runes::Buffer<runes::float3> sums, runes::Buffer<runes::float3> residuals,
                                 std::uint32_t width, std::uint32_t height, runes::Buffer<std::uint32_t> status)
    : film_(std::move(sums), {}, width, height, 0, std::move(status), std::move(residuals)) {
    const auto count = std::uint64_t(width) * height;
    if (!width || !height || !within_image_encoder_limits(width, height) || film_.sums_.size() != count ||
        film_.residuals_.size() != count ||
        (!film_.numerical_status_.empty() && film_.numerical_status_.size() != count))
        throw std::invalid_argument("device film buffers must match positive image dimensions");
}
void FilmPublication::invalidate() noexcept {
    if (film_.validity_) film_.validity_->valid = false;
    film_.validity_.reset();
}
void FilmPublication::publish_completed(std::uint32_t samples_per_pixel) {
    if (!samples_per_pixel || film_.sums_.empty())
        throw std::invalid_argument("device film publication requires storage and completed samples");
    auto validity = std::make_shared<DeviceFilmView::Validity>();
    invalidate();
    film_.spp_ = samples_per_pixel;
    film_.validity_ = std::move(validity);
}
DeviceFilmView FilmPublication::view() const {
    film_.require_valid();
    return film_;
}
} // namespace sowilo
