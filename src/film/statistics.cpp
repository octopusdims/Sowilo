#include "core/shader.hpp"
#include "film/statistics.hpp"
#include "film/resolve.hpp"
#include "core/dsl_math.hpp"
#include "core/runes.hpp"

namespace sowilo {
FilmStatisticsWorkspace FilmStatisticsWorkspace::create(const runes::Device &device, std::size_t pixels) {
    const auto scratch = runes::algorithms::reduction_workspace_size(pixels);
    return {device.create_buffer<float>(pixels),
            device.create_buffer<float>(scratch),
            device.create_buffer<float>(1),
            device.create_buffer<std::uint32_t>(pixels),
            device.create_buffer<std::uint32_t>(scratch),
            device.create_buffer<std::uint32_t>(1)};
}
FilmStatistics::FilmStatistics(const runes::Device &device, DeviceFilmView view,
                               const FilmStatisticsWorkspace &workspace)
    : view_(std::move(view)) {
    using namespace runes;
    using namespace runes::algorithms;
    view_.require_valid();
    const auto spp = static_cast<float>(view_.spp_);
    const auto low = static_cast<float>(double(view_.spp_) - double(spp));
    const auto residuals = view_.residuals_;
    const auto status = view_.numerical_status_;
    // Status and residual buffers may be absent on imported/non-diagnostic films.
    if (status.state() &&
        (status.state() == workspace.invalid.state() || status.state() == workspace.invalid_scratch.state() ||
         status.state() == workspace.invalid_count.state()))
        throw std::invalid_argument("film statistics must not overwrite diagnostic status");
    map_ = check_runes(prepare_map(device, std::tuple{read_view(view_.sums_)},
                                   std::tuple{write_view(workspace.luminance), write_view(workspace.invalid)},
                                   [=](Float3 sum) {
                                       const auto i = dispatch_id().x;
                                       const auto residual = residuals.empty() ? Float3{0.f} : residuals->read(i);
                                       const auto x = sowilo::dsl::resolve_channel(sum.x, residual.x, spp, low);
                                       const auto y = sowilo::dsl::resolve_channel(sum.y, residual.y, spp, low);
                                       const auto z = sowilo::dsl::resolve_channel(sum.z, residual.z, spp, low);
                                       const auto bad = any(!isfinite(x), !isfinite(y), !isfinite(z),
                                                            status.empty() ? Bool{false} : status->read(i) != 0u);
                                       Var luminance = 0.f;
                                       $if (!bad) {
                                           luminance = sowilo::dsl::luminance(make_float3(x, y, z));
                                       };
                                       return std::tuple{Float{luminance}, cast<std::uint32_t>(bad)};
                                   }));
    luminance_ = check_runes(prepare_reduce_sum(device, read_view(workspace.luminance),
                                                write_view(workspace.luminance_sum), workspace.luminance_scratch));
    invalid_ = check_runes(prepare_reduce_sum(device, read_view(workspace.invalid), write_view(workspace.invalid_count),
                                              workspace.invalid_scratch));
}
std::expected<void, runes::Error> FilmStatistics::encode(runes::CommandEncoder &commands) const {
    if (!view_.valid())
        return std::unexpected(
            runes::Error{.code = runes::ErrorCode::invalid_binding, .message = "film statistics view is invalidated"});
    if (auto r = map_.encode(commands); !r) return r;
    if (auto r = luminance_.encode(commands); !r) return r;
    return invalid_.encode(commands);
}
} // namespace sowilo
