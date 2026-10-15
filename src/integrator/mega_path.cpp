#include "integrator/mega_path.hpp"
#include "integrator/path_tracing.hpp"
#include "core/runes.hpp"
#include "film/response.hpp"
#include "renderer/device_execution.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sowilo {

struct MegaPathIntegrator::Impl {
    using Pipeline =
        runes::ComputePipeline<2, std::tuple<runes::BufferReadWrite<runes::float3>, runes::Uniform<runes::uint2>>>;
    runes::Device device;
    runes::Buffer<runes::float3> sums, residuals;
    std::array<runes::Buffer<runes::float3>, 4> aovs, aov_residuals;
    std::uint32_t aov_mask{};
    runes::Buffer<std::uint32_t> invalid;
    runes::Buffer<runes::uint3> volume_counts;
    runes::Buffer<runes::uint2> direct_counts;
    runes::UniformValue<runes::uint2> batch;
    Pipeline pipeline;
    std::uint32_t width{}, height{}, completed{}, validated{};
    bool failed{};
    std::shared_ptr<GpuFilmView::Validity> film_validity;
    double compile_ms{};
    runes::ir::PreparationDiagnostics recording;
    runes::ir::CompilationDiagnostics compilation;
    struct Pending {
        runes::Submission submission;
        std::chrono::steady_clock::time_point start;
        std::uint32_t first{}, count{};
    };
    std::optional<Pending> pending;
    ~Impl() {
        if (pending) (void)pending->submission.wait();
    }
};

MegaPathIntegrator::MegaPathIntegrator(const runes::Device &device, const GpuScene &scene,
                                       const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                                       const RenderSettings &settings, const PreparationObserver &observer)
    : impl_{std::make_unique<Impl>()} {
    validate_volume_direct_sampling(settings);
    const auto max_depth = settings.depth;
    const std::uint64_t count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || !within_image_encoder_limits(width, height) || !within_pixel_index_limits(width, height))
        throw std::invalid_argument("path tracing dimensions must be positive and fit image/pixel addressing limits");
    if (max_depth == std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing scattering depth must leave room for the terminal ray");
    PreparationPhase upload{observer, "upload_integrator"};
    impl_->device = device;
    impl_->width = width;
    impl_->height = height;
    impl_->sums = device.create_buffer<runes::float3>(count);
    impl_->residuals = device.create_buffer<runes::float3>(count);
    if constexpr (numerical_checks) impl_->invalid = device.create_buffer<std::uint32_t>(count);
    if (settings.volume_statistics) impl_->volume_counts = device.create_buffer<runes::uint3>(count);
    if (settings.volume_statistics) impl_->direct_counts = device.create_buffer<runes::uint2>(count);
    impl_->batch = device.create_uniform(runes::uint2{0, 0});
    impl_->aov_mask = settings.aovs;
    for (unsigned i = 0; i < 4; ++i)
        if (settings.aovs & (1u << i)) {
            impl_->aovs[i] = device.create_buffer<runes::float3>(count);
            impl_->aov_residuals[i] = device.create_buffer<runes::float3>(count);
        }
    upload.finish();
    PreparationPhase record{observer, "record_kernel"};
    auto kernel = path_tracing::record_path_kernel(path_tracing::PathContext{scene,
                                                                             resources,
                                                                             settings,
                                                                             width,
                                                                             height,
                                                                             impl_->aovs,
                                                                             impl_->aov_residuals,
                                                                             impl_->residuals,
                                                                             impl_->volume_counts,
                                                                             impl_->direct_counts,
                                                                             impl_->invalid});
    record.finish();
    impl_->recording = kernel.preparation_diagnostics();
    PreparationPhase compile{observer, "compile_kernel"};
    const auto compile_start = std::chrono::steady_clock::now();
    impl_->pipeline = render_device::compile_recorded(
        device, kernel, {.fast_math = false, .initial_threadgroup = {8, 8, 1}, .diagnostics = &impl_->compilation});
    impl_->compile_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start).count();
    compile.finish();
}

MegaPathIntegrator::~MegaPathIntegrator() = default;
VolumeStatistics MegaPathIntegrator::volume_statistics() const {
    VolumeStatistics result;
    if (!impl_->volume_counts.empty())
        for (const auto value : render_device::download_buffer(impl_->volume_counts)) {
            result.queries.coefficient_queries += value[0];
            result.queries.emission_queries += value[1];
            result.queries.intervals += value[2];
        }
    if (!impl_->direct_counts.empty())
        for (const auto value : render_device::download_buffer(impl_->direct_counts)) {
            result.tracking.direct_tracking_events += value[0];
            result.connections.direct_connections += value[1];
        }
    return result;
}
MegaPathIntegrator::MegaPathIntegrator(MegaPathIntegrator &&) noexcept = default;
MegaPathIntegrator &MegaPathIntegrator::operator=(MegaPathIntegrator &&) noexcept = default;

MegaPathIntegrator::Impl &MegaPathIntegrator::active() const {
    if (!impl_ || impl_->failed) throw std::logic_error("path integrator is unavailable after a failed batch");
    return *impl_;
}

void MegaPathIntegrator::submit_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    (void)active();
    if (impl_->pending) throw std::logic_error("a path tracing batch is already pending");
    if (!count || count > std::numeric_limits<std::uint32_t>::max() - impl_->completed)
        throw std::invalid_argument("batch samples must be positive and fit the global sample index");
    const auto start = std::chrono::steady_clock::now();
    if (impl_->film_validity) impl_->film_validity->valid = false;
    impl_->film_validity.reset();
    try {
        auto &pending = impl_->pending.emplace();
        pending.start = start;
        pending.first = impl_->completed;
        pending.count = count;
        runes::CommandEncoder commands;
        check_gpu(commands.update(impl_->batch, runes::uint2{pending.first, pending.count}));
        check_gpu(commands.dispatch(impl_->pipeline(impl_->sums, impl_->batch),
                                    runes::DispatchSize::two(impl_->width, impl_->height), group));
        pending.submission = render_device::submit_commands(impl_->device, std::move(commands));
    } catch (...) {
        impl_->pending.reset();
        impl_->failed = true;
        throw;
    }
}

std::optional<BatchStatistics> MegaPathIntegrator::poll_batch() {
    return wait_batch_for(std::chrono::nanoseconds::zero());
}

std::optional<BatchStatistics> MegaPathIntegrator::wait_batch_for(std::chrono::nanoseconds timeout) {
    (void)active();
    if (!impl_->pending) throw std::logic_error("no path tracing batch is pending");
    auto &pending = *impl_->pending;
    if (!render_device::completion_published(pending.submission, timeout)) return {};
    try {
        const auto profile = render_device::require_success(pending.submission);
        auto validity = std::make_shared<GpuFilmView::Validity>();
        impl_->completed += pending.count;
        impl_->film_validity = std::move(validity);
        const BatchStatistics result{
            pending.first,
            pending.count,
            impl_->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pending.start).count(),
            profile.gpu_ms,
            profile.elapsed_ms};
        impl_->pending.reset();
        return result;
    } catch (...) {
        impl_->failed = true;
        impl_->pending.reset();
        throw;
    }
}

bool MegaPathIntegrator::cancel_pending_batch() {
    (void)active();
    // Ordinary submissions finish before cancellation saves the completed Film.
    return false;
}

BatchStatistics MegaPathIntegrator::render_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    submit_batch(count, group);
    for (;;) {
        // Wait for the current batch before publishing the completed Film.
        (void)impl_->pending->submission.wait();
        if (auto result = poll_batch()) return *result;
    }
}

std::uint32_t MegaPathIntegrator::completed_spp() const noexcept { return impl_ ? impl_->completed : 0u; }
double MegaPathIntegrator::compile_ms() const noexcept { return impl_ ? impl_->compile_ms : 0.; }
const runes::ir::PreparationDiagnostics &MegaPathIntegrator::recording_diagnostics() const {
    return active().recording;
}
const runes::ir::CompilationDiagnostics &MegaPathIntegrator::compilation_diagnostics() const {
    return active().compilation;
}
void MegaPathIntegrator::validate() const {
    if (active().pending) throw std::logic_error("cannot validate a pending or failed path integrator");
    if (!numerical_checks || impl_->validated == impl_->completed) return;
    try {
        gpu_film().validate_numerics();
        impl_->validated = impl_->completed;
    } catch (...) {
        impl_->failed = true;
        if (impl_->film_validity) impl_->film_validity->valid = false;
        throw;
    }
}
std::uint32_t MegaPathIntegrator::numerical_failure_pixels() const {
    if (active().pending || !impl_->completed)
        throw std::logic_error("numerical diagnostics require a completed batch");
    if constexpr (!numerical_checks) return 0;
    const auto status = render_device::download_buffer(impl_->invalid);
    return static_cast<std::uint32_t>(
        std::count_if(status.begin(), status.end(), [](auto value) { return value != 0u; }));
}
GpuFilmView MegaPathIntegrator::gpu_film() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return {impl_->sums,      impl_->film_validity, impl_->width,    impl_->height,
            impl_->completed, impl_->invalid,       impl_->residuals};
}
Film MegaPathIntegrator::download_film(const runes::Buffer<runes::float3> &buffer,
                                       const runes::Buffer<runes::float3> &residuals) const {
    validate();
    const auto sum = render_device::download_buffer(buffer);
    const auto residual = render_device::download_buffer(residuals);
    std::vector<Vec3> pixels;
    std::vector<Vec3> low;
    pixels.reserve(sum.size());
    for (const auto value : sum) pixels.push_back(from_runes(value));
    low.reserve(residual.size());
    for (const auto value : residual) low.push_back(from_runes(value));
    return Film{impl_->width, impl_->height, std::move(pixels), impl_->completed, std::move(low)};
}
Film MegaPathIntegrator::film() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return download_film(impl_->sums, impl_->residuals);
}
Film MegaPathIntegrator::aov(Aov kind) const {
    if (active().pending || !impl_->completed) throw std::logic_error("AOV requires a completed, valid batch");
    const auto index = static_cast<unsigned>(kind);
    if (index >= 4 || !(impl_->aov_mask & (1u << index))) throw std::logic_error("AOV was not requested");
    return download_film(impl_->aovs[index], impl_->aov_residuals[index]);
}
} // namespace sowilo
