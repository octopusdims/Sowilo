#include "renderer/path_renderer.hpp"
#include "integrator/path_tracing.hpp"
#include "renderer/resources.hpp"
#include "renderer/programs.hpp"
#include "core/runes.hpp"
#include "film/response.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sowilo {

struct PathRenderer::Impl {
    using Pipeline = runes::Shader2D<path_tracing::PathView, runes::UInt2>;
    path_tracing::PathArgs arguments;
    runes::Device device;
    runes::Buffer<runes::float3> sums, residuals;
    std::array<runes::Buffer<runes::float3>, 4> aovs, aov_residuals;
    std::uint32_t aov_mask{};
    runes::Buffer<std::uint32_t> invalid;
    runes::Buffer<runes::uint3> volume_counts;
    runes::Buffer<runes::uint2> direct_counts, spatial_counts;
    Pipeline pipeline;
    std::uint32_t width{}, height{}, completed{}, validated{};
    bool failed{};
    FilmPublication film_publication;
    double compile_ms{};
    runes::PreparationDiagnostics recording;
    runes::CompilationDiagnostics compilation;
    struct Pending {
        runes::Submission submission;
        std::chrono::steady_clock::time_point start;
        std::uint32_t first{}, count{};
        double submit_cpu_ms{};
    };
    std::optional<Pending> pending;
    ~Impl() {
        if (pending) (void)pending->submission.wait();
    }
};

PathRenderer::PathRenderer(const runes::Device &device, const GeometryResources &scene,
                           const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                           const RenderSettings &settings, const PreparationObserver &observer, runes::ThreadgroupSize group)
    : impl_{std::make_unique<Impl>()} {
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
    if (settings.volume_statistics && resources.volumes.spectral_spatial())
        impl_->spatial_counts = device.create_buffer<runes::uint2>(count);
    impl_->film_publication = FilmPublication{impl_->sums, impl_->residuals, width, height, impl_->invalid};
    const auto &camera = resources.camera_settings;
    impl_->arguments = {impl_->sums, impl_->residuals, resources.camera, camera.velocity,
                        {camera.shutter_open, camera.shutter_close - camera.shutter_open}};
    impl_->aov_mask = settings.aovs;
    for (unsigned i = 0; i < 4; ++i)
        if (settings.aovs & (1u << i)) {
            impl_->aovs[i] = device.create_buffer<runes::float3>(count);
            impl_->aov_residuals[i] = device.create_buffer<runes::float3>(count);
        }
    upload.finish();
    RenderBindings bindings;
    bindings.geometry(scene);
    bindings.path(resources, settings);
    bindings.specialize(group.x, group.y, group.z);
    for (unsigned i = 0; i < 4; ++i) bindings.resources(impl_->aovs[i], impl_->aov_residuals[i]);
    bindings.resources(impl_->volume_counts, impl_->direct_counts, impl_->invalid, impl_->spatial_counts);
    impl_->pipeline = bindings.shader(device, "path", [&] {
        PreparationPhase record{observer, "record_kernel"};
        auto kernel = path_tracing::record_path_kernel(
            path_tracing::PathContext{scene, resources, settings, impl_->aovs, impl_->aov_residuals,
                                      impl_->volume_counts, impl_->direct_counts, impl_->invalid,
                                      impl_->spatial_counts}, group);
        record.finish();
        PreparationPhase compile{observer, "compile_kernel"};
        const auto start = std::chrono::steady_clock::now();
        auto pipeline = check_runes(device.compile(
            kernel, {.fast_math = false, .immutable_fact_bytes = 0, .diagnostics = &impl_->compilation}));
        impl_->compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        impl_->recording.recorded = impl_->compilation.preparation.recorded;
        impl_->recording.recording_ms = kernel.recording().diagnostics.recording_ms;
        impl_->recording.record_validation_ms = kernel.recording().diagnostics.validation_ms;
        compile.finish();
        return pipeline;
    }, &impl_->compilation);
}

PathRenderer::~PathRenderer() = default;
VolumeStatistics PathRenderer::volume_statistics() const {
    if (active().pending) throw std::logic_error("cannot read volume statistics while a batch is pending");
    VolumeStatistics result;
    if (!impl_->volume_counts.empty())
        for (const auto value : check_runes(impl_->volume_counts.download())) {
            result.queries.coefficient_queries += value[0];
            result.queries.emission_queries += value[1];
            result.queries.intervals += value[2];
        }
    if (!impl_->direct_counts.empty())
        for (const auto value : check_runes(impl_->direct_counts.download())) {
            result.tracking.direct_tracking_events += value[0];
            result.connections.direct_connections += value[1];
        }
    if (!impl_->spatial_counts.empty())
        for (const auto value : check_runes(impl_->spatial_counts.download())) {
            result.queries.cell_fallbacks += value[0];
            result.queries.candidate_events += value[1];
        }
    return result;
}
PathRenderer::PathRenderer(PathRenderer &&) noexcept = default;
PathRenderer &PathRenderer::operator=(PathRenderer &&) noexcept = default;

PathRenderer::Impl &PathRenderer::active() const {
    if (!impl_ || impl_->failed) throw std::logic_error("path integrator is unavailable after a failed batch");
    return *impl_;
}

void PathRenderer::submit_batch(std::uint32_t count) {
    (void)active();
    if (impl_->pending) throw std::logic_error("a path tracing batch is already pending");
    if (!count || count > std::numeric_limits<std::uint32_t>::max() - impl_->completed)
        throw std::invalid_argument("batch samples must be positive and fit the global sample index");
    const auto start = std::chrono::steady_clock::now();
    impl_->film_publication.invalidate();
    try {
        auto &pending = impl_->pending.emplace();
        pending.start = start;
        pending.first = impl_->completed;
        pending.count = count;
        runes::CommandEncoder commands;
        check_runes(commands.dispatch(impl_->pipeline(impl_->arguments, runes::uint2{pending.first, pending.count}),
                                      runes::DispatchSize::two(impl_->width, impl_->height)));
        const auto submit = std::chrono::steady_clock::now();
        pending.submission = check_runes(impl_->device.submit(std::move(commands)));
        pending.submit_cpu_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit).count();
    } catch (...) {
        impl_->pending.reset();
        impl_->failed = true;
        throw;
    }
}

std::optional<BatchStatistics> PathRenderer::poll_batch() { return wait_batch_for(std::chrono::nanoseconds::zero()); }

std::optional<BatchStatistics> PathRenderer::wait_batch_for(std::chrono::nanoseconds timeout) {
    (void)active();
    if (!impl_->pending) throw std::logic_error("no path tracing batch is pending");
    auto &pending = *impl_->pending;
    // Readiness includes failure; check success before publishing the result.
    if (!pending.submission.wait_for(timeout)) return {};
    try {
        check_runes(pending.submission.wait());
        const auto profile = check_runes(pending.submission.profile());
        impl_->film_publication.publish_completed(impl_->completed + pending.count);
        impl_->completed += pending.count;
        const BatchStatistics result{
            pending.first,
            pending.count,
            impl_->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pending.start).count(),
            profile.gpu_ms,
            profile.elapsed_ms, pending.submit_cpu_ms, profile.dispatch_count, profile.dependency_count};
        impl_->pending.reset();
        return result;
    } catch (...) {
        impl_->failed = true;
        impl_->pending.reset();
        throw;
    }
}

BatchStatistics PathRenderer::render_batch(std::uint32_t count) {
    submit_batch(count);
    for (;;) {
        // Wait for the current batch before publishing the completed Film.
        (void)impl_->pending->submission.wait();
        if (auto result = poll_batch()) return *result;
    }
}

std::uint32_t PathRenderer::completed_spp() const noexcept { return impl_ ? impl_->completed : 0u; }
double PathRenderer::compile_ms() const noexcept { return impl_ ? impl_->compile_ms : 0.; }
const runes::PreparationDiagnostics &PathRenderer::recording_diagnostics() const { return active().recording; }
const runes::CompilationDiagnostics &PathRenderer::compilation_diagnostics() const { return active().compilation; }
void PathRenderer::validate() const {
    if (active().pending) throw std::logic_error("cannot validate a pending or failed path integrator");
    if (!numerical_checks || impl_->validated == impl_->completed) return;
    try {
        film_view().validate_numerics();
        impl_->validated = impl_->completed;
    } catch (...) {
        impl_->failed = true;
        impl_->film_publication.invalidate();
        throw;
    }
}
std::uint32_t PathRenderer::numerical_failure_pixels() const {
    if (active().pending || !impl_->completed)
        throw std::logic_error("numerical diagnostics require a completed batch");
    if constexpr (!numerical_checks) return 0;
    const auto status = check_runes(impl_->invalid.download());
    return static_cast<std::uint32_t>(
        std::count_if(status.begin(), status.end(), [](auto value) { return value != 0u; }));
}
DeviceFilmView PathRenderer::film_view() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return impl_->film_publication.view();
}
Film PathRenderer::download_film(const runes::Buffer<runes::float3> &buffer,
                                 const runes::Buffer<runes::float3> &residuals) const {
    validate();
    auto sum = check_runes(buffer.download());
    auto residual = check_runes(residuals.download());
    return Film{impl_->width, impl_->height, std::move(sum), impl_->completed, std::move(residual)};
}
Film PathRenderer::film() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return download_film(impl_->sums, impl_->residuals);
}
Film PathRenderer::aov(Aov kind) const {
    if (active().pending || !impl_->completed) throw std::logic_error("AOV requires a completed, valid batch");
    const auto index = static_cast<unsigned>(kind);
    if (index >= 4 || !(impl_->aov_mask & (1u << index))) throw std::logic_error("AOV was not requested");
    return download_film(impl_->aovs[index], impl_->aov_residuals[index]);
}
} // namespace sowilo
