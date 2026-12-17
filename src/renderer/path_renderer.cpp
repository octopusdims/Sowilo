#include "renderer/path_renderer.hpp"
#include "integrator/path_outputs.hpp"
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

struct PathOutputs::Storage {
    runes::DeviceId device;
    path_tracing::PathOutputLayout layout;
    std::uint32_t width, height, completed{}, validated{};
    runes::Buffer<runes::float3> sums, residuals;
    path_tracing::PathOutputBuffers buffers;
    FilmPublication publication;

    Storage(const runes::Device &owner, path_tracing::PathOutputLayout requested, std::uint32_t w, std::uint32_t h)
        : device{owner.id()}, layout{requested}, width{w}, height{h} {
        if (!w || !h || !within_image_encoder_limits(w, h) || !within_pixel_index_limits(w, h))
            throw std::invalid_argument("path tracing dimensions must be positive and fit image/pixel addressing limits");
        const auto count = std::uint64_t(w) * h;
        sums = owner.create_buffer<runes::float3>(count);
        residuals = owner.create_buffer<runes::float3>(count);
        layout.visit(buffers, [&]<class T>(runes::Buffer<T> &slot) { slot = owner.create_buffer<T>(count); });
        publication = FilmPublication{sums, residuals, w, h, buffers.invalid_pixels};
    }

    void bind(RenderBindings &bindings) const {
        layout.visit(buffers, [&](const auto &slot) {
            if (slot.size() != std::uint64_t(width) * height)
                throw std::invalid_argument("optional output size does not match the film");
            bindings.resources(slot);
        });
    }

    Film download(const runes::Buffer<runes::float3> &values, const runes::Buffer<runes::float3> &low) const {
        auto sum = check_runes(values.download());
        auto residual = check_runes(low.download());
        return Film{width, height, std::move(sum), completed, std::move(residual)};
    }

    Film aov(Aov kind) const {
        const auto i = static_cast<unsigned>(kind);
        if (i >= buffers.aovs.size() || !(layout.aovs & (1u << i))) throw std::logic_error("AOV was not requested");
        return download(buffers.aovs[i], buffers.aov_residuals[i]);
    }

    std::uint32_t numerical_failure_pixels() const {
        if constexpr (!numerical_checks) return 0;
        const auto status = check_runes(buffers.invalid_pixels.download());
        return static_cast<std::uint32_t>(
            std::count_if(status.begin(), status.end(), [](auto value) { return value != 0u; }));
    }

    VolumeStatistics volume_statistics() const;
};

PathOutputs::PathOutputs(std::unique_ptr<Storage> storage) noexcept : storage_{std::move(storage)} {}
PathOutputs::~PathOutputs() = default;
PathOutputs::PathOutputs(PathOutputs &&) noexcept = default;
PathOutputs &PathOutputs::operator=(PathOutputs &&) noexcept = default;

const PathOutputs::Storage &PathOutputs::completed() const {
    if (!completed_spp()) throw std::logic_error("path outputs have no completed samples");
    return *storage_;
}
std::uint32_t PathOutputs::completed_spp() const noexcept { return storage_ ? storage_->completed : 0u; }
DeviceFilmView PathOutputs::film_view() const { return completed().publication.view(); }
Film PathOutputs::film() const { return film_view().download(); }
Film PathOutputs::aov(Aov kind) const {
    film_view().validate_numerics();
    return storage_->aov(kind);
}
VolumeStatistics PathOutputs::volume_statistics() const { return completed().volume_statistics(); }
std::uint32_t PathOutputs::numerical_failure_pixels() const { return completed().numerical_failure_pixels(); }

struct PathRenderer::Impl {
    using Pipeline = runes::Shader2D<path_tracing::PathView, runes::UInt2>;
    path_tracing::PathArgs arguments;
    runes::Device device;
    std::unique_ptr<PathOutputs::Storage> outputs;
    // Keep a scene-only slot prefix and detached program. No retired output
    // is retained here, and direct rebinding survives program cache eviction.
    RenderBindings scene_bindings;
    std::optional<runes::UnboundShader<Pipeline>> program;
    Pipeline pipeline;
    bool failed{};
    double compile_ms{};
    runes::PreparationDiagnostics recording;
    runes::CompilationDiagnostics compilation;
    path_tracing::manifold::Workspace work;
    unsigned trial_batch{};
    struct Pending {
        runes::Submission submission;
        std::chrono::steady_clock::time_point start;
        std::uint32_t first{}, count{};
        double submit_cpu_ms{}, elapsed{};
        std::optional<double> gpu{0.};
        std::size_t dispatches{}, dependencies{};
        std::uint32_t offset{}, sample{}, selector{}, rounds{};
    };
    std::optional<Pending> pending;
    void dispatch(unsigned remaining = 0) {
        auto &p = *pending;
        runes::CommandEncoder commands;
        auto size = runes::DispatchSize::two(outputs->width, outputs->height);
        runes::uint2 batch{p.first, p.count};
        if (work.replay()) {
            check_runes(work.size.upload_at(0, 0u));
            arguments.tile = {outputs->width, outputs->height, p.offset, p.selector};
            const auto pixels = outputs->width * outputs->height;
            const auto lanes = remaining ? remaining : std::min(pixels - p.offset, path_tracing::manifold::capacity);
            size = runes::DispatchSize::two(lanes, 1);
            batch = {p.first + p.sample, 1u};
            // The tail is often a single difficult root. Launch contiguous
            // ranges of the same stream, then reduce before publishing.
            if (remaining && remaining <= 512u && p.rounds >= 2u && trial_batch <= 0xfffffu) {
                const auto stride = std::min(4096u, 8192u / remaining);
                arguments.tile[3] |= stride << 3u;
                auto workers = arguments;
                workers.tile[3] |= 4u;
                check_runes(
                    commands.dispatch(pipeline(workers, batch), runes::DispatchSize::two(remaining * stride, 1)));
            }
        }
        check_runes(commands.dispatch(pipeline(arguments, batch), size));
        const auto submit = std::chrono::steady_clock::now();
        p.submission = check_runes(device.submit(std::move(commands)));
        p.submit_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit).count();
    }

    bool resume() {
        if (!work.replay()) return false;
        auto &p = *pending;
        const auto remaining = check_runes(work.size.download_at(0));
        if (remaining) {
            if (remaining > path_tracing::manifold::capacity) throw std::runtime_error("MNEE work queue overflow");
            p.selector = (p.selector & 1u) + 1u;
            ++p.rounds;
        } else {
            p.selector = 0;
            p.rounds = 0;
            const auto pixels = outputs->width * outputs->height;
            p.offset += std::min(pixels - p.offset, path_tracing::manifold::capacity);
            if (p.offset == pixels) {
                p.offset = 0;
                if (++p.sample == p.count) return false;
            }
        }
        dispatch(remaining);
        return true;
    }
    ~Impl() {
        if (pending) (void)pending->submission.wait();
    }
};

PathRenderer::PathRenderer(const runes::Device &device, const GeometryResources &scene,
                           const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                           const RenderSettings &settings, const PreparationObserver &observer, runes::ThreadgroupSize group)
    : impl_{std::make_unique<Impl>()} {
    const auto max_depth = settings.depth;
    if (max_depth == std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing scattering depth must leave room for the terminal ray");
    PreparationPhase upload{observer, "upload_integrator"};
    impl_->device = device;
    const path_tracing::PathOutputLayout layout{
        settings.aovs, settings.volume_statistics, settings.volume_statistics && resources.volumes.spectral_spatial()};
    impl_->outputs = std::make_unique<PathOutputs::Storage>(device, layout, width, height);
    const auto &output = *impl_->outputs;
    const auto &camera = resources.camera_settings;
    impl_->arguments = {output.sums, output.residuals, resources.camera, camera.velocity,
                        {camera.shutter_open, camera.shutter_close - camera.shutter_open}};
    auto &work = impl_->work;
    impl_->trial_batch = settings.mnee_trial_batch;
    namespace m = path_tracing::manifold;
    if (settings.mnee) {
        if (scene.manifold_casters.empty())
            throw std::invalid_argument("MNEE needs at least one instance with mnee_caster=true");
        if (!settings.mnee_trial_batch || settings.depth < 2)
            throw std::invalid_argument("MNEE requires depth >= 2 and a positive trial batch");
        if (!resources.lights.area.count && !resources.lights.analytic_count)
            throw std::invalid_argument("MNEE requires an area, point, spot or directional light");
        work.casters = check_runes(device.create_buffer<runes::uint2>(scene.manifold_casters));
        if (settings.mnee_statistics) work.counters = device.create_buffer<unsigned>(2 * m::Count);
        if (resources.lights.analytic_count) {
            work.size = device.create_buffer<unsigned>(1);
            work.trials = device.create_buffer<unsigned>(8192);
            work.queue = device.create_buffer<unsigned>(2 * m::capacity);
            work.prefix = device.create_buffer<runes::float3>(m::capacity);
            work.checkpoint = device.create_buffer<runes::uint4>(m::capacity);
            group = {64, 1, 1};
        }
        impl_->scene_bindings.specialize(work.casters.size(), work.replay(), scene.has_mapped_casters);
        impl_->scene_bindings.resources(work.casters, work.counters, work.size, work.queue, work.prefix,
                                        work.checkpoint, work.trials);
    }
    upload.finish();
    impl_->scene_bindings.geometry(scene);
    impl_->scene_bindings.path(resources, settings);
    impl_->scene_bindings.specialize(group.x, group.y, group.z);
    auto bindings = impl_->scene_bindings;
    output.bind(bindings);
    impl_->pipeline = bindings.shader(
        device, "path",
        [&] {
            PreparationPhase record{observer, "record_kernel"};
            path_tracing::PathContext context{scene, resources, settings, output.buffers};
            context.environment.manifold = work;
            auto kernel = path_tracing::record_path_kernel(context, group);
            record.finish();
            PreparationPhase compile{observer, "compile_kernel"};
            const auto start = std::chrono::steady_clock::now();
            auto pipeline = check_runes(device.compile(
                kernel, {.fast_math = false, .immutable_fact_bytes = 0, .diagnostics = &impl_->compilation}));
            impl_->compile_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            impl_->recording.recorded = impl_->compilation.preparation.recorded;
            impl_->recording.recording_ms = kernel.recording().diagnostics.recording_ms;
            impl_->recording.record_validation_ms = kernel.recording().diagnostics.validation_ms;
            compile.finish();
            return pipeline;
        },
        &impl_->compilation);
    impl_->program.emplace(bindings.resource_slots(), impl_->pipeline);
}

PathRenderer::~PathRenderer() = default;
PathOutputs PathRenderer::make_outputs(std::uint32_t width, std::uint32_t height) const {
    const auto &state = active();
    return PathOutputs{std::make_unique<PathOutputs::Storage>(state.device, state.outputs->layout, width, height)};
}

std::optional<PathOutputs> PathRenderer::rebind_outputs(PathOutputs &&next) {
    auto &state = active();
    if (state.pending) throw std::logic_error("cannot replace path outputs during a pending batch");
    if (!next.storage_ || next.storage_->completed)
        throw std::invalid_argument("path renderer requires a fresh output set");
    const auto &fresh = *next.storage_;
    if (fresh.device != state.device.id() || fresh.layout != state.outputs->layout)
        throw std::invalid_argument("path output device or layout does not match the renderer");

    // Finish all allocations and validate the capture types and alias layout
    // before consuming the new set or changing the current publication.
    auto bindings = state.scene_bindings;
    fresh.bind(bindings);
    auto pipeline = state.program->bind(bindings.resource_slots());
    if (!state.work.counters.empty()) {
        const std::array<unsigned, 2 * path_tracing::manifold::Count> zeros{};
        check_runes(state.work.counters.upload(zeros));
    }
    state.pipeline = std::move(pipeline);
    state.arguments.sums = fresh.sums;
    state.arguments.residuals = fresh.residuals;
    PathOutputs old{std::exchange(state.outputs, std::move(next.storage_))};
    state.compile_ms = 0.;
    state.recording = {};
    state.compilation = {};
    state.compilation.program_cache_hit = true;
    if (!old.completed_spp()) return std::nullopt;
    return old;
}

std::map<std::string, std::uint64_t> PathRenderer::manifold_statistics() const {
    const auto &s = active();
    if (s.pending) throw std::logic_error("cannot read MNEE counters while a batch is pending");
    if (s.work.counters.empty()) return {};
    constexpr std::array labels{"candidates", "converged",       "projection_failed", "singular",
                                "stalled",    "blocked_or_dark", "inverse_trials",    "over_16_trials",
                                "resumes",    "connections",     "pt_owned"};
    static_assert(labels.size() == path_tracing::manifold::Count);
    auto counts = check_runes(s.work.counters.download());
    std::map<std::string, std::uint64_t> stats;
    for (unsigned i = 0; i < labels.size(); ++i)
        stats[labels[i]] = counts[2 * i] + (std::uint64_t(counts[2 * i + 1]) << 32u);
    stats["scratch_bytes"] = s.work.queue.size() * 4 + s.work.prefix.size() * 16 + s.work.checkpoint.size() * 16 +
                             s.work.size.size() * 4 + s.work.trials.size() * 4;
    return stats;
}

VolumeStatistics PathRenderer::volume_statistics() const {
    if (active().pending) throw std::logic_error("cannot read volume statistics while a batch is pending");
    return impl_->outputs->volume_statistics();
}

VolumeStatistics PathOutputs::Storage::volume_statistics() const {
    VolumeStatistics result;
    if (!buffers.counts.empty())
        for (const auto value : check_runes(buffers.counts.download())) {
            result.queries.coefficient_queries += value[0];
            result.queries.emission_queries += value[1];
            result.queries.intervals += value[2];
        }
    if (!buffers.direct_counts.empty())
        for (const auto value : check_runes(buffers.direct_counts.download())) {
            result.tracking.direct_tracking_events += value[0];
            result.connections.direct_connections += value[1];
        }
    if (!buffers.spatial_counts.empty())
        for (const auto value : check_runes(buffers.spatial_counts.download())) {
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
    if (!count || count > std::numeric_limits<std::uint32_t>::max() - impl_->outputs->completed)
        throw std::invalid_argument("batch samples must be positive and fit the global sample index");
    const auto start = std::chrono::steady_clock::now();
    impl_->outputs->publication.invalidate();
    try {
        auto &pending = impl_->pending.emplace();
        pending.start = start;
        pending.first = impl_->outputs->completed;
        pending.count = count;
        impl_->dispatch();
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
        pending.elapsed += profile.elapsed_ms;
        if (profile.gpu_ms && pending.gpu)
            *pending.gpu += *profile.gpu_ms;
        else
            pending.gpu.reset();
        pending.dispatches += profile.dispatch_count;
        pending.dependencies += profile.dependency_count;
        if (impl_->resume()) return {};
        impl_->outputs->publication.publish_completed(impl_->outputs->completed + pending.count);
        impl_->outputs->completed += pending.count;
        const BatchStatistics result{
            pending.first,
            pending.count,
            impl_->outputs->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pending.start).count(),
            pending.gpu,
            pending.elapsed,
            pending.submit_cpu_ms,
            pending.dispatches,
            pending.dependencies};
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

std::uint32_t PathRenderer::completed_spp() const noexcept { return impl_ ? impl_->outputs->completed : 0u; }
double PathRenderer::compile_ms() const noexcept { return impl_ ? impl_->compile_ms : 0.; }
const runes::PreparationDiagnostics &PathRenderer::recording_diagnostics() const { return active().recording; }
const runes::CompilationDiagnostics &PathRenderer::compilation_diagnostics() const { return active().compilation; }
void PathRenderer::validate() const {
    if (active().pending) throw std::logic_error("cannot validate a pending or failed path integrator");
    if (!numerical_checks || impl_->outputs->validated == impl_->outputs->completed) return;
    try {
        film_view().validate_numerics();
        impl_->outputs->validated = impl_->outputs->completed;
    } catch (...) {
        impl_->failed = true;
        impl_->outputs->publication.invalidate();
        throw;
    }
}
std::uint32_t PathRenderer::numerical_failure_pixels() const {
    if (active().pending || !impl_->outputs->completed)
        throw std::logic_error("numerical diagnostics require a completed batch");
    return impl_->outputs->numerical_failure_pixels();
}
DeviceFilmView PathRenderer::film_view() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->outputs->completed) throw std::logic_error("render at least one sample before reading the film");
    return impl_->outputs->publication.view();
}
Film PathRenderer::film() const {
    if (active().pending || !impl_->outputs->completed)
        throw std::logic_error("film requires a completed, valid batch");
    validate();
    return impl_->outputs->download(impl_->outputs->sums, impl_->outputs->residuals);
}
Film PathRenderer::aov(Aov kind) const {
    if (active().pending || !impl_->outputs->completed) throw std::logic_error("AOV requires a completed, valid batch");
    validate();
    return impl_->outputs->aov(kind);
}
} // namespace sowilo
