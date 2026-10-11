#include "integrator/mega_path.hpp"
#include "integrator/path_tracing.hpp"
#include "core/runes.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sowilo {

struct MegaPathIntegrator::Impl {
    using Pipeline =
        runes::ComputePipeline<2,
                               std::tuple<runes::BufferRead<runes::float3>, runes::BufferReadWrite<runes::float3>,
                                          runes::Uniform<runes::uint4>, runes::BufferReadWrite<runes::float3>,
                                          runes::BufferReadWrite<runes::float3>, runes::BufferReadWrite<std::uint32_t>,
                                          runes::BufferReadWrite<runes::uint4>, runes::BufferReadWrite<std::uint32_t>,
                                          runes::BufferReadWrite<std::uint32_t>>>;
    runes::Device device;
    runes::Buffer<runes::float3> sums;
    runes::Buffer<runes::float3> candidate_sums;
    runes::Buffer<runes::float3> residuals, candidate_residuals;
    std::array<runes::Buffer<runes::float3>, 4> aovs;
    std::array<runes::Buffer<runes::float3>, 4> candidate_aovs;
    std::array<runes::Buffer<runes::float3>, 4> aov_residuals, candidate_aov_residuals;
    std::uint32_t aov_mask{};
    runes::Buffer<std::uint32_t> invalid;
    runes::Buffer<std::uint32_t> candidate_invalid, urm_required;
    runes::Buffer<runes::uint3> volume_counts;
    runes::Buffer<runes::uint3> candidate_counts, direct_counts, candidate_direct_counts;
    runes::Buffer<runes::float3> urm_samples, urm_means;
    runes::UniformValue<runes::uint4> batch;
    Pipeline pipeline;
    std::uint32_t width{}, height{}, completed{}, validated{};
    std::uint32_t urm_capacity{1};
    bool failed{}, urm{}, sms{}, mapped_sms{}, deferred{};
    std::uint32_t depth{};
    std::size_t sms_capacity{};
    std::uint64_t sms_dispatches{}, sms_inverse_resumes{};
    SmsStatistics sms_published;
    std::array<std::uint64_t, 16> execution_totals{};
    runes::Buffer<std::uint32_t> execution_counts;
    std::uint32_t sms_last_count{};
    std::uint32_t sms_queue_budget_bytes{};
    runes::Buffer<runes::uint4> sms_jobs;
    runes::Buffer<std::uint32_t> sms_pending;
    runes::Buffer<std::uint32_t> sms_progress;
    std::shared_ptr<GpuFilmView::Validity> film_validity;
    double compile_ms{};
    runes::ir::PreparationDiagnostics recording;
    runes::ir::CompilationDiagnostics compilation;
    struct Pending {
        runes::Submission submission;
        runes::Readback<std::uint32_t> required, sms_required;
        runes::Readback<std::uint32_t> execution_required;
        std::chrono::steady_clock::time_point start;
        std::uint32_t first{}, count{};
        std::uint32_t first_row{}, strip_rows{};
        std::uint32_t first_pixel{}, tile_pixels{};
        runes::ThreadgroupSize group;
        std::optional<double> gpu_ms{0.};
        double elapsed_ms{};
        bool committing{};
        std::uint32_t attempts{};
        SmsStatistics sms_statistics;
    };
    std::optional<Pending> pending;
    void collect_execution(Pending &work) {
        if (execution_counts.empty()) return;
        const auto data = check_gpu(work.execution_required.wait());
        const auto first = mapped_sms ? work.first_pixel : work.first_row * width;
        const auto count = mapped_sms ? std::min(work.tile_pixels, width * height - first) : work.strip_rows * width;
        for (std::size_t pixel = first; pixel < std::size_t(first) + count; ++pixel)
            for (unsigned i = 0; i < execution_totals.size(); ++i) {
                const auto value = data[pixel * execution_totals.size() + i];
                if ((i == 15u && value) || value > ~std::uint64_t{} - execution_totals[i])
                    throw std::overflow_error("SMS execution statistics counter overflow");
                execution_totals[i] += value;
            }
    }
    void collect_sms_tile(Pending &work) {
        if (!sms || !depth) return;
        const auto first_pixel = mapped_sms ? work.first_pixel : work.first_row * width;
        const auto count =
            mapped_sms ? std::min(work.tile_pixels, width * height - first_pixel) : work.strip_rows * width;
        const auto rows = check_gpu(sms_jobs.download());
        auto &stats = work.sms_statistics;
        const auto jobs = std::size_t(count) * work.count * depth;
        for (std::size_t slot = 0; slot < jobs; ++slot) {
            const auto i = slot * gpu::sms::job_rows;
            const auto &job = rows[i], &key = rows[i + 1];
            // A cancelled batch can leave the same sample/pixel key in a
            // different slot when its tile stride differs. Range checks alone
            // count those stale duplicates; validate the slot's exact owner.
            const auto sample = work.first + slot / (std::size_t(count) * depth);
            const auto pixel = first_pixel + (slot / depth) % count;
            if (!key[1] || !job[3] || key[0] != sample || key[3] != pixel) continue;
            const auto trials = (std::uint64_t(job[1]) << 32u) | job[0];
            if (!trials) throw std::logic_error("completed SMS inverse job has no trials");
            if (trials > std::numeric_limits<std::uint64_t>::max() - stats.inverse_trials)
                throw std::overflow_error("SMS statistics counter overflow");
            ++stats.inverse_jobs;
            stats.inverse_trials += trials;
            stats.maximum_trials = std::max(stats.maximum_trials, trials);
            ++stats.inverse_trial_histogram[std::bit_width(trials) - 1u];
        }
    }
    ~Impl() {
        if (pending) (void)pending->submission.wait();
    }

    void submit_attempt(Pending &pending) {
        runes::CommandEncoder commands;
        const auto replay = pending.attempts++ != 0u ? 1u : 0u;
        const auto region = mapped_sms ? pending.first_pixel / pending.tile_pixels : pending.first_row;
        check_gpu(
            commands.update(batch, runes::uint4{pending.first, pending.count, urm_capacity, (region << 1u) | replay}));
        auto dispatch = runes::DispatchSize::two(width, pending.strip_rows);
        if (mapped_sms) {
            const auto active = std::min(pending.tile_pixels, width * height - pending.first_pixel);
            dispatch =
                runes::DispatchSize::two(std::min(active, gpu::sms::mapped_tile_side),
                                         (active + gpu::sms::mapped_tile_side - 1u) / gpu::sms::mapped_tile_side);
        }
        check_gpu(commands.dispatch(pipeline(sums, deferred ? candidate_sums : sums, batch, urm_samples, urm_means,
                                             urm_required, sms_jobs, sms_pending, sms_progress),
                                    dispatch, pending.group));
        if (urm) pending.required = check_gpu(commands.download(urm_required));
        if (!execution_counts.empty()) pending.execution_required = check_gpu(commands.download(execution_counts));
        if (sms) {
            pending.sms_required = check_gpu(commands.download(sms_pending));
            ++sms_dispatches;
        }
        pending.submission = check_gpu(device.submit(std::move(commands)));
    }

    runes::Submission submit_commit() {
        const std::size_t pixels = std::size_t(width) * height;
        runes::CommandEncoder commands;
        check_gpu(commands.copy(candidate_sums, sums, pixels));
        check_gpu(commands.copy(candidate_residuals, residuals, pixels));
        if constexpr (numerical_checks) check_gpu(commands.copy(candidate_invalid, invalid, pixels));
        if (!volume_counts.empty()) check_gpu(commands.copy(candidate_counts, volume_counts, pixels));
        if (!direct_counts.empty()) check_gpu(commands.copy(candidate_direct_counts, direct_counts, pixels));
        for (unsigned i = 0; i < 4; ++i)
            if (aov_mask & (1u << i)) {
                check_gpu(commands.copy(candidate_aovs[i], aovs[i], pixels));
                check_gpu(commands.copy(candidate_aov_residuals[i], aov_residuals[i], pixels));
            }
        return check_gpu(device.submit(std::move(commands)));
    }
};

MegaPathIntegrator::MegaPathIntegrator(const runes::Device &device, const GpuScene &scene,
                                       const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                                       const RenderSettings &settings, const PreparationObserver &observer,
                                       std::uint32_t sms_queue_budget_bytes)
    : impl_{std::make_unique<Impl>()} {
    validate_volume_direct_sampling(settings);
    validate_volume_direction_guide(settings.volume_direction_guide);
    if (settings.volume_direct_sampling == VolumeDirectSamplingKind::Auto &&
        resources.volume_direct_sampling == VolumeDirectSamplingKind::Auto)
        throw std::invalid_argument("volume direct auto strategy must be resolved during resource preparation");
    const auto max_depth = settings.depth;
    const std::uint64_t count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || width > std::numeric_limits<int>::max() / 3 || height > std::numeric_limits<int>::max() ||
        count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing dimensions must be positive and fit image/pixel addressing limits");
    if (max_depth == std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing scattering depth must leave room for the terminal ray");
    PreparationPhase upload{observer, "upload_integrator"};
    const auto materials = resources.materials;
    const auto volumes = resources.volumes;
    const auto lights = resources.lights;
    // A receiver and at least one caster consume two scattering events.
    // Prune the manifold program before recording when no such path fits.
    const bool mnee = settings.mnee && max_depth >= 2u &&
                      (settings.manifold_method == ManifoldMethod::Sms ? lights.count : lights.area.count) &&
                      (has_feature(materials.features, SceneFeature::Dielectric) ||
                       has_feature(materials.features, SceneFeature::Conductor)) &&
                      !has_feature(materials.features, SceneFeature::Cutouts);
    impl_->device = device;
    impl_->width = width;
    impl_->height = height;
    impl_->sums = device.create_buffer<runes::float3>(count);
    impl_->residuals = device.create_buffer<runes::float3>(count);
    if constexpr (numerical_checks) impl_->invalid = device.create_buffer<std::uint32_t>(count);
    if (settings.volume_statistics) impl_->volume_counts = device.create_buffer<runes::uint3>(count);
    if (settings.volume_statistics) impl_->direct_counts = device.create_buffer<runes::uint3>(count);
    impl_->urm = settings.transmittance == TransmittanceKind::UnbiasedRayMarching;
    impl_->sms = settings.mnee && settings.manifold_method == ManifoldMethod::Sms;
    if (impl_->sms && settings.manifold_statistics) {
        if (count > std::numeric_limits<std::uint32_t>::max() / gpu::ExecutionCounters::count)
            throw std::overflow_error("SMS statistics exceed buffer addressing limits");
        impl_->execution_counts = device.create_buffer<std::uint32_t>(count * gpu::ExecutionCounters::count);
    }
    impl_->mapped_sms = impl_->sms && resources.manifold_seeds.mapped;
    impl_->deferred = impl_->urm || impl_->sms;
    impl_->depth = settings.depth;
    if (!sms_queue_budget_bytes) throw std::invalid_argument("SMS queue budget must be positive");
    impl_->sms_queue_budget_bytes = sms_queue_budget_bytes;
    if (!settings.sms_trial_batch || settings.sms_trial_batch > 64u)
        throw std::invalid_argument("SMS trial batch must be in 1..64");
    impl_->sms_jobs = device.create_buffer<runes::uint4>(1u);
    impl_->sms_pending = device.create_buffer<std::uint32_t>(1u);
    impl_->sms_progress = device.create_buffer<std::uint32_t>(1u);
    if (impl_->deferred) {
        impl_->candidate_sums = device.create_buffer<runes::float3>(count);
        impl_->candidate_residuals = device.create_buffer<runes::float3>(count);
        if constexpr (numerical_checks) impl_->candidate_invalid = device.create_buffer<std::uint32_t>(count);
        if (settings.volume_statistics) impl_->candidate_counts = device.create_buffer<runes::uint3>(count);
        if (!impl_->direct_counts.empty()) impl_->candidate_direct_counts = device.create_buffer<runes::uint3>(count);
    }
    impl_->urm_samples = device.create_buffer<runes::float3>(impl_->urm ? count : 1);
    impl_->urm_means = device.create_buffer<runes::float3>(impl_->urm ? count : 1);
    impl_->urm_required = device.create_buffer<std::uint32_t>(impl_->urm ? count : 1);
    impl_->batch = device.create_uniform(runes::uint4{0, 0, 1, 0});
    impl_->aov_mask = settings.aovs;
    for (unsigned i = 0; i < 4; ++i)
        if (settings.aovs & (1u << i)) {
            impl_->aovs[i] = device.create_buffer<runes::float3>(count);
            impl_->aov_residuals[i] = device.create_buffer<runes::float3>(count);
        }
    if (impl_->deferred)
        for (unsigned i = 0; i < 4; ++i)
            if (settings.aovs & (1u << i)) {
                impl_->candidate_aovs[i] = device.create_buffer<runes::float3>(count);
                impl_->candidate_aov_residuals[i] = device.create_buffer<runes::float3>(count);
            }
    const auto render_aovs = impl_->deferred ? impl_->candidate_aovs : impl_->aovs;
    const auto render_invalid = impl_->deferred ? impl_->candidate_invalid : impl_->invalid;
    const auto render_counts = impl_->deferred ? impl_->candidate_counts : impl_->volume_counts;

    upload.finish();
    PreparationPhase record{observer, "record_kernel"};
    using namespace gpu;
    path_tracing::PathContext context{scene,
                                      resources,
                                      settings,
                                      width,
                                      height,
                                      mnee,
                                      render_aovs,
                                      impl_->aovs,
                                      impl_->deferred ? impl_->candidate_aov_residuals : impl_->aov_residuals,
                                      impl_->aov_residuals,
                                      impl_->deferred ? impl_->candidate_residuals : impl_->residuals,
                                      impl_->residuals,
                                      render_counts,
                                      impl_->volume_counts,
                                      impl_->deferred ? impl_->candidate_direct_counts : impl_->direct_counts,
                                      impl_->direct_counts,
                                      render_invalid,
                                      impl_->invalid,
                                      sms_queue_budget_bytes,
                                      impl_->execution_counts};
    Kernel2D kernel = [context](BufferRead<runes::float3> prior_sums, BufferReadWrite<runes::float3> sums,
                                Uniform<runes::uint4> batch, BufferReadWrite<runes::float3> samples_scratch,
                                BufferReadWrite<runes::float3> means_scratch, BufferReadWrite<std::uint32_t> required,
                                BufferReadWrite<runes::uint4> sms_jobs, BufferReadWrite<std::uint32_t> sms_pending,
                                BufferReadWrite<std::uint32_t> sms_progress) {
        path_tracing::trace_paths(context, prior_sums, sums, batch, samples_scratch, means_scratch, required, sms_jobs,
                                  sms_pending, sms_progress);
    };
    record.finish();
    impl_->recording = kernel.preparation_diagnostics();
    PreparationPhase compile{observer, "compile_kernel"};
    const auto compile_start = std::chrono::steady_clock::now();
    impl_->pipeline = check_gpu(device.compile(
        kernel, {.fast_math = false, .initial_threadgroup = {8, 8, 1}, .diagnostics = &impl_->compilation}));
    impl_->compile_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start).count();
    compile.finish();
}

MegaPathIntegrator::~MegaPathIntegrator() = default;
VolumeStatistics MegaPathIntegrator::volume_statistics() const {
    VolumeStatistics result;
    if (!impl_->volume_counts.empty())
        for (const auto value : check_gpu(impl_->volume_counts.download())) {
            result.coefficient_queries += value[0];
            result.emission_queries += value[1];
            result.intervals += value[2];
        }
    if (!impl_->direct_counts.empty())
        for (const auto value : check_gpu(impl_->direct_counts.download())) {
            result.direct_attempts += value[0];
            result.direct_tracking_events += value[1];
            result.direct_connections += value[2];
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
        pending.strip_rows = impl_->height;
        pending.group = group;
        impl_->sms_last_count = 0u;
        if (impl_->sms) {
            // Complete every pixel in a strip before reusing the queue for
            // another strip. Candidate film buffers remain private until all
            // strips finish, so cancellation cannot publish a partial batch.
            const auto rows_per_sample = impl_->sms_queue_budget_bytes / (gpu::sms::job_rows * sizeof(runes::uint4)) /
                                         std::max(1u, impl_->depth) / impl_->width;
            pending.strip_rows = std::min(impl_->height, std::max(1u, std::uint32_t(rows_per_sample / count)));
            std::uint64_t pixels = std::uint64_t(impl_->width) * pending.strip_rows;
            if (impl_->mapped_sms) {
                // Bound active lanes as well as samples per lane. A wide image
                // must not turn a single mapped dispatch into an entire row.
                const auto capacity = impl_->sms_queue_budget_bytes / (gpu::sms::job_rows * sizeof(runes::uint4)) /
                                      std::max(1u, impl_->depth) / count;
                pending.tile_pixels = std::min({gpu::sms::mapped_tile_capacity, impl_->width * impl_->height,
                                                std::max(1u, std::uint32_t(capacity))});
                pixels = pending.tile_pixels;
            }
            if (pixels > impl_->sms_pending.size())
                impl_->sms_pending = impl_->device.create_buffer<std::uint32_t>(pixels);
            if (pixels > impl_->sms_progress.size())
                impl_->sms_progress = impl_->device.create_buffer<std::uint32_t>(pixels);
            const auto limit = std::numeric_limits<std::uint32_t>::max();
            if (impl_->depth && (pixels > limit / gpu::sms::job_rows / impl_->depth ||
                                 count > limit / gpu::sms::job_rows / impl_->depth / pixels))
                throw std::overflow_error(
                    "SMS queue exceeds buffer addressing limits; reduce image size or batch size");
            const auto rows = pixels * count * impl_->depth * gpu::sms::job_rows;
            if (rows > impl_->sms_capacity) {
                impl_->sms_jobs = impl_->device.create_buffer<runes::uint4>(rows);
                impl_->sms_capacity = rows;
            }
        }
        impl_->submit_attempt(pending);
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
    if (!pending.submission.wait_for(timeout)) return {};
    try {
        check_gpu(pending.submission.wait());
        const auto profile = check_gpu(pending.submission.profile());
        if (pending.gpu_ms && profile.gpu_ms)
            *pending.gpu_ms += *profile.gpu_ms;
        else
            pending.gpu_ms.reset();
        pending.elapsed_ms += profile.elapsed_ms;
        if (impl_->deferred && !pending.committing) {
            impl_->collect_execution(pending);
            bool retry = false;
            if (impl_->urm) {
                std::uint32_t needed = 0;
                for (const auto count : check_gpu(pending.required.wait())) needed = std::max(needed, count);
                if (needed > impl_->urm_capacity) {
                    impl_->urm_capacity = needed;
                    const std::size_t entries = std::size_t(impl_->width) * impl_->height * needed;
                    impl_->urm_samples = impl_->device.create_buffer<runes::float3>(entries);
                    impl_->urm_means = impl_->device.create_buffer<runes::float3>(entries);
                    retry = true;
                }
            }
            if (impl_->sms) {
                const auto flags_by_pixel = check_gpu(pending.sms_required.wait());
                const auto end = impl_->mapped_sms
                                     ? std::min(pending.tile_pixels, impl_->width * impl_->height - pending.first_pixel)
                                     : std::size_t(pending.strip_rows) * impl_->width;
                bool inverse_resume = false;
                for (std::size_t pixel = 0; pixel < end; ++pixel) {
                    const auto flags = flags_by_pixel[pixel];
                    if (flags & 2u) throw std::overflow_error("SMS inverse probability counter overflow");
                    retry |= (flags & 1u) != 0u;
                    inverse_resume |= (flags & 4u) != 0u;
                }
                if (inverse_resume) ++impl_->sms_inverse_resumes;
            }
            if (retry) {
                impl_->submit_attempt(pending);
                return {};
            }
            impl_->collect_sms_tile(pending);
            if (impl_->mapped_sms && pending.tile_pixels < impl_->width * impl_->height - pending.first_pixel) {
                pending.first_pixel += pending.tile_pixels;
                pending.attempts = 0u;
                impl_->submit_attempt(pending);
                return {};
            }
            if (impl_->sms && !impl_->mapped_sms && pending.first_row + pending.strip_rows < impl_->height) {
                pending.first_row += pending.strip_rows;
                pending.strip_rows = std::min(pending.strip_rows, impl_->height - pending.first_row);
                pending.attempts = 0u;
                impl_->submit_attempt(pending);
                return {};
            }
            pending.submission = impl_->submit_commit();
            pending.committing = true;
            return {};
        }
        auto validity = std::make_shared<GpuFilmView::Validity>();
        impl_->completed += pending.count;
        auto &statistics = pending.sms_statistics;
        if (statistics.inverse_trials >
                std::numeric_limits<std::uint64_t>::max() - impl_->sms_published.session_inverse_trials ||
            statistics.inverse_jobs >
                std::numeric_limits<std::uint64_t>::max() - impl_->sms_published.session_inverse_jobs)
            throw std::overflow_error("SMS session statistics counter overflow");
        statistics.session_inverse_jobs = impl_->sms_published.session_inverse_jobs + statistics.inverse_jobs;
        statistics.session_inverse_trials = impl_->sms_published.session_inverse_trials + statistics.inverse_trials;
        statistics.session_maximum_trials =
            std::max(impl_->sms_published.session_maximum_trials, statistics.maximum_trials);
        for (unsigned i = 0; i < statistics.session_trial_histogram.size(); ++i)
            statistics.session_trial_histogram[i] =
                impl_->sms_published.session_trial_histogram[i] + statistics.inverse_trial_histogram[i];
        impl_->sms_published = statistics;
        impl_->sms_last_count = pending.count;
        impl_->film_validity = std::move(validity);
        const BatchStatistics result{
            pending.first,
            pending.count,
            impl_->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pending.start).count(),
            pending.gpu_ms,
            pending.elapsed_ms};
        impl_->pending.reset();
        return result;
    } catch (...) {
        impl_->failed = true;
        impl_->pending.reset();
        throw;
    }
}

bool MegaPathIntegrator::cancel_pending_batch() {
    auto &state = active();
    if (!state.sms || !state.pending || state.pending->committing) return false;
    // Drain only the currently bounded dispatch. Never publish candidate Film
    // or restart the remaining geometric trials while servicing cancellation.
    try {
        check_gpu(state.pending->submission.wait());
        state.collect_execution(*state.pending);
        state.pending.reset();
        if (state.completed) state.film_validity = std::make_shared<GpuFilmView::Validity>();
        return true;
    } catch (...) {
        state.failed = true;
        state.pending.reset();
        throw;
    }
}

BatchStatistics MegaPathIntegrator::render_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    submit_batch(count, group);
    for (;;) {
        // Advance scratch retries and result publication to completion.
        (void)impl_->pending->submission.wait();
        if (auto result = poll_batch()) return *result;
    }
}

SmsStatistics MegaPathIntegrator::sms_statistics() const {
    const auto &state = active();
    auto result = state.sms_published;
    result.dispatches = state.sms_dispatches;
    result.queue_capacity_bytes = state.sms_capacity * sizeof(runes::uint4);
    result.inverse_resume_dispatches = state.sms_inverse_resumes;
    result.execution = state.execution_totals;
    result.completed_image_rows =
        state.pending ? (state.mapped_sms ? state.pending->first_pixel / state.width : state.pending->first_row)
                      : (state.sms_last_count ? state.height : 0u);
    return result;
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
    const auto status = check_gpu(impl_->invalid.download());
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
    const auto sum = check_gpu(buffer.download());
    const auto residual = check_gpu(residuals.download());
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
