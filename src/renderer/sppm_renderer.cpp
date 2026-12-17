#include "renderer/sppm_renderer.hpp"
#include "renderer/programs.hpp"
#include "renderer/resources.hpp"
#include "integrator/sppm.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sowilo {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t slot_budget = 1u << 20;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

struct SppmRenderer::Impl {
    runes::Device device;
    struct Storage {
        runes::Buffer<sppm::Visible> visible;
        runes::Buffer<sppm::Photon> photons;
        runes::Buffer<runes::uint2> ranks; // bucket+1 and ordinal inside it
        runes::Buffer<std::uint32_t> counts, base, indices, allocated, photon_error;
        runes::Buffer<runes::float3> direct, compensation, tau, phi, sums, residuals;
        runes::Buffer<runes::float2> state; // effective count and squared search radius
        runes::Buffer<runes::uint2> hits;
        runes::Buffer<std::uint32_t> matches, invalid;
    } c;
    runes::DispatchSize image;
    sppm::Grid grid{};
    std::uint32_t slots{}, depth{};
    float alpha{};
    runes::Shader2D<runes::BindingGroup<sppm::CameraArgs>> camera;
    runes::Shader1D<runes::BindingGroup<sppm::ClearArgs>> clear;
    runes::Shader1D<runes::BindingGroup<sppm::PhotonArgs>> trace;
    runes::Shader1D<runes::BindingGroup<sppm::AllocateArgs>> allocate;
    runes::Shader1D<runes::BindingGroup<sppm::ScatterArgs>> scatter;
    runes::Shader2D<runes::BindingGroup<sppm::GatherArgs>> gather;
    runes::Shader2D<runes::BindingGroup<sppm::UpdateArgs>> update;
    FilmPublication publication;
    std::vector<SppmKernelDiagnostics> diagnostics;
    SppmStatistics stats;
    double compile_ms{};
    std::uint32_t completed{};
    bool failed{}, have_times{true}, have_intervals{true};
    runes::Submission pending;
    Clock::time_point started;
    double submit_cpu_ms{};
    ~Impl() {
        if (pending.valid()) (void)pending.wait();
    }

    template <class T> void buffer(runes::Buffer<T> &target, std::uint32_t size) {
        target = device.create_buffer<T>(size);
        stats.buffer_bytes += static_cast<std::uint64_t>(size) * runes::detail::storage_stride<T>;
    }

    template <unsigned Dimensions, typename Args, typename Function>
    auto compile(RenderBindings &bindings, const char *name, Function function) {
        auto &d = diagnostics.emplace_back();
        d.name = name;
        return bindings.shader(
            device, "sppm." + d.name,
            [&] {
                auto kernel = [function] {
                    if constexpr (Dimensions == 1) {
                        return runes::Kernel1D{[function](runes::BindingGroup<Args> args) {
                            runes::set_block_size(128);
                            function(args, runes::dispatch_id().x);
                        }};
                    } else {
                        return runes::Kernel2D{[function](runes::BindingGroup<Args> args) {
                            runes::set_block_size(8, 8);
                            const auto id = runes::dispatch_id();
                            function(args, id.y * runes::dispatch_size().x + id.x);
                        }};
                    }
                }();
                const auto start = Clock::now();
                auto pipeline = check_runes(
                    device.compile(kernel, {.immutable_fact_bytes = 0, .diagnostics = &d.compilation}), name);
                compile_ms += elapsed(start);
                d.recording.recorded = d.compilation.preparation.recorded;
                d.recording.recording_ms = kernel.recording().diagnostics.recording_ms;
                d.recording.record_validation_ms = kernel.recording().diagnostics.validation_ms;
                return pipeline;
            },
            &d.compilation);
    }

    void prepare(sppm::Transport transport, const RenderSettings &settings) {
        RenderBindings scene;
        scene.geometry(transport.scene);
        scene.path(transport.resources, settings);
        camera = compile<2, sppm::CameraArgs>(
            scene, "camera", [transport](const auto &args, runes::UInt p) { sppm::camera_pass(transport, args, p); });
        if (slots) {
            RenderBindings plain;
            clear = compile<1, sppm::ClearArgs>(plain, "clear", sppm::clear_grid);
            allocate = compile<1, sppm::AllocateArgs>(plain, "allocate_buckets", sppm::allocate_buckets);
            scatter = compile<1, sppm::ScatterArgs>(plain, "scatter", sppm::scatter);
            gather = compile<2, sppm::GatherArgs>(
                scene, "gather", [transport](const auto &args, runes::UInt p) { sppm::gather(transport, args, p); });
            scene.sampler(transport.photon_sampler);
            scene.light_sampler(transport.emission_sampler);
            trace = compile<1, sppm::PhotonArgs>(scene, "photon", [transport](const auto &args, runes::UInt id) {
                sppm::trace_photon(transport, args, id);
            });
        }
        RenderBindings film;
        film.path(transport.resources, settings);
        update = compile<2, sppm::UpdateArgs>(film, "update",
                                              [response = transport.resources.film](const auto &args, runes::UInt p) {
                                                  sppm::update(response, args, p);
                                              });
    }
};

SppmRenderer::SppmRenderer(const runes::Device &device, const GeometryResources &scene,
                           const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                           const RenderSettings &settings, const PreparationObserver &observer)
    : impl_(std::make_unique<Impl>()) {
    if (!width || !height || !within_image_encoder_limits(width, height) || !within_pixel_index_limits(width, height))
        throw std::invalid_argument("invalid SPPM raster dimensions");
    validate_configured_path_depth(settings.depth);
    const auto pixels = width * height;
    auto &r = *impl_;
    auto &c = r.c;
    r.device = device;
    r.image = runes::DispatchSize::two(width, height);
    r.depth = settings.depth;
    r.alpha = settings.sppm_alpha;
    const auto extent = length(resources.scene_upper - resources.scene_lower);
    const auto radius = settings.initial_radius ? settings.initial_radius : (extent > 0.f ? .005f * extent : .005f);
    if (!(settings.sppm_alpha > 0.f && settings.sppm_alpha < 1.f) || !(radius > 0.f) ||
        !std::isnormal(radius * radius) || !std::isfinite(extent) || extent / radius > 1.e7f)
        throw std::invalid_argument("invalid SPPM alpha or radius outside the representable spatial grid");
    const auto paths = settings.photons_per_iteration ? settings.photons_per_iteration : pixels;
    const auto deposits =
        settings.depth > 1 && resources.lights.count && scene.accel.valid() ? settings.depth - 1u : 0u;
    if (std::uint64_t{paths} * deposits > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("SPPM photons times deposit depth exceeds the per-iteration counter range");
    const auto block_size = deposits ? std::min(paths, slot_budget / deposits) : 0;
    r.slots = deposits * block_size;
    const auto bucket_count = std::bit_ceil(std::max(r.slots, 256u));
    r.grid = {(resources.scene_upper + resources.scene_lower) * .5f, 1.f / radius, block_size, bucket_count - 1u};
    r.stats.initial_radius = radius;
    r.stats.photons_per_iteration = paths;
    PreparationPhase upload{observer, "upload_integrator"};
    PreparedSampler photon_sampler;
    if (r.slots) {
        photon_sampler = prepare_sampler(device, settings.sampler, settings.seed ^ 0x9e3779b97f4a7c15ull);
        r.buffer(c.photons, r.slots);
        r.buffer(c.indices, r.slots);
        r.buffer(c.ranks, r.slots);
        r.buffer(c.counts, bucket_count);
        r.buffer(c.base, bucket_count);
        r.buffer(c.allocated, 1);
        if constexpr (numerical_checks) r.buffer(c.photon_error, 1);
    }
    r.buffer(c.visible, pixels);
    r.buffer(c.direct, pixels);
    r.buffer(c.compensation, pixels);
    r.buffer(c.state, pixels);
    r.buffer(c.hits, pixels);
    r.buffer(c.tau, pixels);
    r.buffer(c.matches, pixels);
    r.buffer(c.phi, pixels);
    r.buffer(c.sums, pixels);
    r.buffer(c.residuals, pixels);
    if constexpr (numerical_checks) r.buffer(c.invalid, pixels);
    r.publication = FilmPublication{c.sums, c.residuals, width, height, c.invalid};
    upload.finish();
    PreparationPhase compile{observer, "record_and_compile_sppm"};
    r.prepare({scene, resources, photon_sampler, resources.emission_sampler}, settings);
}

SppmRenderer::~SppmRenderer() = default;

void SppmRenderer::submit_batch(std::uint32_t count) {
    auto &r = *impl_;
    if (r.failed || r.pending.valid() || count != 1 || r.completed == ~0u)
        throw std::logic_error("SPPM requires one complete iteration per submission");
    r.publication.invalidate();
    r.started = Clock::now();
    const auto &c = r.c;
    try {
        runes::CommandEncoder commands;
        const auto paths = r.stats.photons_per_iteration;
        const float radius = r.stats.initial_radius;
        const sppm::CameraArgs camera{c.visible,      c.matches,       c.phi,       c.state, c.direct,
                                      c.compensation, radius * radius, r.completed, r.depth, c.invalid};
        check_runes(commands.begin_interval("camera"));
        check_runes(commands.dispatch(r.camera(camera), r.image));
        check_runes(commands.end_interval());
        if (r.slots) {
            const auto buckets = r.grid.bucket_mask + 1u;
            const sppm::ClearArgs clear{c.counts, c.allocated, c.ranks};
            const sppm::AllocateArgs allocate{c.counts, c.allocated, c.base};
            const sppm::ScatterArgs scatter{c.ranks, c.base, c.indices};
            const sppm::GatherArgs gather{c.visible, c.state, c.counts, c.base,  c.indices, c.photons,
                                          c.matches, c.phi,   r.grid,   r.depth, c.invalid};
            for (std::uint32_t first = 0; first < paths;) {
                const auto count_in_block = std::min(paths - first, r.grid.block_size);
                const sppm::PhotonArgs photon{c.counts,    c.photons, c.ranks, r.grid,
                                              r.completed, first,     r.depth, c.photon_error};
                check_runes(commands.begin_interval("clear_and_trace"));
                check_runes(commands.dispatch(r.clear(clear), buckets));
                check_runes(commands.dispatch(r.trace(photon), count_in_block));
                check_runes(commands.end_interval());
                check_runes(commands.begin_interval("index"));
                check_runes(commands.dispatch(r.allocate(allocate), buckets / sppm::buckets_per_group));
                check_runes(commands.dispatch(r.scatter(scatter), r.slots));
                check_runes(commands.end_interval());
                check_runes(commands.begin_interval("gather"));
                check_runes(commands.dispatch(r.gather(gather), r.image));
                check_runes(commands.end_interval());
                first += count_in_block;
            }
        }
        const sppm::UpdateArgs update{c.visible, c.matches, c.phi,       c.direct, c.compensation, c.state,  c.tau,
                                      c.hits,    c.sums,    c.residuals, r.alpha,  paths,          c.invalid};
        check_runes(commands.begin_interval("update"));
        check_runes(commands.dispatch(r.update(update), r.image));
        check_runes(commands.end_interval());
        const auto submit = Clock::now();
        r.pending = check_runes(r.device.submit(std::move(commands)), "SPPM iteration");
        r.submit_cpu_ms = elapsed(submit);
    } catch (...) {
        r.failed = true;
        throw;
    }
}

std::optional<BatchStatistics> SppmRenderer::wait_batch_for(std::chrono::nanoseconds timeout) {
    auto &r = *impl_;
    if (r.failed || !r.pending.valid()) throw std::logic_error("no SPPM iteration pending");
    if (!r.pending.wait_for(timeout)) return {};
    try {
        check_runes(r.pending.wait(), "SPPM iteration");
        const auto profile = check_runes(r.pending.profile());
        ++r.stats.submission_count;
        r.stats.dispatch_count += profile.dispatch_count;
        r.stats.dependency_count += profile.dependency_count;
        r.have_times = r.have_times && profile.gpu_ms.has_value();
        r.have_intervals = r.have_intervals && !profile.intervals.empty();
        if (r.have_intervals) {
            for (const auto &interval : profile.intervals) r.stats.stage_ms[interval.name] += interval.gpu_ms;
        } else {
            r.stats.stage_ms.clear();
        }
        r.pending = {};
        ++r.completed;
        if (r.slots) r.stats.emitted_photons += r.stats.photons_per_iteration;
        r.publication.publish_completed(r.completed);
        const auto cpu_ms = elapsed(r.started);
        return BatchStatistics{r.completed - 1u,  1u, r.completed, cpu_ms, r.have_times ? profile.gpu_ms : std::nullopt,
                               profile.elapsed_ms, r.submit_cpu_ms, profile.dispatch_count, profile.dependency_count};
    } catch (...) {
        r.failed = true;
        throw;
    }
}

std::uint32_t SppmRenderer::completed_spp() const noexcept { return impl_->completed; }
double SppmRenderer::compile_ms() const noexcept { return impl_->compile_ms; }
const std::vector<SppmKernelDiagnostics> &SppmRenderer::diagnostics() const { return impl_->diagnostics; }
DeviceFilmView SppmRenderer::film_view() const {
    if (impl_->failed || impl_->pending.valid() || !impl_->completed)
        throw std::logic_error("SPPM has no completed film");
    return impl_->publication.view();
}
void SppmRenderer::validate() const {
    const auto view = film_view();
    if constexpr (numerical_checks) {
        view.validate_numerics();
        if (impl_->slots && check_runes(impl_->c.photon_error.download()).front())
            throw std::runtime_error("non-finite SPPM photon path");
    }
}
Film SppmRenderer::film() const {
    validate();
    return film_view().download();
}
std::uint32_t SppmRenderer::numerical_failure_pixels() const {
    if constexpr (!numerical_checks) return 0u;
    (void)film_view();
    const auto values = check_runes(impl_->c.invalid.download());
    return static_cast<std::uint32_t>(std::count_if(values.begin(), values.end(), [](auto v) { return v != 0u; }));
}
SppmStatistics SppmRenderer::statistics() const {
    (void)film_view();
    auto result = impl_->stats;
    const auto states = check_runes(impl_->c.state.download());
    for (const auto &s : states) result.mean_radius += std::sqrt(double(s[1]));
    result.mean_radius /= static_cast<double>(states.size());
    for (const auto &h : check_runes(impl_->c.hits.download()))
        result.photon_hits += (std::uint64_t{h[1]} << 32) + h[0];
    return result;
}
} // namespace sowilo
