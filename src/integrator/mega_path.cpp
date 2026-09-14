#include "integrator/mega_path.hpp"
#include "geometry/ray_offset.hpp"
#include "camera/perspective.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "light/area_sampling.hpp"
#include "light/environment_sampling.hpp"
#include "sampler/path_sampler.hpp"
#include "surface/gpu_materials.hpp"

#include <chrono>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sowilo {
namespace {
using namespace gpu;
using Dimension = sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }
constexpr float ray_max = 0x1.fffffep127f;

Pdf checked_area_to_solid_angle(const Pdf &area, F distance_squared, F abs_light_cosine, UInt &invalid) {
    Float density = 0.f;
    if_(has_measure(area, PdfMeasure::Area) & (distance_squared > 0.f) & isfinite(distance_squared) &
        (abs_light_cosine > 0.f) & isfinite(abs_light_cosine), [&] {
        density = area.value * distance_squared / abs_light_cosine;
        // Pdf construction deliberately represents invalid densities as None.
        // Preserve arithmetic failure before it can become a null light event.
        if_(!isfinite(density), [&] { invalid = 1u; });
    });
    return solid_angle_pdf(density);
}


void direct_contribution(const GpuScene &scene, const Surface &surface, V3 throughput,
    const Evaluation &bsdf, V3 wi, V3 emitted, const Pdf &light_pdf, const Ray &shadow,
    Float3 &radiance, UInt &invalid) {
    const auto valid = finite3(bsdf.f) & finite3(emitted) & finite3(wi) & finite3(shadow.origin) &
                       finite3(shadow.direction) & (dot3(shadow.direction, shadow.direction) > 0.f);
    if_else(valid, [&] {
        if_(has_measure(light_pdf, PdfMeasure::SolidAngle) &
            (maximum_component(bsdf.f) > 0.f) & (maximum_component(emitted) > 0.f), [&] {
            const auto blocked = scene.accel->occluded(shadow);
            if_(!blocked, [&] {
                const auto weight = power_heuristic(light_pdf, bsdf.pdf);
                const auto cosine = absolute(dot3(surface.ns, wi));
                const auto contribution = scale(throughput * bsdf.f * emitted,
                                                 cosine * weight / light_pdf.value);
                if_else(finite3(contribution), [&] { radiance = radiance + contribution; },
                        [&] { invalid = 1u; });
            });
        });
    }, [&] { invalid = 1u; });
}

void direct_area(const GpuScene &scene, const GpuAreaLights &lights, bool plastic,
    const BsdfParameters &material, const Surface &surface, V3 throughput, U choice,
    F u, F v, float source_probability, Float3 &radiance, UInt &invalid) {
    const auto light = sample_area(lights, scene, choice, u, v);
    const auto delta = light.position - surface.position;
    const auto distance_squared = dot3(delta, delta);
    if_(!isfinite(distance_squared), [&] { invalid = 1u; });
    if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
        const auto wi = scale(delta, 1.f / sqrt(distance_squared));
        const auto light_cosine = dot3(light.normal, -wi);
        if_(light.double_sided | (light_cosine > 0.f), [&] {
            const auto conditional = checked_area_to_solid_angle(light.pdf, distance_squared, absolute(light_cosine), invalid);
            const auto pdf = selected_light_pdf(conditional, source_probability);
            const auto bsdf = evaluate_bsdf(plastic, material, surface, wi);
            direct_contribution(scene, surface, throughput, bsdf, wi, light.radiance, pdf,
                area_shadow_ray(surface.position, surface.ng, light.position, light.normal, wi,
                    surface.position_error, light.position_error, light.traversal_error), radiance, invalid);
        });
    });
}

void direct_environment(const GpuScene &scene, const GpuEnvironment &environment, bool plastic,
    const BsdfParameters &material, const Surface &surface, V3 throughput, F index, F u, F v,
    float source_probability, Float3 &radiance, UInt &invalid) {
    const auto light = gpu::environment_sample(environment, index, u, v);
    const auto pdf = selected_light_pdf(light.pdf, source_probability);
    const auto bsdf = evaluate_bsdf(plastic, material, surface, light.wi);
    const auto origin = offset_ray_origin(surface.position, surface.ng, light.wi, surface.position_error);
    direct_contribution(scene, surface, throughput, bsdf, light.wi, light.radiance, pdf,
        Ray{origin, light.wi, Float{0.f}, Float{ray_max}}, radiance, invalid);
}
} // namespace

struct MegaPathIntegrator::Impl {
    using Pipeline = runes::ComputePipeline<2, std::tuple<runes::BufferReadWrite<runes::float3>,
        runes::BufferReadWrite<std::uint32_t>, runes::Uniform<runes::uint2>>>;
    runes::Device device;
    runes::Buffer<runes::float3> sums;
    runes::Buffer<std::uint32_t> invalid;
    runes::UniformValue<runes::uint2> batch;
    Pipeline pipeline;
    std::uint32_t width{}, height{}, completed{};
    bool failed{};
    double compile_ms{};
};

MegaPathIntegrator::MegaPathIntegrator(const runes::Device &device, const HostScene &host, const GpuScene &scene,
    std::uint32_t width, std::uint32_t height, std::uint32_t seed, std::uint32_t max_depth)
    : impl_{std::make_unique<Impl>()} {
    const std::uint64_t count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || width > std::numeric_limits<int>::max() / 3 ||
        height > std::numeric_limits<int>::max() || count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing dimensions must be positive and fit image/pixel addressing limits");
    if (!max_depth || max_depth == std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing scattering depth must be positive and leave room for the terminal ray");
    if (!scene.accel.valid()) throw std::invalid_argument("path tracing requires a built scene acceleration structure");
    const auto camera_data = perspective_data(host.camera);
    const auto camera = check_gpu(device.create_buffer<runes::float4>(std::span{camera_data}));
    const auto materials = upload_materials(device, host);
    const auto lights = upload_area_lights(device, host);
    const auto environment = host.environment
        ? upload_environment(device, make_environment_distribution(*host.environment)) : GpuEnvironment{};
    const auto sources = make_light_source_selection(lights.count, environment.enabled);
    impl_->device = device; impl_->width = width; impl_->height = height;
    impl_->sums = device.create_buffer<runes::float3>(count);
    impl_->invalid = device.create_buffer<std::uint32_t>(count);
    impl_->batch = device.create_uniform(runes::uint2{0, 0});

    using namespace gpu;
    Kernel2D kernel = [scene, camera, materials, lights, environment, width, height, seed, max_depth,
                       sources](BufferReadWrite<runes::float3> sums,
                       BufferReadWrite<std::uint32_t> invalid_pixels, Uniform<runes::uint2> batch) {
        const auto x = dispatch_id().x, y = dispatch_id().y;
        const auto pixel = y * width + x;
        const auto bounds = batch.value();
        const auto first_sample = extract<0>(bounds), sample_count = extract<1>(bounds);
        Float3 sum = sums.read(pixel);
        UInt invalid = invalid_pixels.read(pixel);
        for_(0u, sample_count, 1u, [&](UInt offset) {
            if_(invalid != 0u, [&] { break_(); });
            PathSampler sampler{UInt{seed}, UInt{pixel}, UInt{first_sample + offset}};
            const auto jitter_x = sampler.next(), jitter_y = sampler.next();
            const auto primary = perspective_ray(camera, x, y, UInt{width}, UInt{height}, jitter_x, jitter_y);
            Float3 origin = primary.ray.origin, direction = primary.ray.direction;
            Float3 radiance = runes::float3{}, throughput = runes::float3{1, 1, 1};
            Float cone_width = 0.f, cone_spread = primary.cone_spread;
            Float3 previous_position = runes::float3{};
            Pdf previous_pdf = solid_angle_pdf(Float{0.f});
            Bool have_previous = false;
            // max_depth counts BSDF scattering events. The additional terminal
            // ray still evaluates emission/environment, completing both MIS strategies.
            for_(0u, max_depth + 1u, 1u, [&](UInt bounce) {
                const auto random = sampler.bounce();
                const auto hit = scene.accel->trace_closest(Ray{origin, direction, Float{0.f}, Float{ray_max}});
                if_(!hit.hit, [&] {
                    if (environment.enabled) {
                        Float weight = 1.f;
                        if_(have_previous, [&] {
                            const auto competing = selected_light_pdf(gpu::environment_pdf(environment, direction), sources.probability);
                            weight = power_heuristic(previous_pdf, competing);
                        });
                        radiance = radiance + scale(throughput * gpu::environment_eval(environment, direction), weight);
                    }
                    break_();
                });
                cone_width = cone_width + hit.t * cone_spread;
                const auto surface = surface_interaction(scene, hit, -direction, cone_width);
                const auto material_index = scene.instance_materials->read(hit.instance_index);
                const auto material = material_parameters(materials, material_index, surface);
                if (lights.count) {
                    const auto triangle = triangle_index(scene, hit);
                    const auto emitted = area_emission(lights, scene, triangle, -direction);
                    Float weight = 1.f;
                    if_(have_previous & (maximum_component(emitted) > 0.f), [&] {
                        // MIS geometry uses unoffset surface endpoints. Offsets are
                        // numerical ray construction details, never PDF distances.
                        const auto delta = surface.position - previous_position;
                        const auto distance_squared = dot3(delta, delta);
                        if_(!isfinite(distance_squared), [&] { invalid = 1u; });
                        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
                            const auto toward_previous = scale(-delta, 1.f / sqrt(distance_squared));
                            const auto conditional = checked_area_to_solid_angle(area_pdf(lights.inverse_area->read(triangle)),
                                distance_squared, absolute(dot3(surface.ng, toward_previous)), invalid);
                            weight = power_heuristic(previous_pdf, selected_light_pdf(conditional, sources.probability));
                        });
                    });
                    radiance = radiance + scale(throughput * emitted, weight);
                }
                if_(bounce == max_depth, [&] { break_(); });
                if (sources.count) {
                    const auto choice = select_light_source(sources, random.selection_raw);
                    auto area = [&] {
                        direct_area(scene, lights, materials.has_plastic, material, surface, throughput, choice,
                            random[dimension(Dimension::light_u)], random[dimension(Dimension::light_v)],
                            sources.probability, radiance, invalid);
                    };
                    auto sky = [&] {
                        direct_environment(scene, environment, materials.has_plastic, material, surface, throughput,
                            random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                            random[dimension(Dimension::light_v)], sources.probability, radiance, invalid);
                    };
                    if (environment.enabled && lights.count) if_else(choice < lights.count, area, sky);
                    else if (environment.enabled) sky();
                    else area();
                }
                if_(invalid != 0u, [&] { break_(); });
                const auto scattered = sample_bsdf(materials.has_plastic, material, surface,
                    random[dimension(Dimension::bsdf_component)], random[dimension(Dimension::bsdf_u)],
                    random[dimension(Dimension::bsdf_v)]);
                if_(!finite3(scattered.wi) | !finite3(scattered.f), [&] { invalid = 1u; break_(); });
                if_(!has_measure(scattered.pdf, PdfMeasure::SolidAngle) | (maximum_component(scattered.f) <= 0.f),
                    [&] { break_(); });
                const auto length_squared = dot3(scattered.wi, scattered.wi);
                if_(!(length_squared > 0.f) | !isfinite(length_squared), [&] { invalid = 1u; break_(); });
                throughput = scale(throughput * scattered.f,
                    absolute(dot3(surface.ns, scattered.wi)) / scattered.pdf.value);
                if_(!finite3(throughput), [&] { invalid = 1u; break_(); });
                if_(maximum_component(throughput) <= 0.f, [&] { break_(); });
                // The first roulette decision follows the third scattering event.
                if_(bounce + 1u >= 3u, [&] {
                    const auto survival = clamp(maximum_component(throughput), .05f, .95f);
                    if_(random[dimension(Dimension::roulette)] >= survival, [&] { break_(); });
                    throughput = scale(throughput, 1.f / survival);
                });
                previous_position = surface.position;
                previous_pdf = scattered.pdf;
                have_previous = true;
                direction = scale(scattered.wi, 1.f / sqrt(length_squared));
                origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
                // Broad diffuse footprints and roughness-dependent glossy growth
                // conservatively increase the projected checker filter diameter.
                Float broadening = 1.f;
                if (materials.has_plastic) if_(material.kind == 1u, [&] { broadening = 2.f * sqrt(material.alpha); });
                cone_spread = minimum(cone_spread + broadening, 2.f);
                if_(!finite3(origin) | !finite3(direction), [&] { invalid = 1u; break_(); });
            });
            if_(!finite3(radiance), [&] { invalid = 1u; });
            sum = sum + radiance; // Preserve sequential FP32 order across batch boundaries.
            if_(!finite3(sum), [&] { invalid = 1u; });
        });
        sums.write(pixel, sum);
        invalid_pixels.write(pixel, invalid);
    };
    const auto compile_start = std::chrono::steady_clock::now();
    impl_->pipeline = check_gpu(device.compile(kernel));
    impl_->compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start).count();
}

MegaPathIntegrator::~MegaPathIntegrator() = default;
MegaPathIntegrator::MegaPathIntegrator(MegaPathIntegrator &&) noexcept = default;
MegaPathIntegrator &MegaPathIntegrator::operator=(MegaPathIntegrator &&) noexcept = default;

BatchStatistics MegaPathIntegrator::render_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    if (!impl_ || impl_->failed) throw std::logic_error("path integrator is unavailable after a failed batch");
    if (!count || count > std::numeric_limits<std::uint32_t>::max() - impl_->completed)
        throw std::invalid_argument("batch samples must be positive and fit the global sample index");
    const auto start = std::chrono::steady_clock::now();
    const auto first = impl_->completed;
    try {
        runes::CommandEncoder commands;
        check_gpu(commands.update(impl_->batch, runes::uint2{first, count}));
        check_gpu(commands.dispatch(impl_->pipeline(impl_->sums, impl_->invalid, impl_->batch),
            runes::DispatchSize::two(impl_->width, impl_->height), group));
        const auto status = check_gpu(commands.download(impl_->invalid));
        const auto submission = check_gpu(impl_->device.submit(std::move(commands)));
        check_gpu(submission.wait());
        const auto invalid = check_gpu(status.wait());
        for (std::size_t i = 0; i != invalid.size(); ++i)
            if (invalid[i]) throw std::runtime_error("non-finite path arithmetic at pixel " + std::to_string(i));
        const auto profile = check_gpu(submission.profile());
        impl_->completed += count;
        return {first, count, impl_->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), profile.gpu_ms};
    } catch (...) { impl_->failed = true; throw; }
}

std::uint32_t MegaPathIntegrator::completed_spp() const noexcept { return impl_ ? impl_->completed : 0u; }
double MegaPathIntegrator::compile_ms() const noexcept { return impl_ ? impl_->compile_ms : 0.; }
Film MegaPathIntegrator::film() const {
    if (!impl_ || impl_->failed) throw std::logic_error("cannot read a failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    const auto sum = check_gpu(impl_->sums.download());
    std::vector<Vec3> pixels; pixels.reserve(sum.size());
    for (const auto value : sum) pixels.push_back(from_runes(value));
    return Film{impl_->width, impl_->height, std::move(pixels), impl_->completed};
}
} // namespace sowilo
