#include "volume/direct_sampling.hpp"
#include "volume/phase.hpp"
#include "volume/density_grid.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "light/source_sampling.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include "volume/runtime_volumes.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace gpu = sowilo::gpu;
namespace volume = sowilo::gpu::volume;
using Triple = std::array<double, 3>;

void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
struct Moments {
    double sum = 0., squared = 0.;
    unsigned count = 0;
    void add(double value) {
        check(std::isfinite(value), "nonfinite direct-segment observation");
        sum += value;
        squared += value * value;
        ++count;
    }
    double mean() const { return sum / count; }
    double error() const { return std::sqrt(std::max(0., squared / count - mean() * mean()) / count); }
    void expect(double expected, const std::string &label) const {
        const auto tolerance = 7. * error() + 3e-5 * std::max(1., std::abs(expected));
        check(std::abs(mean() - expected) <= tolerance, label + ": mean=" + std::to_string(mean()) +
                                                            " expected=" + std::to_string(expected) +
                                                            " standard_error=" + std::to_string(error()));
    }
};

struct Field {
    Triple absorption{}, scattering{}, emission{};
    double g = 0., constant = 1., slope = 0.;
};
struct Scenario {
    std::string name;
    std::vector<Field> fields;
    Vec3 origin{2, 2, 1}, anchor{3.2f, 2, 3};
    float length = 4.f;
    Triple incident{1., .7, 1.3}, intensity{8., 5., 3.};
    bool spot = false;
};
double hg(double cosine, double g) {
    const auto denominator = 1. + g * g - 2. * g * cosine;
    return (1. - g * g) / (4. * std::numbers::pi * denominator * std::sqrt(denominator));
}
double density(const Field &field, double z) { return field.constant + field.slope * z; }
double extinction(const Field &field, unsigned c) { return field.absorption[c] + field.scattering[c]; }
double optical_depth(const Scenario &s, unsigned c, double t) {
    double result = 0.;
    for (const auto &field : s.fields)
        result += extinction(field, c) * (density(field, s.origin.z) * t + .5 * field.slope * t * t);
    return result;
}
// Independent FP64 quadrature of the physical single-scattering integral. The
// linear VDB fixtures have exact density and optical-depth formulas in their
// interior, so this reference never uses the renderer's tracking/PDF helpers.
template <typename F> double integrate(const Scenario &s, F function) {
    constexpr unsigned intervals = 16384;
    const auto step = double(s.length) / intervals;
    double sum = function(0.) + function(s.length);
    for (unsigned i = 1; i < intervals; ++i) sum += (i % 2 ? 4. : 2.) * function(i * step);
    return sum * step / 3.;
}
double direct_reference(const Scenario &s, unsigned c) {
    return integrate(s, [&](double t) {
        const double z = s.origin.z + t, dx = s.anchor.x - s.origin.x, dy = s.anchor.y - s.origin.y,
                     dz = s.anchor.z - z;
        const auto distance_squared = dx * dx + dy * dy + dz * dz;
        const auto distance = std::sqrt(distance_squared);
        double scattering_phase = 0., shadow_depth = 0.;
        for (const auto &field : s.fields) {
            scattering_phase += field.scattering[c] * density(field, z) * hg(dz / distance, field.g);
            shadow_depth += extinction(field, c) * density(field, .5 * (z + s.anchor.z)) * distance;
        }
        double falloff = 1.;
        if (s.spot) {
            const auto cone = std::clamp(dx / distance, -1., 1.);
            const auto transition = std::clamp((cone - .4) / (.85 - .4), 0., 1.);
            falloff = std::pow(transition, 4.);
        }
        return s.incident[c] * scattering_phase * s.intensity[c] * falloff / distance_squared *
               std::exp(-optical_depth(s, c, t) - shadow_depth);
    });
}
double collision_reference(const Scenario &s, unsigned c) {
    return integrate(s, [&](double t) {
        double coefficient = 0.;
        for (const auto &field : s.fields) coefficient += field.scattering[c] * density(field, s.origin.z + t);
        return s.incident[c] * coefficient * std::exp(-optical_depth(s, c, t));
    });
}
double source_reference(const Scenario &s, unsigned c) {
    return integrate(s, [&](double t) {
        double coefficient = 0.;
        for (const auto &field : s.fields) coefficient += field.emission[c] * density(field, s.origin.z + t);
        return s.incident[c] * coefficient * std::exp(-optical_depth(s, c, t));
    });
}
Vec3 vec(const Triple &value) { return {float(value[0]), float(value[1]), float(value[2])}; }
float3 packed(const Triple &value) { return {float(value[0]), float(value[1]), float(value[2])}; }
std::shared_ptr<DensityGrid> linear_grid(const Field &field) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) accessor.setValue({x, y, z}, float(density(field, z)));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
}
GpuVolumes upload(Device &device, const Scenario &s) {
    std::vector<Medium> media;
    std::vector<Volume> regions;
    for (unsigned i = 0; i < s.fields.size(); ++i) {
        const auto &field = s.fields[i];
        Medium medium;
        medium.name = s.name + std::to_string(i);
        medium.kind = field.slope != 0. ? MediumKind::Grid : MediumKind::Homogeneous;
        medium.sigma_a = vec(field.absorption);
        medium.sigma_s = vec(field.scattering);
        medium.emission = vec(field.emission);
        medium.g = float(field.g);
        if (medium.kind == MediumKind::Grid) medium.grid = linear_grid(field);
        media.push_back(std::move(medium));
        regions.push_back({.medium_index = i, .bounds = {{0, 0, 0}, {7, 7, 7}}});
    }
    return test_upload_volumes(device, media, regions);
}

std::array<Moments, 3> sample_means(Device &device, const Scenario &s, unsigned count,
                                    volume::DirectDistanceTechnique technique) {
    const auto volumes = upload(device, s);
    constexpr unsigned fields = 7;
    auto output = device.create_buffer<float3>(count * fields);
    auto flags = device.create_buffer<uint4>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint4> metadata) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const Float3 origin = to_runes(s.origin), direction = float3{0, 0, 1}, anchor = to_runes(s.anchor);
        const Float3 incident = packed(s.incident);
        Var<std::uint32_t> invalid = 0u;
        const auto sample = volume::sample_direct_segment(volumes, origin, direction, Float{s.length}, incident,
                                                          sampling::pcg_hash(id + 0x91b3u), invalid, UInt{0u}, anchor,
                                                          Bool{true}, Bool{true}, nullptr, technique);
        const auto old = volume::sample_collision_segment(volumes, origin, direction, Float{s.length}, incident,
                                                          sampling::pcg_hash(id + 0xe733u), invalid, UInt{0u});
        Var<runes::float3> direct = float3{}, escaped = float3{}, scattered = float3{}, old_escaped = float3{},
                           old_scattered = float3{};
        if_(sample.direct_sample.valid.load(), [&] {
            const auto t = sample.direct_sample.distance.load();
            const auto position = origin + scale(direction, t);
            const auto delta = anchor - position;
            const auto distance_squared = dot3(delta, delta), distance = sqrt(distance_squared);
            const auto wi = scale(delta, 1.f / distance);
            volume::PhaseMixture phase(volumes, volume::RayPoint{origin, direction, t, Float{s.length}});
            const auto phase_value = phase.evaluate(direction, wi).value;
            Var<runes::float3> depth = float3{};
            for (const auto &field : s.fields) {
                const auto rho = float(field.constant) + .5f * float(field.slope) * (extract<2>(position) + s.anchor.z);
                depth.store(depth.load() + (scale(Float3{packed({field.absorption[0] + field.scattering[0],
                                                                 field.absorption[1] + field.scattering[1],
                                                                 field.absorption[2] + field.scattering[2]})},
                                                  rho * distance)));
            }
            Var<float> falloff = 1.f;
            if (s.spot) {
                const auto transition = clamp((extract<0>(wi) - .4f) / (.85f - .4f), 0.f, 1.f);
                falloff.store(transition * transition * transition * transition);
            }
            direct.store(scale(sample.direct_sample.scattering_weight.load() * phase_value *
                                   Float3{packed(s.intensity)} * volume::exponential(depth.load(), Float{1.f}),
                               falloff.load() / distance_squared));
        });
        if_else(
            sample.continuation.collision.scattered.load(),
            [&] { scattered.store(sample.continuation.throughput.load()); },
            [&] { escaped.store(sample.continuation.throughput.load()); });
        if_else(
            old.continuation.collision.scattered.load(),
            [&] { old_scattered.store(old.continuation.throughput.load()); },
            [&] { old_escaped.store(old.continuation.throughput.load()); });
        out.write(id * fields, direct.load());
        out.write(id * fields + 1u, escaped.load());
        out.write(id * fields + 2u, scattered.load());
        out.write(id * fields + 3u, sample.source_radiance.load());
        out.write(id * fields + 4u, old_escaped.load());
        out.write(id * fields + 5u, old_scattered.load());
        out.write(id * fields + 6u, old.source_radiance.load());
        Var<std::uint32_t> relation = 0u;
        if_(sample.direct_sample.valid.load(), [&] {
            relation.store(1u);
            if_else(
                sample.continuation.collision.scattered.load(),
                [&] {
                    if_else(
                        sample.direct_sample.distance.load() < sample.continuation.collision.distance.load(),
                        [&] { relation.store(2u); }, [&] { relation.store(3u); });
                },
                [&] { relation.store(4u); });
        });
        metadata.write(id,
                       make_uint4(invalid.load(), relation.load(), cast<unsigned>(sample.direct_sample.valid.load()),
                                  cast<unsigned>(sample.continuation.collision.scattered.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, flags), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto metadata = require(flags.download());
    std::array<std::array<Moments, 3>, fields> moments;
    std::array<unsigned, 5> relations{};
    for (unsigned i = 0; i < count; ++i) {
        check(metadata[i][0] == 0u, s.name + " numerical status=" + std::to_string(metadata[i][0]));
        ++relations[metadata[i][1]];
        for (unsigned field = 0; field < fields; ++field)
            for (unsigned c = 0; c < 3; ++c) moments[field][c].add(values[i * fields + field][c]);
    }
    for (unsigned c = 0; c < 3; ++c) {
        const auto label =
            s.name + " technique=" + std::to_string(unsigned(technique)) + " channel=" + std::to_string(c);
        const auto escape = s.incident[c] * std::exp(-optical_depth(s, c, s.length));
        const auto scattering = collision_reference(s, c), emission = source_reference(s, c);
        moments[0][c].expect(direct_reference(s, c), label + " direct integral");
        moments[1][c].expect(escape, label + " continuation escape");
        moments[2][c].expect(scattering, label + " continuation scattering");
        moments[3][c].expect(emission, label + " source radiance");
        moments[4][c].expect(escape, label + " legacy escape");
        moments[5][c].expect(scattering, label + " legacy scattering");
        moments[6][c].expect(emission, label + " legacy source radiance");
        for (unsigned field = 1; field <= 3; ++field) {
            const auto a = moments[field][c], b = moments[field + 3u][c];
            const auto tolerance = 7. * std::hypot(a.error(), b.error()) + 3e-5;
            check(std::abs(a.mean() - b.mean()) <= tolerance, label + " changed legacy continuation/source mean");
        }
    }
    if (s.name == "rgb-point" && technique == volume::DirectDistanceTechnique::Equiangular)
        check(relations[2] > 0u && relations[3] > 0u && relations[4] > 0u,
              "equiangular direct sample must survive before/after real continuation and continuation escape");
    if (s.name == "source-absorption")
        check(relations[0] == count, "pure source/absorber created a direct scattering sample");
    std::cout << s.name << " technique=" << unsigned(technique) << " direct=" << moments[0][0].mean()
              << " reference=" << direct_reference(s, 0) << " samples=" << count << '\n';
    return moments[0];
}

Scenario rgb_scenario() { return {"rgb-point", {{{.2, .3, .4}, {.4, .2, .1}, {.3, .1, .2}, .45}}}; }
void exercise(Device &device, Scenario scenario, unsigned count) {
    for (auto technique : {volume::DirectDistanceTechnique::Distance, volume::DirectDistanceTechnique::Equiangular,
                           volume::DirectDistanceTechnique::Mis})
        sample_means(device, scenario, count, technique);
}

void degenerate_and_disabled(Device &device, unsigned count) {
    auto s = rgb_scenario();
    const auto volumes = upload(device, s);
    auto output = device.create_buffer<float4>(count);
    auto status = device.create_buffer<uint4>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<uint4> flags) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const Float3 origin = to_runes(s.origin), direction = float3{0, 0, 1}, on_ray = float3{2, 2, 8};
        Var<std::uint32_t> invalid = 0u;
        const auto seed = sampling::pcg_hash(id + 817u);
        const auto distance = volume::sample_direct_segment(
            volumes, origin, direction, Float{s.length}, Float3{packed(s.incident)}, seed, invalid, UInt{0u}, on_ray,
            Bool{true}, Bool{true}, nullptr, volume::DirectDistanceTechnique::Distance);
        const auto fallback =
            volume::sample_direct_segment(volumes, origin, direction, Float{s.length}, Float3{packed(s.incident)}, seed,
                                          invalid, UInt{0u}, on_ray, Bool{true}, Bool{true});
        const auto disabled =
            volume::sample_direct_segment(volumes, origin, direction, Float{s.length}, Float3{packed(s.incident)}, seed,
                                          invalid, UInt{0u}, Float3{to_runes(s.anchor)}, Bool{true}, Bool{false});
        out.write(id, make_float4(volume::absolute_max_component(distance.direct_sample.scattering_weight.load() -
                                                                 fallback.direct_sample.scattering_weight.load()),
                                  volume::absolute_max_component(distance.continuation.throughput.load() -
                                                                 fallback.continuation.throughput.load()),
                                  volume::absolute_max_component(distance.continuation.throughput.load() -
                                                                 disabled.continuation.throughput.load()),
                                  volume::absolute_max_component(distance.source_radiance.load() -
                                                                 disabled.source_radiance.load())));
        flags.write(
            id, make_uint4(invalid.load(), cast<unsigned>(disabled.direct_sample.valid.load()),
                           cast<unsigned>(distance.direct_sample.valid.load() != fallback.direct_sample.valid.load()),
                           cast<unsigned>(distance.continuation.collision.scattered.load() !=
                                          disabled.continuation.collision.scattered.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    for (const auto value : require(output.download()))
        for (unsigned c = 0; c < 4; ++c)
            check(value[c] == 0.f, "degenerate/disabled direct strategy altered continuation");
    for (const auto value : require(status.download()))
        for (unsigned c = 0; c < 4; ++c) check(value[c] == 0u, "degenerate endpoint fallback status mismatch");
}

void partitioned_segment(Device &device, unsigned count) {
    const auto whole = rgb_scenario();
    auto left = whole, right = whole;
    left.name = "split-left";
    right.name = "split-right";
    left.length = 1.75f;
    right.origin.z += left.length;
    right.length -= left.length;
    for (unsigned c = 0; c < 3; ++c) right.incident[c] *= std::exp(-optical_depth(whole, c, left.length));
    for (auto technique : {volume::DirectDistanceTechnique::Distance, volume::DirectDistanceTechnique::Equiangular,
                           volume::DirectDistanceTechnique::Mis}) {
        const auto a = sample_means(device, whole, count, technique);
        const auto b = sample_means(device, left, count, technique);
        const auto c = sample_means(device, right, count, technique);
        for (unsigned channel = 0; channel < 3; ++channel) {
            // The streams intentionally need not match across parameterizations;
            // test the complete physical integral with conservative covariance.
            const auto tolerance = 7. * (a[channel].error() + b[channel].error() + c[channel].error()) + 1e-4;
            check(std::abs(a[channel].mean() - b[channel].mean() - c[channel].mean()) <= tolerance,
                  "splitting the medium segment changed direct-light energy");
            check(std::abs(direct_reference(whole, channel) - direct_reference(left, channel) -
                           direct_reference(right, channel)) < 1e-9,
                  "independent split reference does not partition the physical integral");
        }
    }
}

HostScene native_area_scene(bool heterogeneous = false) {
    HostScene host;
    host.camera = {{2, 2, 1}, {2, 2, 5}, {0, 1, 0}, .001f};
    host.materials.push_back({.name = "black", .kind = MaterialKind::Matte, .color = {0, 0, 0}});
    host.meshes.push_back(make_quad_mesh({0, 0, 5}, {7, 0, 5}, {7, 7, 5}, {0, 7, 5}));
    host.instances.push_back({.name = "terminal", .mesh_index = 0, .material_index = 0});
    // The primary ray misses this emitter; it is reached only by NEE or a
    // phase-sampled continuation. All camera/light connections stay in fog.
    host.meshes.push_back(make_quad_mesh({2.5f, 1, 2}, {2.5f, 3, 2}, {2.5f, 3, 4}, {2.5f, 1, 4}));
    host.emitters.push_back({"area", {4, 2, 1}, true});
    host.instances.push_back({.name = "area", .mesh_index = 1, .material_index = 0, .emitter_index = 0u});
    Medium medium;
    medium.name = "rgb fog";
    medium.kind = heterogeneous ? MediumKind::Grid : MediumKind::Homogeneous;
    medium.sigma_a = {.1f, .2f, .1f};
    medium.sigma_s = {.15f, .3f, .5f};
    if (heterogeneous) {
        Field field;
        field.constant = .2;
        field.slope = .1;
        medium.grid = linear_grid(field);
    }
    host.media.push_back(std::move(medium));
    host.volumes.push_back({.name = "fog", .medium_index = 0, .bounds = {{0, 0, 0}, {7, 7, 7}}});
    return host;
}
RenderSettings direct_settings() {
    return {.seed = 90319,
            .depth = 1,
            .volume_sampling = VolumeSamplingKind::Collision,
            .volume_direct_sampling = VolumeDirectSamplingKind::DistanceEquiangularMis};
}
std::array<Moments, 3> film_moments(const Film &film) {
    std::array<Moments, 3> result;
    for (unsigned i = 0; i < film.sums().size(); ++i) {
        const auto value = film.average(i);
        result[0].add(value.x);
        result[1].add(value.y);
        result[2].add(value.z);
    }
    return result;
}
void same_film(const Film &a, const Film &b, const std::string &message) {
    check(a.samples_per_pixel() == b.samples_per_pixel() && a.sums().size() == b.sums().size(), message + " shape");
    for (unsigned i = 0; i < a.sums().size(); ++i) {
        const auto x = a.sums()[i], y = b.sums()[i];
        check(x.x == y.x && x.y == y.y && x.z == y.z, message);
        const auto rx = a.residual(i), ry = b.residual(i);
        check(rx.x == ry.x && rx.y == ry.y && rx.z == ry.z, message + " compensation");
        const auto ax = a.average(i), ay = b.average(i);
        check(ax.x == ay.x && ax.y == ay.y && ax.z == ay.z, message + " resolved average");
    }
}
bool same_statistics(const VolumeStatistics &a, const VolumeStatistics &b) {
    return a.coefficient_queries == b.coefficient_queries && a.emission_queries == b.emission_queries &&
           a.intervals == b.intervals && a.direct_attempts == b.direct_attempts &&
           a.direct_tracking_events == b.direct_tracking_events && a.direct_connections == b.direct_connections;
}
Triple rectangle_reference(double x, double y_min, double y_max, double z_min, double z_max, const Triple &emitted) {
    // Independent FP64 midpoint cubature over camera distance and physical
    // emitter area. This includes neither sampled PDFs nor MIS weights.
    constexpr unsigned nt = 160, ny = 80, nz = 80;
    constexpr Triple extinction{.25, .5, .6}, scattering{.15, .3, .5};
    const double measure = (4. / nt) * ((y_max - y_min) / ny) * ((z_max - z_min) / nz);
    Triple value{};
    for (unsigned it = 0; it < nt; ++it)
        for (unsigned iy = 0; iy < ny; ++iy)
            for (unsigned iz = 0; iz < nz; ++iz) {
                const double t = (it + .5) * 4. / nt;
                const double y = y_min + (iy + .5) * (y_max - y_min) / ny, z = z_min + (iz + .5) * (z_max - z_min) / nz;
                const double r2 = x * x + y * y + (z - t) * (z - t), r = std::sqrt(r2);
                for (unsigned c = 0; c < 3; ++c)
                    value[c] += scattering[c] * emitted[c] * std::exp(-extinction[c] * (t + r)) * std::abs(x) *
                                measure / (4. * std::numbers::pi * r2 * r);
            }
    return value;
}
Triple area_reference() { return rectangle_reference(.5, -1., 1., 1., 3., {4., 2., 1.}); }
void add_null_interface(HostScene &host) {
    const auto material = static_cast<unsigned>(host.materials.size());
    const auto mesh = static_cast<unsigned>(host.meshes.size());
    host.materials.push_back({.name = "null interface", .kind = MaterialKind::Interface});
    host.meshes.push_back(make_quad_mesh({0, 0, 2.5f}, {7, 0, 2.5f}, {7, 7, 2.5f}, {0, 7, 2.5f}));
    host.instances.push_back({.name = "null interface",
                              .mesh_index = mesh,
                              .material_index = material,
                              .medium_interface = MediumInterface{~0u, ~0u}});
}
void native_area_energy(Device &device, unsigned count, bool split_by_interface = false) {
    auto host = native_area_scene();
    if (split_by_interface) {
        // An optically inert interface splits both the camera segment and
        // some light connections. Independent fog is physically unchanged;
        // the same quadrature must hold with a new endpoint per segment and
        // the original angular-MIS reference across phase-ray interfaces.
        add_null_interface(host);
    }
    auto settings = direct_settings();
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator integrator(device, geometry, resources, 8, 8, settings);
    (void)integrator.render_batch(std::max(128u, count / 64u));
    const auto actual = film_moments(integrator.film());
    const auto expected = area_reference();
    for (unsigned c = 0; c < 3; ++c) {
        actual[c].expect(expected[c], std::string{split_by_interface ? "null-interface area" : "native area"} +
                                          " single-scattering/phase-hit energy channel " + std::to_string(c));
        std::cout << (split_by_interface ? "null-interface area[" : "native area[") << c << "]=" << actual[c].mean()
                  << " reference=" << expected[c] << '\n';
    }
    check(integrator.numerical_failure_pixels() == 0, "native area energy numerical failure");
    settings.depth = 0;
    MegaPathIntegrator terminal(device, geometry, resources, 4, 4, settings);
    (void)terminal.render_batch(32);
    for (const auto value : terminal.film().sums())
        check(value.x == 0.f && value.y == 0.f && value.z == 0.f,
              "depth zero counted a scattering direct-light sample");
}
void verify_spatial_pmf_shift(Device &device, const GpuLightSampler &sampler) {
    auto output = device.create_buffer<float2>(sampler.count);
    Kernel1D kernel = [=](BufferWrite<float2> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        out.write(id, make_float2(light_source_pmf(sampler, id, Float3{float3{2, 2, 1}}),
                                  light_source_pmf(sampler, id, Float3{float3{2, 2, 4.5f}})));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), sampler.count));
    require(require(device.submit(std::move(commands))).wait());
    double difference = 0.;
    for (const auto value : require(output.download())) difference += std::abs(double(value[0]) - value[1]);
    check(difference > .1, "multi-area BVH fixture must change source PMF substantially along the camera segment");
}
void native_multisource_energy(Device &device, unsigned count) {
    auto expected = area_reference();
    const auto second = rectangle_reference(-.5, -1.5, 1.5, 2.6, 3.8, {.7, 3., 1.6});
    for (unsigned c = 0; c < 3; ++c) expected[c] += second[c];
    for (bool split_by_interface : {false, true}) {
        auto host = native_area_scene();
        // The two rectangles lie on opposite sides of x=2. A segment from
        // the camera ray to either rectangle cannot intersect the other one.
        // The later, broad rectangle changes the spatial source distribution
        // substantially between selection and the sampled scattering point.
        host.meshes.push_back(
            make_quad_mesh({1.5f, .5f, 3.6f}, {1.5f, 3.5f, 3.6f}, {1.5f, 3.5f, 4.8f}, {1.5f, .5f, 4.8f}));
        host.emitters.push_back({"late area", {.7f, 3.f, 1.6f}, true});
        host.instances.push_back({.name = "late area", .mesh_index = 2, .material_index = 0, .emitter_index = 1u});
        if (split_by_interface) add_null_interface(host);
        const auto geometry = upload_scene(device, host);
        for (const auto kind : {LightSamplerKind::Uniform, LightSamplerKind::Power, LightSamplerKind::Bvh}) {
            auto settings = direct_settings();
            settings.light_sampler = kind;
            const auto label = std::string{"native multi-area "} + std::string{light_sampler_name(kind)} +
                               (split_by_interface ? " split" : " whole");
            std::cout << label << " started" << std::endl;
            const auto resources = prepare_render_resources(device, host, settings);
            check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
            static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                          "renderer resources retained legacy volume descriptors");
            check(resources.lights.count == 4u,
                  "multi-area fixture must contain four independently selected triangles");
            if (kind == LightSamplerKind::Bvh) verify_spatial_pmf_shift(device, resources.light_sampler);
            MegaPathIntegrator integrator(device, geometry, resources, 8, 8, settings);
            (void)integrator.render_batch(std::max(512u, count / 64u));
            const auto actual = film_moments(integrator.film());
            for (unsigned c = 0; c < 3; ++c) {
                actual[c].expect(expected[c], label + " phase-hit/NEE energy channel " + std::to_string(c));
                std::cout << label << '[' << c << "]=" << actual[c].mean() << " reference=" << expected[c] << '\n';
            }
            check(integrator.numerical_failure_pixels() == 0, label + " numerical failure");
        }
    }
}
void native_transmittance_methods(Device &device, unsigned count, unsigned selected_method = ~0u) {
    constexpr std::array methods{TransmittanceKind::Delta,
                                 TransmittanceKind::Ratio,
                                 TransmittanceKind::ResidualDelta,
                                 TransmittanceKind::ResidualRatio,
                                 TransmittanceKind::PowerSeriesSingle,
                                 TransmittanceKind::PowerSeriesTruncated,
                                 TransmittanceKind::PowerSeriesRecursive,
                                 TransmittanceKind::PowerSeriesCmf,
                                 TransmittanceKind::UnbiasedRayMarching,
                                 TransmittanceKind::PowerSeriesCmfMajorant};
    if (selected_method != ~0u && selected_method >= methods.size())
        throw std::invalid_argument("unknown native transmittance method case");
    const auto host = native_area_scene();
    const auto expected = area_reference();
    const auto geometry = upload_scene(device, host);
    auto settings = direct_settings();
    const auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    // Homogeneous control is intentional: this isolates compatibility of each
    // connection estimator with distance/phase MIS. Heterogeneous statistics
    // and URM scratch replay have separate tests, with independent references.
    for (unsigned index = 0; index < methods.size(); ++index) {
        if (selected_method != ~0u && selected_method != index) continue;
        const auto method = methods[index];
        settings.transmittance = method;
        const auto label = std::string{"native transmittance "} + std::string{transmittance_name(method)};
        std::cout << label << " started" << std::endl;
        MegaPathIntegrator integrator(device, geometry, resources, 8, 8, settings);
        (void)integrator.render_batch(std::max(512u, count / 64u));
        const auto actual = film_moments(integrator.film());
        for (unsigned c = 0; c < 3; ++c) {
            actual[c].expect(expected[c], label + " direct-distance energy channel " + std::to_string(c));
            std::cout << label << '[' << c << "]=" << actual[c].mean() << " reference=" << expected[c] << '\n';
        }
        check(integrator.numerical_failure_pixels() == 0, label + " numerical failure");
    }
}
void native_independent_source(Device &device, unsigned count) {
    auto host = native_area_scene();
    host.instances.resize(1);
    host.meshes.resize(1);
    host.emitters.clear();
    host.media.clear();
    host.volumes.clear();
    Medium source;
    source.name = "independent emission field";
    source.kind = MediumKind::Grid;
    source.grid = linear_grid(Field{});
    source.density_scale = 0.f;
    source.emission = {.4f, .2f, .1f};
    source.emission_grid = linear_grid(Field{});
    host.media.push_back(source);
    host.volumes.push_back({.medium_index = 0});
    host.media.push_back({.name = "absorption", .kind = MediumKind::Homogeneous, .sigma_a = {.3f, 0.f, .7f}});
    host.volumes.push_back({.medium_index = 1, .bounds = {{0, 0, 0}, {7, 7, 7}}});
    auto settings = direct_settings();
    settings.depth = 0;
    settings.volume_statistics = true;
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    check(resources.volumes.emissive && !resources.volumes.scattering, "independent source fixture classification");
    MegaPathIntegrator zero(device, geometry, resources, 8, 8, settings);
    (void)zero.render_batch(std::max(128u, count / 64u));
    const auto actual = film_moments(zero.film());
    constexpr Triple absorption{.3, 0., .7}, emission{.4, .2, .1};
    for (unsigned c = 0; c < 3; ++c) {
        const double expected =
            emission[c] * (absorption[c] == 0. ? 4. : -std::expm1(-4. * absorption[c]) / absorption[c]);
        actual[c].expect(expected, "independent emission/absorption overlap channel " + std::to_string(c));
    }
    const auto stats = zero.volume_statistics();
    check(stats.direct_attempts == 0 && stats.direct_connections == 0,
          "source-only scene incorrectly sampled a scattering direct endpoint");
    settings.depth = 1;
    MegaPathIntegrator one(device, geometry, resources, 8, 8, settings);
    (void)one.render_batch(std::max(128u, count / 64u));
    same_film(zero.film(), one.film(), "depth zero omitted or duplicated source-only emission");
}
void native_replay_and_statistics(Device &device, VolumeDirectSamplingKind direct) {
    const auto host = native_area_scene(true);
    auto settings = direct_settings();
    settings.volume_direct_sampling = direct;
    std::cout << "replay " << volume_direct_sampling_name(direct) << std::endl;
    settings.aovs = aov_bit(Aov::Shadow) | aov_bit(Aov::Ng) | aov_bit(Aov::Ns) | aov_bit(Aov::NsRaw);
    settings.transmittance = TransmittanceKind::UnbiasedRayMarching;
    settings.volume_statistics = true;
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    auto stream = require(device.default_stream());
    auto complete = [&](MegaPathIntegrator &integrator, unsigned count) {
        const auto first = integrator.completed_spp();
        const auto previous = integrator.volume_statistics();
        integrator.submit_batch(count);
        for (unsigned stages = 1; stages <= 12; ++stages) {
            require(stream.synchronize());
            // Before the first poll, only a candidate attempt has run. Later
            // polls can enqueue a valid commit whose buffers are visible to
            // a synchronous download before completed_spp is published.
            if (stages == 1)
                check(same_statistics(previous, integrator.volume_statistics()),
                      "direct URM candidate attempt wrote committed counters");
            if (const auto result = integrator.poll_batch()) {
                check(stages >= 2 && result->first_sample == first && result->sample_count == count &&
                          result->completed_spp == first + count,
                      "direct URM replay changed batch publication or sample range");
                return stages;
            }
            check(integrator.completed_spp() == first, "direct URM replay published unfinished samples");
        }
        throw std::runtime_error("direct URM replay failed to finish");
    };
    MegaPathIntegrator whole(device, geometry, resources, 4, 4, settings);
    check(complete(whole, 32) >= 3, "direct URM fixture did not exercise scratch growth");
    MegaPathIntegrator split(device, geometry, resources, 4, 4, settings);
    (void)complete(split, 11);
    (void)split.render_batch(21);
    same_film(whole.film(), split.film(), "direct whole/split or URM replay changed film");
    for (const auto aov : {Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw})
        same_film(whole.aov(aov), split.aov(aov),
                  "direct whole/split or URM replay changed AOV " + std::string{aov_names[static_cast<unsigned>(aov)]});
    check(film_moments(whole.aov(Aov::Ng))[0].mean() > 0.,
          "direct URM AOV fixture must reach visible terminal geometry");
    const auto a = whole.volume_statistics(), b = split.volume_statistics();
    const bool attempts_valid =
        direct == VolumeDirectSamplingKind::Collision ? a.direct_attempts == 0 : a.direct_attempts > 0;
    check(a.coefficient_queries > 0 && attempts_valid && a.direct_tracking_events > 0 && a.direct_connections > 0 &&
              same_statistics(a, b),
          "direct statistics included discarded URM attempts or changed with batching");
    settings.volume_statistics = false;
    MegaPathIntegrator uninstrumented(device, geometry, resources, 4, 4, settings);
    (void)uninstrumented.render_batch(32);
    same_film(whole.film(), uninstrumented.film(), "direct statistics changed random draws or film");
    for (const auto aov : {Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw})
        same_film(whole.aov(aov), uninstrumented.aov(aov),
                  "direct statistics changed AOV " + std::string{aov_names[static_cast<unsigned>(aov)]});
    check(same_statistics(uninstrumented.volume_statistics(), VolumeStatistics{}),
          "disabled direct statistics reported counters");
    check(whole.numerical_failure_pixels() == 0 && split.numerical_failure_pixels() == 0 &&
              uninstrumented.numerical_failure_pixels() == 0,
          "native direct URM/statistics numerical failure");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        const unsigned count = argc > 3 ? unsigned(std::stoul(argv[3])) : backend == "interpreter" ? 2048u : 32768u;
        auto run = [&](const char *name, auto test) {
            if (argc > 2) {
                const std::string_view selection{argv[2]};
                const bool production = std::string_view{name}.starts_with("native-");
                const bool replay_group =
                    selection == "native-replay" && std::string_view{name}.starts_with("native-replay-");
                if (selection == "core" ? production : selection != name && selection != "all" && !replay_group) return;
            }
            const auto start = std::chrono::steady_clock::now();
            std::cout << name << " started" << std::endl;
            test();
            std::cout << name << " passed in "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s"
                      << std::endl;
        };
        run("rgb", [&] { exercise(device, rgb_scenario(), count); });
        run("spot", [&] {
            auto s = rgb_scenario();
            s.name = "rgb-spot";
            s.spot = true;
            exercise(device, s, count);
        });
        run("zero", [&] {
            Scenario s{"zero-channel", {{{0., .2, 0.}, {0., .5, .15}, {0., .2, .3}, -.35}}};
            exercise(device, s, count);
        });
        run("grid-overlap", [&] {
            Scenario s{"grid-overlap",
                       {{{.1, .2, .05}, {.35, .1, .25}, {.2, .1, .3}, .65, .2, .1},
                        {{.12, .03, .07}, {.05, .22, .1}, {.1, .05, .15}, -.5}}};
            exercise(device, s, count);
        });
        run("source", [&] {
            Scenario s{"source-absorption",
                       {{{0., 0., 0.}, {0., 0., 0.}, {1., 2., 3.}}, {{.3, 0., .7}, {0., 0., 0.}, {0., 0., 0.}}}};
            exercise(device, s, count);
        });
        run("degenerate", [&] { degenerate_and_disabled(device, count); });
        run("split", [&] { partitioned_segment(device, count); });
        if (backend != "interpreter") {
            run("native-area", [&] { native_area_energy(device, count); });
            run("native-interface", [&] { native_area_energy(device, count, true); });
            run("native-multisource", [&] { native_multisource_energy(device, count); });
            run("native-methods",
                [&] { native_transmittance_methods(device, count, argc > 4 ? unsigned(std::stoul(argv[4])) : ~0u); });
            run("native-source", [&] { native_independent_source(device, count); });
            run("native-replay-mis",
                [&] { native_replay_and_statistics(device, VolumeDirectSamplingKind::DistanceEquiangularMis); });
            run("native-replay-collision",
                [&] { native_replay_and_statistics(device, VolumeDirectSamplingKind::Collision); });
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
