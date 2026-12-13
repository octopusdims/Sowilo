#include "geometry/mesh.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "transport/phase_mixture.hpp"
#include "transport/delta_tracking.hpp"
#include "reference/volumes.hpp"
#include "integrator/volume_lighting.hpp"
#include "renderer/path_renderer.hpp"
#include "renderer/resources.hpp"
#include "reference/emitter_distribution.hpp"
#include "medium/blackbody.hpp"
#include "core/warp.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include "reference/volume_emitter.hpp"
#include "scene/volumes_runtime.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <bit>
#include <iostream>
#include <numbers>
#include <string_view>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char *message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + ": actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
}
HostScene source_scene(float size = .15f) {
    HostScene host;
    host.media.push_back({.name = "source", .kind = MediumKind::Homogeneous, .emission = {30, 15, 6}});
    host.volumes.push_back({.name = "source", .medium_index = 0, .bounds = {{-size, -size, 2}, {size, size, 2.3f}}});
    return host;
}
void submit(Device &device, const auto &kernel, unsigned count, const auto &...buffers) {
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(buffers...), count));
    require(require(device.submit(std::move(commands))).wait());
}

// Independent FP64 box intersections in WORLD distance, used for both the PDF
// reference and deterministic cubature of illumination.
std::pair<double, double> intersect(Vec3 o, Vec3 d, VolumeBounds b) {
    double lo = 0., hi = 1e100;
    const double p[]{o[0], o[1], o[2]}, w[]{d[0], d[1], d[2]}, a[]{b.min[0], b.min[1], b.min[2]},
        z[]{b.max[0], b.max[1], b.max[2]};
    for (unsigned i = 0; i < 3; ++i) {
        if (w[i] == 0.) {
            if (p[i] < a[i] || p[i] > z[i]) return {};
        } else {
            const auto x = (a[i] - p[i]) / w[i], y = (z[i] - p[i]) / w[i];
            lo = std::max(lo, std::min(x, y));
            hi = std::min(hi, std::max(x, y));
        }
    }
    return hi > lo ? std::pair{lo, hi} : std::pair<double, double>{};
}
double cube_pdf(Vec3 origin, Vec3 direction, VolumeBounds box) {
    const auto [a, b] = intersect(origin, direction, box);
    const auto s = box.max - box.min;
    return (b * b * b - a * a * a) / (3. * s[0] * s[1] * s[2]);
}

void directional_pdf(Device &device, unsigned count) {
    HostScene host;
    host.media.push_back({.name = "unit", .kind = MediumKind::Homogeneous, .emission = {1, 1, 1}});
    host.volumes.push_back({.medium_index = 0, .bounds = {{0, 0, 0}, {1, 1, 1}}});
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    check(test_volume_emitter_count(volumes) == 1, "homogeneous emitter not prepared");
    auto output = device.create_buffer<float4>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u, state = sampling::pcg_hash(id + 731u);
        const Float3 outside = float3{.5f, .5f, -1.f};
        const auto light = volume::sample_emission_direction(volumes, outside, state, invalid);
        out.write(id, pack(light.wi.load(), light.pdf.value.load()));
        if_(!light.valid.load(), [&] { invalid.store(4u); });
        errors.write(id, invalid.load());
    };
    submit(device, kernel, count, output, status);
    double cosine = 0.;
    for (const auto p : require(output.download())) {
        const auto expected = cube_pdf({.5f, .5f, -1.f}, {p[0], p[1], p[2]}, {{0, 0, 0}, {1, 1, 1}});
        near(p[3], expected, 2e-4 * std::max(1., expected),
             "marginal angular PDF differs from independent world-box integral");
        cosine += p[2];
    }
    for (auto error : require(status.download())) check(error == 0, "source direction sampling failed");
    // Integrate sample-direction moments independently over uniform source positions.
    double expected_cosine = 0.;
    constexpr unsigned n = 48;
    for (unsigned x = 0; x < n; ++x)
        for (unsigned y = 0; y < n; ++y)
            for (unsigned z = 0; z < n; ++z) {
                const double dx = (x + .5) / n - .5, dy = (y + .5) / n - .5, dz = 1. + (z + .5) / n;
                expected_cosine += dz / std::sqrt(dx * dx + dy * dy + dz * dz) / (n * n * n);
            }
    near(cosine / count, expected_cosine, .0025,
         "sampled angular distribution disagrees with source-volume distribution");

    // Two differently weighted coincident regions must sum to the SAME PDF;
    // counting only the chosen emitter gives incorrect MIS for overlaps.
    host.media.push_back({.name = "overlap", .kind = MediumKind::Homogeneous, .emission = {7, 7, 7}});
    host.volumes.push_back(host.volumes[0]);
    host.volumes[1].medium_index = 1;
    const auto overlap = test_upload_volumes(device, host.media, host.volumes);
    auto pdfs = device.create_buffer<float4>(count);
    Kernel1D normalization = [=](BufferWrite<float4> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u, state = sampling::pcg_hash(id + 31u);
        const auto u = sowilo::dsl::random(state), v = sowilo::dsl::random(state);
        const auto w = volume::sample_phase(Float3{float3{0, 0, 1}}, Float{0.f}, u, v);
        const Float3 o = float3{.5f, .5f, .5f};
        const auto a = volume::emission_direction_pdf(volumes, o, w, invalid);
        const auto b = volume::emission_direction_pdf(overlap, o, w, invalid);
        const auto outside =
            volume::emission_direction_pdf(overlap, Float3{float3{.5f, .5f, -1}}, Float3{float3{0, 0, 1}}, invalid);
        out.write(id, make_float4(a.value, b.value, outside.value, power_heuristic(a, b) + power_heuristic(b, a)));
        errors.write(id, invalid.load());
    };
    submit(device, normalization, count, pdfs, status);
    double sum = 0.;
    for (const auto p : require(pdfs.download())) {
        sum += p[0] * 4 * std::numbers::pi;
        near(p[0], p[1], 2e-6, "overlapping emitter PDF is not a full mixture");
        near(p[2], 7. / 3., 1e-5, "parallel axis marginal PDF");
        near(p[3], 1., 1e-6, "angular MIS weights do not partition unity");
    }
    near(sum / count, 1., .025, "angular PDF is not normalized");
    for (auto error : require(status.download())) check(error == 0, "PDF normalization query failed");
}

void octree_pdf(Device &device) {
    // A two-level octree with alternating empty and emitting cells; all cell
    // probabilities are exact binary fractions. Exercise both split directions.
    VolumeEmissionProposal p;
    p.topology.resize(73);
    p.mass.resize(73);
    p.topology[0].children = 1;
    p.mass[0] = 32.;
    for (unsigned c = 0; c < 8; ++c) {
        p.topology[1 + c].children = 9 + c * 8;
        p.mass[1 + c] = 4.;
        for (unsigned j = 0; j < 8; ++j) p.mass[9 + c * 8 + j] = (j % 2) ? 1. : 0.;
    }
    p.unit_to_world(0, 0) = -2;
    p.unit_to_world(1, 1) = 3;
    p.unit_to_world(2, 2) = .5f;
    p.unit_to_world(0, 1) = .4f;
    p.unit_to_world(2, 3) = 2;
    ReferenceVolumes volumes;
    upload_volume_emitters(device, std::span{&p, 1}, volumes);
    std::vector<float3> origins, directions;
    for (float z : {-.5f, 0.f, .25f, .5f, .75f, 1.f, 1.5f})
        for (float sign : {-1.f, 1.f}) {
            origins.push_back((transform_point(p.unit_to_world, {.5f, .5f, z})));
            directions.push_back((checked_normalize(transform_vector(p.unit_to_world, {0, 0, sign}))));
        }
    for (unsigned i = 0; i < 256; ++i) {
        const float a = float((i * 71u + 13u) % 257u) / 257.f, b = float((i * 113u + 97u) % 257u) / 257.f,
                    c = float((i * 151u + 31u) % 257u) / 257.f;
        const Vec3 from{i % 2 ? -.7f : 1.3f, a, b}, to{c, b, a};
        origins.push_back((transform_point(p.unit_to_world, from)));
        directions.push_back((checked_normalize(transform_vector(p.unit_to_world, to - from))));
    }
    auto o = require(device.create_buffer<float3>(origins)), d = require(device.create_buffer<float3>(directions));
    auto values = device.create_buffer<float>(origins.size());
    auto status = device.create_buffer<std::uint32_t>(origins.size());
    Kernel1D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        out.write(id, volume::reference::emission_direction_pdf(volumes, o->read(id), d->read(id), invalid).value);
        errors.write(id, invalid.load());
    };
    submit(device, kernel, unsigned(origins.size()), values, status);
    const auto actual = require(values.download());
    const auto inverse = inverse_affine(p.unit_to_world);
    for (unsigned i = 0; i < origins.size(); ++i) {
        const auto origin = transform_point(inverse, (origins[i]));
        const auto direction = transform_vector(inverse, (directions[i]));
        double expected = 0.;
        // This distribution reduces to two emitting z slabs of density 2.
        for (unsigned z : {1u, 3u}) {
            const auto [a, b] = intersect(origin, direction, {{0, 0, z * .25f}, {1, 1, (z + 1) * .25f}});
            expected += 2. * (b * b * b - a * a * a) / (3. * 3.); // |det transform|=3
        }
        near(actual[i], expected, 2e-5 * std::max(expected, 1.), "octree PDF split-plane/mirrored-affine query");
    }
    for (auto error : require(status.download())) check(error == 0, "octree PDF numerical failure");
}

void scale_invariance(Device &device) {
    std::array<VolumeResources, 3> volumes;
    constexpr std::array scales{1e-25f, 1.f, 1e20f};
    for (unsigned i = 0; i < 3; ++i) {
        HostScene host;
        host.media.push_back({.kind = MediumKind::Homogeneous, .emission = {1, 1, 1}});
        Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {1, 1, 1}}};
        region.object_to_world(0, 0) = scales[i];
        region.object_to_world(1, 1) = scales[i];
        region.object_to_world(2, 2) = scales[i];
        host.volumes.push_back(region);
        volumes[i] = test_upload_volumes(device, host.media, host.volumes);
    }
    auto output = device.create_buffer<float>(3);
    auto status = device.create_buffer<std::uint32_t>(1);
    Kernel1D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        Var<std::uint32_t> invalid = 0u;
        for (unsigned i = 0; i < 3; ++i)
            out.write(i, volume::emission_direction_pdf(volumes[i],
                                                        Float3{float3{.5f * scales[i], .5f * scales[i], -scales[i]}},
                                                        Float3{float3{0, 0, 1}}, invalid)
                             .value);
        errors.write(0u, invalid.load());
    };
    submit(device, kernel, 1, output, status);
    for (auto p : require(output.download())) near(p, 7. / 3., 2e-5, "angular PDF is not invariant to scene scale");
    check(require(status.download())[0] == 0, "scene scale overflowed angular PDF");
}

void sheared_pdf(Device &device) {
    // det = 4097*4097 - 4096*4098 = 1. FP32 rounds both products
    // to the same value. Exercise each cofactor, both signs, and a ray rate
    // that would round the matrix coefficients before the compensated products.
    constexpr unsigned count = 12;
    std::array<VolumeResources, count> volumes;
    std::array<float3, count> origins{}, directions{};
    std::array<float, count> expected{};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned x = i % 3, y = (x + 1) % 3, z = (x + 2) % 3;
        const bool reverse = (i / 3) % 2;
        const float stretch = i < 6 ? 1.f : 3.f;
        HostScene host;
        host.media.push_back({.kind = MediumKind::Homogeneous, .emission = {1, 1, 1}});
        Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {1, 1, 1}}};
        region.object_to_world(x, x) = reverse ? 4096.f : 4097.f;
        region.object_to_world(x, y) = reverse ? 4097.f : 4096.f;
        region.object_to_world(y, x) = reverse ? 4097.f : 4098.f;
        region.object_to_world(y, y) = reverse ? 4098.f : 4097.f;
        region.object_to_world(z, z) = stretch;
        host.volumes.push_back(region);
        volumes[i] = test_upload_volumes(device, host.media, host.volumes);
        origins[i][z] = -stretch;
        directions[i][z] = 1.f;
        expected[i] = stretch * stretch * 7.f / 3.f;
    }
    auto output = device.create_buffer<float>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        for (unsigned i = 0; i < count; ++i) {
            Var<std::uint32_t> invalid = 0u;
            out.write(
                i,
                volume::emission_direction_pdf(volumes[i], Float3{origins[i]}, Float3{directions[i]}, invalid).value);
            errors.write(i, invalid.load());
        }
    };
    submit(device, kernel, 1, output, status);
    const auto values = require(output.download());
    const auto errors = require(status.download());
    for (unsigned i = 0; i < count; ++i) {
        const auto label = "shear case " + std::to_string(i);
        check(errors[i] == 0, (label + " rejected by the angular PDF Jacobian").c_str());
        near(values[i], expected[i], 2e-5, (label + " changed the angular PDF Jacobian").c_str());
    }
}

void anisotropic_pdf(Device &device) {
    // Normalizing all matrix coefficients by the largest entry makes the
    // small 2x2 minor underflow, although world volume and angular PDF fit.
    HostScene host;
    host.media.push_back({.kind = MediumKind::Homogeneous, .emission = {1, 1, 1}});
    Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {1, 1, 1}}};
    region.object_to_world(0, 0) = 1e20f;
    region.object_to_world(1, 1) = region.object_to_world(2, 2) = 1e-10f;
    host.volumes.push_back(region);
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float>(1);
    auto status = device.create_buffer<std::uint32_t>(1);
    Kernel1D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        Var<std::uint32_t> invalid = 0u;
        out.write(
            0u, volume::emission_direction_pdf(volumes, Float3{float3{0, 0, -1e-10f}}, Float3{float3{0, 0, 1}}, invalid)
                    .value);
        errors.write(0u, invalid.load());
    };
    submit(device, kernel, 1, output, status);
    check(require(status.download())[0] == 0, "anisotropic emitter rejected by angular Jacobian");
    near(require(output.download())[0], 7. / 3. * 1e-30, 2e-35, "anisotropic angular PDF");
}

double reference_illumination(const HostScene &host, bool phase = false, float absorption = 0.f) {
    const auto box = host.volumes[0].bounds;
    const auto extent = box.max - box.min;
    constexpr unsigned n = 64;
    const double dv = double(extent[0]) * extent[1] * extent[2] / (n * n * n);
    double sum = 0.;
    for (unsigned x = 0; x < n; ++x)
        for (unsigned y = 0; y < n; ++y)
            for (unsigned z = 0; z < n; ++z) {
                const double px = box.min[0] + (x + .5) * extent[0] / n, py = box.min[1] + (y + .5) * extent[1] / n,
                             pz = box.min[2] + (z + .5) * extent[2] / n;
                const double r2 = px * px + py * py + pz * pz, r = std::sqrt(r2);
                double tr = 1.;
                if (absorption > 0.f) {
                    const auto [entry, exit] = intersect({}, Vec3{float(px / r), float(py / r), float(pz / r)}, box);
                    tr = std::exp(-absorption * (r - entry));
                }
                const double scattering = phase ? 1. / (4 * std::numbers::pi) : pz / (r * std::numbers::pi);
                sum += 30. * scattering / r2 * tr * dv;
            }
    return sum;
}

void mis_energy(Device &device, unsigned count, float size, bool phase) {
    auto host = source_scene(size);
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float4>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id + 917u), invalid = 0u;
        const Float3 origin = float3{};
        const auto light = volume::sample_emission_direction(volumes, origin, state, invalid);
        Var<runes::float3> tr = float3{1, 1, 1};
        const auto emitted = volume::emission_integral(volumes, origin, light.wi.load(), Float{100.f}, tr,
                                                       sampling::pcg_step(state), invalid);
        const auto scatter_pdf =
            solid_angle_pdf(phase ? Float{1.f / (4 * pi)} : maximum(extract<2>(light.wi.load()), 0.f) / pi);
        Var<float> nee = 0.f, mis = 0.f;
        if_(light.valid.load(), [&] {
            nee.store(extract<0>(emitted) * scatter_pdf.value / light.pdf.value.load());
            mis.store(nee.load() * power_heuristic(light.pdf.load(), scatter_pdf));
        });
        const auto u = sowilo::dsl::random(state), v = sowilo::dsl::random(state);
        const auto w =
            phase ? volume::sample_phase(Float3{float3{0, 0, 1}}, Float{0.f}, u, v) : cosine_hemisphere(u, v);
        const auto p = solid_angle_pdf(phase ? Float{1.f / (4 * pi)} : extract<2>(w) / pi);
        Var<runes::float3> beta = float3{1, 1, 1}, path_emission = float3{};
        (void)volume::sample(volumes, origin, w, Float{100.f}, beta, sampling::pcg_step(state), invalid, UInt{0u},
                             &path_emission);
        const auto q = volume::emission_direction_pdf(volumes, origin, w, invalid);
        const auto path = extract<0>(path_emission.load());
        mis.store(mis.load() + (path * power_heuristic(p, q)));
        out.write(id, make_float4(nee.load(), path, mis.load(), mis.load() * mis.load()));
        errors.write(id, invalid.load());
    };
    submit(device, kernel, count, output, status);
    std::array<double, 4> sum{};
    double path2 = 0.;
    for (const auto p : require(output.download())) {
        for (unsigned c = 0; c < 4; ++c) sum[c] += p[c];
        path2 += p[1] * p[1];
    }
    for (auto error : require(status.download())) check(error == 0, "volume light MIS numerical failure");
    for (auto &s : sum) s /= count;
    const auto expected = reference_illumination(host, phase);
    near(sum[0], expected, .035 * expected, "light-only estimator energy");
    near(sum[2], expected, .035 * expected, "MIS energy (double counting or lost emission)");
    const auto variance = sum[3] - sum[2] * sum[2], baseline = path2 / count - sum[1] * sum[1];
    if (size < .2f) check(variance < baseline * .1, "small source MIS did not reduce variance");
    std::cout << "MIS size=" << size << " phase=" << phase << " reference=" << expected << " light=" << sum[0]
              << " path=" << sum[1] << " combined=" << sum[2] << " variance=" << variance
              << " path_variance=" << baseline << '\n';
}

void native_integration(Device &device) {
    auto host = source_scene();
    host.camera = {{0, 0, 1}, {0, 0, 0}, {0, 1, 0}, .001f};
    host.materials.push_back({.name = "matte", .kind = MaterialKind::Matte, .color = {1, 1, 1}});
    host.meshes.push_back(make_quad_mesh({-5, -5, 0}, {5, -5, 0}, {5, 5, 0}, {-5, 5, 0}));
    host.instances.push_back({.mesh_index = 0, .material_index = 0});
    RenderSettings settings{.seed = 711, .depth = 1};
    auto geometry = upload_scene(device, host);
    auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer full(device, geometry, resources, 4, 4, settings), split(device, geometry, resources, 4, 4, settings);
    (void)full.render_batch(256);
    (void)split.render_batch(97);
    (void)split.render_batch(159);
    const auto a = full.film(), b = split.film();
    check(a.width() == b.width() && a.height() == b.height() && a.samples_per_pixel() == b.samples_per_pixel(),
          "emissive MIS batching changed Film shape/sample count");
    double mean = 0.;
    for (unsigned i = 0; i < a.sums().size(); ++i) {
        const auto x = a.sums()[i], y = b.sums()[i];
        check(x[0] == y[0] && x[1] == y[1] && x[2] == y[2], "emissive MIS leading sum changed with batching");
        const auto rx = a.residual(i), ry = b.residual(i);
        check(rx[0] == ry[0] && rx[1] == ry[1] && rx[2] == ry[2], "emissive MIS compensation changed with batching");
        const auto ax = a.average(i), ay = b.average(i);
        check(ax[0] == ay[0] && ax[1] == ay[1] && ax[2] == ay[2],
              "emissive MIS resolved average changed with batching");
        mean += a.average(i)[0] / a.sums().size();
    }
    near(mean, reference_illumination(host), .025 * reference_illumination(host),
         "surface integrator omitted volume NEE without area/environment lights");

    auto layered_host = host;
    Material stack{.kind = MaterialKind::Layered};
    stack.interfaces = {0};
    layered_host.materials.push_back(stack);
    layered_host.instances[0].material_index = 1;
    const auto layered_geometry = upload_scene(device, layered_host);
    const auto layered_resources = prepare_render_resources(device, layered_host, settings);
    PathRenderer layered_render(device, layered_geometry, layered_resources, 4, 4, settings);
    (void)layered_render.render_batch(1024);
    double layered_mean = 0.;
    const auto layered_film = layered_render.film();
    for (unsigned i = 0; i < layered_film.sums().size(); ++i)
        layered_mean += layered_film.average(i)[0] / layered_film.sums().size();
    near(layered_mean, reference_illumination(host), .025 * reference_illumination(host),
         "layered proxy MIS includes volume source connections");

    Environment environment;
    environment.image = {1, 1, {{.25f, .5f, .75f}}};
    host.environment = environment;
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer mixed(device, geometry, resources, 4, 4, settings);
    (void)mixed.render_batch(512);
    mean = 0.;
    const auto mixed_film = mixed.film();
    for (unsigned i = 0; i < mixed_film.sums().size(); ++i) mean += mixed_film.average(i)[0] / mixed_film.sums().size();
    near(mean, .25 + reference_illumination(host), .006, "volume MIS interfered with environment MIS");
    host.environment.reset();

    const auto source_box = host.volumes[0].bounds;
    const auto reference = reference_illumination(host, false, .7f);
    host.volumes.clear();
    host.media[0].sigma_a = {.7f, .7f, .7f};
    host.materials.push_back({.name = "interface", .kind = MaterialKind::Interface});
    host.meshes.push_back(make_box_mesh(source_box.min, source_box.max));
    host.instances.push_back({.mesh_index = 1,
                              .material_index = 1,
                              .reverse_orientation = true,
                              .medium_interface = MediumInterface{0u, ~0u}});
    geometry = upload_scene(device, host);
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    check(test_volume_emitter_count(resources.volumes) == 1, "mesh homogeneous source lacks a finite proposal");
    PathRenderer boundary(device, geometry, resources, 4, 4, settings);
    (void)boundary.render_batch(512);
    const auto film = boundary.film();
    mean = 0.;
    for (unsigned i = 0; i < film.sums().size(); ++i) mean += film.average(i)[0] / film.sums().size();
    near(mean, reference, .03 * reference, "null boundary source/MIS energy");

    // A real dielectric blocks the straight source connection, including IOR=1.
    // BSDF transmission still sees the source, with MIS weight one for a delta.
    host.materials[1].kind = MaterialKind::Dielectric;
    host.materials[1].ior = 1.f;
    host.materials[1].roughness = 0.f;
    geometry = upload_scene(device, host);
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    auto output = device.create_buffer<float3>(1);
    auto errors = device.create_buffer<std::uint32_t>(1);
    Kernel1D blocked = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::dsl;
        Var<std::uint32_t> invalid = 0u;
        out.write(0u, volume_light_radiance(geometry, resources.materials, resources.volumes, Float3{float3{0, 0, 1}},
                                            Float3{float3{0, 0, 1}}, Float{0.f}, Float{0.f}, UInt{7u}, UInt{8u},
                                            UInt{0u}, invalid));
        status.write(0u, invalid.load());
    };
    submit(device, blocked, 1, output, errors);
    near(require(output.download())[0][0], 0, 0, "straight volume NEE leaked through refractive glass");
    host.camera = {{0, 0, 1}, {0, 0, 3}, {0, 1, 0}, .001f};
    settings.depth = 1;
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer delta(device, geometry, resources, 2, 2, settings);
    (void)delta.render_batch(4);
    near(delta.film().average(0)[0], 30. * (1 - std::exp(-.7 * .3)) / .7, 2e-4,
         "delta transmission lost source emission to MIS");
    stack.interfaces = {1, 1, 1};
    stack.slabs.resize(2);
    host.materials.push_back(stack);
    host.instances[1].material_index = 2;
    geometry = upload_scene(device, host);
    resources = prepare_render_resources(device, host, settings);
    PathRenderer layered_delta(device, geometry, resources, 2, 2, settings);
    (void)layered_delta.render_batch(4);
    near(layered_delta.film().average(0)[0], 30. * (1 - std::exp(-.7 * .3)) / .7, 2e-4,
         "layered delta exit switches the scene medium once and preserves volume emission");
}

std::shared_ptr<DensityGrid> field(float value) {
    nanovdb::tools::build::FloatGrid grid(0.f);
    auto accessor = grid.getAccessor();
    for (int x = 0; x < 4; ++x)
        for (int y = 0; y < 4; ++y)
            for (int z = 0; z < 4; ++z) accessor.setValue({x, y, z}, value);
    auto handle = nanovdb::tools::createNanoGrid(grid, nanovdb::tools::StatsMode::Disable);
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()));
}
void boundary_thermal_material_proposal(Device &device) {
    HostScene host;
    host.camera = {{13, 1, -3}, {13, 1, 4}, {0, 1, 0}, 45};
    auto material = std::make_shared<MediumMaterial>(MediumMaterial{
        .name = "thermal", .extinction = {.2f, .3f, .4f}, .albedo = field_constant(Vec3{.25f, .5f, .75f})});
    Medium medium{.name = "boundary thermal", .kind = MediumKind::Homogeneous};
    medium.material = material;
    medium.temperature_grid = field(3000);
    medium.emission_scale = 1e-5f;
    Mat4 placement = runes::identity_matrix<4>();
    placement(0, 0) = placement(1, 1) = placement(2, 2) = 2.f;
    placement(0, 3) = 10.f;
    placement(1, 3) = -2.f;
    placement(2, 3) = 1.f;
    host.boundary_regions.push_back({.medium_index = 0, .object_to_world = placement, .boundary_medium = true});
    host.media.push_back(std::move(medium));
    host.materials.push_back({.name = "interface", .kind = MaterialKind::Interface});
    host.meshes.push_back(make_box_mesh({0, 0, 0}, {3, 3, 3}));
    host.instances.push_back({.mesh_index = 0,
                              .material_index = 0,
                              .object_to_world = placement,
                              .world_to_object = inverse_affine(placement),
                              .reverse_orientation = true,
                              .medium_interface = MediumInterface{0u, ~0u}});
    const auto resources = prepare_render_resources(device, host, RenderSettings{});
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    check(test_volume_region_count(resources.volumes) == 1 && resources.volumes.emissive(),
          "thermal-only homogeneous boundary material must retain its physical source");
    const auto regions = require(resources.volumes.runtime->tables.regions.download());
    check(regions.size() == 1, "thermal-only homogeneous boundary material has invalid runtime records");
    const auto flags = regions[0].medium.flags;
    check((flags & volume_table::Thermal) != 0 && (flags & volume_table::Unbounded) != 0,
          "thermal-only homogeneous boundary material lost thermal or unbounded support");
    const auto emitters = require(resources.volumes.runtime->tables.emitters.download());
    check(emitters.size() == 1 && test_volume_emitter_count(resources.volumes) == 1,
          "thermal-only homogeneous boundary material lacks finite emitter proposal");
    const auto unit_to_world = emitters[0].unit_to_world;
    for (unsigned c = 0; c < 8; ++c) {
        const Vec3 unit{c & 4 ? 1.f : 0.f, c & 2 ? 1.f : 0.f, c & 1 ? 1.f : 0.f};
        const auto expected = transform_point(placement, unit * 3.f);
        const auto actual = transform_point(unit_to_world, unit);
        near(length(actual - expected), 0, 1e-6, "boundary thermal proposal must cover transformed mesh support");
    }

    auto white = std::make_shared<MediumMaterial>(*material);
    white->albedo = field_constant(Vec3{1, 1, 1});
    host.media[0].material = white;
    const auto conservative = prepare_render_resources(device, host, RenderSettings{});
    check(bool(conservative.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    check(!conservative.volumes.emissive() && test_volume_emitter_count(conservative.volumes) == 0 &&
              test_volume_region_count(conservative.volumes) == 1,
          "white albedo must suppress both thermal source and emitter proposal");
    const auto conservative_regions = require(conservative.volumes.runtime->tables.regions.download());
    check(conservative_regions.size() == 1, "white-albedo runtime region is missing");
    check((conservative_regions[0].medium.flags & volume_table::Thermal) == 0,
          "white albedo retained a thermal runtime source");

    host.media[0].material.reset();
    host.media[0].sigma_a = {.1f, 0.f, 0.f};
    const auto legacy = prepare_render_resources(device, host, RenderSettings{});
    check(legacy.volumes.emissive() && test_volume_emitter_count(legacy.volumes) == 1,
          "absorbing legacy coefficients must retain the boundary thermal proposal");
    host.media[0].sigma_a = {};
    const auto transparent = prepare_render_resources(device, host, RenderSettings{});
    check(!transparent.volumes.emissive() && test_volume_emitter_count(transparent.volumes) == 0,
          "temperature alone must not make a nonabsorbing boundary medium emit");
    host.media[0].temperature_grid.reset();
    host.media[0].emission = {1.f, 2.f, 3.f};
    const auto constant = prepare_render_resources(device, host, RenderSettings{});
    check(constant.volumes.emissive() && test_volume_emitter_count(constant.volumes) == 1,
          "constant boundary emission must retain its proposal without absorption or temperature");
}
void grid_sources(Device &device, unsigned count) {
    HostScene host;
    host.media.push_back({.name = "density", .kind = MediumKind::Grid, .grid = field(1), .emission = {2, 1, .5f}});
    host.volumes.push_back({.medium_index = 0});
    const auto ordinary = test_upload_volumes(device, host.media, host.volumes);
    auto shifted = field(1);
    shifted->index_to_object(0, 3) = 10;
    shifted->object_to_index = inverse_affine(shifted->index_to_object);
    host.media[0].density_scale = 0;
    host.media[0].emission_grid = shifted;
    const auto independent = test_upload_volumes(device, host.media, host.volumes);
    check(test_volume_emitter_count(independent) == 1, "independent emission field missing from proposals");
    host.media[0].density_scale = 1;
    host.media[0].emission_grid.reset();
    host.media[0].emission = {};
    host.media[0].sigma_a = {.2f, .2f, .2f};
    host.media[0].temperature_grid = field(3000);
    const auto thermal = test_upload_volumes(device, host.media, host.volumes);
    check(test_volume_emitter_count(thermal) == 1, "thermal field missing from proposals");
    auto output = device.create_buffer<float4>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u, state = sampling::pcg_hash(id + 133u);
        const Float3 w = float3{0, 0, 1};
        auto integral = [&](const VolumeResources &v, Float3 o, Float length) {
            Var<runes::float3> beta = float3{1, 1, 1};
            return volume::emission_integral(v, o, w, length, beta, sampling::pcg_step(state), invalid);
        };
        const auto a = integral(ordinary, Float3{float3{1, 1, -2}}, Float{8.f});
        const auto b = integral(independent, Float3{float3{11, 1, -2}}, Float{8.f});
        // Stay within the constant part of both trilinear fields.
        const auto c = integral(thermal, Float3{float3{1, 1, 0}}, Float{3.f});
        const auto light = volume::sample_emission_direction(independent, Float3{float3{11, 1, -2}}, state, invalid);
        if_(!light.valid.load(), [&] { invalid.store(4u); });
        out.write(id, make_float4(extract<0>(a), extract<0>(b), extract<0>(c), light.pdf.value.load()));
        errors.write(id, invalid.load());
    };
    submit(device, kernel, count, output, status);
    std::array<double, 3> sum{};
    for (const auto p : require(output.download()))
        for (unsigned c = 0; c < 3; ++c) sum[c] += p[c] / count;
    near(sum[0], 8., .25, "heterogeneous source integral");
    near(sum[1], 8., .25, "independent source support integral");
    const auto expected = blackbody_rgb(3000)[0] * (1 - std::exp(-.6));
    near(sum[2], expected, .04 * expected, "thermal source integral");
    for (auto error : require(status.download())) check(error == 0, "grid source numerical failure");
}

void scattering_integration(Device &device, bool multiple = true) {
    auto host = source_scene();
    host.camera = {{0, 0, 0}, {0, 0, -1}, {0, 1, 0}, .001f};
    host.media.push_back({.name = "fog", .kind = MediumKind::Homogeneous, .sigma_s = {.6f, .6f, .6f}});
    const VolumeBounds fog{{-1, -1, -1}, {1, 1, 1}};
    host.volumes.push_back({.medium_index = 1, .bounds = fog});
    RenderSettings settings{.seed = 918, .depth = multiple ? 1u : 6u, .volume_multiple_scattering = multiple};
    auto geometry = upload_scene(device, host);
    auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer render(device, geometry, resources, 4, 4, settings);
    (void)render.render_batch(2048);
    const auto film = render.film();
    double actual = 0.;
    for (unsigned i = 0; i < film.sums().size(); ++i) actual += film.average(i)[0] / film.sums().size();
    const auto box = host.volumes[0].bounds;
    const auto extent = box.max - box.min;
    constexpr unsigned n = 24;
    const double dv = double(extent[0]) * extent[1] * extent[2] / (n * n * n), dt = 1. / n;
    double expected = 0.;
    for (unsigned t = 0; t < n; ++t)
        for (unsigned x = 0; x < n; ++x)
            for (unsigned y = 0; y < n; ++y)
                for (unsigned z = 0; z < n; ++z) {
                    const double distance = (t + .5) * dt;
                    const double px = box.min[0] + (x + .5) * extent[0] / n, py = box.min[1] + (y + .5) * extent[1] / n,
                                 pz = box.min[2] + (z + .5) * extent[2] / n + distance;
                    const double r2 = px * px + py * py + pz * pz, r = std::sqrt(r2);
                    const auto [entry, exit] =
                        intersect({0, 0, float(-distance)}, {float(px / r), float(py / r), float(pz / r)}, fog);
                    expected += .6 * std::exp(-.6 * (distance + exit)) * 30. / (4 * std::numbers::pi * r2) * dv * dt;
                }
    near(actual, expected, .035 * expected, "phase-vertex NEE and MIS disagree with single-scattering quadrature");
    std::cout << "single scattering reference=" << expected << " rendered=" << actual << '\n';
}

void direct_volume_scattering(Device &device) {
    HostScene host;
    host.camera = {{0, 0, 0}, {0, 0, -1}, {0, 1, 0}, .001f};
    host.media.push_back({.name = "water", .kind = MediumKind::Homogeneous, .sigma_s = {.6f, .6f, .6f}});
    host.volumes.push_back({.medium_index = 0, .bounds = {{-1, -1, -1}, {1, 1, 1}}});
    host.lights.push_back({.name = "sun", .kind = AnalyticLightKind::Directional,
                           .direction = {0, 0, 1}, .intensity = {3, 3, 3}});
    RenderSettings settings{.seed = 918, .depth = 6, .volume_multiple_scattering = false};
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    PathRenderer renderer(device, geometry, resources, 4, 4, settings);
    (void)renderer.render_batch(2048);
    const auto film = renderer.film();
    double actual = 0.;
    for (unsigned i = 0; i < film.sums().size(); ++i) actual += film.average(i)[0] / film.sums().size();
    // Both camera and shadow travel toward -Z. Their distances through the
    // unit-depth slab sum to one metre regardless of the scattering position.
    const double expected = .6 * std::exp(-.6) * 3. / (4 * std::numbers::pi);
    near(actual, expected, .02 * expected, "direct volume mode differs from the single-scattering integral");
    std::cout << "direct volume scattering reference=" << expected << " rendered=" << actual << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        const bool native = backend != "interpreter";
        auto run = [&](const char *name, auto test) {
            if (argc > 2) {
                const std::string_view selection{argv[2]};
                const bool production = std::string_view{name} == "boundary_thermal_material_proposal" ||
                                        std::string_view{name} == "native_integration" ||
                                        std::string_view{name} == "scattering_integration" ||
                                        std::string_view{name} == "direct_volume_scattering";
                if (selection == "core" ? production : selection != name && selection != "all") return;
            }
            std::cout << name << " started" << std::endl;
            test();
            std::cout << name << " passed" << std::endl;
        };
        run("directional_pdf", [&] { directional_pdf(device, native ? 32768 : 4096); });
        run("octree_pdf", [&] { octree_pdf(device); });
        run("scale_invariance", [&] { scale_invariance(device); });
        run("sheared_pdf", [&] { sheared_pdf(device); });
        run("anisotropic_pdf", [&] { anisotropic_pdf(device); });
        run("mis_energy_small", [&] { mis_energy(device, native ? 32768 : 4096, .15f, false); });
        run("mis_energy_large", [&] { mis_energy(device, native ? 32768 : 4096, 2.f, false); });
        run("mis_energy_phase", [&] { mis_energy(device, native ? 32768 : 4096, .15f, true); });
        run("grid_sources", [&] { grid_sources(device, native ? 32768 : 4096); });
        run("boundary_thermal_material_proposal", [&] { boundary_thermal_material_proposal(device); });
        if (native) run("native_integration", [&] { native_integration(device); });
        if (native) run("scattering_integration", [&] { scattering_integration(device); });
        if (native) run("direct_volume_scattering", [&] {
            direct_volume_scattering(device);
            scattering_integration(device, false);
        });
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
