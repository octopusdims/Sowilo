#include "scene/build_lights.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "integrator/light_sampling.hpp"
#include "reference/finite_light_endpoint.hpp"
#include "sampler/light/selection.hpp"
#include "integrator/path_samples.hpp"
#include "test_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
std::size_t checks = 0;
void check(bool value, const std::string &message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double tolerance = 3e-5) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * (1. + std::abs(expected)),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}
template <typename Function> void rejects(Function &&function, const std::string &message) {
    try {
        function();
    } catch (const std::invalid_argument &) {
        ++checks;
        return;
    }
    throw std::runtime_error(message);
}

// Independent FP64 geometry; do not call the uploaded sampling helpers or the
// host area distribution's area calculation to form expected values.
struct D {
    double x{}, y{}, z{};
    double operator[](unsigned i) const { return i == 0 ? x : i == 1 ? y : z; }
};
D operator+(D a, D b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D operator-(D a, D b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D operator*(D a, double b) { return {a.x * b, a.y * b, a.z * b}; }
double dot(D a, D b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D cross(D a, D b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
D norm(D a) { return a * (1. / std::sqrt(dot(a, a))); }
D point(const Mat4 &m, Vec3 p) {
    return {double(m(0, 0)) * p[0] + double(m(0, 1)) * p[1] + double(m(0, 2)) * p[2] + m(0, 3),
            double(m(1, 0)) * p[0] + double(m(1, 1)) * p[1] + double(m(1, 2)) * p[2] + m(1, 3),
            double(m(2, 0)) * p[0] + double(m(2, 1)) * p[1] + double(m(2, 2)) * p[2] + m(2, 3)};
}
float3 packed(D value) { return {float(value.x), float(value.y), float(value.z)}; }
struct Triangle {
    D a, b, c, normal;
    double area;
    Vec3 radiance;
    bool double_sided;
};
std::vector<Triangle> flatten(const HostScene &scene) {
    std::vector<Triangle> result;
    for (const auto &instance : scene.instances) {
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        for (const auto &face : mesh.triangles) {
            const auto a = point(instance.object_to_world, mesh.vertices[face[0]].position);
            const auto b = point(instance.object_to_world, mesh.vertices[face[1]].position);
            const auto c = point(instance.object_to_world, mesh.vertices[face[2]].position);
            const auto vector = cross(b - a, c - a);
            const auto light = instance.emitter_index ? scene.emitters.at(*instance.emitter_index) : AreaEmitter{};
            result.push_back(
                {a, b, c, norm(vector), .5 * std::sqrt(dot(vector, vector)), light.radiance, light.double_sided});
        }
    }
    return result;
}
HostScene fixture() {
    HostScene scene;
    scene.source_meters_per_unit = .01f; // Provenance only; transforms are already metres.
    scene.materials.push_back(Material{});
    Mesh mesh;
    mesh.name = "triangle";
    mesh.vertices = {{.position = {0, 0, 0}}, {.position = {2, 0, 0}}, {.position = {0, 1, 0}}};
    mesh.triangles = {{0, 1, 2}};
    scene.meshes.push_back(mesh);
    mesh.name = "two triangles";
    mesh.triangles.push_back({2, 1, 0});
    scene.meshes.push_back(mesh);
    scene.emitters = {{"front", {4, 2, 1}, false}, {"both", {1, 3, 5}, true}, {"black", {}, true}};
    scene.instances.push_back({.name = "nonemitting"});
    Instance stretched{.name = "stretched", .emitter_index = 0u};
    stretched.object_to_world = runes::matrix_from_rows<4>({2, .5f, 0, 1, 0, 3, 0, -2, .25f, 0, 1, 4, 0, 0, 0, 1});
    scene.instances.push_back(stretched);
    Instance mirrored{.name = "mirrored", .emitter_index = 0u};
    mirrored.object_to_world = runes::matrix_from_rows<4>({-1, 0, 0, -3, 0, 2, 0, 0, 0, 0, 1, 3, 0, 0, 0, 1});
    scene.instances.push_back(mirrored);
    scene.instances.push_back({.name = "black", .emitter_index = 2u});
    Instance small{.name = "small two sided", .emitter_index = 1u};
    small.object_to_world = runes::matrix_from_rows<4>({.5f, 0, 0, 4, 0, .25f, 0, 5, 0, 0, 4, -2, 0, 0, 0, 1});
    scene.instances.push_back(small);
    scene.instances.push_back({.name = "two nonemitting", .mesh_index = 1u});
    return scene;
}
unsigned reference_index(const HostScene &scene, uint2 reference) {
    unsigned index = reference[1];
    for (unsigned i = 0; i < reference[0]; ++i)
        index += static_cast<unsigned>(scene.meshes[scene.instances[i].mesh_index].triangles.size());
    return index;
}
void receiver_reference_contracts(Device &device) {
    std::array<std::size_t, 2> nodes{}, allocations{};
    for (unsigned borrow = 0; borrow < 2; ++borrow) {
        Kernel1D kernel = [=](BufferWrite<float3> out) {
            const sowilo::dsl::Surface surface;
            const Float3 position = float3{1, 2, 3};
            if (borrow) {
                const auto surface_view = sowilo::dsl::surface_light_reference(surface);
                const auto volume_view = sowilo::dsl::volume_light_reference(position);
                (void)surface_view;
                (void)volume_view;
            }
            out.write(0u, position);
        };
        nodes[borrow] = sowilo::test::executable(kernel).nodes.size();
        allocations[borrow] = sowilo::test::executable(kernel).private_allocations.size();
    }
    check(nodes[0] == nodes[1] && allocations[0] == allocations[1],
          "borrowing light receiver must not record loads, nodes or private storage");
    auto host = fixture();
    host.lights.push_back({.position = {1, 2, 6}, .intensity = {2, 3, 4}});
    host.lights.push_back({.kind = AnalyticLightKind::Directional, .direction = {0, 0, -1}});
    const auto geometry = upload_geometry(device, host);
    const auto light_data = make_scene_light_set(host, {});
    const auto lights = upload_light_set(device, light_data, {});
    check(lights.references.state()->is_immutable() && lights.triangle_lights.state()->is_immutable() &&
              lights.area.triangles.state()->is_immutable() && lights.area.instance_offsets.state()->is_immutable() &&
              lights.area.emission.state()->is_immutable() && lights.area.inverse_area.state()->is_immutable() &&
              lights.analytic_position.state()->is_immutable() && lights.analytic_direction.state()->is_immutable() &&
              lights.analytic_intensity.state()->is_immutable(),
          "prepared lights must publish immutable resources, not just read-only bindings");
    check(lights.area.emission.state()->immutable_words().size() == light_data.triangle_emission.size() * 4 &&
              lights.area.inverse_area.state()->immutable_words().size() == light_data.triangle_inverse_area.size(),
          "small emission and inverse-area tables must retain their compiler facts");
    const auto sampler = prepare_light_sampler(device, light_data, LightSamplerKind::Uniform);
    std::array<std::vector<float4>, 2> values;
    constexpr unsigned count = 64, rows = 6;
    for (unsigned borrowed = 0; borrowed < 2; ++borrowed) {
        auto output = device.create_buffer<float4>(count * rows);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            const auto id = dispatch_id().x;
            const Float3 position = float3{0, 0, 9};
            Var<unsigned> invalid = 0u;
            const auto sample = [&] {
                if (borrowed)
                    return sowilo::dsl::sample_volume_light(lights, sampler, geometry, position, sampling::pcg_hash(id),
                                                            Float{.3f}, Float{.25f}, Float{.75f}, invalid);
                const sowilo::dsl::Surface legacy{position,         Float3{float3{}}, Float3{float3{}},
                                                  Float3{float3{}}, Float2{float2{}}, Float{0.f},
                                                  Float{0.f}};
                return sowilo::dsl::sample_light(lights, sampler, geometry, legacy, sampling::pcg_hash(id), Float{.3f},
                                                 Float{.25f}, Float{.75f}, invalid);
            }();
            out.write(id * rows, sowilo::dsl::pack(sample.wi.load(), sample.pdf.value.load()));
            out.write(id * rows + 1u, sowilo::dsl::pack(sample.radiance.load(), cast<float>(sample.valid.load())));
            out.write(id * rows + 2u, sowilo::dsl::pack(sample.shadow.origin.load(), sample.shadow.t_min.load()));
            out.write(id * rows + 3u, sowilo::dsl::pack(sample.shadow.direction.load(), sample.shadow.t_max.load()));
            out.write(id * rows + 4u, make_float4(cast<float>(sample.finite.load()), cast<float>(invalid.load()),
                                                  cast<float>(sample.endpoint.hit.load()), sample.endpoint.t.load()));
            out.write(id * rows + 5u, make_float4(extract<0>(sample.endpoint.barycentrics.load()),
                                                  extract<1>(sample.endpoint.barycentrics.load()),
                                                  cast<float>(sample.endpoint.instance_index.load()),
                                                  cast<float>(sample.endpoint.primitive_index.load())));
        };
        nodes[borrowed] = sowilo::test::executable(kernel).nodes.size();
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), count));
        require(require(device.submit(std::move(commands))).wait());
        values[borrowed] = require(output.download());
    }
    check(values[0] == values[1], "borrowed volume receiver changed light samples, PDFs or shadow endpoints");
    check(nodes[1] < nodes[0], "volume receiver retained fake Surface recording work");
}

void host_tables(Device &device) {
    const auto scene = fixture();
    const auto host = make_scene_light_set(scene, {});
    const auto uploaded = upload_light_set(device, host, {});
    const auto &lights = uploaded.area;
    const auto reference = flatten(scene);
    check(lights.count == 3, "only nonblack emitting triangles enter the selection table");
    const auto records = require(lights.triangles.download());
    const std::array instances{1u, 2u, 4u};
    for (unsigned i = 0; i < records.size(); ++i)
        check(records[i][0] == instances[i] && records[i][1] == 0u, "area records retain instance and primitive IDs");
    check(require(lights.instance_offsets.download()) ==
              std::vector<unsigned>{invalid_light_id, 0, 1, invalid_light_id, 2, invalid_light_id},
          "black and nonemitting instances have no light records");
    const auto emission = require(lights.emission.download());
    const auto inverse = require(lights.inverse_area.download());
    const auto identities = require(uploaded.references.download());
    const auto mapping = require(uploaded.triangle_lights.download());
    check(mapping == std::vector<std::uint32_t>{0u, 1u, 2u},
          "canonical triangle IDs exclude black emitters and nonemitters");
    for (unsigned id = 0; id < identities.size(); ++id) {
        check(identities[id][0] == static_cast<unsigned>(LightKind::Area), "light kind is explicit");
        check(mapping[identities[id][1]] == id, "light ID round-trips through local area and triangle indices");
    }
    check(emission.size() == 3 && inverse.size() == 3, "tables contain only emitting triangles");
    for (unsigned i = 0; i < records.size(); ++i) {
        const auto &triangle = reference[reference_index(scene, records[i])];
        near(emission[i][0], triangle.radiance[0], "emission R");
        near(emission[i][1], triangle.radiance[1], "emission G");
        near(emission[i][2], triangle.radiance[2], "emission B");
        near(emission[i][3], triangle.double_sided ? 1 : 0, "two-sided metadata");
        near(inverse[i], 1. / triangle.area, "instance world-area reciprocal");
    }
    auto black = scene;
    for (auto &light : black.emitters) light.radiance = {};
    const auto disabled = upload_light_set(device, make_scene_light_set(black, {}), {}).area;
    check(disabled.count == 0 && disabled.triangles.empty() && disabled.emission.empty() &&
              disabled.inverse_area.empty(),
          "all-black area source disabled");
    for (bool sky : {false, true}) {
        EnvironmentDistribution environment;
        environment.enabled = sky;
        for (const HostScene *input : std::array<const HostScene *, 2>{&scene, &black}) {
            const auto set = make_scene_light_set(*input, environment);
            check(set.lights.size() == (input == &scene ? 3u : 0u) + sky,
                  "light set includes one enabled black environment");
            check((set.environment_id != invalid_light_id) == sky, "environment identity is explicit");
            if (sky)
                check(set.lights[set.environment_id].kind == LightKind::Environment,
                      "environment ID resolves its type");
        }
    }
    rejects(
        [&] {
            EnvironmentDistribution mismatch;
            mismatch.enabled = true;
            (void)upload_light_set(device, host, mismatch);
        },
        "upload accepted an environment absent from the canonical light set");
    rejects(
        [&] {
            auto bad = scene;
            bad.emitters[0].radiance[0] = -1;
            (void)make_scene_light_set(bad, {});
        },
        "negative emission accepted");
    rejects(
        [&] {
            auto bad = scene;
            bad.emitters[0].radiance[0] = std::numeric_limits<float>::infinity();
            (void)make_scene_light_set(bad, {});
        },
        "infinite emission accepted");
    rejects(
        [&] {
            auto bad = scene;
            bad.instances[1].object_to_world(0, 0) = 0;
            bad.instances[1].object_to_world(2, 0) = 0;
            (void)make_scene_light_set(bad, {});
        },
        "zero-area emitter accepted");
}

void sampled_values(Device &device, bool native) {
    const auto source = fixture();
    const auto scene = native ? upload_scene(device, source) : upload_geometry(device, source);
    const auto lights = upload_light_set(device, make_scene_light_set(source, {}), {}).area;
    const auto reference = flatten(source);
    const std::array indices{1u, 2u, 4u};
    constexpr unsigned per_triangle = 4096;
    std::vector<float4> draws;
    std::mt19937 random{0x196513u};
    for (unsigned choice = 0; choice < indices.size(); ++choice)
        for (unsigned i = 0; i < per_triangle; ++i) {
            const auto u = sowilo::sampling::unit_float(random()), v = sowilo::sampling::unit_float(random());
            draws.push_back({float(choice), u, v, 0});
        }
    // Explicit corners and a guarded out-of-range choice supplement random draws.
    draws.insert(draws.end(), {{0, 0, 0, 0}, {0, 1, 0, 0}, {0, 1, 1, 0}, {3, .5f, .5f, 0}});
    auto input = require(device.create_buffer<float4>(draws));
    auto output = device.create_buffer<float4>(draws.size() * 6);
    const auto probability = 1.f / (lights.count + 1u);
    Kernel1D kernel = [&](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto draw = in.read(i);
        const auto light = sowilo::dsl::sample_area(lights, scene, cast<std::uint32_t>(extract<0>(draw)),
                                                    extract<1>(draw), extract<2>(draw));
        out.write(i * 6u, sowilo::dsl::pack(light.position.load(), light.pdf.value.load()));
        out.write(i * 6u + 1u, sowilo::dsl::pack(light.normal.load(), cast<float>(light.pdf.measure.load())));
        out.write(i * 6u + 2u, sowilo::dsl::pack(light.radiance.load(), cast<float>(light.double_sided.load())));
        // Original endpoints give distance^2=4 and cos_light=1. The selected
        // density therefore includes the full source mixture factor 1/4.
        const auto conditional = sowilo::dsl::area_to_solid_angle(light.pdf.load(), Float{4.f}, Float{1.f});
        const auto selected = sowilo::dsl::selected_light_pdf(conditional, probability);
        const auto wrong_units = sowilo::dsl::selected_light_pdf(light.pdf.load(), probability);
        out.write(i * 6u + 3u,
                  make_float4(conditional.value, selected.value, cast<float>(selected.measure), wrong_units.value));
        const auto empty = sowilo::dsl::sample_area(AreaLightResources{}, scene, UInt{0u}, Float{0.f}, Float{0.f});
        out.write(i * 6u + 4u, sowilo::dsl::pack(empty.radiance.load(), empty.pdf.value.load()));
        out.write(i * 6u + 5u,
                  sowilo::dsl::pack(sowilo::dsl::area_emission(
                                        AreaLightResources{}, scene,
                                        sowilo::dsl::Hit{Bool{true}, Float{1.f}, UInt{0u}, UInt{0u}, Float2{float2{}}},
                                        light.normal.load()),
                                    Float{0.f}));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(draws.size()), 64u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    std::array<std::array<double, 3>, 3> first{}, second{};
    for (unsigned i = 0; i < draws.size(); ++i) {
        const auto choice = unsigned(draws[i][0]);
        const auto position = actual[i * 6], normal = actual[i * 6 + 1], color = actual[i * 6 + 2],
                   pdf = actual[i * 6 + 3];
        if (choice >= indices.size()) {
            for (const auto &v : {position, normal, color, pdf})
                for (unsigned k = 0; k < 4; ++k) check(v[k] == 0, "out-of-range area choice must produce no sample");
            continue;
        }
        const auto &triangle = reference[indices[choice]];
        const double root = std::sqrt(double(draws[i][1]));
        const std::array bary{1. - root, root * (1. - draws[i][2]), root * draws[i][2]};
        const auto expected = triangle.a * bary[0] + triangle.b * bary[1] + triangle.c * bary[2];
        for (unsigned k = 0; k < 3; ++k) {
            near(position[k], expected[k], "uniform triangle position");
            near(normal[k], triangle.normal[k], "world winding normal");
            if (i < per_triangle * indices.size()) {
                first[choice][k] += bary[k];
                second[choice][k] += bary[k] * bary[k];
            }
        }
        near(position[3], 1. / triangle.area, "conditional area PDF");
        check(normal[3] == float(sowilo::dsl::PdfMeasure::Area), "surface sampling keeps Area measure");
        near(color[0], triangle.radiance[0], "sample radiance R");
        near(color[1], triangle.radiance[1], "sample radiance G");
        near(color[2], triangle.radiance[2], "sample radiance B");
        near(color[3], triangle.double_sided ? 1 : 0, "sample two-sided flag");
        near(pdf[0], 4. / triangle.area, "area-to-solid-angle Jacobian");
        near(pdf[1], 1. / triangle.area, "joint light PDF includes source PMF once");
        check(pdf[2] == float(sowilo::dsl::PdfMeasure::SolidAngle) && pdf[3] == 0,
              "selected light PDF requires SolidAngle");
        for (const auto &v : {actual[i * 6 + 4], actual[i * 6 + 5]})
            for (unsigned k = 0; k < 4; ++k) check(v[k] == 0, "disabled area source must not access empty buffers");
    }
    for (unsigned choice = 0; choice < indices.size(); ++choice)
        for (unsigned k = 0; k < 3; ++k) {
            near(first[choice][k] / per_triangle, 1. / 3., "uniform area barycentric mean", .012);
            near(second[choice][k] / per_triangle, 1. / 6., "uniform area barycentric second moment", .012);
        }
    std::vector<uint2> hit_records;
    for (unsigned i = 0; i < source.instances.size(); ++i)
        for (unsigned j = 0; j < source.meshes[source.instances[i].mesh_index].triangles.size(); ++j)
            hit_records.push_back({i, j});
    const auto hit_buffer = require(device.create_buffer<uint2>(hit_records));
    auto emission_output = device.create_buffer<float4>(reference.size() * 3);
    Kernel1D emission_kernel = [&](BufferWrite<float4> out) {
        const auto triangle = dispatch_id().x;
        const auto record = hit_buffer->read(triangle);
        const sowilo::dsl::Hit hit{Bool{true}, Float{1.f}, extract<0>(record), extract<1>(record), Float2{float2{}}};
        const auto geometry = sowilo::dsl::world_triangle(scene, hit.instance_index, hit.primitive_index);
        const auto normal = geometry.normal();
        out.write(triangle * 3u, sowilo::dsl::pack(sowilo::dsl::area_emission(lights, scene, hit, normal), Float{0.f}));
        out.write(triangle * 3u + 1u,
                  sowilo::dsl::pack(sowilo::dsl::area_emission(lights, scene, hit, -normal), Float{0.f}));
        const auto tangent = sowilo::dsl::normalized(geometry.e1);
        out.write(triangle * 3u + 2u,
                  sowilo::dsl::pack(sowilo::dsl::area_emission(lights, scene, hit, tangent), Float{0.f}));
    };
    const auto emission_pipeline = require(device.compile(emission_kernel));
    CommandEncoder emission_commands;
    require(
        emission_commands.dispatch(emission_pipeline(emission_output), static_cast<unsigned>(reference.size()), 1u));
    require(require(device.submit(std::move(emission_commands))).wait());
    const auto values = require(emission_output.download());
    for (unsigned i = 0; i < reference.size(); ++i)
        for (unsigned side = 0; side < 3; ++side) {
            const auto expected = side == 0 || reference[i].double_sided ? reference[i].radiance : Vec3{};
            near(values[i * 3 + side][0], expected[0], "one/two-sided emission R");
            near(values[i * 3 + side][1], expected[1], "one/two-sided emission G");
            near(values[i * 3 + side][2], expected[2], "one/two-sided emission B");
        }
}

void shadow_segments(Device &device) {
    HostScene source;
    source.materials.emplace_back();
    const std::array blockers{0.f, 1.f, 3.f, -1.f, 1.999f, 2.001f, .0005f};
    for (unsigned i = 0; i < blockers.size(); ++i) {
        const auto x = float(i * 2);
        auto plane = [&](float z) {
            Mesh mesh;
            mesh.vertices = {
                {.position = {x - .4f, -.4f, z}}, {.position = {x + .4f, -.4f, z}}, {.position = {x, .4f, z}}};
            mesh.triangles = {{0, 1, 2}};
            source.instances.push_back(
                {.name = "shadow fixture", .mesh_index = static_cast<unsigned>(source.meshes.size())});
            source.meshes.push_back(mesh);
        };
        plane(0);
        plane(2);
        if (i != 0) plane(blockers[i]);
    }
    const auto scene = upload_scene(device, source);
    auto output = device.create_buffer<float4>(blockers.size() * 3);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = cast<float>(i) * 2.f;
        Var<std::uint32_t> first_triangle = 0u;
        if_(i != 0u, [&] { first_triangle.store(3u * i - 1u); });
        const auto point = make_float3(x, Float{0.f}, Float{0.f});
        const auto endpoint = make_float3(x, Float{0.f}, Float{2.f});
        const auto shadow = sowilo::dsl::area_shadow_ray(
            point, Float3{float3{0, 0, 1}}, endpoint, Float3{float3{0, 0, -1}}, Float3{float3{0, 0, 1}},
            sowilo::dsl::triangle_position_error(scene, first_triangle.load(),
                                                 sowilo::dsl::world_triangle(scene, first_triangle.load(), UInt{0u}),
                                                 point),
            sowilo::dsl::triangle_position_error(
                scene, first_triangle.load() + 1u,
                sowilo::dsl::world_triangle(scene, first_triangle.load() + 1u, UInt{0u}), endpoint),
            scene.traversal_error->read(first_triangle.load() + 1u));
        const auto hit = scene.accel->occluded(shadow);
        const auto unbounded = scene.accel->occluded(Ray{shadow.origin, shadow.direction, Float{0.f}, Float{10.f}});
        out.write(i * 3u, make_float4(cast<float>(hit), cast<float>(unbounded), shadow.t_min, shadow.t_max));
        out.write(i * 3u + 1u, sowilo::dsl::pack(shadow.origin, Float{0.f}));
        out.write(i * 3u + 2u, sowilo::dsl::pack(shadow.direction, Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), static_cast<unsigned>(blockers.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < blockers.size(); ++i) {
        const auto value = values[i * 3];
        const auto expected = i == 1 || i == 4 || i == 6;
        check(value[0] == float(expected), "only blockers between offset endpoints occlude area light");
        check(value[1] == 1.f, "uncapped control ray must hit endpoint geometry");
        check(value[2] == 0.f && value[3] == std::nextafter(1.f, 0.f), "shadow ray uses unit-segment t range");
        const auto origin = values[i * 3 + 1], direction = values[i * 3 + 2];
        check(origin[2] > 0.f && origin[2] + direction[2] < 2.f, "shadow endpoints move away from both surfaces");
        near(origin[0], i * 2., "shadow origin X");
        near(direction[0], 0., "shadow direction X");
    }
}

std::uint32_t reference_select(std::uint32_t count, std::uint32_t word, unsigned *retries = nullptr) {
    if (!count) return ~std::uint32_t{0};
    const auto threshold = (std::uint64_t{1} << 32) % count;
    std::uint32_t state = word ^ 0x85ebca6bu;
    for (;;) {
        const auto product = std::uint64_t{word} * count;
        if (std::uint32_t(product) >= threshold) return std::uint32_t(product >> 32);
        if (retries) ++*retries;
        // Independent ordinary integer PCG arithmetic for the retry stream.
        state = std::uint32_t(std::uint64_t{state} * 747796405u + 2891336453u);
        const auto permuted = std::uint32_t(std::uint64_t{(state >> ((state >> 28u) + 4u)) ^ state} * 277803737u);
        word = (permuted >> 22u) ^ permuted;
    }
}
void source_selection(Device &device) {
    constexpr std::array counts{0u, 1u, 2u, 3u, 5u, 7u, 31u, 10000019u, 1u << 24};
    std::vector<std::uint32_t> words{0u, 1u, 2u, 0xffffffffu, 0x80000000u, 0xaaaaaaabu, 0x7fffffffu};
    std::mt19937 random{0x991bc2u};
    for (unsigned i = 0; i < 32768; ++i) words.push_back(random());
    auto input = require(device.create_buffer<std::uint32_t>(words));
    auto output = device.create_buffer<std::uint32_t>(words.size() * counts.size());
    auto products = device.create_buffer<std::uint32_t>(words.size());
    Kernel1D kernel = [&](BufferRead<std::uint32_t> in, BufferWrite<std::uint32_t> out,
                          BufferWrite<std::uint32_t> high) {
        const auto i = dispatch_id().x;
        const auto word = in.read(i);
        for (unsigned c = 0; c < counts.size(); ++c) {
            const auto count = counts[c];
            out.write(i * unsigned(counts.size()) + c, sowilo::dsl::select_uniform_light(count, word));
        }
        high.write(i, sowilo::dsl::multiply_high(word, UInt{0xffffffffu}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, products), static_cast<unsigned>(words.size()), 64u));
    require(require(device.submit(std::move(commands))).wait());
    const auto selected = require(output.download()), multiplied = require(products.download());
    unsigned retries = 0;
    for (unsigned c = 0; c < counts.size(); ++c) {
        const auto count = counts[c];
        std::vector<unsigned> histogram(count <= 31 ? count : 0);
        for (unsigned i = 0; i < words.size(); ++i) {
            const auto expected = reference_select(count, words[i], &retries);
            const auto actual = selected[i * counts.size() + c];
            check(actual == expected, "source selector differs from independent uint64/rejection reference");
            check(count ? actual < count : actual == ~0u, "source choice range/empty sentinel");
            if (!histogram.empty() && i >= 7) ++histogram[actual];
        }
        if (count > 1 && !histogram.empty()) {
            const auto expected = 32768. / count;
            const auto sigma = std::sqrt(expected * (1. - 1. / count));
            for (const auto observed : histogram)
                check(std::abs(observed - expected) <= 6. * sigma,
                      "source selection histogram outside six-sigma binomial range");
        }
    }
    for (unsigned i = 0; i < words.size(); ++i)
        check(multiplied[i] == std::uint32_t((std::uint64_t{words[i]} * 0xffffffffu) >> 32),
              "portable multiply-high full-width boundary");
    check(retries > 0, "source selection did not exercise rejection retries");

    // Forcing a rejection on a separate selector stream cannot consume main
    // BSDF/roulette dimensions or change any later bounce's raw source draw.
    auto snapshots = device.create_buffer<std::uint32_t>(5);
    Kernel1D independence = [&](BufferWrite<std::uint32_t> out) {
        sowilo::dsl::Sampler a{sowilo::dsl::IndependentSampler{UInt{17u}, UInt{31u}, UInt{7u}}},
            b{sowilo::dsl::IndependentSampler{UInt{17u}, UInt{31u}, UInt{7u}}};
        const auto first = path_sampling::sample_bounce(a);
        const auto other_first = path_sampling::sample_bounce(b);
        const auto selected = sowilo::dsl::select_uniform_light(3u, UInt{0u});
        const auto next = path_sampling::sample_bounce(a), other_next = path_sampling::sample_bounce(b);
        out.write(0u, first.selection_raw);
        out.write(1u, other_first.selection_raw);
        out.write(2u, next.selection_raw);
        out.write(3u, other_next.selection_raw);
        out.write(4u, selected);
    };
    const auto independence_pipeline = require(device.compile(independence));
    CommandEncoder independence_commands;
    require(independence_commands.dispatch(independence_pipeline(snapshots), 1u));
    require(require(device.submit(std::move(independence_commands))).wait());
    const auto snapshot = require(snapshots.download());
    check(snapshot[0] == snapshot[1] && snapshot[2] == snapshot[3], "source rejection advanced the main path sampler");
    check(snapshot[4] == reference_select(3u, 0u), "forced source rejection did not execute correctly");
}
void weighted_sources(Device &device) {
    for (bool sky : {false, true}) {
        auto host = fixture();
        EnvironmentDistribution environment{};
        environment.enabled = sky;
        environment.integral = 1.;
        auto light_set = make_scene_light_set(host, environment);
        if (sky) {
            // A distribution must preserve explicit IDs even when the
            // environment does not follow the area lights in the collection.
            std::rotate(light_set.lights.begin(), light_set.lights.end() - 1, light_set.lights.end());
            light_set.environment_id = 0u;
            for (auto &id : light_set.triangle_lights)
                if (id != invalid_light_id) ++id;
        }
        for (auto kind : {LightSamplerKind::Uniform, LightSamplerKind::Power, LightSamplerKind::Bvh}) {
            const auto sources = prepare_light_sampler(device, light_set, kind);
            if (kind == LightSamplerKind::Uniform)
                check(std::holds_alternative<UniformLightDistribution>(sources.distribution),
                      "uniform selection owns no distribution buffers");
            if (kind == LightSamplerKind::Power) {
                const auto &power = std::get<PowerLightDistribution>(sources.distribution);
                check(power.pmf.size() == light_set.lights.size(),
                      "power selection owns a PMF lookup indexed by canonical light ID");
            }
            constexpr unsigned count = 8192;
            auto output = device.create_buffer<float4>(count);
            auto probabilities = device.create_buffer<float>(sources.count);
            Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<float> pmfs) {
                const auto i = dispatch_id().x;
                const Float3 point = float3{1, 2, 3};
                const auto selected = sowilo::dsl::sample_light_source(sources, point, sampling::pcg_hash(UInt{i}));
                const auto queried = sowilo::dsl::light_source_pmf(sources, selected.id, point);
                out.write(i, make_float4(cast<float>(selected.id), selected.pmf, queried,
                                         sowilo::dsl::light_source_pmf(sources, UInt{invalid_light_id}, point)));
                if_(i < sources.count, [&] { pmfs.write(i, sowilo::dsl::light_source_pmf(sources, i, point)); });
            };
            const auto pipeline = require(device.compile(kernel));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output, probabilities), count));
            require(require(device.submit(std::move(commands))).wait());
            const auto values = require(output.download());
            const auto pmfs = require(probabilities.download());
            std::vector<unsigned> frequency(sources.count);
            double total = 0.;
            for (auto p : pmfs) {
                check(p > 0.f, "source PMF positive");
                total += p;
            }
            near(total, 1., "source PMF normalization");
            double total_power = 0.;
            for (const auto &light : light_set.lights) total_power += light.power;
            if (kind == LightSamplerKind::Power)
                for (unsigned id = 0; id < sources.count; ++id)
                    near(pmfs[id], light_set.lights[id].power / total_power, "power PMF follows canonical light power");
            for (auto v : values) {
                check(v[0] >= 0 && v[0] < sources.count, "source index in bounds");
                ++frequency[static_cast<unsigned>(v[0])];
                near(v[1], v[2], "sampled and queried source probability");
                near(v[3], 0., "unknown light IDs have zero probability");
            }
            for (unsigned i = 0; i < sources.count; ++i)
                check(std::abs(double(frequency[i]) / count - pmfs[i]) < .025, "source sampling frequency matches PMF");
        }
    }
    const auto none = prepare_light_sampler(device, make_scene_light_set({}, {}), LightSamplerKind::Bvh);
    check(none.count == 0, "empty light distribution");
    // Uniform preparation must not inspect power or build a weighted tree.
    auto no_weights = make_scene_light_set(fixture(), {});
    no_weights.lights.front().power = std::numeric_limits<double>::quiet_NaN();
    check(prepare_light_sampler(device, no_weights, LightSamplerKind::Uniform).count == 3u,
          "uniform preparation is independent of power preprocessing");
    rejects([&] { (void)prepare_light_sampler(device, no_weights, LightSamplerKind::Power); },
            "power preparation accepted invalid weights");
}

void invalid_environment_identity(Device &device) {
    auto lights = make_scene_light_set(fixture(), {});
    lights.environment_id = 0u;
    rejects([&] { (void)prepare_light_sampler(device, lights, LightSamplerKind::Bvh); },
            "BVH preparation accepted an area light as the environment");
    lights.environment_id = static_cast<std::uint32_t>(lights.lights.size());
    rejects([&] { (void)prepare_light_sampler(device, lights, LightSamplerKind::Bvh); },
            "BVH preparation accepted an out-of-range environment ID");
    lights.lights.clear();
    lights.environment_id = 0u;
    rejects([&] { (void)prepare_light_sampler(device, lights, LightSamplerKind::Bvh); },
            "empty light set accepted an environment ID");
}

void invalid_sampler_modes(Device &device) {
    for (const bool empty : {false, true}) {
        const auto lights = empty ? HostLightSet{} : make_scene_light_set(fixture(), {});
        for (const auto value : {-1, 99})
            rejects([&] { (void)prepare_light_sampler(device, lights, static_cast<LightSamplerKind>(value)); },
                    "light sampler preparation accepted an unknown mode");
    }
}

void reordered_light_dispatch(Device &device) {
    auto host = fixture();
    for (auto &emitter : host.emitters) emitter.double_sided = true;
    Environment sky;
    sky.image = {1u, 1u, {{7.f, 11.f, 13.f}}};
    const auto environment = make_environment_distribution(sky);
    auto set = make_scene_light_set(host, environment);
    std::rotate(set.lights.begin(), set.lights.end() - 1, set.lights.end());
    set.environment_id = 0u;
    for (auto &id : set.triangle_lights)
        if (id != invalid_light_id) ++id;
    const auto lights = upload_light_set(device, set, environment);
    const auto sampler = prepare_light_sampler(device, set, LightSamplerKind::Uniform);
    const auto scene = upload_geometry(device, host);
    check(lights.count == 4u && lights.environment_id == 0u,
          "dispatch fixture puts environment before three area lights");
    auto output = device.create_buffer<float4>(lights.count * 3u);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const Float3 point = float3{1, 2, 10}, normal = float3{0, 0, 1};
        const sowilo::dsl::Surface reference{point, normal, normal, normal, Float2{float2{}}, Float{0.f}, Float{0.f}};
        Var<std::uint32_t> invalid = 0u;
        // Four equal-width integer buckets select each explicit light ID.
        const auto raw = id * 0x40000000u + 0x20000000u;
        const auto light = sowilo::dsl::sample_light(lights, sampler, scene, reference, raw, Float{.2f}, Float{.25f},
                                                     Float{.5f}, invalid);
        out.write(id * 3u, sowilo::dsl::pack(light.radiance.load(), light.pdf.value.load()));
        out.write(id * 3u + 1u, sowilo::dsl::pack(light.wi.load(), cast<float>(light.valid.load())));
        out.write(id * 3u + 2u,
                  make_float4(cast<float>(invalid.load()),
                              sowilo::dsl::environment_light_pdf(lights, sampler, point, light.wi.load()).value,
                              cast<float>(light.pdf.measure.load()), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), lights.count, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    const auto triangles = flatten(host);
    const double environment_density = 1. / (16. * std::acos(-1.));
    for (unsigned id = 0; id < lights.count; ++id) {
        const auto radiance = actual[id * 3u], direction = actual[id * 3u + 1u], metadata = actual[id * 3u + 2u];
        D expected_direction;
        Vec3 expected_radiance;
        double expected_pdf;
        if (set.lights[id].kind == LightKind::Environment) {
            expected_direction = {0, 0, 1};
            expected_radiance = {7, 11, 13};
            expected_pdf = environment_density;
        } else {
            const auto &triangle = triangles[reference_index(host, set.area_triangles[set.lights[id].index])];
            const auto position = triangle.a * .5 + triangle.b * .25 + triangle.c * .25;
            const auto delta = position - D{1, 2, 10};
            expected_direction = norm(delta);
            expected_radiance = triangle.radiance;
            expected_pdf =
                dot(delta, delta) / (4. * triangle.area * std::abs(dot(triangle.normal, expected_direction)));
        }
        near(radiance[0], expected_radiance[0], "explicit light reference dispatches radiance R");
        near(radiance[1], expected_radiance[1], "explicit light reference dispatches radiance G");
        near(radiance[2], expected_radiance[2], "explicit light reference dispatches radiance B");
        near(radiance[3], expected_pdf, "reordered light direction PDF includes its selection PMF");
        for (unsigned axis = 0; axis < 3; ++axis)
            near(direction[axis], expected_direction[axis], "reordered light direction");
        check(direction[3] == 1.f && metadata[0] == 0.f, "reordered light produces a valid finite sample");
        near(metadata[1], environment_density, "environment MIS uses its explicit light ID");
        check(metadata[2] == static_cast<float>(sowilo::dsl::PdfMeasure::SolidAngle),
              "light facade returns solid-angle density");
    }
}
void analytic_lights(Device &device) {
    for (auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional}) {
        HostScene host;
        host.lights.push_back({.kind = kind, .position = {0, 0, 2}, .direction = {0, 0, -1}, .intensity = {8, 4, 2}});
        const auto set = make_scene_light_set(host, {});
        const auto lights = upload_light_set(device, set, {});
        const auto sampler = prepare_light_sampler(device, set, LightSamplerKind::Power);
        auto output = device.create_buffer<float4>(4);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            const auto i = dispatch_id().x;
            Var<sowilo::Surface> reference;
            reference.position.store(sowilo::dsl::make_float3(0.f, 0.f, -cast<float>(i) * 2.f));
            reference.ng.store(float3{0, 0, 1});
            Var<std::uint32_t> invalid = 0u;
            const auto sample = sowilo::dsl::sample_light(lights, sampler, GeometryResources{}, reference.load(),
                                                          UInt{0u}, Float{.5f}, Float{.5f}, Float{.5f}, invalid);
            out.write(i, sowilo::dsl::pack(sample.radiance.load(), sample.pdf.value.load()));
            if_(!sample.valid.load() | !sowilo::dsl::has_measure(sample.pdf.load(), sowilo::dsl::PdfMeasure::Discrete) |
                    (invalid.load() != 0u),
                [&] { out.write(i, float4{-1, -1, -1, -1}); });
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 4u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < 4; ++i) {
            const double factor = kind == AnalyticLightKind::Directional ? 1. : 1. / ((2. + 2 * i) * (2. + 2 * i));
            near(values[i][0], 8 * factor, "analytic intensity and distance law");
            near(values[i][1], 4 * factor, "analytic green channel");
            near(values[i][3], 1, "delta light selection probability");
        }
    }
    rejects(
        [&] {
            HostScene s;
            s.lights.push_back({.kind = AnalyticLightKind::Spot, .inner_angle = 40, .outer_angle = 20});
            (void)make_scene_light_set(s, {});
        },
        "reversed cone accepted");
    HostScene host;
    host.lights.push_back({.kind = AnalyticLightKind::Spot,
                           .direction = {0, 0, 1},
                           .intensity = {1, 1, 1},
                           .inner_angle = 30,
                           .outer_angle = 60});
    const auto set = make_scene_light_set(host, {});
    const auto lights = upload_light_set(device, set, {});
    const auto sampler = prepare_light_sampler(device, set, LightSamplerKind::Uniform);
    const double transition = (std::cos(std::acos(-1.) / 6) + .5) / 2;
    std::vector<float3> positions{
        {0, 0, 1}, {1, 0, 0}, {float(std::sqrt(1 - transition * transition)), 0, float(transition)}};
    const auto input = require(device.create_buffer<float3>(positions));
    auto output = device.create_buffer<float>(3);
    Kernel1D kernel = [&](BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const auto sample = sowilo::dsl::sample_volume_light(lights, sampler, GeometryResources{}, input->read(i),
                                                             UInt{0u}, Float{.5f}, Float{.5f}, Float{.5f}, invalid);
        out.write(i, extract<0>(sample.radiance.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 3u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    near(actual[0], 1, "spot cone core");
    near(actual[1], 0, "spot cone exterior");
    near(actual[2], 1. / 16, "spot quartic transition");
}

void deferred_finite_endpoints(Device &device) {
    HostScene host;
    host.materials.push_back(Material{});
    Mesh mesh;
    mesh.vertices = {{.position = {0, 0, 0}}, {.position = {2, 0, 0}}, {.position = {0, 1, 0}}};
    mesh.triangles = {{0, 1, 2}};
    host.meshes.push_back(mesh);
    host.emitters.push_back({"front", {4, 2, 1}, false});
    host.instances.push_back({.emitter_index = 0u});
    for (auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional})
        host.lights.push_back({.kind = kind, .position = {0, 0, 0}, .direction = {0, 0, 1}, .intensity = {8, 4, 2}});
    Environment sky;
    sky.image = {1u, 1u, {{7.f, 11.f, 13.f}}};
    const auto environment = make_environment_distribution(sky);
    const auto set = make_scene_light_set(host, environment);
    const auto lights = upload_light_set(device, set, environment);
    const auto sampler = prepare_light_sampler(device, set, LightSamplerKind::Uniform);
    const auto scene = upload_geometry(device, host);
    check(lights.count == 5u, "endpoint fixture contains all five light kinds");
    std::vector<unsigned> words;
    for (unsigned i = 0; i < lights.count; ++i)
        words.push_back(unsigned((std::uint64_t{2 * i + 1} << 31) / lights.count));
    const auto input = require(device.create_buffer<unsigned>(words));
    auto output = device.create_buffer<float4>(lights.count * 5u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const Float3 selection_reference = float3{0, 0, -2}, receiver = float3{0, 0, 2};
        const auto endpoint = sowilo::dsl::reference::sample_finite_light_endpoint(
            lights, sampler, scene, selection_reference, input->read(id), Float{.25f}, Float{.5f});
        Var<std::uint32_t> invalid = 0u;
        const auto front = sowilo::dsl::reference::evaluate_finite_endpoint(receiver, endpoint, invalid);
        const auto back = sowilo::dsl::reference::evaluate_finite_endpoint(selection_reference, endpoint, invalid);
        const auto coincident =
            sowilo::dsl::reference::evaluate_finite_endpoint(endpoint.position.load(), endpoint, invalid);
        const auto old = sowilo::dsl::sample_volume_light(lights, sampler, scene, selection_reference, input->read(id),
                                                          Float{.2f}, Float{.25f}, Float{.5f}, invalid);
        out.write(id * 5u, make_float4(cast<float>(endpoint.source_id.load()), endpoint.source_pmf.load(),
                                       cast<float>(endpoint.valid.load()), cast<float>(front.valid.load())));
        out.write(id * 5u + 1u, sowilo::dsl::pack(front.radiance.load(), front.pdf.value.load()));
        out.write(id * 5u + 2u, make_float4(cast<float>(back.valid.load()), cast<float>(old.finite.load()),
                                            cast<float>(coincident.valid.load()), cast<float>(invalid.load())));
        out.write(id * 5u + 3u, sowilo::dsl::pack(endpoint.position.load(), cast<float>(front.pdf.measure.load())));
        out.write(id * 5u + 4u, sowilo::dsl::pack(front.shadow.origin.load(), front.shadow.t_max.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), lights.count, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned id = 0; id < lights.count; ++id) {
        const auto metadata = values[id * 5u], radiance = values[id * 5u + 1u], flags = values[id * 5u + 2u],
                   point = values[id * 5u + 3u], shadow = values[id * 5u + 4u];
        const auto &source = set.lights[id];
        const bool area = source.kind == LightKind::Area;
        const bool analytic = source.kind == LightKind::Analytic;
        const auto analytic_kind = analytic ? host.lights[source.index].kind : AnalyticLightKind::Directional;
        const bool finite = area || (analytic && analytic_kind != AnalyticLightKind::Directional);
        near(metadata[0], id, "endpoint retains canonical source identity");
        near(metadata[1], .2, "finite endpoint selection preserves infinite-source probability mass");
        check(metadata[2] == float(finite) && metadata[3] == float(finite),
              "endpoint selection must not reject back-facing area or spot exterior at selection origin");
        check(flags[1] == float(finite), "old vertex-light path classifies finite sources even when invalid");
        check(flags[2] == 0.f && flags[3] == 0.f,
              "coincident receiver yields no connection without arithmetic failure");
        check(flags[0] == float(analytic_kind == AnalyticLightKind::Point),
              "receiver evaluation applies area facing and spot cone");
        if (!finite) continue;
        near(shadow[0], 0., "volume connection leaves receiver X exact");
        near(shadow[1], 0., "volume connection leaves receiver Y exact");
        near(shadow[2], 2., "volume connection leaves receiver Z exact");
        if (area) {
            const double distance_squared = .5 * .5 + .25 * .25 + 4.;
            const double cosine = 2. / std::sqrt(distance_squared);
            near(point[0], .5, "area endpoint sampled independently of receiver X");
            near(point[1], .25, "area endpoint sampled independently of receiver Y");
            near(radiance[0], 4., "area endpoint retains emission");
            near(radiance[3], .2 * distance_squared / cosine, "endpoint area Jacobian uses actual receiver");
            near(point[3], unsigned(sowilo::dsl::PdfMeasure::SolidAngle), "area endpoint uses solid-angle measure");
            near(shadow[3], std::nextafter(1.f, 0.f), "area shadow keeps unit-segment parameterization");
        } else {
            near(radiance[0], 2., "analytic endpoint applies receiver inverse-square falloff");
            near(radiance[3], .2, "analytic endpoint preserves discrete source PMF");
            near(point[3], unsigned(sowilo::dsl::PdfMeasure::Discrete), "analytic endpoint uses discrete measure");
            near(shadow[3], std::nextafter(2.f, 0.f), "point shadow is capped before selected endpoint");
        }
    }
}

void frozen_source_reference(Device &device) {
    auto host = fixture();
    for (auto &emitter : host.emitters) emitter.double_sided = true;
    const auto set = make_scene_light_set(host, {});
    const auto lights = upload_light_set(device, set, {});
    const auto sampler = prepare_light_sampler(device, set, LightSamplerKind::Bvh);
    const auto scene = upload_geometry(device, host);
    constexpr unsigned count = 128;
    auto output = device.create_buffer<float4>(count * 2u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        const auto id = dispatch_id().x;
        const Float3 origin = float3{-20, 1, 10}, receiver = float3{20, 2, 8};
        const auto endpoint = sowilo::dsl::reference::sample_finite_light_endpoint(
            lights, sampler, scene, origin, sampling::pcg_hash(id), Float{.25f}, Float{.5f});
        Var<std::uint32_t> invalid = 0u;
        const auto evaluated = sowilo::dsl::reference::evaluate_finite_endpoint(receiver, endpoint, invalid);
        Var<sowilo::Surface> emitter;
        emitter.position.store(endpoint.position.load());
        emitter.ng.store(endpoint.normal.load());
        const auto frozen = sowilo::dsl::surface_light_pdf(lights, sampler, scene, endpoint.hit.load(), emitter.load(),
                                                           receiver, origin, invalid);
        const auto local = sowilo::dsl::surface_light_pdf(lights, sampler, scene, endpoint.hit.load(), emitter.load(),
                                                          receiver, invalid);
        out.write(id * 2u,
                  make_float4(evaluated.pdf.value.load(), frozen.value, local.value, cast<float>(invalid.load())));
        out.write(id * 2u + 1u, make_float4(endpoint.source_pmf.load(),
                                            sowilo::dsl::light_source_pmf(sampler, endpoint.source_id.load(), origin),
                                            sowilo::dsl::light_source_pmf(sampler, endpoint.source_id.load(), receiver),
                                            cast<float>(evaluated.valid.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    bool different = false;
    for (unsigned i = 0; i < count; ++i) {
        const auto pdfs = values[i * 2u], pmfs = values[i * 2u + 1u];
        near(pdfs[0], pdfs[1], "reverse area-light PDF preserves segment-origin source selection");
        near(pmfs[0], pmfs[1], "endpoint records original spatial light PMF");
        near(pdfs[0] * pmfs[2], pdfs[2] * pmfs[0], "selection-reference overload preserves receiver geometry");
        check(pdfs[3] == 0.f && pmfs[3] == 1.f, "frozen selection reference evaluation is valid");
        different |= std::abs(pmfs[0] - pmfs[2]) > 1e-4f;
    }
    check(different, "spatial sampler fixture must distinguish receiver and selection reference");
}
void receiver_link_contract(Device &device) {
    HostScene host;
    host.materials.emplace_back();
    Mesh mesh;
    mesh.vertices = {{{0, 0, 0}}, {{2, 0, 0}}, {{0, 1, 0}}};
    mesh.triangles = {{0, 1, 2}};
    host.meshes.push_back(mesh);
    host.emitters.push_back({.radiance = {2, 3, 4}, .light_link_mask = 1u});
    host.instances.push_back({.emitter_index = 0u});
    host.instances.push_back({.light_link_mask = 1u});
    host.lights.push_back({.position = {0, 0, 2}, .intensity = {6, 7, 8}, .light_link_mask = 2u});
    host.lights.push_back({.position = {1, 0, 2}, .intensity = {3, 4, 5}});
    const auto prepared = make_scene_light_set(host, {});
    check(prepared.light_links == std::vector<std::uint32_t>{1u, 2u, 0u}, "source light masks follow light IDs");
    const auto lights = upload_light_set(device, prepared, {});
    const auto sampler = prepare_light_sampler(device, prepared, LightSamplerKind::Uniform);
    const auto geometry = upload_geometry(device, host);
    check(require(geometry.instance_light_links.download()) == std::vector<std::uint32_t>{0u, 1u},
          "shared geometry retains distinct receiver membership");
    std::vector<uint2> queries;
    for (unsigned source = 0; source < 3; ++source)
        for (auto mask : {0u, 1u, 2u, 3u, ~0u})
            queries.push_back({static_cast<std::uint32_t>((double(source) + .5) * 4294967296. / 3.), mask});
    const auto input = require(device.create_buffer<uint2>(queries));
    auto output = device.create_buffer<float4>(queries.size() * 6);
    Kernel1D kernel = [&](BufferRead<uint2> in, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        const auto query = in.read(i);
        const UInt selection = extract<0>(query), links = extract<1>(query);
        const sowilo::dsl::Surface receiver{Float3{float3{0, 0, 4}}, Float3{float3{0, 0, -1}},
                                            Float3{float3{0, 0, -1}}, Float3{float3{0, 0, -1}}};
        Var<std::uint32_t> invalid = 0u;
        const auto all = sample_light(lights, sampler, geometry, receiver, selection,
                                      Float{.3f}, Float{.25f}, Float{.75f}, invalid);
        const auto linked = sample_light(lights, sampler, geometry, receiver, selection,
                                         Float{.3f}, Float{.25f}, Float{.75f}, invalid, nullptr, nullptr, &links);
        const auto volume = sample_volume_light(lights, sampler, geometry, receiver.position, selection,
                                                Float{.3f}, Float{.25f}, Float{.75f}, invalid);
        const Hit hit{Bool{true}, Float{1.f}, UInt{0u}, UInt{0u}, Float2{float2{.2f, .3f}}};
        const auto emitted = area_emission(lights.area, geometry, hit, Float3{float3{0, 0, 1}},
                                           nullptr, nullptr, &links);
        out.write(i * 6u, pack(all.radiance, cast<float>(all.valid)));
        out.write(i * 6u + 1u, pack(linked.radiance, cast<float>(linked.valid)));
        out.write(i * 6u + 2u, make_float4(all.pdf.value.load(), linked.pdf.value.load(),
                                         cast<float>(invalid), cast<float>(selection)));
        out.write(i * 6u + 3u, pack(emitted, Float{0.f}));
        out.write(i * 6u + 4u, pack(volume.radiance, cast<float>(volume.valid)));
        out.write(i * 6u + 5u, pack(linked.wi - all.wi, Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(queries.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < queries.size(); ++i) {
        const auto source = i / 5, mask = queries[i][1];
        const bool allowed = source == 2 || (source == 0 ? (mask & 1u) : (mask & 2u));
        const bool area_allowed = (mask & 1u) != 0;
        near(values[i * 6][3], 1., "unlinked reference source is geometrically valid");
        near(values[i * 6 + 1][3], allowed, "receiver membership controls sampled light support");
        near(values[i * 6 + 2][0], values[i * 6 + 2][1], "link filtering retains proposal probability");
        near(values[i * 6 + 2][2], 0., "light-link sampling diagnostic");
        near(values[i * 6 + 4][3], source == 2, "surface groups do not illuminate a volume receiver");
        for (unsigned c = 0; c < 3; ++c) {
            near(values[i * 6 + 1][c], allowed ? values[i * 6][c] : 0., "sampled linked radiance");
            near(values[i * 6 + 3][c], area_allowed ? double(c + 2) : 0., "path-hit and direct link agreement");
            near(values[i * 6 + 4][c], source == 2 ? values[i * 6][c] : 0., "volume linked radiance");
            near(values[i * 6 + 5][c], 0., "light links retain the sampled direction");
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        const bool native = device.capabilities().ray_tracing;
        check(backend == "interpreter" || native, "native area visibility tests require hardware ray queries");
        receiver_reference_contracts(device);
        receiver_link_contract(device);
        host_tables(device);
        analytic_lights(device);
        deferred_finite_endpoints(device);
        frozen_source_reference(device);
        sampled_values(device, native);
        source_selection(device);
        weighted_sources(device);
        invalid_environment_identity(device);
        invalid_sampler_modes(device);
        reordered_light_dispatch(device);
        if (native) shadow_segments(device);
        std::cout << checks << " area-light sampling and visibility checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
