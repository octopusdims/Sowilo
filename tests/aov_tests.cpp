#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "renderer/aov.hpp"
#include "geometry/ray_offset.hpp"
#include "camera/perspective.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "film/film.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>

#ifndef SOWILO_SOURCE_DIR
#error SOWILO_SOURCE_DIR must identify the Sowilo source directory
#endif

namespace {
using namespace sowilo;
std::size_t checks = 0;
void check(bool value, const std::string &message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double tolerance = 3e-5) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * (1. + std::abs(expected)),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}
// The CPU reference uses double arithmetic directly from HostScene, without
// downloading shading buffers or calling the DSL camera/interaction helpers.
struct D {
    double x{}, y{}, z{};
};
D d(Vec3 a) { return {a[0], a[1], a[2]}; }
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
D normal(const Mat4 &m, Vec3 n, bool preserve_magnitude = false) {
    const D a{m(0, 0), m(1, 0), m(2, 0)}, b{m(0, 1), m(1, 1), m(2, 1)}, c{m(0, 2), m(1, 2), m(2, 2)};
    const auto transformed =
        (cross(b, c) * n[0] + cross(c, a) * n[1] + cross(a, b) * n[2]) * (1. / dot(a, cross(b, c)));
    return preserve_magnitude ? transformed : norm(transformed);
}
void near(Vec3 actual, D expected, const std::string &message) {
    near(actual[0], expected.x, message + " x");
    near(actual[1], expected.y, message + " y");
    near(actual[2], expected.z, message + " z");
}
struct Triangle {
    std::array<D, 3> p, n;
    std::array<Vec2, 3> uv;
    D ng;
    std::uint32_t instance{}, primitive{};
};
std::vector<Triangle> triangles(const HostScene &scene) {
    std::vector<Triangle> result;
    for (std::uint32_t i = 0; i < scene.instances.size(); ++i) {
        const auto &instance = scene.instances[i];
        const auto &mesh = scene.meshes[instance.mesh_index];
        for (std::uint32_t j = 0; j < mesh.triangles.size(); ++j) {
            Triangle t;
            t.instance = i;
            t.primitive = j;
            for (unsigned k = 0; k < 3; ++k)
                t.p[k] = point(instance.object_to_world, mesh.vertices[mesh.triangles[j][k]].position);
            const auto area = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            if (dot(area, area) == 0.) continue;
            t.ng = norm(area);
            for (unsigned k = 0; k < 3; ++k) {
                const auto &v = mesh.vertices[mesh.triangles[j][k]];
                t.n[k] =
                    v.has_normal ? normal(instance.object_to_world, v.normal, mesh.preserve_normal_magnitude) : t.ng;
                t.uv[k] = v.has_uv ? v.uv : Vec2{};
            }
            result.push_back(t);
        }
    }
    return result;
}
struct CpuRay {
    D origin, direction;
};
CpuRay camera_ray(const Camera &camera, unsigned x, unsigned y, unsigned width, unsigned height) {
    const auto forward = norm(d(camera.target) - d(camera.position));
    const auto right = norm(cross(d(camera.up), forward)), up = cross(forward, right);
    const double tangent = std::tan(camera.fov_degrees * std::numbers::pi / 360.);
    const double px = (2. * (x + .5) / width - 1.) * double(width) / height * tangent;
    const double py = (1. - 2. * (y + .5) / height) * tangent;
    return {d(camera.position), norm(forward + right * px + up * py)};
}
struct CpuHit {
    const Triangle *triangle{};
    double t = std::numeric_limits<double>::max(), u{}, v{};
};
CpuHit intersect(const Triangle &triangle, CpuRay ray, double edge_tolerance = 0.) {
    const auto e1 = triangle.p[1] - triangle.p[0], e2 = triangle.p[2] - triangle.p[0];
    const auto p = cross(ray.direction, e2);
    const double determinant = dot(e1, p);
    if (std::abs(determinant) < 1e-14) return {};
    const auto s = ray.origin - triangle.p[0];
    const double u = dot(s, p) / determinant;
    const auto q = cross(s, e1);
    const double v = dot(ray.direction, q) / determinant;
    const double t = dot(e2, q) / determinant;
    if (u < -edge_tolerance || v < -edge_tolerance || u + v > 1. + edge_tolerance || t < 0.) return {};
    return {&triangle, t, u, v};
}
CpuHit closest(const std::vector<Triangle> &mesh, CpuRay ray) {
    CpuHit hit;
    for (const auto &triangle : mesh) {
        const auto candidate = intersect(triangle, ray);
        if (candidate.triangle && candidate.t < hit.t) hit = candidate;
    }
    return hit;
}
void compare(const HostScene &scene, const AovImage &image, const std::string &label) {
    const auto mesh = triangles(scene);
    std::size_t hits = 0;
    for (unsigned y = 0; y < image.height; ++y)
        for (unsigned x = 0; x < image.width; ++x) {
            const auto ray = camera_ray(scene.camera, x, y, image.width, image.height);
            auto expected = closest(mesh, ray);
            const auto &actual = image.pixels[y * image.width + x];
            const auto where = label + " pixel " + std::to_string(x) + "," + std::to_string(y);
            check(actual.hit == bool(expected.triangle), where + " hit/miss");
            if (!expected.triangle) {
                check(actual.instance_index == ~0u && actual.primitive_index == ~0u &&
                          actual.t == std::numeric_limits<float>::max(),
                      where + " miss fields");
                near(actual.position, {}, where + " miss position");
                near(actual.geometric_normal, {}, where + " miss normal");
                near(actual.uv[0], 0., where + " miss u");
                near(actual.uv[1], 0., where + " miss v");
                continue;
            }
            ++hits;
            if (actual.instance_index != expected.triangle->instance ||
                actual.primitive_index != expected.triangle->primitive) {
                // Cornell's wall/ceiling intersection lies exactly on some pixel
                // centers. Validate the device-selected primitive independently and
                // require it to tie the closest distance, without assuming tie order.
                const auto selected = std::find_if(mesh.begin(), mesh.end(), [&](const auto &t) {
                    return t.instance == actual.instance_index && t.primitive == actual.primitive_index;
                });
                check(selected != mesh.end(), where + " unknown instance/primitive");
                const auto alternative = intersect(*selected, ray, 2e-5);
                check(alternative.triangle != nullptr, where + " selected primitive must intersect CPU ray");
                near(alternative.t, expected.t, where + " selected primitive must be closest");
                expected = alternative;
            }
            const auto &t = *expected.triangle;
            const double b0 = 1. - expected.u - expected.v;
            near(actual.t, expected.t, where + " distance");
            near(actual.position, ray.origin + ray.direction * expected.t, where + " world position");
            near(actual.geometric_normal, t.ng, where + " geometric normal");
            auto ns = t.n[0] * b0 + t.n[1] * expected.u + t.n[2] * expected.v;
            ns = dot(ns, ns) > 0. ? norm(ns) : t.ng;
            if (dot(ns, t.ng) < 0.) ns = ns * -1.;
            near(actual.shading_normal, ns, where + " shading normal");
            near(actual.uv[0], t.uv[0][0] * b0 + t.uv[1][0] * expected.u + t.uv[2][0] * expected.v, where + " u");
            near(actual.uv[1], t.uv[0][1] * b0 + t.uv[1][1] * expected.u + t.uv[2][1] * expected.v, where + " v");
        }
    check(hits > image.pixels.size() / 20, label + " meaningful hit coverage");
    std::cout << label << ": " << hits << "/" << image.pixels.size() << " primary hits matched CPU\n";
}
HostScene transformed_scene() {
    HostScene scene;
    scene.camera = {{0, 0, 6}, {0, 0, 0}, {0, 1, 0}, 50};
    scene.materials.emplace_back();
    Mesh mesh;
    mesh.name = "smooth UV triangle";
    mesh.vertices = {{{-.7f, -.6f, 0}, {-.15f, .1f, 1}, {0, 0}, true, true},
                     {{.7f, -.6f, 0}, {.25f, .05f, 1}, {1, 0}, true, true},
                     {{0, .7f, 0}, {0, -.2f, 1}, {.5f, 1}, true, true}};
    mesh.triangles = {{0, 1, 2}};
    scene.meshes.push_back(mesh);
    for (unsigned i = 0; i < 4; ++i) {
        Instance instance;
        instance.name = "transform " + std::to_string(i);
        instance.object_to_world(0, 3) = i % 2 == 0 ? -1.f : 1.f;
        instance.object_to_world(1, 3) = i < 2 ? 1.f : -1.f;
        if (i == 1) {
            instance.object_to_world(0, 0) = 0;
            instance.object_to_world(0, 1) = -1;
            instance.object_to_world(1, 0) = 1;
            instance.object_to_world(1, 1) = 0;
        }
        if (i == 2) {
            instance.object_to_world(0, 0) = 1.3f;
            instance.object_to_world(1, 1) = .7f;
        }
        if (i == 3) {
            instance.object_to_world(0, 0) = -1.f;
            instance.object_to_world(0, 2) = .3f;
        }
        // Leave the cached inverse stale to exercise upload_scene's recomputation.
        scene.instances.push_back(instance);
    }
    return scene;
}
void offsets(const runes::Device &device, const GeometryResources &scene, const HostScene &host) {
    using namespace runes;
    using namespace sowilo::dsl;
    const auto mesh = triangles(host);
    std::vector<float4> inputs;
    std::vector<D> expected_positions, expected_normals;
    for (const auto &t : mesh)
        for (const double side : {-1., 1.})
            for (const double tangent : {0., 1000.}) {
                const auto p = t.p[0] * .3 + t.p[1] * .3 + t.p[2] * .4;
                const auto outgoing = norm(t.ng * side + norm(t.p[1] - t.p[0]) * tangent);
                const auto origin = p + t.ng * 2.;
                inputs.insert(inputs.end(), {float4{float(origin.x), float(origin.y), float(origin.z), 0},
                                             float4{float(-t.ng.x), float(-t.ng.y), float(-t.ng.z), 10},
                                             float4{float(outgoing.x), float(outgoing.y), float(outgoing.z), 0}});
                expected_positions.push_back(p);
                expected_normals.push_back(t.ng * side);
            }
    const auto in = check_runes(device.create_buffer<float4>(std::span{inputs}));
    auto out = device.create_buffer<float4>(expected_positions.size());
    Kernel1D kernel = [scene](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto origin = in.read(i * 3u), direction = in.read(i * 3u + 1u);
        const auto outgoing = in.read(i * 3u + 2u).xyz();
        const Ray ray{origin.xyz(), direction.xyz(), Float{0.f}, Float{10.f}};
        const auto hit = scene.accel->trace_closest(ray);
        Var<runes::float3> moved = float3{};
        Var<float> status = -1.f;
        if_(hit.hit, [&] {
            const auto s = surface_interaction(scene, hit, ray, Float{0.f});
            moved.store(offset_ray_origin(s.position, s.ng, outgoing, s.position_error));
            status.store(cast<float>(scene.accel->occluded(Ray{moved.load(), outgoing, Float{0.f}, Float{.01f}})));
        });
        out.write(i, pack(moved.load(), status.load()));
    };
    const auto shader = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(shader(in, out), static_cast<std::uint32_t>(expected_positions.size())));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto actual = check_runes(out.download());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i][3] == 0.f, "offset self-intersection for normal/grazing direction " + std::to_string(i));
        const D moved{actual[i][0], actual[i][1], actual[i][2]};
        check(dot(moved - expected_positions[i], expected_normals[i]) > 0.,
              "offset must lie strictly outside oriented surface");
    }
}
void weighted_normals(const runes::Device &device) {
    auto host = transformed_scene();
    auto &mesh = host.meshes[0];
    mesh.preserve_normal_magnitude = true;
    mesh.vertices[0].normal = mesh.vertices[0].normal * .2f;
    mesh.vertices[1].normal = mesh.vertices[1].normal * 7.f;
    mesh.vertices[2].normal = {};
    // The CPU reference independently inverse-transforms unnormalized vectors,
    // interpolates them and normalizes once. This distinguishes weighting from
    // merely allowing zero normals, including mirrored/nonuniform instances.
    const auto baseline = render_aovs(device, upload_scene(device, host), host.camera, 79, 61);
    compare(host, baseline, "weighted source normals");
    const auto weighted_vertices = mesh.vertices;
    for (float factor : {1e-16f, 1e18f}) {
        mesh.vertices = weighted_vertices;
        for (auto &vertex : mesh.vertices) vertex.normal = vertex.normal * factor;
        const auto scaled = render_aovs(device, upload_scene(device, host), host.camera, 79, 61);
        compare(host, scaled, factor < 1.f ? "tiny weighted normals" : "large weighted normals");
        for (std::size_t i = 0; i < scaled.pixels.size(); ++i)
            near(scaled.pixels[i].shading_normal, d(baseline.pixels[i].shading_normal),
                 "weighted normals are invariant under common scaling");
    }
    for (auto &vertex : mesh.vertices) vertex.normal = {};
    compare(host, render_aovs(device, upload_scene(device, host), host.camera, 79, 61), "zero source normal fallback");
    mesh.preserve_normal_magnitude = false;
    bool rejected = false;
    try {
        (void)upload_scene(device, host);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "legacy normal mode continues to reject zero authored normals");
    mesh.preserve_normal_magnitude = true;
    mesh.vertices[0].normal[0] = std::numeric_limits<float>::quiet_NaN();
    rejected = false;
    try {
        (void)upload_scene(device, host);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "weighted normal mode still rejects non-finite authored normals");
}
void save(const AovImage &image, const std::filesystem::path &directory, const std::string &name) {
    std::filesystem::create_directories(directory);
    std::vector<Vec3> normals, uv;
    normals.reserve(image.pixels.size());
    uv.reserve(image.pixels.size());
    for (const auto &pixel : image.pixels) {
        normals.push_back(pixel.hit ? pixel.shading_normal * .5f + Vec3{.5f, .5f, .5f} : Vec3{});
        uv.push_back(pixel.hit ? Vec3{pixel.uv[0] - std::floor(pixel.uv[0]), pixel.uv[1] - std::floor(pixel.uv[1]), 0}
                               : Vec3{});
    }
    write_png(directory / (name + "-normal.png"), Film{image.width, image.height, std::move(normals), 1u});
    write_png(directory / (name + "-uv.png"), Film{image.width, image.height, std::move(uv), 1u});
}
void invalid_inputs(const runes::Device &device, const GeometryResources &scene, Camera camera) {
    const Camera canonical{{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 60.f};
    const auto canonical_data = perspective_data(canonical);
    near(canonical_data[2][0], -1., "camera right is negative world X when looking down -Z");
    near(canonical_data[3][1], 1., "camera up remains positive world Y");
    check(camera_ray(canonical, 0, 1, 3, 3).direction.x > 0. && camera_ray(canonical, 2, 1, 3, 3).direction.x < 0. &&
              camera_ray(canonical, 1, 0, 3, 3).direction.y > 0.,
          "camera left/right/top orientation");
    auto rejects = [&](auto &&operation, const char *message) {
        try {
            operation();
        } catch (const std::invalid_argument &) {
            ++checks;
            return;
        }
        throw std::runtime_error(message);
    };
    rejects([&] { (void)render_aovs(device, scene, camera, 0u, 10u); }, "zero AOV width accepted");
    rejects([&] { (void)render_aovs(device, scene, camera, 10u, 0u); }, "zero AOV height accepted");
    rejects([&] { (void)render_aovs(device, scene, camera, ~0u, 2u); }, "overflowing AOV dimensions accepted");
    for (const float fov :
         {0.f, 180.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        camera.fov_degrees = fov;
        rejects([&] { (void)perspective_data(camera); }, "invalid perspective field of view accepted");
    }
    camera.fov_degrees = 50.f;
    camera.target = camera.position;
    rejects([&] { (void)perspective_data(camera); }, "zero camera direction accepted");
    camera.target = camera.position + camera.up;
    rejects([&] { (void)perspective_data(camera); }, "parallel camera up/direction accepted");
}
} // namespace

int main(int argc, char **argv) {
    try {
        std::string_view backend = "vulkan";
        int output_argument = 1;
        if (argc > 1 && (std::string_view{argv[1]} == "vulkan" || std::string_view{argv[1]} == "metal" ||
                         std::string_view{argv[1]} == "cpu")) {
            backend = argv[1];
            output_argument = 2;
        }
        const auto device = sowilo::test::device(backend);
        check(device.capabilities().ray_tracing, "AOV tests require hardware ray queries");
        const std::filesystem::path source{SOWILO_SOURCE_DIR};
        const auto cornell = load_scene(source / "scenes/cornell_box/scene.json");
        const auto cornell_gpu = upload_scene(device, cornell);
        // Mixed parity avoids camera rays exactly coincident with the outer
        // Cornell box silhouette, where float and double rounding can disagree.
        const auto cornell_image = render_aovs(device, cornell_gpu, cornell.camera, 97, 64);
        compare(cornell, cornell_image, "Cornell");
        invalid_inputs(device, cornell_gpu, cornell.camera);
        auto occlusion = transformed_scene();
        occlusion.instances = {Instance{}, Instance{}};
        occlusion.instances[0].object_to_world(2, 3) = 1.f;
        occlusion.instances[0].camera_visible = false;
        const auto behind = render_aovs(device, upload_scene(device, occlusion), occlusion.camera, 1, 1);
        check(behind.pixels[0].hit && behind.pixels[0].instance_index == 1u,
              "camera AOV continues to the visible instance behind a hidden foreground");
        occlusion.instances[1].camera_visible = false;
        const auto empty = render_aovs(device, upload_scene(device, occlusion), occlusion.camera, 1, 1);
        check(!empty.pixels[0].hit && empty.pixels[0].instance_index == ~0u, "hidden instances leave an AOV miss");
        const auto synthetic = transformed_scene();
        const auto synthetic_gpu = upload_scene(device, synthetic);
        const auto synthetic_image = render_aovs(device, synthetic_gpu, synthetic.camera, 79, 61);
        compare(synthetic, synthetic_image, "transformed instances");
        auto rebound = transformed_scene();
        rebound.camera.fov_degrees = 46.f;
        rebound.camera.shutter_open = .5f;
        rebound.camera.shutter_close = 1.5f;
        rebound.camera.velocity = {.2f, 0.f, 0.f};
        const auto resized = render_aovs(device, synthetic_gpu, rebound.camera, 67, 54);
        // The CPU reference uses a static camera. Translate both points to the shutter midpoint.
        rebound.camera.position = rebound.camera.position + rebound.camera.velocity;
        rebound.camera.target = rebound.camera.target + rebound.camera.velocity;
        compare(rebound, resized, "rebound camera and extent");
        offsets(device, synthetic_gpu, synthetic);
        weighted_normals(device);
        if (argc > output_argument) {
            const std::filesystem::path output{argv[output_argument]};
            save(render_aovs(device, cornell_gpu, cornell.camera, 384, 384), output, "cornell");
            save(synthetic_image, output, "transforms");
            const auto shaderball = load_scene(source / "scenes/shaderball/scene.json");
            const auto ball = render_aovs(device, upload_scene(device, shaderball), shaderball.camera, 384, 384);
            save(ball, output, "shaderball");
            std::cout << "AOV previews: " << output.string() << '\n';
        }
        std::cout << checks << " AOV checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
