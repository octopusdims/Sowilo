#include "scene/build_materials.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "surface/mapping.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "bsdf_test_support.hpp"

namespace {
void mapping_values(Device &device) {
    sowilo::HostScene host;
    const std::array<sowilo::Vec3, 4> normals{{{.5f, .5f, 1.f}, {.8f, .5f, .9f}, {.5f, .8f, .9f}, {.5f, .5f, .5f}}};
    for (const auto n : normals) {
        const auto index = static_cast<unsigned>(host.textures.size());
        host.textures.push_back({.name = "normal", .value = n});
        host.materials.push_back({.name = "normal", .normal_texture = sowilo::ColorTextureRef{index}});
    }
    sowilo::ImageTexture image;
    image.name = "ramp";
    image.image = {2, 2, {{.1f, .1f, .1f}, {.3f, .3f, .3f}, {.5f, .5f, .5f}, {.7f, .7f, .7f}}};
    host.images.push_back(image);
    host.textures.push_back({.name = "height",
                             .value_type = sowilo::TextureValue::Float,
                             .operation = sowilo::TextureOperation::Image,
                             .first = 0});
    host.materials.push_back({.name = "bump", .bump_texture = sowilo::FloatTextureRef{4}});
    host.textures.push_back({.name = "constant-height", .value_type = sowilo::TextureValue::Float, .value = {3, 3, 3}});
    host.materials.push_back({.name = "constant-bump", .bump_texture = sowilo::FloatTextureRef{5}});
    auto materials = sowilo::upload_scene_materials(device, host);

    struct Geometry {
        V a, b, c, n0, n1, n2;
        bool degenerate_uv;
    };
    const std::vector<Geometry> geometry{
        {{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, false},
        {{0, 0, 0}, {-2, 0, 0}, {0, 3, 0}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, false},     // Mirrored transform.
        {{1, 2, 3}, {3, 2, 3}, {1.4, 2, 6}, {0, -1, 0}, {0, -1, 0}, {0, -1, 0}, false}, // Rotation and shear.
        {{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {0, 0, 1}, {.4, 0, .9}, {0, .2, .95}, false}, // Normal curvature.
        {{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, true}};
    sowilo::HostScene geometry_source;
    geometry_source.materials.emplace_back();
    auto vec = [](V v) { return sowilo::Vec3{float(v.x), float(v.y), float(v.z)}; };
    for (const auto &g : geometry) {
        sowilo::Mesh mesh;
        mesh.preserve_normal_magnitude = true;
        mesh.vertices = {{vec(g.a), vec(g.n0), {0, 0}, true, true},
                         {vec(g.b), vec(g.n1), g.degenerate_uv ? sowilo::Vec2{} : sowilo::Vec2{1, 0}, true, true},
                         {vec(g.c), vec(g.n2), g.degenerate_uv ? sowilo::Vec2{} : sowilo::Vec2{0, 1}, true, true}};
        mesh.triangles = {{0, 1, 2}};
        geometry_source.instances.push_back({.mesh_index = static_cast<unsigned>(geometry_source.meshes.size())});
        geometry_source.meshes.push_back(std::move(mesh));
    }
    const auto scene = sowilo::upload_geometry(device, geometry_source);
    const auto material_count = static_cast<unsigned>(host.materials.size());
    const auto count = static_cast<unsigned>(geometry.size()) * material_count;
    auto output = device.create_buffer<float4>(count * 4);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        sowilo::dsl::Hit hit{Bool{true}, Float{1.f}, i / material_count, UInt{0u}, Float2{float2{.375f, .375f}}};
        Var<sowilo::Surface> surface{
            sowilo::dsl::triangle_surface(scene, hit, Float3{float3{0, 0, 1}}, Float{0.f}, true)};
        const auto before = surface.ng.load();
        sowilo::dsl::map_surface(materials, i % material_count, surface);
        out.write(i * 4u, sowilo::dsl::pack(surface.ns.load(), sowilo::dsl::dot3(before, surface.ng.load())));
        out.write(i * 4u + 1u, sowilo::dsl::pack(surface.dpdu.load(), Float{0.f}));
        out.write(i * 4u + 2u, sowilo::dsl::pack(surface.dpdv.load(), Float{0.f}));
        out.write(i * 4u + 3u, sowilo::dsl::pack(surface.raw_ns.load(), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned g = 0; g < geometry.size(); ++g) {
        const auto &v = geometry[g];
        const auto ng = norm(cross(v.b - v.a, v.c - v.a));
        const auto raw = norm(v.n0 * .25 + v.n1 * .375 + v.n2 * .375);
        const auto ns = dot(raw, ng) < 0 ? raw * -1 : raw;
        V dpdu = v.b - v.a;
        if (v.degenerate_uv) dpdu = Frame{ng, ng}.t;
        V dpdv = cross(ns, dpdu);
        dpdu = cross(dpdv, ns);
        const auto t = norm(dpdu), bt = norm(dpdv);
        for (unsigned m = 0; m < material_count; ++m) {
            const auto index = 4 * (g * material_count + m);
            V expected = ns;
            if (m == 1) expected = norm(t * .6 + ns * .8);
            if (m == 2) expected = norm(bt * .6 + ns * .8);
            if (m >= 4) {
                // The 2x2 ramp is affine within this texel cell: dh/du=.4,
                // dh/dv=-.8. UV fallback samples the periodic seam at (0,0).
                double hu = m == 4 ? .4 : 0, hv = m == 4 ? -.8 : 0;
                const auto h = m == 4 ? .45 : 3.;
                if (v.degenerate_uv && m == 4) {
                    hu = -.4;
                    hv = .8;
                }
                V dnu{}, dnv{};
                if (!v.degenerate_uv) {
                    const auto sign = dot(raw, ng) < 0 ? -1. : 1.;
                    dnu = (v.n1 - v.n0) * sign;
                    dnv = (v.n2 - v.n0) * sign;
                }
                expected = norm(cross(dpdu + ns * hu + dnu * h, dpdv + ns * hv + dnv * h));
            }
            if (dot(expected, ng) < 0) expected = expected * -1;
            for (unsigned axis = 0; axis < 3; ++axis) {
                // Forward texture differences divide FP32 interpolation error
                // by the .0005 UV step, so use an absolute angular tolerance.
                near(result[index][axis], expected[axis], "mapping " + std::to_string(g) + "/" + std::to_string(m),
                     .001, 1e-4);
                near(result[index + 1][axis], dpdu[axis], "source tangent");
                near(result[index + 2][axis], dpdv[axis], "right-handed bitangent");
                near(result[index + 3][axis], raw[axis], "unperturbed source normal remains available");
            }
            near(result[index][3], 1., "mapping preserves the geometric normal");
        }
    }
    // A separate UV ramp makes the source-space reference independent of
    // the right-handed shading frame used by legacy world-space bump.
    sowilo::HostScene affine;
    affine.images = host.images;
    affine.textures.push_back(host.textures[4]);
    affine.materials.push_back({.name = "object", .bump_texture = sowilo::FloatTextureRef{0},
                                .bump_object_space = true});
    for (unsigned i = 0; i < 2; ++i) {
        sowilo::Mesh mesh;
        mesh.preserve_normal_magnitude = true;
        mesh.vertices = {{{0, 0, 0}, {0, 0, 1}, {0, 0}, true, true},
                         {{1, 0, 0}, {i * .2f, 0, 1}, {1, 0}, true, true},
                         {{0, 1, 0}, {0, i * .4f, 1}, {0, 1}, true, true}};
        mesh.triangles = {{0, 1, 2}};
        affine.meshes.push_back(std::move(mesh));
        sowilo::Instance instance{.mesh_index = i};
        auto &m = instance.object_to_world;
        m(0, 0) = 2.f;
        m(0, 1) = .3f;
        m(0, 2) = .5f;
        m(1, 1) = 3.f;
        m(1, 2) = -.25f;
        m(2, 2) = .75f;
        affine.instances.push_back(instance);
    }
    const auto geometry_buffer = sowilo::upload_geometry(device, affine);
    const auto objects = sowilo::upload_scene_materials(device, affine);
    auto mapped = device.create_buffer<float3>(2);
    Kernel1D bump = [&](BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        sowilo::dsl::Hit hit{Bool{true}, Float{1.f}, i, UInt{0u}, Float2{float2{.375f, .375f}}};
        Var<sowilo::Surface> surface{
            sowilo::dsl::triangle_surface(geometry_buffer, hit, Float3{float3{0, 0, 1}}, Float{0.f}, true)};
        sowilo::dsl::map_surface(objects, UInt{0u}, surface);
        out.write(i, surface.ns.load());
    };
    auto map_pipeline = require(device.compile(bump));
    CommandEncoder map_commands;
    require(map_commands.dispatch(map_pipeline(mapped), 2u, 1u));
    require(require(device.submit(std::move(map_commands))).wait());
    const auto actual = require(mapped.download());
    for (unsigned i = 0; i < 2; ++i) {
        auto displaced = [i](double u, double v) {
            const auto q = V{u, v, 0} + norm({i * .2 * u, i * .4 * v, 1}) * (.45 + .4 * (u - .375) - .8 * (v - .375));
            return V{2 * q.x + .3 * q.y + .5 * q.z, 3 * q.y - .25 * q.z, .75 * q.z};
        };
        const double h = 1e-5, t = .375;
        const auto reference = norm(cross(displaced(t + h, t) - displaced(t - h, t),
                                          displaced(t, t + h) - displaced(t, t - h)));
        for (unsigned c = 0; c < 3; ++c)
            near(actual[i][c], reference[c], "object-space bump from UV ramp", .001, .0002);
    }

    host.materials[0].bump_texture = sowilo::FloatTextureRef{4};
    bool rejected = false;
    try {
        (void)sowilo::upload_scene_materials(device, host);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "host rejects ambiguous normal and bump roots");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        mapping_values(device);
        std::cout << checks << " surface mapping checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
