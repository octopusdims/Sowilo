#include "surface/mapping_differential.hpp"
#include "integrator/manifold_differential.hpp"
#include "surface/roughness_differential.hpp"
#include "integrator/cone_differential.hpp"
#include "integrator/manifold_blocks.hpp"
#include "bsdf_test_support.hpp"
#include "sms_mapped_differential.hpp"

namespace {
void differentials(Device &device, bool geometric = false, bool degenerate = false, bool flipped = false) {
    using namespace sowilo;
    HostScene host;
    ImageTexture image;
    image.name = "differential pattern";
    image.uv_scale = {.7f, -1.3f};
    image.uv_offset = {.13f, .21f};
    image.image.width = image.image.height = 8u;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 8; ++x) {
            image.image.pixels.push_back({.3f + .03f * x + .01f * y, .4f + .01f * x + .025f * y, .8f + .002f * x * y});
            image.alpha.push_back(.2f + .04f * x + .02f * y);
        }
    host.images.push_back(image);
    host.checkers.push_back({.even = {.4f, .5f, .8f}, .odd = {.7f, .3f, .9f}, .uv_scale = {7.f, -5.f}});
    auto add = [&](TextureNode node) {
        const auto index = unsigned(host.textures.size());
        host.textures.push_back(std::move(node));
        return index;
    };
    auto normal = [&](unsigned root) {
        host.materials.push_back({.name = "normal differential", .normal_texture = ColorTextureRef{root}});
    };
    auto bump = [&](unsigned root) {
        host.materials.push_back({.name = "bump differential", .bump_texture = FloatTextureRef{root}});
    };
    normal(add({.name = "constant normal", .value = {.6f, .4f, .9f}}));
    normal(add({.name = "image normal", .operation = TextureOperation::Image, .first = 0u}));
    normal(add({.name = "checker normal", .operation = TextureOperation::Checker, .first = 0u}));
    for (unsigned channel = 0; channel < 6; ++channel)
        bump(add({.name = "image bump",
                  .value_type = TextureValue::Float,
                  .operation = TextureOperation::Image,
                  .first = 0u,
                  .channel = channel}));
    const auto scalar = add({.name = "scalar image",
                             .value_type = TextureValue::Float,
                             .operation = TextureOperation::Image,
                             .first = 0u,
                             .channel = 3u});
    const auto square = add({.name = "square",
                             .value_type = TextureValue::Float,
                             .operation = TextureOperation::Scale,
                             .first = scalar,
                             .second = scalar});
    bump(
        add({.name = "sqrt", .value_type = TextureValue::Float, .operation = TextureOperation::Sqrt, .first = square}));
    host.checkers.push_back({.even = {.2f, .2f, .2f}, .odd = {.8f, .8f, .8f}, .uv_scale = {7.f, -5.f}});
    bump(add({.name = "checker bump",
              .value_type = TextureValue::Float,
              .operation = TextureOperation::Checker,
              .first = 1u}));
    const auto tiny = add({.name = "tiny alpha", .value_type = TextureValue::Float, .value = {.0002f, .0002f, .0002f}});
    const auto zero = add({.name = "zero alpha", .value_type = TextureValue::Float, .value = {0, 0, 0}});
    for (unsigned i = 0; i < host.materials.size(); ++i) {
        auto &m = host.materials[i];
        m.kind = MaterialKind::Conductor;
        m.remap_roughness = (i & 1u) != 0u;
        m.roughness_texture = FloatTextureRef{i % 4u == 3u ? tiny : scalar};
        if (i % 4u == 1u) {
            m.u_roughness_texture = FloatTextureRef{scalar};
            m.v_roughness_texture = FloatTextureRef{square};
        }
        if (i % 4u == 2u) {
            m.u_roughness = 0.f;
            m.v_roughness = .3f;
        }
        if (i == 7u) m.roughness_texture = FloatTextureRef{zero};
    }
    const auto materials = upload_materials(device, host);
    Mesh mesh;
    mesh.preserve_normal_magnitude = true;
    mesh.vertices = {{{0, 0, 0}, {.1f, -.1f, 1.f}, {0, 0}, true, true},
                     {{2, 0, 0}, {.4f, .1f, 1.2f}, {1, 0}, true, true},
                     {{.2f, 3, 0}, {-.1f, .3f, .9f}, {0, 1}, true, true}};
    if (degenerate)
        for (auto &vertex : mesh.vertices) vertex.uv = {};
    mesh.triangles = {{0, 1, 2}};
    host.meshes.push_back(mesh);
    host.instances.push_back({.mesh_index = 0u, .material_index = 0u});
    const auto scene = upload_geometry(device, host);
    const auto n = unsigned(host.materials.size()), count = n * 3u;
    auto output = device.create_buffer<float4>(count * 4u + 2u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x, material = id % n, mode = id / n;
        Var<float> fu = 0.f, fv = 0.f, d_fu = 0.f, d_fv = 0.f;
        if_(mode > 0u, [&] {
            fu.store(.18f);
            fv.store(.11f);
            d_fu.store(.035f);
            d_fv.store(-.02f);
        });
        if_(mode == 2u, [&] {
            fu.store(.47f);
            fv.store(.39f);
        });
        auto surface = [&](F t) {
            if (geometric) {
                const Hit hit{Bool{true}, Float{1.f}, UInt{0u}, UInt{0u},
                              make_float2(.31f + .07f * t, .29f - .09f * t)};
                const auto wo = normalized(make_float3(.13f + .1f * t, -.1f - .2f * t, Float{1.f}));
                auto s = surface_interaction(scene, hit, wo, fu.load() + t * d_fu.load(), true);
                if (flipped) {
                    s.ng.store(-s.ng.load());
                    s.ns.store(-s.ns.load());
                }
                return s;
            }
            const auto ns = normalized(make_float3(.17f + .3f * t, -.08f + .1f * t, Float{1.f}));
            Surface s{Float3{float3{}},
                      Float3{float3{0, 0, 1}},
                      ns,
                      Float3{float3{0, 0, 1}},
                      make_float2(.37f + .07f * t, .43f - .09f * t),
                      fu.load() + t * d_fu.load(),
                      fv.load() + t * d_fv.load()};
            s.dpdv.store(cross3(ns, Float3{float3{1, .2f, 0}}));
            s.dpdu.store(cross3(s.dpdv.load(), ns));
            s.dndu.store(float3{.3f, .1f, 0});
            s.dndv.store(float3{-.2f, .4f, 0});
            return s;
        };
        auto s = surface(Float{0.f});
        auto input_derivative = [&] {
            if (geometric) {
                const Hit hit{Bool{true}, Float{1.f}, UInt{0u}, UInt{0u}, Float2{float2{.31f, .29f}}};
                const auto triangle = world_triangle(scene, UInt{0u}, UInt{0u});
                return manifold::surface_geometry_differential(
                    scene, hit, s, scale(triangle.e1, .07f) - scale(triangle.e2, .09f),
                    normalization_derivative(Float3{float3{.13f, -.1f, 1}}, Float3{float3{.1f, -.2f, 0}}), fu.load(),
                    d_fu.load());
            }
            const auto dn = normalization_derivative(Float3{float3{.17f, -.08f, 1}}, Float3{float3{.3f, .1f, 0}});
            const auto db = cross3(dn, Float3{float3{1, .2f, 0}});
            return SurfaceDifferential{Float2{float2{.07f, -.09f}},
                                       d_fu.load(),
                                       d_fv.load(),
                                       dn,
                                       cross3(db, s.ns.load()) + cross3(s.dpdv.load(), dn),
                                       db};
        };
        const auto d = input_derivative();
        auto packed = [](V3 value) {
            return make_float4(extract<0>(value), extract<1>(value), extract<2>(value), Float{0.f});
        };
        if_(id == 0u, [&] {
            for (unsigned i = 0; i < 2; ++i) {
                const auto magnitude = i ? 1e30f : 1e-30f;
                out.write(count * 4u + i, packed(normalization_derivative(
                                              Float3{float3{0, 0, magnitude}},
                                              Float3{float3{magnitude, 2.f * magnitude, 3.f * magnitude}})));
            }
        });
        const auto result = mapped_normal_differential(materials, material, s, d);
        map_surface(materials, material, s);
        out.write(id * 4u, packed(result.value - s.ns.load()));
        out.write(id * 4u + 1u, packed(result.derivative));
        for (unsigned pass = 0; pass < 2u; ++pass) {
            Var<float> epsilon = pass == 0u ? .008f : .004f;
            // Point bump mapping already divides interpolation by 0.0005.
            // A larger outer difference avoids amplifying FP32 cancellation
            // twice, while remaining inside these reconstruction cells.
            if_((mode == 0u) & (material >= 3u), [&] { epsilon.store(pass == 0u ? .032f : .016f); });
            auto plus = surface(epsilon.load()), minus = surface(-epsilon.load());
            map_surface(materials, material, plus);
            map_surface(materials, material, minus);
            out.write(id * 4u + 2u + pass,
                      packed(scale(plus.ns.load() - minus.ns.load(), 1.f / (2.f * epsilon.load()))));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 2; ++i) {
        near(values[count * 4u + i][0], 1., "normal derivative is scale invariant (x)");
        near(values[count * 4u + i][1], 2., "normal derivative is scale invariant (y)");
        near(values[count * 4u + i][2], 0., "normal derivative is tangential");
    }
    for (unsigned i = 0; i < count; ++i)
        for (unsigned axis = 0; axis < 3; ++axis) {
            const auto label = "mapped derivative " + std::to_string(geometric) + "/" + std::to_string(degenerate) +
                               "/" + std::to_string(flipped) + " case " + std::to_string(i) + "/" +
                               std::to_string(axis);
            near(values[4u * i][axis], 0., label + " value agrees with ordinary BSDF mapping", 0., 2e-6);
            const auto tolerance = i < n && i % n >= 3u ? .006 : .0005;
            near(values[4u * i + 1u][axis], values[4u * i + 2u][axis], label + " FD h", .02, tolerance);
            near(values[4u * i + 1u][axis], values[4u * i + 3u][axis], label + " FD h/2", .02, tolerance);
        }
    if (!geometric) {
        auto roughness_output = device.create_buffer<float4>(count * 2u);
        Kernel1D roughness_kernel = [=](BufferWrite<float4> out) {
            using namespace gpu;
            const auto id = dispatch_id().x, material = id % n, mode = id / n;
            Var<float> footprint = .18f;
            if_(mode == 0u, [&] { footprint.store(.03f); });
            if_(mode == 2u, [&] { footprint.store(.47f); });
            auto sample = [&](F t) {
                return Surface{Float3{float3{}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               make_float2(.37f + .07f * t, .43f - .09f * t),
                               footprint.load() + .035f * t,
                               Float{.11f} - .02f * t};
            };
            const auto s = sample(Float{0.f});
            const auto value = material_parameters(materials, material, s);
            const SurfaceDifferential d{Float2{float2{.07f, -.09f}}, Float{.035f}, Float{-.02f}};
            const auto derivative = roughness_differential(materials, material, s, d, value);
            out.write(id * 2u,
                      make_float4(extract<0>(derivative), extract<1>(derivative), value.alpha.load(), alpha_y(value)));
            auto finite_difference = [&](float h) {
                const auto a = material_parameters(materials, material, sample(Float{h}));
                const auto b = material_parameters(materials, material, sample(Float{-h}));
                return make_float2((a.alpha.load() - b.alpha.load()) / (2.f * h),
                                   (alpha_y(a) - alpha_y(b)) / (2.f * h));
            };
            const auto a = finite_difference(.008f), b = finite_difference(.004f);
            out.write(id * 2u + 1u, make_float4(extract<0>(a), extract<1>(a), extract<0>(b), extract<1>(b)));
        };
        const auto p = require(device.compile(roughness_kernel));
        CommandEncoder commands;
        require(commands.dispatch(p(roughness_output), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto result = require(roughness_output.download());
        for (unsigned i = 0; i < count; ++i)
            for (unsigned axis = 0; axis < 2; ++axis) {
                near(result[2u * i][axis], result[2u * i + 1u][axis], "roughness derivative h " + std::to_string(i),
                     .01, .0002);
                near(result[2u * i][axis], result[2u * i + 1u][axis + 2u],
                     "roughness derivative h/2 " + std::to_string(i), .01, .0002);
            }
    }
}
void cone_differentials(Device &device) {
    auto output = device.create_buffer<float4>(24u);
    Kernel1D kernel = [](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        Var<float3> n0 = float3{.1f, .03f, 1}, dn0 = float3{.05f, -.08f, 0};
        Var<float3> wo0 = float3{.5f, .2f, 1}, dwo0 = float3{.1f, -.03f, 0};
        Var<float3> wi0 = float3{.8f, .2f, -1}, dwi0 = float3{-.07f, .06f, 0};
        Var<float> eta = 1.5f, broadening = .4f;
        if_(id == 1u, [&] { wi0.store(float3{.1f, .03f, -1}); });
        if_(id == 3u, [&] { eta.store(1.f / 1.5f); });
        if_(id == 4u, [&] { eta.store(1.f); });
        if_(id == 6u, [&] { broadening.store(1.9f); });
        if_(id == 7u, [&] {
            n0.store(float3{0, 0, 1});
            dn0.store(float3{});
            wo0.store(float3{1, 0, 0});
            dwo0.store(float3{});
        });
        const auto delta = (id < 5u) | (id == 7u), transmitted = id != 0u;
        auto surface_at = [&](F t) {
            return Surface{Float3{float3{}},
                           Float3{float3{0, 0, 1}},
                           normalized(n0.load() + scale(dn0.load(), t)),
                           normalized(wo0.load() + scale(dwo0.load(), t)),
                           Float2{float2{}},
                           Float{0.f},
                           Float{0.f}};
        };
        auto wi_at = [&](F t) { return normalized(wi0.load() + scale(dwi0.load(), t)); };
        auto ordinary = [&](F t) {
            const auto s = surface_at(t);
            Var<float> width = .2f + .03f * t, spread = .3f + .02f * t;
            advance_ray_cone(width, spread, s, wi_at(t), eta.load(), delta, transmitted, broadening.load() + .07f * t);
            return make_float2(width.load(), spread.load());
        };
        const auto s = surface_at(Float{0.f});
        const auto result = scatter_cone_differential(
            s, normalization_derivative(n0.load(), dn0.load()), normalization_derivative(wo0.load(), dwo0.load()),
            wi_at(Float{0.f}), normalization_derivative(wi0.load(), dwi0.load()), eta.load(), delta, transmitted,
            broadening.load(), Float{.07f}, Float{.2f}, Float{.3f}, Float{.03f}, Float{.02f});
        const auto value = ordinary(Float{0.f});
        out.write(id * 3u, make_float4(extract<0>(result) - extract<0>(value), extract<1>(result) - extract<1>(value),
                                       extract<2>(result), extract<3>(result)));
        for (unsigned pass = 0; pass < 2; ++pass) {
            const auto h = pass ? .004f : .008f;
            const auto a = ordinary(Float{h}), b = ordinary(Float{-h});
            out.write(id * 3u + 1u + pass,
                      make_float4((extract<0>(a) - extract<0>(b)) / (2.f * h),
                                  (extract<1>(a) - extract<1>(b)) / (2.f * h), Float{0.f}, Float{0.f}));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned axis = 0; axis < 2; ++axis) {
            near(result[i * 3u][axis], 0., "cone value matches PT", 0., 0.);
            for (unsigned pass = 0; pass < 2; ++pass)
                near(result[i * 3u][axis + 2u], result[i * 3u + 1u + pass][axis],
                     "cone derivative " + std::to_string(i), .003, .0005);
        }
}
void block_matrices(Device &device) {
    const std::array<float4, 4> source{{{0, 2, 0, 1}, {1, 1, 0, 0}, {0, 0, 3, -1}, {2, 0, 1, 4}}};
    std::vector<float4> input;
    for (const auto magnitude : {1e-30f, 1.f, 1e30f})
        for (auto row : source) {
            for (unsigned i = 0; i < 4; ++i) row[i] *= magnitude;
            input.push_back(row);
        }
    input.insert(input.end(), source.begin(), source.end());
    input[13] = input[12];
    for (unsigned i = 0; i < 4; ++i) input.push_back({});
    input.insert(input.end(), source.begin(), source.end());
    input[20][0] = std::numeric_limits<float>::infinity();
    Kernel1D kernel = [](BufferRead<float4> input, BufferWrite<float4> output) {
        using namespace gpu;
        namespace block = manifold::blocks;
        const auto id = dispatch_id().x;
        block::Matrix a;
        for_(4u, [&](UInt row) { a.rows.write(row, input.read(id * 4u + row)); });
        const auto inverse = block::inverse(a);
        for_(4u, [&](UInt row) { output.write(id * 10u + row, inverse.matrix.rows.read(row)); });
        Var<float> valid = 0.f, arithmetic = 0.f;
        if_(inverse.valid.load(), [&] { valid.store(1.f); });
        if_(inverse.arithmetic.load(), [&] { arithmetic.store(1.f); });
        output.write(id * 10u + 8u, make_float4(valid.load(), arithmetic.load(), Float{0.f}, Float{0.f}));
        if_(inverse.valid.load(), [&] {
            block::Matrix identity;
            for (unsigned row = 0; row < 4; ++row) {
                float4 value{};
                value[row] = 1.f;
                identity.rows.write(UInt{row}, value);
            }
            const auto product = block::multiply(a, inverse.matrix);
            const auto residual = block::subtract(product, identity);
            for_(4u, [&](UInt row) { output.write(id * 10u + 4u + row, residual.rows.read(row)); });
            output.write(id * 10u + 9u, block::multiply(a, Float4{float4{.3f, -.2f, .7f, 1.1f}}));
        });
    };
    const auto result = run(device, kernel, input, 6u, 10u);
    for (unsigned i = 0; i < 6; ++i) {
        check(result[i * 10u + 8u][0] == (i < 3 ? 1.f : 0.f), "pivoted inverse distinguishes singular blocks");
        check(result[i * 10u + 8u][1] == (i == 5 ? 1.f : 0.f), "inverse reports nonfinite arithmetic separately");
        if (i >= 3) continue;
        for (unsigned row = 0; row < 4; ++row) {
            for (unsigned col = 0; col < 4; ++col) {
                double product = 0.;
                for (unsigned k = 0; k < 4; ++k) product += double(input[i * 4u + row][k]) * result[i * 10u + k][col];
                near(product, row == col ? 1. : 0., "FP64 host product verifies GPU inverse", 0., 2e-5);
                near(result[i * 10u + 4u + row][col], 0., "GPU block product and subtraction", 0., 2e-5);
            }
            const std::array<float, 4> v{.3f, -.2f, .7f, 1.1f};
            double expected = 0.;
            for (unsigned k = 0; k < 4; ++k) expected += double(input[i * 4u + row][k]) * v[k];
            near(result[i * 10u + 9u][row], expected, "block-vector product", 2e-5, 1e-35);
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        if (argc > 2 && (std::string_view{argv[2]} == "manifold" || std::string_view{argv[2]} == "walk")) {
            mapped_constraints(device, std::string_view{argv[2]} == "walk");
            std::cout << checks << " mapped constraint checks passed\n";
            return 0;
        }
        differentials(device);
        differentials(device, true);
        differentials(device, true, true);
        differentials(device, true, false, true);
        differentials(device, true, true, true);
        cone_differentials(device);
        block_matrices(device);
        std::cout << checks << " mapped differential checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
