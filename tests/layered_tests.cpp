#include "surface/material_scattering.hpp"
#include "surface/validation.hpp"
#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "test_device.hpp"
#include "layered_reference.hpp"
#include <cmath>
#include <iostream>
#include <numbers>
#include <random>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
unsigned checks{};
void check(bool pass, const char *what) {
    ++checks;
    if (!pass) throw std::runtime_error(what);
}
void near(double a, double b, const char *what, double tolerance = 3e-4) {
    if (!std::isfinite(a) || std::abs(a - b) >= tolerance)
        std::cerr << what << ": actual=" << a << " expected=" << b << " tolerance=" << tolerance << '\n';
    check(std::isfinite(a) && std::abs(a - b) < tolerance, what);
}
template <class F> void rejects(F &&f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "invalid layer graph must be rejected");
}
struct Moments {
    double sum{}, square{};
    std::size_t n{};
    void add(double x) {
        check(std::isfinite(x) && x >= 0., "finite nonnegative estimate");
        sum += x;
        square += x * x;
        ++n;
    }
    double mean() const { return sum / double(n); }
    double error() const { return std::sqrt(std::max(0., square / double(n) - mean() * mean()) / double(n)); }
    void expect(double value, const char *what) const {
        std::cout << what << ": " << mean() << " +/- " << error() << " expected " << value << '\n';
        near(mean(), value, what, 6 * error() + 1e-4);
    }
};
std::uint32_t append(HostScene &s, Material m) {
    m.name = "m" + std::to_string(s.materials.size());
    s.materials.push_back(std::move(m));
    return static_cast<std::uint32_t>(s.materials.size() - 1);
}
std::uint32_t stack(HostScene &s, std::vector<std::uint32_t> interfaces, float thickness = 0.f, Vec3 albedo = {}) {
    Material m{.kind = MaterialKind::Layered};
    m.interfaces = std::move(interfaces);
    m.slabs.resize(m.interfaces.size() - 1, MaterialSlab{thickness, albedo, 0.f});
    return append(s, std::move(m));
}
void graph_contracts() {
    HostScene s;
    const auto identity = append(s, Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.f});
    auto id = stack(s, {identity, identity});
    auto info = inspect_material_graph(s.materials);
    check(info.transmission_eta[id] == 1.f, "index-matched stack IOR");
    s.materials[id].slabs.clear();
    rejects([&] { inspect_material_graph(s.materials); });
    s.materials[id].slabs.resize(1);
    s.materials[id].interfaces[0] = id;
    rejects([&] { inspect_material_graph(s.materials); });
    s.materials[id].interfaces[0] = 999u;
    rejects([&] { inspect_material_graph(s.materials); });
    s.materials[id].interfaces[0] = identity;
    s.materials[id].slabs[0].thickness = -1.f;
    rejects([&] { validate_material(s.materials[id]); });
    s.materials[id].slabs[0].thickness = 0.f;
    const auto glass = append(s, Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    const auto mix =
        append(s, Material{.kind = MaterialKind::Mix, .first_material = glass, .second_material = identity});
    info = inspect_material_graph(s.materials);
    check(!info.transmission_eta[mix], "standalone mix can transmit with varying IOR");
    rejects([&] { validate_layered_boundary(info, mix, 1.5f); });
    rejects([&] { validate_layered_boundary(info, id, 1.5f); });
    stack(s, {mix});
    rejects([&] { inspect_material_graph(s.materials); });
    s.materials[mix].mix_amount = 0.f;
    info = inspect_material_graph(s.materials);
    check(info.transmission_eta.back() == 1.5f, "inactive mix branch does not constrain the stack IOR");
    validate_layered_boundary(info, mix, 1.5f);
    // More than 32 nested graph nodes are allowed; layer count and call depth
    // are independent quantities.
    for (unsigned i = 0; i < 40; ++i) id = stack(s, {id});
    check(inspect_material_graph(s.materials).depth >= 40, "scene-sized graph stack");
}

void single_interfaces(Device &device) {
    HostScene scene;
    for (auto kind : {MaterialKind::Matte, MaterialKind::Plastic, MaterialKind::Conductor, MaterialKind::Dielectric,
                      MaterialKind::ThinDielectric, MaterialKind::DiffuseTransmission})
        for (auto roughness : {0.f, .4f})
            append(scene, Material{.kind = kind, .eta = {.2f, .3f, .4f}, .k = {2, 3, 4}, .roughness = roughness});
    const unsigned leaves = unsigned(scene.materials.size());
    for (unsigned i = 0; i < leaves; ++i) stack(scene, {i});
    const auto resources = upload_scene_materials(device, scene);
    constexpr unsigned directions = 16;
    auto output = device.create_buffer<float4>(leaves * directions * 3);
    Kernel1D kernel = [resources, leaves, directions](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x, leaf = i / directions, direction = i % directions;
        const auto z = .03f + .96f * cast<float>(direction / 2u) / 7.f;
        Var<float> sign = 1.f;
        if_((direction % 2u) != 0u, [&] { sign = -1.f; });
        Var<sowilo::Surface> s{float3{}, float3{0, 0, 1}, float3{0, 0, 1},
                               make_float3(sqrt(1.f - z * z), Float{0.f}, sign.load() * z)};
        s.scattering_seed = sampling::pcg_hash(i + 9211u);
        const auto m = material_parameters(resources, leaf, s.load());
        Var<std::uint32_t> rng = sampling::pcg_hash(s.scattering_seed.load() ^ 0x72b4913du), invalid = 0u;
        const auto c = random(rng), u = random(rng), v = random(rng);
        const auto expected = sample_bsdf(m, s.load(), c, u, v, TransportMode::Radiance, resources.bsdf_candidates);
        const auto actual = layered::sample(resources, leaf + leaves, s.load(), TransportMode::Radiance, invalid);
        out.write(i * 3u, pack(actual.weight - expected.weight, cast<float>(invalid.load())));
        Var<runes::float4> geometry = float4{};
        if_(maximum_component(expected.weight) > 0.f,
            [&] { geometry = pack(actual.wi - expected.wi, actual.eta - expected.eta); });
        out.write(i * 3u + 1u, geometry.load());
        const auto wi = make_float3(Float{-.3f}, Float{.4f}, sign.load() * Float{.8660254f});
        const auto a = layered::evaluate(resources, leaf + leaves, s.load(), wi, TransportMode::Radiance, invalid);
        const auto b = evaluate_bsdf(m, s.load(), wi, TransportMode::Radiance, resources.bsdf_candidates);
        out.write(i * 3u + 2u, pack(a.f - b.f, cast<float>(invalid.load())));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder command;
    require(command.dispatch(pipeline(output), leaves * directions));
    require(require(device.submit(std::move(command))).wait());
    const auto differences = require(output.download());
    for (unsigned i = 0; i < differences.size(); ++i)
        for (unsigned c = 0; c < 4; ++c) {
            if (std::abs(differences[i][c]) >= 3e-4)
                std::cerr << "leaf " << i / (3u * directions) << " direction " << (i / 3u) % directions << " record "
                          << i % 3u << " component " << c << '\n';
            near(differences[i][c], 0., "single-interface leaf equivalence", 3e-4);
        }
}

void tilted_coat(Device &device) {
    // A lossless, index-matched coat must leave a Lambertian substrate unchanged.
    // Tilting only the triangle normal models a facet under a smooth paint finish.
    HostScene scene;
    append(scene, Material{.kind = MaterialKind::CoatedDiffuse,
                           .color = {.5f, .5f, .5f},
                           .thickness = 0.f,
                           .roughness = 0.f,
                           .ior = 1.f});
    // At sin(theta) = .6 the second coat always reflects, independent of the random stream.
    append(scene, Material{.kind = MaterialKind::CoatedDiffuse, .roughness = 0.f, .ior = .5f});
    const auto resources = upload_scene_materials(device, scene);
    Kernel1D kernel = [resources](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const Float3 wo = float3{0, 0, 1}, wi = float3{.6f, 0, .8f};
        Var<sowilo::Surface> s{float3{}, wi, wo, wo};
        Var<std::uint32_t> invalid = 0u;
        const auto f = layered::evaluate(resources, UInt{0u}, s.load(), wi, TransportMode::Radiance, invalid);
        s.wo = wi;
        const auto adjoint = layered::evaluate(resources, UInt{0u}, s.load(), wo, TransportMode::Importance, invalid);
        const auto sample = layered::sample(resources, UInt{1u}, s.load(), TransportMode::Radiance, invalid);
        out.write(0u, make_float4(extract<0>(sample.weight), extract<0>(f.f), extract<0>(adjoint.f),
                                 cast<float>(invalid.load())));
    };
    auto output = device.create_buffer<float4>(1);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download()).front();
    near(result[0], 1., "tilted coat preserves radiance under total internal reflection");
    near(result[1], .5 / std::numbers::pi, "tilted coat preserves diffuse radiance");
    // Convert both directions to the geometric projected measure, |ns.w| / |ng.w|.
    near(result[2] / .8, result[1] * .8, "tilted coat reversed importance is the radiance adjoint");
    check(result[3] == 0.f, "tilted coat numerical diagnostic");
}

void transport(Device &device, unsigned count) {
    check(count > 0, "layered sample count must be positive");
    HostScene scene;
    const auto identity = append(scene, Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.f});
    const auto entry = append(scene, Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    const auto exit = append(scene, Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.f / 1.5f});
    const auto diffuse = append(scene, Material{.kind = MaterialKind::Matte, .color = {.6f, .6f, .6f}});
    const auto sheet = append(scene, Material{.kind = MaterialKind::DiffuseTransmission,
                                              .color = {.2f, .2f, .2f},
                                              .transmittance = {.7f, .7f, .7f}});
    std::vector<std::uint32_t> roots;
    for (unsigned length : {1u, 2u, 3u, 64u, 256u})
        roots.push_back(stack(scene, std::vector<std::uint32_t>(length, identity)));
    roots.push_back(stack(scene, {entry, exit}));             // 5 smooth sheet
    roots.push_back(stack(scene, {identity, identity}, .7f)); // 6 absorption
    roots.push_back(stack(scene, {sheet, sheet}));            // 7 continuous R/T
    roots.push_back(stack(scene, {identity, diffuse}, .2f));  // 8 matched diffuse coating
    const auto mixed = append(
        scene,
        Material{.kind = MaterialKind::Mix, .first_material = diffuse, .second_material = diffuse, .mix_amount = .3f});
    roots.push_back(stack(scene, {identity, mixed}));    // 9 duplicate mixture leaves
    roots.push_back(stack(scene, {roots[5], roots[5]})); // 10 nested transparent sheets
    const auto coat = append(scene, Material{.kind = MaterialKind::CoatedDiffuse,
                                             .color = {.6f, .6f, .6f},
                                             .thickness = .2f,
                                             .roughness = 0.f,
                                             .ior = 1.f});
    roots.push_back(stack(scene, {identity, coat}));                     // 11 legacy composite substrate
    roots.push_back(stack(scene, {identity, identity}, .5f, {1, 1, 1})); // 12 conservative scattering slab
    const auto metal = append(
        scene, Material{.kind = MaterialKind::Conductor, .eta = {.3f, .5f, .7f}, .k = {3, 3, 3}, .roughness = 0.f});
    roots.push_back(stack(scene, {entry, metal})); // 13 all-delta coated mirror
    const auto thin = append(scene, Material{.kind = MaterialKind::ThinDielectric, .ior = 1.5f});
    roots.push_back(stack(scene, {thin})); // 14 thin dielectric substrate
    const auto plastic = append(scene, Material{.kind = MaterialKind::Plastic, .roughness = .3f});
    roots.push_back(stack(scene, {identity, plastic})); // 15 plastic substrate
    roots.push_back(stack(scene, {entry, diffuse}));    // 16 refractive diffuse coat
    const auto rough_entry = append(scene, Material{.kind = MaterialKind::Dielectric, .roughness = .4f, .ior = 1.5f});
    roots.push_back(stack(scene, {rough_entry, diffuse})); // 17 continuous coating
    const auto coated_metal = append(scene, Material{.kind = MaterialKind::CoatedConductor,
                                                     .eta = {.3f, .5f, .7f},
                                                     .k = {3, 3, 3},
                                                     .thickness = .1f,
                                                     .roughness = .3f,
                                                     .substrate_roughness = .3f});
    roots.push_back(stack(scene, {identity, coated_metal})); // 18 legacy coated conductor
    const auto mixed_layers = append(scene, Material{.kind = MaterialKind::Mix,
                                                     .first_material = roots[16],
                                                     .second_material = roots[8],
                                                     .mix_amount = .35f});
    roots.push_back(stack(scene, {identity, mixed_layers})); // 19 mixture of layered closures
    scene.textures.push_back(
        {.name = "tilted normal", .operation = TextureOperation::Constant, .value = {.8f, .5f, .9f}});
    auto mapped = scene.materials[diffuse];
    mapped.normal_texture = ColorTextureRef{0u};
    roots.push_back(stack(scene, {identity, append(scene, mapped)})); // 20 mapped substrate
    mapped = scene.materials[coated_metal];
    mapped.normal_texture = ColorTextureRef{0u};
    roots.push_back(stack(scene, {identity, append(scene, mapped)})); // 21 mapped nested coat
    roots.push_back(stack(scene, {entry}));                           // 22 non-unit endpoint IOR
    roots.push_back(stack(scene, {rough_entry}));                     // 23 rough transmitting endpoint
    // Scene-wide axis storage must not give a legacy metal substrate the
    // top interface's roughness as its other axis.
    append(scene, Material{.kind = MaterialKind::Plastic, .u_roughness = .2f, .v_roughness = .4f});
    const auto resources = upload_scene_materials(device, scene);
    check(resources.layer_stack_depth < 10, "256 interfaces do not allocate 256 graph frames");
    const auto ids = require(device.create_buffer<std::uint32_t>(std::span{roots}));
    const auto size = count * unsigned(roots.size()) * 2u;
    auto output = device.create_buffer<float4>(size * 3u);
    // Identity stacks are deterministic. Retain several seeds on both sides,
    // but keep the complete sample stream for every stochastic scenario.
    const auto identity_count = std::min(count, 4u);
    std::vector<std::uint32_t> sample_lanes;
    for (unsigned s = 0; s < roots.size() * 2u; ++s)
        for (unsigned j = 0; j < (s < 10u ? identity_count : count); ++j) sample_lanes.push_back(s * count + j);
    const auto sample_indices = require(device.create_buffer<std::uint32_t>(std::span{sample_lanes}));
    Kernel1D kernel = [resources, count](BufferRead<std::uint32_t> ids, BufferRead<std::uint32_t> lanes,
                                         BufferWrite<float4> output) {
        using namespace sowilo::dsl;
        const auto i = lanes.read(dispatch_id().x);
        const auto scenario = i / count;
        const auto id = ids.read(scenario / 2u);
        Var<float> sign = 1.f;
        if_((scenario % 2u) != 0u, [&] { sign = -1.f; });
        Var<sowilo::Surface> surface{float3{}, float3{0, 0, 1}, float3{0, 0, 1},
                                     make_float3(Float{0.f}, Float{0.f}, sign.load())};
        surface.raw_ns = float3{0, 0, 1};
        surface.dpdu = float3{1, 0, 0};
        surface.dpdv = float3{0, 1, 0};
        surface.scattering_seed = sampling::pcg_hash(i + 31841u);
        Var<std::uint32_t> invalid = 0u;
        const auto sample = layered::sample(resources, id, surface.load(), TransportMode::Radiance, invalid);
        output.write(i * 3u, pack(sample.weight, cast<float>(transmits(sample))));
        output.write(i * 3u + 1u, pack(sample.wi, cast<float>(is_delta(sample))));
        output.write(i * 3u + 2u,
                     make_float4(sample.eta, sample.pdf.value, mis_pdf(sample).value, cast<float>(invalid.load())));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(ids, sample_indices, output), unsigned(sample_lanes.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    std::vector<Moments> reflection(roots.size() * 2), transmission(roots.size() * 2), energy(roots.size() * 2);
    std::vector<Moments> continuous_r(roots.size() * 2), continuous_t(roots.size() * 2);
    for (unsigned s = 0; s < roots.size() * 2; ++s) {
        for (unsigned j = 0; j < (s < 10u ? identity_count : count); ++j) {
            const auto i = s * count + j;
            const auto a = values[i * 3], b = values[i * 3 + 1], c = values[i * 3 + 2];
            check(c[3] == 0.f, "layered sample numerical diagnostic");
            check(c[1] == 0.f, "layered sample does not invent a marginal PDF");
            const bool trans = a[3] != 0;
            if (s < 10u) {
                const auto sign = s % 2u ? -1.f : 1.f;
                for (unsigned channel = 0; channel < 3; ++channel) {
                    near(a[channel], 1., "identity stack preserves throughput");
                    near(b[channel], channel == 2u ? -sign : 0.f, "identity stack preserves direction");
                }
                near(c[0], 1., "identity stack preserves eta");
                check(trans && b[3] == 1.f, "identity stack is discrete transmission");
            }
            reflection[s].add(trans ? 0. : a[0]);
            transmission[s].add(trans ? a[0] : 0.);
            energy[s].add(a[0]);
            continuous_r[s].add(!trans && b[3] == 0.f ? a[0] : 0.);
            continuous_t[s].add(trans && b[3] == 0.f ? a[0] : 0.);
            if (a[0] > 0.f) {
                const auto sign = s % 2 ? -1.f : 1.f;
                check((b[2] * sign < 0.f) == trans, "external side determines the transmission flag");
                check(c[2] > 0.f, "live event has an MIS density");
                if (s / 2u == 22u || s / 2u == 23u)
                    near(c[0], trans ? (s % 2u ? 1. / 1.5 : 1.5) : 1., "net eta follows the external sides");
            }
        }
    }
    for (unsigned s = 0; s < 10; ++s) {
        transmission[s].expect(1., "arbitrary-length identity stack");
        reflection[s].expect(0., "identity reflection");
    }
    const auto r = .04, sheet_r = 2 * r / (1 + r);
    for (unsigned side = 0; side < 2; ++side) {
        reflection[10 + side].expect(sheet_r, "smooth slab reflection series");
        transmission[10 + side].expect(1 - sheet_r, "smooth slab transmission series");
        energy[10 + side].expect(1., "lossless slab furnace");
        transmission[12 + side].expect(std::exp(-.7), "Beer-Lambert slab");
        reflection[14 + side].expect(.2 + .7 * .7 * .2 / (1 - .2 * .2), "diffuse stack reflection series");
        transmission[14 + side].expect(.7 * .7 / (1 - .2 * .2), "diffuse stack transmission series");
        energy[24 + side].expect(1., "multiple-scattering slab furnace");
        transmission[42 + side].expect(0., "mapped legacy coat stays opaque");
        if (count >= 262144) {
            check(reflection[10 + side].error() <= .01 * sheet_r, "smooth slab energy precision <= 1%");
            check(transmission[14 + side].error() <= .01 * transmission[14 + side].mean(),
                  "diffuse transmission energy precision <= 1%");
            check(energy[24 + side].error() <= .01, "scattering furnace precision <= 1%");
        }
    }
    for (unsigned side = 0; side < 2; ++side) {
        std::array<Moments, 8> bins, reference;
        for (unsigned j = 0; j < count; ++j) {
            const auto i = (24u + side) * count + j;
            const auto weight = values[i * 3u][0], cosine = values[i * 3u + 1u][2];
            const auto bin = std::clamp(int((cosine + 1.f) * 4.f), 0, 7);
            for (int k = 0; k < 8; ++k) bins[k].add(k == bin ? weight : 0.);
        }
        std::mt19937_64 rng{0x697824u + side};
        for (unsigned j = 0; j < 65536; ++j) {
            const auto v = layered_reference::trace({{1., -1.}, {1., -1.}}, {{.5, 1.}}, side != 0, rng);
            const auto bin = std::clamp(int((v.direction.z + 1) * 4), 0, 7);
            for (int k = 0; k < 8; ++k) reference[k].add(k == bin ? v.weight : 0.);
        }
        for (unsigned k = 0; k < 8; ++k)
            near(bins[k].mean(), reference[k].mean(), "FP64 reference angular bins",
                 6 * std::hypot(bins[k].error(), reference[k].error()) + 1e-4);
    }
    // Keep the original indices so packing does not change stochastic seeds.
    // Purely discrete roots need zero-continuous-component checks, not an
    // integral with hundreds of identical zero contributions.
    const std::array continuous_scenarios{14u, 15u, 16u, 17u, 18u, 19u, 22u, 23u, 24u, 25u, 30u, 31u, 32u,
                                          33u, 34u, 35u, 36u, 37u, 38u, 39u, 40u, 41u, 42u, 43u, 46u, 47u};
    const auto continuous_scenario = [&](unsigned s) {
        return std::find(continuous_scenarios.begin(), continuous_scenarios.end(), s) != continuous_scenarios.end();
    };
    std::vector<std::uint32_t> evaluation_lanes;
    for (unsigned s = 0; s < roots.size() * 2u; ++s)
        for (unsigned j = 0; j < (continuous_scenario(s) ? count : identity_count); ++j)
            evaluation_lanes.push_back(s * count + j);
    const auto evaluation_indices = require(device.create_buffer<std::uint32_t>(std::span{evaluation_lanes}));
    Kernel1D evaluate = [resources, count](BufferRead<std::uint32_t> ids, BufferRead<std::uint32_t> lanes,
                                           BufferWrite<float4> output) {
        using namespace sowilo::dsl;
        const auto i = lanes.read(dispatch_id().x), scenario = i / count;
        const auto id = ids.read(scenario / 2u);
        Var<float> sign = 1.f;
        if_((scenario % 2u) != 0u, [&] { sign = -1.f; });
        Var<std::uint32_t> rng = sampling::pcg_hash(i + 0x641b87u), invalid = 0u;
        const auto z = 2.f * random(rng) - 1.f, phi = 2.f * pi * random(rng);
        const auto radius = sqrt(max(1.f - z * z, 0.f));
        const auto wi = make_float3(radius * cos(phi), radius * sin(phi), z);
        Var<sowilo::Surface> surface{float3{}, float3{0, 0, 1}, float3{0, 0, 1},
                                     make_float3(Float{0.f}, Float{0.f}, sign.load())};
        surface.raw_ns = float3{0, 0, 1};
        surface.dpdu = float3{1, 0, 0};
        surface.dpdv = float3{0, 1, 0};
        surface.scattering_seed = sampling::pcg_hash(i + 0x73e189u);
        const auto e = layered::evaluate(resources, id, surface.load(), wi, TransportMode::Radiance, invalid);
        output.write(i * 3u, pack(scale(e.f, 4.f * pi * abs(z)), cast<float>(z * sign.load() < 0.f)));
        output.write(i * 3u + 1u, make_float4(cast<float>(invalid.load()), e.pdf.value, mis_pdf(e).value, Float{0.f}));
    };
    auto evaluator = require(device.compile(evaluate));
    CommandEncoder evaluation;
    require(evaluation.dispatch(evaluator(ids, evaluation_indices, output), unsigned(evaluation_lanes.size())));
    require(require(device.submit(std::move(evaluation))).wait());
    const auto evaluated = require(output.download());
    for (unsigned s = 0; s < roots.size() * 2u; ++s) {
        if (continuous_scenario(s)) continue;
        for (unsigned j = 0; j < identity_count; ++j) {
            const auto i = s * count + j;
            const auto a = evaluated[i * 3u], b = evaluated[i * 3u + 1u];
            check(b[0] == 0.f && b[1] == 0.f, "discrete evaluation numerical diagnostic and absent marginal PDF");
            for (unsigned c = 0; c < 3; ++c) near(a[c], 0., "discrete stack has no continuous component");
        }
    }
    for (unsigned s : continuous_scenarios) {
        Moments er, et, mis;
        for (unsigned j = 0; j < count; ++j) {
            const auto i = s * count + j;
            const auto a = evaluated[i * 3u], b = evaluated[i * 3u + 1u];
            check(b[0] == 0.f, "layered evaluation numerical diagnostic");
            check(b[1] == 0.f, "evaluation leaves marginal PDF absent");
            er.add(a[3] != 0.f ? 0. : a[0]);
            et.add(a[3] != 0.f ? a[0] : 0.);
            const double light_pdf = 1. / (4. * std::numbers::pi);
            const auto sample = values[i * 3u], direction = values[i * 3u + 1u], density = values[i * 3u + 2u];
            const double q = density[2], ql = b[2];
            const double wb = direction[3] != 0.f ? 1. : q * q / (q * q + light_pdf * light_pdf);
            const double wl = light_pdf * light_pdf / (ql * ql + light_pdf * light_pdf);
            mis.add(sample[0] * wb + a[0] * wl);
        }
        near(er.mean(), continuous_r[s].mean(), "evaluation agrees with analog reflection",
             6 * std::hypot(er.error(), continuous_r[s].error()) + 1e-4);
        near(et.mean(), continuous_t[s].mean(), "evaluation agrees with analog transmission",
             6 * std::hypot(et.error(), continuous_t[s].error()) + 1e-4);
        near(mis.mean(), energy[s].mean(), "proxy MIS agrees with pure BSDF sampling including delta paths",
             6 * std::hypot(mis.error(), energy[s].error()) + 1e-4);
        std::cout << "scenario " << s << " integrated R/T " << er.mean() << '/' << et.mean() << '\n';
    }
    // Reciprocity is between Radiance and the reversed Importance kernel;
    // refraction's eta^2 factor is therefore tested, rather than dropped.
    Kernel1D reciprocal = [resources, count](BufferRead<std::uint32_t> ids, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x, scenario = i / count;
        const auto id = ids.read(scenario / 2u);
        Var<float> sign = 1.f;
        if_((scenario % 2u) != 0u, [&] { sign = -1.f; });
        const Float3 wo = float3{.6f, 0, .8f};
        const auto wi = make_float3(Float{-.3f}, Float{.4f}, sign.load() * .8660254f);
        Var<sowilo::Surface> s{float3{}, float3{0, 0, 1}, float3{0, 0, 1}, wo};
        s.scattering_seed = sampling::pcg_hash(i + 0x74621u);
        Var<std::uint32_t> invalid = 0u;
        const auto a = layered::evaluate(resources, id, s.load(), wi, TransportMode::Radiance, invalid);
        s.wo = wi;
        s.scattering_seed = sampling::pcg_hash(i + 0xd1ce3u);
        const auto b = layered::evaluate(resources, id, s.load(), wo, TransportMode::Importance, invalid);
        out.write(i, make_float4(extract<0>(a.f), extract<0>(b.f), cast<float>(invalid.load()), Float{0.f}));
    };
    std::vector<std::uint32_t> reciprocal_ids{roots[7], roots[12], roots[16], roots[17], roots[19], roots[23]};
    const auto reciprocal_buffer = require(device.create_buffer<std::uint32_t>(std::span{reciprocal_ids}));
    auto rp = require(device.compile(reciprocal));
    CommandEncoder rc;
    require(rc.dispatch(rp(reciprocal_buffer, output), count * unsigned(reciprocal_ids.size()) * 2u));
    require(require(device.submit(std::move(rc))).wait());
    const auto reciprocals = require(output.download());
    for (unsigned scenario = 0; scenario < reciprocal_ids.size() * 2u; ++scenario) {
        Moments a, b;
        for (unsigned j = 0; j < count; ++j) {
            const auto v = reciprocals[scenario * count + j];
            a.add(v[0]);
            b.add(v[1]);
            check(v[2] == 0.f, "reciprocity numerical diagnostic");
        }
        near(a.mean(), b.mean(), "eta-corrected reciprocity", 6 * std::hypot(a.error(), b.error()) + 1e-4);
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        graph_contracts();
        single_interfaces(device);
        tilted_coat(device);
        transport(device, argc > 2 ? unsigned(std::stoul(argv[2])) : backend == "interpreter" ? 512u : 8192u);
        std::cout << checks << " layered contracts passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
