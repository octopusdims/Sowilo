#include "surface/coating.hpp"
#include "bsdf_test_support.hpp"

namespace {
void limits(Device &device) {
    Kernel1D kernel = [](BufferRead<float4>, BufferWrite<float4> out) {
        Var<sowilo::BsdfParameters> m{
            UInt{4u}, Float3{float3{.2f, .5f, .8f}}, Float3{float3{}}, Float{0.f}, Float{1.5f}, Float{.01f}};
        const auto surface = sowilo::dsl::coating::bottom_surface(Float3{float3{0, 0, 1}});
        const auto delta = sowilo::dsl::coating::sample(m.load(), surface, Float{0.f}, Float{.3f}, Float{.7f},
                                                        sowilo::dsl::TransportMode::Radiance, false, true);
        const auto diffuse = sowilo::dsl::coating::sample(m.load(), surface, Float{.9f}, Float{.3f}, Float{.7f},
                                                          sowilo::dsl::TransportMode::Radiance, false, true);
        const auto e = sowilo::dsl::coating::evaluate(m.load(), surface, diffuse.wi,
                                                      sowilo::dsl::TransportMode::Radiance, false, true);
        out.write(0u, sowilo::dsl::pack(delta.weight, delta.pdf.value));
        out.write(1u, sowilo::dsl::pack(delta.wi, cast<float>(delta.pdf.measure)));
        out.write(2u, sowilo::dsl::pack(diffuse.weight, diffuse.pdf.value));
        out.write(3u, sowilo::dsl::pack(e.f, extract<2>(diffuse.wi)));
        m.eta.store(1.f);
        m.thickness.store(0.f);
        m.color.store(float3{.2f, .5f, .8f});
        m.absorption.store(float3{2, 3, 4});
        m.substrate_alpha.store(.3f);
        const auto wi = Float3{float3{.6f, 0, .8f}};
        const auto bare = sowilo::dsl::evaluate_conductor(sowilo::dsl::coating::bottom_material(m.load()), surface, wi);
        const auto coated =
            sowilo::dsl::coating::evaluate(m.load(), surface, wi, sowilo::dsl::TransportMode::Radiance, true, true);
        out.write(4u, sowilo::dsl::pack(bare.f, Float{0.f}));
        out.write(5u, sowilo::dsl::pack(coated.f, Float{0.f}));
    };
    const auto v = run(device, kernel, {{}}, 1, 6);
    for (unsigned c = 0; c < 3; ++c) {
        near(v[0][c], 1, "smooth top Fresnel cancels its branch probability");
        near(v[2][c], v[3][c] * v[3][3] / v[2][3], "continuous layer weight uses marginal proposal PDF");
        near(v[4][c], v[5][c], "index-matched zero-depth coating recovers bare rough metal");
    }
    near(v[0][3], .04, "smooth interface branch probability");
    near(v[1][2], 1, "smooth reflection direction");
    near(v[1][3], double(sowilo::dsl::PdfMeasure::Discrete), "smooth coating peak is discrete");
    near(v[2][3], .96 * v[3][3] / pi, "continuous proposal excludes smooth reflection mass");
}

double phase(double cosine, double g) {
    const auto denominator = 1 + g * g - 2 * g * cosine;
    return (1 - g * g) / (4 * pi * denominator * std::sqrt(denominator));
}
void phase_and_single_scattering(Device &device) {
    constexpr unsigned count = 4096;
    const std::vector<float4> inputs{{-.99f, 0, 0, 0},  {-.5f, 0, 0, 0}, {-.0001f, 0, 0, 0}, {0, 0, 0, 0},
                                     {.0001f, 0, 0, 0}, {.5f, 0, 0, 0},  {.99f, 0, 0, 0}};
    Kernel1D kernel = [=](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x, scenario = i / count;
        const auto g = extract<0>(in.read(scenario));
        const auto u = (cast<float>(i % count) + .5f) / float(count);
        const auto direction = sowilo::dsl::coating::sample_phase(Float3{float3{0, 0, 1}}, g, u, Float{.27f});
        const auto p = sowilo::dsl::coating::phase(Float3{float3{0, 0, 1}}, direction, g);
        Var<sowilo::BsdfParameters> m{UInt{4u}, Float3{float3{}}, Float3{float3{}}, Float{0.f}, Float{1.f}, Float{.7f}};
        m.layer_albedo.store(float3{.5f, .5f, .5f});
        m.phase_g.store(g);
        const auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{0, .8f, .6f}};
        const auto value = sowilo::dsl::coating::value(m.load(), wo, wi, i, sowilo::dsl::TransportMode::Radiance, 1);
        out.write(i, make_float4(extract<2>(direction), p, extract<0>(value), sowilo::dsl::dot3(direction, direction)));
    };
    const auto values = run(device, kernel, inputs, count * unsigned(inputs.size()), 1);
    for (unsigned j = 0; j < inputs.size(); ++j) {
        const auto g = inputs[j][0];
        double cosine = 0, value = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto v = values[j * count + i];
            cosine += v[0];
            value += v[2];
            near(v[1], phase(v[0], g), "HG phase evaluation matches FP64", .003, 1e-5);
            near(v[3], 1, "phase sample is a unit vector");
        }
        near(cosine / count, g, "HG inverse CDF has the expected mean cosine", .001, .0002);
        const auto reference = .5 * phase(-.48, g) / (1.4) * (1 - std::exp(-.7 * (1 / .8 + 1 / .6)));
        near(value / count, reference, "single scattering matches slab transport integral", .035, 1e-5);
    }
}

void reciprocity_and_energy(Device &device) {
    constexpr unsigned count = 4096;
    // Smooth scattering metal, rough scattering metal, and a scattering diffuse coat.
    const std::vector<float4> inputs{{0, .5f, 0, 1}, {.35f, .5f, .4f, 1}, {.2f, .8f, -.2f, 0}};
    Kernel1D kernel = [=](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto p = in.read(i / count);
        Var<sowilo::BsdfParameters> m{
            UInt{6u}, Float3{float3{.3f, .5f, .7f}}, Float3{float3{2, 3, 4}}, extract<0>(p), Float{1.5f}, Float{.5f}};
        m.layer_albedo.store(sowilo::dsl::splat(extract<1>(p)));
        m.phase_g.store(extract<2>(p));
        m.substrate_alpha.store(.4f);
        const auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{0, .8f, .6f}};
        Var<sowilo::Surface> surface{sowilo::dsl::coating::bottom_surface(wo)};
        surface.scattering_seed.store(i + 0x1234u);
        Var<std::uint32_t> rng = sowilo::sampling::pcg_hash(i + 0x4321u);
        const auto component = sowilo::dsl::random(rng), u = sowilo::dsl::random(rng), v = sowilo::dsl::random(rng);
        Var<runes::float3> forward = float3{}, reverse = float3{};
        Var<sowilo::Scatter> sample{sowilo::dsl::null_scatter()};
        if_else(
            extract<3>(p) != 0.f,
            [&] {
                forward.store(
                    sowilo::dsl::coating::value(m.load(), wo, wi, i, sowilo::dsl::TransportMode::Radiance, 10, true));
                reverse.store(sowilo::dsl::coating::value(m.load(), wi, wo, i + 0x7654u,
                                                          sowilo::dsl::TransportMode::Radiance, 10, true));
                sample.store(sowilo::dsl::coating::sample(m.load(), surface.load(), component, u, v,
                                                          sowilo::dsl::TransportMode::Radiance, true, true));
            },
            [&] {
                forward.store(sowilo::dsl::coating::value(m.load(), wo, wi, i, sowilo::dsl::TransportMode::Radiance));
                reverse.store(
                    sowilo::dsl::coating::value(m.load(), wi, wo, i + 0x7654u, sowilo::dsl::TransportMode::Radiance));
                sample.store(sowilo::dsl::coating::sample(m.load(), surface.load(), component, u, v,
                                                          sowilo::dsl::TransportMode::Radiance, false, true));
            });
        out.write(i * 3u, sowilo::dsl::pack(forward.load(), Float{0.f}));
        out.write(i * 3u + 1u, sowilo::dsl::pack(reverse.load(), Float{0.f}));
        out.write(i * 3u + 2u, sowilo::dsl::pack(sample.weight.load(), sample.pdf.value.load()));
    };
    const auto values = run(device, kernel, inputs, count * unsigned(inputs.size()), 3);
    for (unsigned j = 0; j < inputs.size(); ++j)
        for (unsigned c = 0; c < 3; ++c) {
            std::array<double, 3> sum{}, squares{};
            for (unsigned i = 0; i < count; ++i)
                for (unsigned k = 0; k < 3; ++k) {
                    const auto v = values[(j * count + i) * 3 + k][c];
                    check(std::isfinite(v) && v >= 0, "scattering coat stays finite and nonnegative");
                    sum[k] += v;
                    squares[k] += double(v) * v;
                }
            auto variance = [&](unsigned k) { return std::max(0., squares[k] / count - std::pow(sum[k] / count, 2)); };
            check(std::abs(sum[0] - sum[1]) / count < 6 * std::sqrt((variance(0) + variance(1)) / count) + .0001,
                  "scattering layer is reciprocal within Monte Carlo error");
            const auto energy = sum[2] / count;
            check(energy > .01 && energy < 1 + 6 * std::sqrt(variance(2) / count),
                  "scattering coat conserves furnace energy");
            std::cout << "layer " << j << " channel " << c << " energy " << energy << '\n';
        }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        limits(device);
        phase_and_single_scattering(device);
        reciprocity_and_energy(device);
        std::cout << checks << " layered scattering checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
