#include "surface/coating.hpp"
#include "bsdf_test_support.hpp"

namespace {
void limits(Device &device) {
    Kernel1D kernel = [](BufferRead<float4>, BufferWrite<float4> out) {
        gpu::BsdfParameters m{UInt{4u},   Float3{float3{.2f, .5f, .8f}}, Float3{float3{}}, Float{0.f}, Float{1.5f},
                              Float{.01f}};
        gpu::Surface surface = gpu::coating::bottom_surface(Float3{float3{0, 0, 1}});
        const auto delta = gpu::coating::sample(m, surface, Float{0.f}, Float{.3f}, Float{.7f},
                                                gpu::TransportMode::Radiance, false, true);
        const auto diffuse = gpu::coating::sample(m, surface, Float{.9f}, Float{.3f}, Float{.7f},
                                                  gpu::TransportMode::Radiance, false, true);
        const auto e = gpu::coating::evaluate(m, surface, diffuse.wi, gpu::TransportMode::Radiance, false, true);
        out.write(0u, gpu::pack(delta.weight, delta.pdf.value));
        out.write(1u, gpu::pack(delta.wi, cast<float>(delta.pdf.measure)));
        out.write(2u, gpu::pack(diffuse.weight, diffuse.pdf.value));
        out.write(3u, gpu::pack(e.f, extract<2>(diffuse.wi)));
        m.eta = 1.f;
        m.thickness = 0.f;
        m.color = float3{.2f, .5f, .8f};
        m.absorption = float3{2, 3, 4};
        m.substrate_alpha = .3f;
        const auto wi = Float3{float3{.6f, 0, .8f}};
        const auto bare = gpu::evaluate_conductor(gpu::coating::bottom_material(m), surface, wi);
        const auto coated = gpu::coating::evaluate(m, surface, wi, gpu::TransportMode::Radiance, true, true);
        out.write(4u, gpu::pack(bare.f, Float{0.f}));
        out.write(5u, gpu::pack(coated.f, Float{0.f}));
    };
    const auto v = run(device, kernel, {{}}, 1, 6);
    for (unsigned c = 0; c < 3; ++c) {
        near(v[0][c], 1, "smooth top Fresnel cancels its branch probability");
        near(v[2][c], v[3][c] * v[3][3] / v[2][3], "continuous layer weight uses marginal proposal PDF");
        near(v[4][c], v[5][c], "index-matched zero-depth coating recovers bare rough metal");
    }
    near(v[0][3], .04, "smooth interface branch probability");
    near(v[1][2], 1, "smooth reflection direction");
    near(v[1][3], double(gpu::PdfMeasure::Discrete), "smooth coating peak is discrete");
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
        const auto direction = gpu::coating::sample_phase(Float3{float3{0, 0, 1}}, g, u, Float{.27f});
        const auto p = gpu::coating::phase(Float3{float3{0, 0, 1}}, direction, g);
        gpu::BsdfParameters m{UInt{4u}, Float3{float3{}}, Float3{float3{}}, Float{0.f}, Float{1.f}, Float{.7f}};
        m.layer_albedo = float3{.5f, .5f, .5f};
        m.phase_g = g;
        const auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{0, .8f, .6f}};
        const auto value = gpu::coating::value(m, wo, wi, i, gpu::TransportMode::Radiance, 1);
        out.write(i, make_float4(extract<2>(direction), p, extract<0>(value), gpu::dot3(direction, direction)));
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
        gpu::BsdfParameters m{
            UInt{6u}, Float3{float3{.3f, .5f, .7f}}, Float3{float3{2, 3, 4}}, extract<0>(p), Float{1.5f}, Float{.5f}};
        m.layer_albedo = gpu::splat(extract<1>(p));
        m.phase_g = extract<2>(p);
        m.substrate_alpha = .4f;
        const auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{0, .8f, .6f}};
        auto surface = gpu::coating::bottom_surface(wo);
        surface.scattering_seed = i + 0x1234u;
        UInt rng = sowilo::sampling::pcg_hash(i + 0x4321u);
        const auto component = gpu::random(rng), u = gpu::random(rng), v = gpu::random(rng);
        Float3 forward = float3{}, reverse = float3{};
        auto sample = gpu::null_scatter();
        if_else(
            extract<3>(p) != 0.f,
            [&] {
                forward = gpu::coating::value(m, wo, wi, i, gpu::TransportMode::Radiance, 10, true);
                reverse = gpu::coating::value(m, wi, wo, i + 0x7654u, gpu::TransportMode::Radiance, 10, true);
                sample = gpu::coating::sample(m, surface, component, u, v, gpu::TransportMode::Radiance, true, true);
            },
            [&] {
                forward = gpu::coating::value(m, wo, wi, i, gpu::TransportMode::Radiance);
                reverse = gpu::coating::value(m, wi, wo, i + 0x7654u, gpu::TransportMode::Radiance);
                sample = gpu::coating::sample(m, surface, component, u, v, gpu::TransportMode::Radiance, false, true);
            });
        out.write(i * 3u, gpu::pack(forward, Float{0.f}));
        out.write(i * 3u + 1u, gpu::pack(reverse, Float{0.f}));
        out.write(i * 3u + 2u, gpu::pack(sample.weight, sample.pdf.value));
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
