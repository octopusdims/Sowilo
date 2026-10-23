#include "surface/coating.hpp"
#include "bsdf_test_support.hpp"

namespace {

double fresnel(double c, double eta) {
    const auto st2 = (1. - c * c) / (eta * eta);
    if (st2 >= 1.) return 1.;
    const auto ct = std::sqrt(std::max(0., 1. - st2));
    const auto a = (eta * c - ct) / (eta * c + ct);
    const auto b = (c - eta * ct) / (c + eta * ct);
    return .5 * (a * a + b * b);
}

// Independent smooth-layer solution: Lambertian reflection erases direction
// memory at each bottom visit, so successive round trips form a geometric sum.
double smooth_layer(double rho, double eta, double depth, double co, double ci) {
    constexpr unsigned n = 100000;
    double reflected = 0.;
    for (unsigned i = 0; i != n; ++i) {
        const auto c = (i + .5) / n;
        reflected += 2. * c * fresnel(c, 1. / eta) * std::exp(-2. * depth / c) / n;
    }
    const auto ct_o = std::sqrt(1. - (1. - co * co) / (eta * eta));
    const auto ct_i = std::sqrt(1. - (1. - ci * ci) / (eta * eta));
    const auto first = rho / pi * (1. - fresnel(co, eta)) * (1. - fresnel(ci, eta)) / (eta * eta) *
                       std::exp(-depth * (1. / ct_o + 1. / ct_i));
    double sum = 0., term = 1.;
    for (unsigned i = 0; i != 5; ++i) {
        sum += term;
        term *= rho * reflected;
    }
    return first * sum;
}

void exact_limits(Device &device) {
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        auto id = dispatch_id().x;
        auto p = in.read(id);
        const sowilo::dsl::BsdfParameters m{
            UInt{4u}, Float3{float3{.2f, .5f, .8f}}, Float3{float3{}}, extract<0>(p), extract<1>(p), extract<2>(p)};
        Var<sowilo::Surface> surface{Float3{float3{}},
                                     Float3{float3{0, 0, 1}},
                                     Float3{float3{0, 0, 1}},
                                     Float3{float3{.6f, 0, .8f}},
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        surface.scattering_seed.store(id);
        auto wi = Float3{float3{-.8f, 0, .6f}};
        auto e =
            sowilo::dsl::coating::evaluate(m, surface.load(), wi, sowilo::dsl::TransportMode::Radiance, false, true);
        auto s = sowilo::dsl::coating::sample(m, surface.load(), Float{.8f}, Float{.37f}, Float{.19f},
                                              sowilo::dsl::TransportMode::Radiance, false, true);
        auto se =
            sowilo::dsl::coating::evaluate(m, surface.load(), s.wi, sowilo::dsl::TransportMode::Radiance, false, true);
        out.write(id * 4u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(id * 4u + 1u, sowilo::dsl::pack(s.wi, s.pdf.value));
        out.write(id * 4u + 2u, sowilo::dsl::pack(s.weight, s.eta));
        out.write(id * 4u + 3u, sowilo::dsl::pack(se.f, cast<float>(s.pdf.measure)));
    };
    std::vector<float4> inputs;
    for (float alpha : {0.f, 1e-6f, 1e-4f, .001f, .1f, .6f})
        for (float eta : {1.f, 1.00001f, 1.01f, 1.5f})
            for (float thickness : {0.f, .01f, 1.f}) inputs.push_back({alpha, eta, thickness, 0});
    auto output = run(device, kernel, inputs, unsigned(inputs.size()), 4);
    for (unsigned i = 0; i != inputs.size(); ++i) {
        auto e = output[4 * i], direction = output[4 * i + 1], weight = output[4 * i + 2], se = output[4 * i + 3];
        check(std::isfinite(e[0]) && std::isfinite(e[1]) && std::isfinite(e[2]) && e[3] > 0.,
              "layer evaluation stays finite near index matching");
        for (unsigned c = 0; c != 3; ++c) {
            check(e[c] >= 0. && weight[c] >= 0., "layer has nonnegative spectrum");
            near(weight[c], se[c] * std::abs(direction[2]) / direction[3], "true marginal PDF throughput", 1e-5);
        }
        near(weight[3], 1., "opaque layered material keeps exterior medium");
        near(se[3], double(sowilo::dsl::PdfMeasure::SolidAngle), "coating proposal uses solid angle");
        near(dot(unpack(direction), unpack(direction)), 1., "sampled direction normalized");
        if (inputs[i][1] == 1.f) {
            for (unsigned c = 0; c != 3; ++c) {
                const double rho[] = {.2, .5, .8};
                near(e[c], rho[c] / pi * std::exp(-inputs[i][2] * (1. / .8 + 1. / .6)),
                     "index-matched absorbing layer analytic solution", 1e-5);
            }
            near(e[3], .6 / pi, "index-matched proposal is cosine");
        }
    }
}

void smooth_limit_and_depth(Device &device) {
    constexpr unsigned per_eta = 4096, count = 4 * per_eta;
    Kernel1D kernel = [=](BufferRead<float4>, BufferWrite<float4> out) {
        auto id = dispatch_id().x;
        Var<float> eta = 1.01f;
        if_((id / per_eta) % 2u == 1u, [&] { eta.store(1.5f); });
        Var<float> alpha = .001f;
        if_(id >= 2u * per_eta, [&] { alpha.store(0.f); });
        const sowilo::dsl::BsdfParameters m{
            UInt{4u}, Float3{float3{.2f, .5f, .8f}}, Float3{float3{}}, alpha.load(), eta.load(), Float{.01f}};
        auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{-.8f, 0, .6f}};
        auto short_f = sowilo::dsl::coating::value(m, wo, wi, id, sowilo::dsl::TransportMode::Radiance, 2);
        auto long_f = sowilo::dsl::coating::value(m, wo, wi, id, sowilo::dsl::TransportMode::Radiance, 10);
        out.write(id * 2u, sowilo::dsl::pack(long_f, Float{0.f}));
        out.write(id * 2u + 1u, sowilo::dsl::pack(short_f, Float{0.f}));
    };
    auto output = run(device, kernel, std::vector<float4>{{}}, count, 2);
    std::array<std::array<double, 3>, 4> sum{}, first{};
    for (unsigned i = 0; i != count; ++i)
        for (unsigned c = 0; c != 3; ++c) {
            check(output[2 * i][c] >= output[2 * i + 1][c], "internal reflection adds nonnegative path contributions");
            sum[i / per_eta][c] += output[2 * i][c];
            first[i / per_eta][c] += output[2 * i + 1][c];
        }
    for (unsigned e = 0; e != 4; ++e)
        for (unsigned c = 0; c != 3; ++c) {
            const double rho[] = {.2, .5, .8};
            const double eta[] = {double(1.01f), 1.5};
            near(sum[e][c] / per_eta, smooth_layer(rho[c], eta[e % 2], .01, .8, .6),
                 "roughness approaches independent analytic smooth layered series", .035, .00015);
            check(sum[e][c] > first[e][c] * (e % 2 == 0 ? 1.001 : 1.05),
                  "model includes repeated internal reflection rather than a single interface blend");
        }
}

void reciprocity_and_energy(Device &device) {
    constexpr unsigned count = 8192;
    Kernel1D kernel = [](BufferRead<float4>, BufferWrite<float4> out) {
        auto id = dispatch_id().x;
        const sowilo::dsl::BsdfParameters m{
            UInt{4u}, Float3{float3{.2f, .5f, .8f}}, Float3{float3{}}, Float{.31622777f}, Float{1.5f}, Float{.01f}};
        auto wo = Float3{float3{.6f, 0, .8f}}, wi = Float3{float3{-.8f, 0, .6f}};
        auto forward = sowilo::dsl::coating::value(m, wo, wi, id, sowilo::dsl::TransportMode::Radiance);
        auto reverse = sowilo::dsl::coating::value(m, wi, wo, id + 0x71c3u, sowilo::dsl::TransportMode::Radiance);
        Var<sowilo::Surface> surface{
            Float3{float3{}}, Float3{float3{0, 0, 1}}, Float3{float3{0, 0, 1}}, wo, Float2{float2{}}, Float{0.f},
            Float{0.f}};
        surface.scattering_seed.store(id + 0x31415926u);
        Var<std::uint32_t> rng = sowilo::sampling::pcg_hash(id + 0xc1542u);
        auto component = sowilo::dsl::random(rng), u = sowilo::dsl::random(rng), v = sowilo::dsl::random(rng);
        auto sample = sowilo::dsl::coating::sample(m, surface.load(), component, u, v,
                                                   sowilo::dsl::TransportMode::Radiance, false, true);
        out.write(id * 3u, sowilo::dsl::pack(forward, Float{0.f}));
        out.write(id * 3u + 1u, sowilo::dsl::pack(reverse, Float{0.f}));
        out.write(id * 3u + 2u, sowilo::dsl::pack(sample.weight, sample.pdf.value));
    };
    auto output = run(device, kernel, std::vector<float4>{{}}, count, 3);
    std::array<double, 3> forward{}, reverse{}, energy{};
    unsigned nulls = 0;
    for (unsigned i = 0; i != count; ++i) {
        if (output[3 * i + 2][3] == 0.f) ++nulls;
        for (unsigned c = 0; c != 3; ++c) {
            check(std::isfinite(output[3 * i + 2][c]), "sampled coating weight is finite");
            forward[c] += output[3 * i][c];
            reverse[c] += output[3 * i + 1][c];
            energy[c] += output[3 * i + 2][c];
        }
    }
    for (unsigned c = 0; c != 3; ++c) {
        near(forward[c] / count, reverse[c] / count, "rough coated diffuse reciprocity in expectation", .035, .0002);
        check(energy[c] / count > .04 && energy[c] / count < 1.01, "white furnace energy stays below incident energy");
    }
    check(energy[0] < energy[1] && energy[1] < energy[2], "substrate reflectance monotonically affects energy");
    check(nulls > 0, "below-surface VNDF proposals retain their null probability");
    std::cout << "coated diffuse directional reflectance: " << energy[0] / count << ", " << energy[1] / count << ", "
              << energy[2] / count << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        exact_limits(device);
        smooth_limit_and_depth(device);
        reciprocity_and_energy(device);
        std::cout << checks << " coated diffuse physical and numerical checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
