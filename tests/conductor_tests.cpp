#include "surface/conductor.hpp"
#include "bsdf_test_support.hpp"
#include <complex>

namespace {

// Independent FP64 complex Snell/Fresnel evaluation, rather than the real
// arithmetic rearrangement used by the DSL implementation.
double complex_fresnel(double cosine, double eta, double k) {
    const std::complex<double> index{eta, k};
    const auto ct = std::sqrt(1. - (1. - cosine * cosine) / (index * index));
    const auto rs = (cosine - index * ct) / (cosine + index * ct);
    const auto rp = (index * cosine - ct) / (index * cosine + ct);
    return .5 * (std::norm(rs) + std::norm(rp));
}

double masking_lambda(V w, double alpha) {
    return .5 * (std::sqrt(1. + alpha * alpha * (w.x * w.x + w.y * w.y) / (w.z * w.z)) - 1.);
}

Eval reference(const Case &c, V wi, bool importance = false) {
    if (c.alpha <= 0. || !reflection_hemisphere(c, wi)) return {};
    const Frame frame{c.ns, c.wo};
    const auto wo = frame.local(c.wo), incoming = frame.local(wi);
    if (wo.z <= 1e-8 || incoming.z <= 1e-8) return {};
    const auto wm = norm(wo + incoming);
    const auto a2 = c.alpha * c.alpha;
    const auto denominator = (wm.x * wm.x + wm.y * wm.y) / a2 + wm.z * wm.z;
    const auto d = 1. / (pi * a2 * denominator * denominator);
    const auto lambda_o = masking_lambda(wo, c.alpha);
    const auto g = 1. / (1. + lambda_o + masking_lambda(incoming, c.alpha));
    const auto factor = d * g / (4. * wo.z * incoming.z) * correction(c, wi, importance);
    const auto cosine = std::clamp(dot(wo, wm), 0., 1.);
    return {{factor * complex_fresnel(cosine, c.color.x, c.absorption.x),
             factor * complex_fresnel(cosine, c.color.y, c.absorption.y),
             factor * complex_fresnel(cosine, c.color.z, c.absorption.z)},
            d / (4. * wo.z * (1. + lambda_o))};
}

Case metal() {
    Case c;
    c.kind = 2;
    c.color = rounded({.2, .9, 1.1});
    c.absorption = rounded({3., 2., 1.5});
    return c;
}

// Double precision reference using complex Snell angles and an explicit
// sum of the two polarized interface amplitudes.
double film_reference(double c, double n, double t, double lambda) {
    const std::complex<double> substrate{1., 2.};
    const double s2 = 1. - c * c;
    const double cf = std::sqrt(1. - s2 / (n * n));
    const auto cs = std::sqrt(1. - s2 / (substrate * substrate));
    const auto phase = std::polar(1., 4. * std::numbers::pi * t * n * cf / lambda);
    auto combine = [&](double top, std::complex<double> bottom) {
        return std::norm((top + bottom * phase) / (1. + top * bottom * phase));
    };
    const auto s = combine((c - n * cf) / (c + n * cf), (n * cf - substrate * cs) / (n * cf + substrate * cs));
    const auto p = combine((n * c - cf) / (n * c + cf), (substrate * cf - n * cs) / (substrate * cf + n * cs));
    return .5 * (s + p);
}

void interference(Device &device) {
    std::vector<float4> inputs;
    for (float c : {.002f, .15f, .5f, .77f, 1.f})
        for (float n : {1.f, 1.13f, 1.5f})
            for (float t : {0.f, 93.f, 300.f, 850.f})
                for (float nm : {0.f, 410.f, 532.f, 673.f}) inputs.push_back({c, n, t, nm});
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto v = in.read(i);
        Var<sowilo::BsdfParameters> m;
        m.color = float3{1, 1, 1};
        m.absorption = float3{2, 2, 2};
        m.film = sowilo::dsl::make_float3(v.y, v.z, v.w);
        out.write(i, sowilo::dsl::pack(sowilo::dsl::conductor_reflection(v.x, m), 1.f));
    };
    const auto values = run(device, kernel, inputs, static_cast<unsigned>(inputs.size()), 1);
    constexpr double rgb[] = {610., 550., 460.};
    for (unsigned i = 0; i < inputs.size(); ++i) {
        const auto &v = inputs[i];
        for (unsigned j = 0; j < 3; ++j) {
            const auto reference = film_reference(v[0], v[1], v[2], v[3] > 0 ? v[3] : rgb[j]);
            near(values[i][j], reference, "film vs complex Fresnel", 1e-4, 1e-5);
            check(values[i][j] >= 0 && values[i][j] <= 1, "passive film");
        }
    }
}

void numerical_values(Device &device) {
    std::vector<Case> inputs;
    auto append = [&](Case c) {
        c.ng = rounded(c.ng);
        c.ns = rounded(c.ns);
        c.wo = rounded(c.wo);
        c.wi = rounded(c.wi);
        c.alpha = float(c.alpha);
        c.u = float(c.u);
        c.v = float(c.v);
        inputs.push_back(c);
    };
    append(metal());
    auto c = metal();
    c.alpha = 0.;
    append(c); // Exact smooth limit stays discrete.
    c.alpha = -1.;
    append(c); // Defensive rejection of invalid DSL parameters.
    c = metal();
    c.wo = {1, 0, 0};
    append(c);
    c = metal();
    c.wi = {1, 0, 0};
    append(c);
    c = metal();
    c.wi = {0, 0, -1};
    append(c);
    c = metal();
    c.alpha = 1.;
    c.u = .99;
    append(c); // VNDF null proposal.
    c = metal();
    c.alpha = .001;
    c.wi = c.wo;
    c.u = .01;
    append(c);
    c = metal();
    c.wo = {0, 0, -1};
    c.wi = norm({.3, -.2, -1});
    append(c);
    c = metal();
    c.ns = norm({.35, .1, 1});
    c.wo = norm({.1, .4, 1});
    c.wi = norm({-.1, .1, 1});
    append(c);
    c = metal();
    c.ns = {.8, 0, .6};
    c.wi = {.8, 0, -.6};
    c.u = 0.;
    append(c);
    c.wo = c.wo * -1.;
    c.wi = c.wi * -1.;
    append(c);
    std::mt19937 rng{34531};
    auto uniform = [&] { return (double(rng() >> 8) + .5) / 16777216.; };
    for (unsigned k = 0; k != 128; ++k) {
        c = metal();
        c.alpha = .015 + .98 * uniform();
        c.ns = norm({.4 * (uniform() - .5), .4 * (uniform() - .5), 1.});
        c.wo = norm({uniform() - .5, uniform() - .5, .05 + uniform()});
        c.wi = norm({uniform() - .5, uniform() - .5, .05 + uniform()});
        c.u = uniform();
        c.v = uniform();
        append(c);
    }
    std::vector<float4> data;
    for (const auto &input : inputs) {
        data.insert(data.end(), {pack(input.color, input.alpha), pack(input.absorption, input.u),
                                 pack(input.ng, input.v), pack(input.ns, 0), pack(input.wo, 0), pack(input.wi, 0)});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto index = dispatch_id().x;
        const auto eta = in.read(index * 6u), k = in.read(index * 6u + 1u), ng = in.read(index * 6u + 2u);
        const auto ns = in.read(index * 6u + 3u), wo = in.read(index * 6u + 4u), wi = in.read(index * 6u + 5u);
        const sowilo::dsl::BsdfParameters m{
            UInt{2u}, eta.xyz(), k.xyz(), extract<3>(eta), Float{1.f}, Float{0.f}};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     ng.xyz(),
                                     ns.xyz(),
                                     wo.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto e = sowilo::dsl::evaluate_conductor(m, s, wi.xyz());
        const auto importance =
            sowilo::dsl::evaluate_conductor(m, s, wi.xyz(), sowilo::dsl::TransportMode::Importance);
        const auto sample = sowilo::dsl::sample_conductor(m, s, Float{.7f}, extract<3>(k), extract<3>(ng));
        out.write(index * 5u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(index * 5u + 1u, sowilo::dsl::pack(importance.f, importance.pdf.value));
        out.write(index * 5u + 2u, sowilo::dsl::pack(sample.wi, sample.pdf.value));
        out.write(index * 5u + 3u, sowilo::dsl::pack(sample.weight, cast<float>(sample.pdf.measure)));
        out.write(index * 5u + 4u, make_float4(cast<float>(sample.flags), sample.eta,
                                               cast<float>(sowilo::dsl::is_delta(sample)), cast<float>(e.pdf.measure)));
    };
    const auto values = run(device, kernel, data, static_cast<unsigned>(inputs.size()), 5);
    unsigned nulls = 0, valid = 0;
    for (unsigned i = 0; i != inputs.size(); ++i) {
        const auto &input = inputs[i];
        const auto e = reference(input, input.wi), importance = reference(input, input.wi, true);
        const auto evaluated = values[5 * i], evaluated_importance = values[5 * i + 1];
        const auto sampled = values[5 * i + 2], weight = values[5 * i + 3], meta = values[5 * i + 4];
        const auto label = "conductor " + std::to_string(i);
        for (unsigned channel = 0; channel != 3; ++channel) {
            near(evaluated[channel], e.f[channel], label + " complex Fresnel GGX evaluation");
            near(evaluated_importance[channel], importance.f[channel], label + " importance correction");
        }
        near(evaluated[3], e.pdf, label + " VNDF reflection density");
        near(evaluated_importance[3], e.pdf, label + " mode independent density");
        check(meta[3] == float(e.pdf > 0 ? sowilo::dsl::PdfMeasure::SolidAngle : sowilo::dsl::PdfMeasure::None),
              label + " evaluation measure");
        near(meta[1], 1., label + " opaque eta");
        if (input.alpha == 0) {
            check(meta[2] == 1 && weight[3] == float(sowilo::dsl::PdfMeasure::Discrete),
                  label + " exact zero roughness is delta");
            near(sampled[3], 1., label + " smooth probability");
            for (unsigned channel = 0; channel != 3; ++channel)
                near(weight[channel], complex_fresnel(1., input.color[channel], input.absorption[channel]),
                     label + " smooth Fresnel");
            continue;
        }
        check(meta[2] == 0, label + " finite roughness is continuous or null");
        if (sampled[3] == 0) {
            ++nulls;
            check(weight[0] == 0 && weight[1] == 0 && weight[2] == 0 && sampled[0] == 0 && sampled[1] == 0 &&
                      sampled[2] == 0 && meta[0] == 0 && weight[3] == float(sowilo::dsl::PdfMeasure::None),
                  label + " invalid proposal is null");
            continue;
        }
        ++valid;
        const auto direction = unpack(sampled);
        near(dot(direction, direction), 1., label + " normalized sample");
        check(reflection_hemisphere(input, direction), label + " sample stays on geometric hemisphere");
        check(meta[0] == float(sowilo::dsl::ScatterFlags::Reflection) &&
                  weight[3] == float(sowilo::dsl::PdfMeasure::SolidAngle),
              label + " reflection classification");
        const auto at_sample = reference(input, direction);
        near(sampled[3], at_sample.pdf, label + " sample PDF", 2e-3);
        for (unsigned channel = 0; channel != 3; ++channel)
            near(weight[channel], at_sample.f[channel] * std::abs(dot(input.ns, direction)) / at_sample.pdf,
                 label + " sample weight", 2e-3);
    }
    check(nulls > 0 && valid > 0, "rough conductor exercises both accepted and null samples");
}

void integrated_energy_and_density(Device &device) {
    constexpr unsigned resolution = 96, samples = resolution * resolution;
    std::vector<Case> materials;
    for (double cosine : {1., .2})
        for (double alpha : {.2, .6, 1.}) {
            auto c = metal();
            c.alpha = float(alpha);
            c.wo = rounded({std::sqrt(1. - cosine * cosine), 0, cosine});
            materials.push_back(c);
        }
    std::vector<float4> data;
    for (const auto &m : materials)
        for (unsigned y = 0; y != resolution; ++y)
            for (unsigned x = 0; x != resolution; ++x) {
                data.emplace_back((x + .5f) / resolution, (y + .5f) / resolution, float(m.alpha), 0.f);
                data.push_back(pack(m.wo, 0));
            }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto draws = in.read(i * 2u), wo = in.read(i * 2u + 1u);
        const sowilo::dsl::BsdfParameters m{
            UInt{2u},  Float3{float3{.2f, .9f, 1.1f}}, Float3{float3{3.f, 2.f, 1.5f}}, extract<2>(draws), Float{1.f},
            Float{0.f}};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     Float3{float3{0, 0, 1}},
                                     Float3{float3{0, 0, 1}},
                                     wo.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto sample = sowilo::dsl::sample_conductor(m, s, Float{.5f}, extract<0>(draws), extract<1>(draws));
        out.write(i, sowilo::dsl::pack(sample.weight, cast<float>(sowilo::dsl::valid_scatter_pdf(sample))));
    };
    const auto result = run(device, kernel, data, static_cast<unsigned>(materials.size()) * samples, 1);
    for (unsigned k = 0; k != materials.size(); ++k) {
        const auto &m = materials[k];
        V mean{};
        unsigned accepted = 0;
        for (unsigned n = 0; n != samples; ++n) {
            const auto weight = result[k * samples + n];
            for (unsigned channel = 0; channel != 3; ++channel)
                check(std::isfinite(weight[channel]) && weight[channel] >= 0 && weight[channel] <= 1.0001f,
                      "single-scattering unperturbed conductor has bounded nonnegative throughput");
            mean = mean + unpack(weight) * (1. / samples);
            accepted += weight[3] != 0;
        }
        // Integrate over solid angle, independently of VNDF sample generation.
        // Comparing the PDF mass with the accepted sample fraction catches a
        // missing Jacobian, NDF/VNDF mixup and accidental null renormalization.
        constexpr unsigned nz = 512, nphi = 256;
        V integral{};
        double mass = 0.;
        for (unsigned z = 0; z != nz; ++z)
            for (unsigned p = 0; p != nphi; ++p) {
                const auto cosine = (z + .5) / nz, phi = 2. * pi * (p + .5) / nphi;
                const auto sine = std::sqrt(1. - cosine * cosine);
                const auto e = reference(m, {sine * std::cos(phi), sine * std::sin(phi), cosine});
                integral = integral + e.f * (cosine * 2. * pi / (nz * nphi));
                mass += e.pdf * 2. * pi / (nz * nphi);
            }
        for (unsigned channel = 0; channel != 3; ++channel) {
            near(mean[channel], integral[channel], "sampling estimates the independently integrated BRDF", 0., .003);
            check(mean[channel] <= 1., "conductor energy conservation");
        }
        near(double(accepted) / samples, mass, "VNDF accepted probability matches unnormalized density integral", 0.,
             .006);
        if (m.alpha >= .6) check(accepted < samples, "rough samples must preserve below-surface null probability");
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        interference(device);
        numerical_values(device);
        integrated_energy_and_density(device);
        std::cout << checks << " rough conductor numeric, PDF and energy checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
