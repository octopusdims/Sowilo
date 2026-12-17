#include "surface/matte.hpp"
#include "bsdf_test_support.hpp"
#include <utility>

namespace {
// Lambert's closed-form BSDF and its cosine proposal provide an independent
// radiance throughput check: f * abs(cos(theta)) / p == color.
Eval evaluate_matte(const Case &c, V wi) {
    const Frame frame{c.ns, c.wo};
    const auto co = dot(c.wo, frame.n), ci = dot(wi, frame.n);
    if (co <= 0 || ci <= 0 || !reflection_hemisphere(c, wi)) return {};
    return {c.color * (1. / pi), ci / pi};
}
V sample_matte(const Case &c) {
    const auto wi = Frame{c.ns, c.wo}.world(
        {std::sqrt(c.u) * std::cos(2. * pi * c.v), std::sqrt(c.u) * std::sin(2. * pi * c.v), std::sqrt(1. - c.u)});
    return reflection_hemisphere(c, wi) ? wi : V{};
}
void matte_values(Device &device) {
    auto inputs = cases(false);
    Case grazing;
    grazing.wi = rounded(norm({1, 0, 1e-9}));
    inputs.push_back(grazing); // Matte has no microfacet horizon cutoff.
    // Same smooth surface over two triangle orientations. Both directions
    // stay above both triangles. Only the adjoint depends on the triangle.
    Case tilted;
    tilted.ns = tilted.wi = rounded({.6, 0, .8});
    const auto forward = inputs.size();
    inputs.push_back(tilted);
    auto aligned = tilted;
    aligned.ng = aligned.ns;
    inputs.push_back(aligned);
    std::swap(tilted.wo, tilted.wi);
    inputs.push_back(tilted);
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.insert(data.end(), {pack(c.color, 0), pack(c.ng, 0), pack(c.ns, 0), pack(c.wo, c.u), pack(c.wi, c.v)});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto color = in.read(i * 5u), ng = in.read(i * 5u + 1u), ns = in.read(i * 5u + 2u);
        const auto wo = in.read(i * 5u + 3u), wi = in.read(i * 5u + 4u);
        const sowilo::dsl::BsdfParameters m{
            UInt{0u}, color.xyz(), Float3{float3{}}, Float{.2f}, Float{1.5f}, Float{1.f}};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     ng.xyz(),
                                     ns.xyz(),
                                     wo.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto e = sowilo::dsl::evaluate_matte(m, s, wi.xyz());
        const auto importance =
            sowilo::dsl::evaluate_matte(m, s, wi.xyz(), sowilo::dsl::TransportMode::Importance);
        const auto sample = sowilo::dsl::sample_matte(m, s, extract<3>(wo), extract<3>(wi));
        out.write(i * 5u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, sowilo::dsl::pack(sample.wi, sample.pdf.value));
        out.write(i * 5u + 2u, sowilo::dsl::pack(sample.weight, cast<float>(sample.pdf.measure)));
        out.write(i * 5u + 3u, make_float4(sowilo::dsl::shading_correction(s, wi.xyz()),
                                           sowilo::dsl::shading_correction(s, wi.xyz(),
                                                                           sowilo::dsl::TransportMode::Importance),
                                           cast<float>(e.pdf.measure), importance.pdf.value));
        out.write(i * 5u + 4u, sowilo::dsl::pack(importance.f, cast<float>(sample.flags)));
    };
    const auto values = run(device, kernel, data, static_cast<std::uint32_t>(inputs.size()), 5);
    // Forward si/gi = 1/.8, so/go = .8. Compare the two directions
    // in the geometric projected measure, independently of correction().
    const auto base = forward * 5;
    near(values[base][0], values[base + 5][0], "tilting the triangle preserves Lambert radiance");
    near(values[base + 4][0], values[base][0] * .64, "tilted Lambert importance factor");
    near(values[base][0] / .8, values[base + 14][0] * .8, "reversed Lambert adjoint");
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &c = inputs[k];
        const auto expected = evaluate_matte(c, c.wi);
        const auto got = values[k * 5], sampled = values[k * 5 + 1], sampled_weight = values[k * 5 + 2];
        const auto extras = values[k * 5 + 3], importance = values[k * 5 + 4];
        const auto label = "matte " + std::to_string(k);
        if (!reflection_hemisphere(c, c.wi))
            check(got[0] == 0.f && got[1] == 0.f && got[2] == 0.f && got[3] == 0.f &&
                      extras[2] == float(sowilo::dsl::PdfMeasure::None),
                  label + " geometric transmission must have zero f and no PDF");
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(got[channel], expected.f[channel], label + " eval f");
            near(importance[channel], expected.pdf > 0 ? c.color[channel] * correction(c, c.wi, true) / pi : 0.,
                 label + " importance f");
        }
        near(got[3], expected.pdf, label + " cosine pdf", 3e-4, 1e-11);
        near(extras[3], expected.pdf, label + " mode-independent PDF", 3e-4, 1e-11);
        check(extras[2] == (expected.pdf > 0 ? float(sowilo::dsl::PdfMeasure::SolidAngle)
                                             : float(sowilo::dsl::PdfMeasure::None)),
              label + " eval measure");
        near(extras[0], 1., label + " radiance correction");
        near(extras[1], correction(c, c.wi, true), label + " importance correction");
        const auto reference_direction = sample_matte(c);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(sampled[channel], reference_direction[channel], label + " sampled direction", 1e-4, 2e-5);
        const auto direction = unpack(sampled);
        if (dot(reference_direction, reference_direction) == 0.)
            check(sampled[0] == 0.f && sampled[1] == 0.f && sampled[2] == 0.f && sampled[3] == 0.f &&
                      sampled_weight[0] == 0.f && sampled_weight[1] == 0.f && sampled_weight[2] == 0.f &&
                      sampled_weight[3] == float(sowilo::dsl::PdfMeasure::None),
                  label + " rejected proposal must remain a null sample");
        else
            check(reflection_hemisphere(c, direction),
                  label + " accepted sample must reflect about the geometric surface");
        near(dot(direction, direction), dot(reference_direction, reference_direction) > 0 ? 1. : 0.,
             label + " unit or null sample", 1e-5);
        const auto reference_sample = evaluate_matte(c, direction);
        for (unsigned channel = 0; channel < 3; ++channel) {
            const auto weight = reference_sample.pdf > 0 ? reference_sample.f[channel] *
                                                               std::abs(dot(direction, c.ns)) / reference_sample.pdf
                                                         : 0.;
            near(sampled_weight[channel], weight, label + " sample/evaluate throughput weight");
        }
        near(sampled[3], reference_sample.pdf, label + " sample/evaluate pdf");
        check(sampled_weight[3] ==
                  (sampled[3] > 0 ? float(sowilo::dsl::PdfMeasure::SolidAngle) : float(sowilo::dsl::PdfMeasure::None)),
              label + " sample measure");
        check(importance[3] == (sampled[3] > 0 ? float(sowilo::dsl::ScatterFlags::Reflection)
                                               : float(sowilo::dsl::ScatterFlags::None)),
              label + " matte reflection event flags");
        if (sampled[3] > 0) {
            for (unsigned channel = 0; channel < 3; ++channel)
                near(sampled_weight[channel], c.color[channel], label + " Lambert throughput");
        }
    }
}
void pdf_values(Device &device) {
    const std::vector<float4> input{{1, 2, 3, 0},
                                    {0, 2, 3, 0},
                                    {-1, 2, 3, 0},
                                    {1e30f, 2e30f, 3, 0},
                                    {std::numeric_limits<float>::infinity(), 2, 3, 0},
                                    {std::numeric_limits<float>::quiet_NaN(), 2, 3, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto a = sowilo::dsl::solid_angle_pdf(extract<0>(x)), b = sowilo::dsl::solid_angle_pdf(extract<1>(x));
        const auto area = sowilo::dsl::area_pdf(extract<1>(x));
        const auto discrete = sowilo::dsl::discrete_pdf(extract<1>(x));
        const auto converted = sowilo::dsl::area_to_solid_angle(area, Float{4.f}, Float{.5f});
        const auto invalid = sowilo::dsl::area_to_solid_angle(a, Float{4.f}, Float{.5f});
        const auto grazing = sowilo::dsl::area_to_solid_angle(area, Float{4.f}, Float{0.f});
        out.write(i * 2u, make_float4(sowilo::dsl::power_heuristic(a, b), sowilo::dsl::power_heuristic(a, area),
                                      sowilo::dsl::power_heuristic(a, discrete), cast<float>(a.measure)));
        out.write(i * 2u + 1u,
                  make_float4(converted.value, cast<float>(converted.measure), invalid.value, grazing.value));
    };
    const auto actual = run(device, kernel, input, static_cast<std::uint32_t>(input.size()), 2);
    for (unsigned k = 0; k < input.size(); ++k) {
        const auto valid = std::isfinite(input[k][0]) && input[k][0] > 0;
        near(actual[k * 2][0], valid ? .2 : 0., "compatible PDF MIS");
        near(actual[k * 2][1], valid ? 1. : 0., "area PDF must not compete with directional PDF");
        near(actual[k * 2][2], valid ? 1. : 0., "discrete PDF must not compete with directional PDF");
        near(actual[k * 2][3],
             valid ? double(sowilo::dsl::PdfMeasure::SolidAngle) : double(sowilo::dsl::PdfMeasure::None),
             "PDF invalid density measure");
        near(actual[k * 2 + 1][0], double(input[k][1]) * 8., "area to solid-angle Jacobian");
        near(actual[k * 2 + 1][1], double(sowilo::dsl::PdfMeasure::SolidAngle), "converted PDF measure");
        check(actual[k * 2 + 1][2] == 0 && actual[k * 2 + 1][3] == 0, "invalid PDF conversion accepted");
    }
}

void scattering_contract(Device &device) {
    const std::vector<float4> input{{.25f, 0, 0, 0},
                                    {1, 0, 0, 0},
                                    {1.5f, 0, 0, 0},
                                    {0, 0, 0, 0},
                                    {-1, 0, 0, 0},
                                    {std::numeric_limits<float>::infinity(), 0, 0, 0},
                                    {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto probability = extract<0>(in.read(i));
        const Float3 direction = float3{0, .6f, .8f}, coefficient = float3{.2f, .4f, .8f};
        const sowilo::dsl::Surface surface{Float3{float3{}},
                                           Float3{float3{0, 0, 1}},
                                           Float3{float3{0, 0, 1}},
                                           Float3{float3{0, 0, 1}},
                                           Float2{float2{}},
                                           Float{0.f},
                                           Float{0.f}};
        const auto delta =
            sowilo::dsl::discrete_scatter(direction, coefficient, probability, sowilo::dsl::ScatterFlags::Reflection);
        const sowilo::dsl::Evaluation evaluation{coefficient, sowilo::dsl::solid_angle_pdf(probability)};
        const auto continuous =
            sowilo::dsl::continuous_scatter(evaluation, surface, direction, sowilo::dsl::ScatterFlags::Reflection);
        const auto rejected = sowilo::dsl::continuous_scatter(
            sowilo::dsl::Evaluation{coefficient, sowilo::dsl::discrete_pdf(probability)}, surface, direction,
            sowilo::dsl::ScatterFlags::Reflection);
        const auto null = sowilo::dsl::null_scatter();
        const auto transmission =
            sowilo::dsl::discrete_scatter(-direction, coefficient, Float{1.f}, sowilo::dsl::ScatterFlags::Transmission);
        const sowilo::dsl::Scatter area_sample{direction, coefficient, sowilo::dsl::area_pdf(Float{.5f}),
                                               UInt{static_cast<std::uint32_t>(sowilo::dsl::ScatterFlags::Reflection)},
                                               Float{1.f}};
        const auto light_pdf = sowilo::dsl::solid_angle_pdf(Float{.5f});
        out.write(i * 8u, sowilo::dsl::pack(delta.weight, delta.pdf.value));
        out.write(i * 8u + 1u, sowilo::dsl::pack(continuous.weight, continuous.pdf.value));
        out.write(i * 8u + 2u, make_float4(cast<float>(delta.flags), cast<float>(delta.pdf.measure),
                                           cast<float>(sowilo::dsl::valid_scatter_pdf(delta)),
                                           sowilo::dsl::power_heuristic(delta.pdf, light_pdf)));
        out.write(i * 8u + 3u, make_float4(cast<float>(continuous.flags), cast<float>(continuous.pdf.measure),
                                           cast<float>(sowilo::dsl::valid_scatter_pdf(continuous)),
                                           sowilo::dsl::power_heuristic(light_pdf, delta.pdf)));
        out.write(i * 8u + 4u, sowilo::dsl::pack(null.weight, cast<float>(sowilo::dsl::valid_scatter_pdf(null))));
        out.write(i * 8u + 5u, sowilo::dsl::pack(rejected.weight, cast<float>(rejected.pdf.measure)));
        out.write(i * 8u + 6u, make_float4(cast<float>(sowilo::dsl::valid_scatter_pdf(area_sample)),
                                           cast<float>(sowilo::dsl::is_delta(continuous)),
                                           cast<float>(sowilo::dsl::transmits(transmission)),
                                           cast<float>(sowilo::dsl::is_delta(transmission))));
        out.write(i * 8u + 7u,
                  make_float4(extract<0>(null.wi), cast<float>(null.flags), cast<float>(sowilo::dsl::is_delta(null)),
                              cast<float>(sowilo::dsl::is_delta(delta))));
    };
    const auto values = run(device, kernel, input, static_cast<std::uint32_t>(input.size()), 8);
    for (unsigned i = 0; i < input.size(); ++i) {
        const double probability = input[i][0];
        const bool density_valid = std::isfinite(probability) && probability > 0.;
        const bool delta_valid = density_valid && probability <= 1.;
        const auto delta = values[i * 8], continuous = values[i * 8 + 1];
        const auto delta_meta = values[i * 8 + 2], continuous_meta = values[i * 8 + 3];
        const std::array coefficients{.2f, .4f, .8f};
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(delta[channel], delta_valid ? coefficients[channel] / probability : 0., "delta branch weight");
            if (delta_valid)
                near(probability * delta[channel], coefficients[channel],
                     "delta expected contribution includes branch probability once");
            near(continuous[channel], density_valid ? coefficients[channel] * double(.8f) / probability : 0.,
                 "continuous weight includes cosine and density once");
        }
        near(delta[3], delta_valid ? probability : 0., "delta probability range");
        near(continuous[3], density_valid ? probability : 0., "solid-angle density can exceed one");
        check(delta_meta[0] == (delta_valid ? float(sowilo::dsl::ScatterFlags::Reflection) : 0.f) &&
                  delta_meta[1] ==
                      (delta_valid ? float(sowilo::dsl::PdfMeasure::Discrete) : float(sowilo::dsl::PdfMeasure::None)) &&
                  delta_meta[2] == float(delta_valid),
              "delta reflection retains its flag and discrete probability");
        check(continuous_meta[0] == (density_valid ? 1.f : 0.f) &&
                  continuous_meta[1] == (density_valid ? float(sowilo::dsl::PdfMeasure::SolidAngle)
                                                       : float(sowilo::dsl::PdfMeasure::None)) &&
                  continuous_meta[2] == float(density_valid),
              "continuous flags require a solid-angle density");
        near(delta_meta[3], delta_valid ? 1. : 0., "delta event does not compete with a continuous light PDF");
        near(continuous_meta[3], 1., "continuous light PDF does not compete with a delta event");
        for (unsigned channel = 0; channel < 4; ++channel) {
            near(values[i * 8 + 4][channel], 0., "null event has finite zero weight and no valid PDF");
            near(values[i * 8 + 5][channel], 0., "continuous helper rejects discrete measures");
        }
        check(values[i * 8 + 6] == float4{0, 0, 1, 1},
              "area measure rejected; continuous reflection and delta transmission classified by measure");
        check(values[i * 8 + 7] == float4{0, 0, 0, float(delta_valid)},
              "null is not delta; discrete reflection is delta independently of flags");
    }
}

void scatter_eta(Device &device) {
    const std::vector<float4> input{{1.5f, 0, 0, 0}, {1.f / 1.5f, 0, 0, 0}, {1.f, 0, 0, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto eta = extract<0>(in.read(i));
        const Float3 direction = float3{0, .6f, .8f}, coefficient = float3{.2f, .4f, .8f};
        const sowilo::dsl::Surface surface{Float3{float3{}},
                                           Float3{float3{0, 0, 1}},
                                           Float3{float3{0, 0, 1}},
                                           Float3{float3{0, 0, 1}},
                                           Float2{float2{}},
                                           Float{0.f},
                                           Float{0.f}};
        const sowilo::dsl::Evaluation evaluation{coefficient, sowilo::dsl::solid_angle_pdf(Float{.5f})};
        const auto reflection =
            sowilo::dsl::discrete_scatter(direction, coefficient, Float{.4f}, sowilo::dsl::ScatterFlags::Reflection);
        const auto transmission = sowilo::dsl::discrete_scatter(-direction, coefficient, Float{.6f},
                                                                sowilo::dsl::ScatterFlags::Transmission, eta);
        const auto continuous =
            sowilo::dsl::continuous_scatter(evaluation, surface, direction, sowilo::dsl::ScatterFlags::Reflection);
        const auto invalid = sowilo::dsl::discrete_scatter(direction, coefficient, Float{0.f},
                                                           sowilo::dsl::ScatterFlags::Transmission, eta);
        out.write(i, make_float4(reflection.eta, transmission.eta, continuous.eta, invalid.eta));
    };
    const auto values = run(device, kernel, input, static_cast<std::uint32_t>(input.size()), 1);
    for (unsigned i = 0; i < input.size(); ++i) {
        near(values[i][0], 1., "reflection keeps relative IOR 1");
        near(values[i][1], input[i][0], "transmission records eta_t/eta_i");
        near(values[i][2], 1., "continuous events do not change the medium IOR");
        near(values[i][3], 1., "rejected discrete events keep the null relative IOR");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        pdf_values(device);
        scattering_contract(device);
        scatter_eta(device);
        matte_values(device);
        std::cout << checks << " matte and typed PDF numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
