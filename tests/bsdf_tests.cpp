#include "surface/bsdf.hpp"
#include "bsdf_test_support.hpp"

namespace {
void shader_math_contract(Device &device) {
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto v = in.read(i);
        const auto direction = normalize_safe(v.xyz(), 1e-30f);
        out.write(i, sowilo::dsl::pack(direction, runes::dsl::abs(v.w)));
    };
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const auto result = run(device, kernel, {{0, 0, 0, -0.f}, {1e-18f, 0, 0, -inf}, {0, 3, 4, nan}, {0, 0, 0, tiny}},
                            4u, 1u);
    for (unsigned i = 0; i < 3; ++i) check(result[0][i] == 0.f, "zero normal became nonzero");
    check(result[0][3] == 0.f && !std::signbit(result[0][3]), "abs(-0) must return positive zero");
    near(result[1][0], .001, "squared length threshold for normalization");
    check(result[1][3] == inf, "negative infinity was not made positive");
    near(result[2][1], .6, "normalized direction y");
    near(result[2][2], .8, "normalized direction z");
    check(std::isnan(result[2][3]), "abs must propagate NaN");
    check(result[3][3] == tiny, "abs must preserve positive subnormals");
}

void named_record_contract(Device &device) {
    Kernel1D kernel = [](BufferRead<float4>, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<sowilo::BsdfParameters> material{UInt{0u}, Float3{float3{.2f, .4f, .8f}}};
        Var<sowilo::Surface> surface{float3{}, float3{0, 0, 1}, float3{0, 0, 1}, float3{0, 0, 1}};
        const auto original_material = material.load();
        const auto original_surface = surface.load();
        const DispatchCandidates candidates{std::array{0u}};
        const Float u{.3f}, v{.7f};
        const auto first =
            sample_bsdf(original_material, original_surface, u, u, v, TransportMode::Radiance, candidates);
        material.color.store(float3{.8f, .1f, .2f});
        surface.ns.store(float3{0, 0, -1});
        const auto repeated =
            sample_bsdf(original_material, original_surface, u, u, v, TransportMode::Radiance, candidates);
        const auto direct = sample_matte(original_material, original_surface, u, v);
        out.write(id * 6u, sowilo::dsl::pack(first.weight, first.pdf.value));
        out.write(id * 6u + 1u, sowilo::dsl::pack(repeated.weight, repeated.pdf.value));
        out.write(id * 6u + 2u, sowilo::dsl::pack(direct.weight, direct.pdf.value));
        material.kind.store(999u);
        const auto missing = sample_bsdf(material.load(), surface.load(), u, u, v, TransportMode::Radiance, candidates);
        const auto evaluation =
            evaluate_bsdf(material.load(), surface.load(), first.wi, TransportMode::Radiance, candidates);
        out.write(id * 6u + 3u, sowilo::dsl::pack(missing.weight, missing.eta));
        out.write(id * 6u + 4u, make_float4(missing.pdf.value, cast<float>(missing.pdf.measure),
                                            cast<float>(missing.flags), evaluation.pdf.value));
        out.write(id * 6u + 5u, sowilo::dsl::pack(evaluation.f, cast<float>(evaluation.pdf.measure)));
    };
    const auto values = run(device, kernel, {{}}, 1u, 6u);
    for (unsigned lane = 0; lane != 4; ++lane) {
        check(values[0][lane] == values[1][lane], "later material/normal updates changed a saved BSDF value");
        check(values[1][lane] == values[2][lane], "named callable changed matte throughput or PDF");
        check(values[3][lane] == (lane == 3 ? 1.f : 0.f), "unknown BSDF tag changed null scatter defaults");
        check(values[4][lane] == 0.f && values[5][lane] == 0.f, "unknown BSDF tag acquired a PDF or evaluation");
    }
}

void thin_glass_table(Device &device) {
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        constexpr auto tag = sowilo::material_tag(sowilo::MaterialKind::ThinDielectric);
        const DispatchCandidates thin_only{std::array{tag}};
        const BsdfParameters material{sowilo::BsdfParameters{.kind = tag, .eta = 1.5f}};
        const auto i = dispatch_id().x;
        const auto draw = in.read(i);
        const Surface surface{Float3{float3{}}, Float3{float3{0, 0, 1}}, draw.xyz(), Float3{float3{0, 0, 1}}};
        const auto scatter = sample_bsdf(material, surface, draw.w, draw.x, draw.y,
                                         TransportMode::Importance, thin_only);
        const auto eval = evaluate_bsdf(material, surface, scatter.wi, TransportMode::Importance, thin_only);
        out.write(i * 2u, make_float4(scatter.wi.z, scatter.pdf.value, eval.f.x, eval.pdf.value));
        out.write(i * 2u + 1u, sowilo::dsl::pack(scatter.weight, scatter.eta));
    };
    check(!kernel.build_error() && kernel.ast_function().calls.size() == 1,
          "thin dielectric must only register a sampler");
    const auto values = run(device, kernel, {{0, 0, 1, 0}, {0, 0, 1, .9f}, {.6f, 0, .8f, 0}, {.6f, 0, .8f, .9f}},
                            4u, 2u);
    near(values[0][0], 1., "thin glass reflected direction");
    near(values[2][0], -1., "thin glass transmitted direction");
    // At ns=(.6,0,.8) reflection preserves the shading cosine and
    // changes the geometric cosine from 1 to 2*.8*.8 - 1 = .28.
    near(values[4][0], .28, "tilted thin glass reflected direction");
    near(values[5][0], .28, "tilted delta reflection importance weight");
    near(values[6][0], -1., "tilted thin glass straight-through direction");
    near(values[7][0], 1., "straight-through importance weight");
    for (unsigned i : {0u, 4u})
        near(values[i][1] + values[i + 2][1], 1., "thin glass discrete probabilities");
    for (unsigned i = 0; i < values.size(); i += 2) {
        const auto &v = values[i];
        check(v[2] == 0.f && v[3] == 0.f, "thin glass acquired a continuous evaluation");
        near(values[i + 1][3], 1., "thin glass relative IOR");
    }
}

// Independent FP64 reference for dielectric Fresnel, GGX VNDF and coated diffuse scattering.
double fresnel(double c, double eta) {
    c = std::clamp(c, 0., 1.);
    const auto sine_t = std::sqrt(std::max(0., 1. - c * c)) / eta;
    if (sine_t >= 1.) return 1.;
    const auto ct = std::sqrt(std::max(0., 1. - sine_t * sine_t));
    const auto rs = (eta * c - ct) / (eta * c + ct);
    const auto rp = (c - eta * ct) / (c + eta * ct);
    return .5 * (rs * rs + rp * rp);
}
double fresnel_integral(double eta) {
    const auto inv = 1. / eta;
    const auto fit = eta >= 1. ? -1.4399 * inv * inv + .7099 * inv + .6681 + .0636 * eta
                               : -.4399 + .7099 * inv - .3319 * inv * inv + .0636 * inv * inv * inv;
    return std::clamp(fit, 0., .999);
}
double lambda(V w, double alpha) {
    if (std::abs(w.z) <= 1e-8) return std::numeric_limits<double>::infinity();
    return .5 * (std::sqrt(1. + alpha * alpha * (w.x * w.x + w.y * w.y) / (w.z * w.z)) - 1.);
}
double distribution(V wm, double alpha) {
    if (wm.z <= 0.) return 0.;
    const auto d = (wm.x * wm.x + wm.y * wm.y) / (alpha * alpha) + wm.z * wm.z;
    return 1. / (pi * alpha * alpha * d * d);
}
double substrate_probability(const Case &c, double co) {
    const auto f = fresnel(co, c.eta);
    const auto average_transmittance =
        std::exp(-2. * (c.absorption.x + c.absorption.y + c.absorption.z) / 3. * c.thickness);
    const auto diffuse = std::max(0., (c.color.x + c.color.y + c.color.z) / 3. * average_transmittance * (1. - f));
    return diffuse + f > 0 ? diffuse / (diffuse + f) : 0.;
}
Eval evaluate(const Case &c, V wi) {
    if (c.kind > 1 || !reflection_hemisphere(c, wi)) return {};
    const Frame frame{c.ns, c.wo};
    const auto o = frame.local(c.wo), i = frame.local(wi);
    if (o.z <= 1e-8 || i.z <= 1e-8) return {};
    if (c.kind == 0) return {c.color * (1. / pi), i.z / pi};
    const auto wm = norm(o + i);
    const auto d = distribution(wm, c.alpha), go = 1. / (1. + lambda(o, c.alpha));
    const auto g = 1. / (1. + lambda(o, c.alpha) + lambda(i, c.alpha));
    const auto coat = fresnel(std::abs(dot(o, wm)), c.eta) * d * g / (4. * o.z * i.z);
    const auto fi = fresnel(i.z, c.eta), fo = fresnel(o.z, c.eta), fdr = fresnel_integral(c.eta);
    const auto path = c.thickness * (1. / std::max(o.z, 1e-6) + 1. / std::max(i.z, 1e-6));
    auto channel = [&](unsigned k) {
        const auto substrate = c.color[k] / std::max(1e-4, 1. - c.color[k] * fdr) * std::exp(-c.absorption[k] * path) *
                               (1. - fi) * (1. - fo) / (c.eta * c.eta * pi);
        return coat + substrate;
    };
    const auto p = substrate_probability(c, o.z);
    return {{channel(0), channel(1), channel(2)}, (1. - p) * d * go / (4. * o.z) + p * i.z / pi};
}
V visible_normal(V wo, double alpha, double u, double v) {
    const auto h = norm({alpha * wo.x, alpha * wo.y, wo.z});
    const auto t1 = h.z < .99999 ? norm(cross({0, 0, 1}, h)) : V{1, 0, 0};
    const auto t2 = cross(h, t1);
    const auto x = std::sqrt(u) * std::cos(2. * pi * v);
    const auto blend = .5 * (1. + h.z);
    const auto y = (1. - blend) * std::sqrt(std::max(0., 1. - x * x)) + blend * std::sqrt(u) * std::sin(2. * pi * v);
    const auto n = t1 * x + t2 * y + h * std::sqrt(std::max(0., 1. - x * x - y * y));
    return norm({alpha * n.x, alpha * n.y, std::max(1e-6, n.z)});
}
V sample(const Case &c) {
    if (c.kind > 1) return {};
    const Frame frame{c.ns, c.wo};
    const auto o = frame.local(c.wo);
    if (o.z <= 1e-8) return {};
    V wi{std::sqrt(c.u) * std::cos(2. * pi * c.v), std::sqrt(c.u) * std::sin(2. * pi * c.v), std::sqrt(1. - c.u)};
    if (c.kind == 1 && c.component >= substrate_probability(c, o.z)) {
        const auto wm = visible_normal(o, c.alpha, c.u, c.v);
        wi = norm(wm * (2. * dot(o, wm)) - o);
        if (wi.z <= 0.) return {};
    }
    const auto world = frame.world(wi);
    return reflection_hemisphere(c, world) ? world : V{};
}

void bsdf_values(Device &device) {
    auto inputs = cases(true);
    inputs.push_back(cases(false).front()); // Runtime dispatcher also selects matte.
    Case unsupported;
    unsupported.kind = 99;
    inputs.push_back(unsupported); // Unrecognized material tags produce no event.
    Case tiny;
    tiny.kind = 1;
    tiny.eta = 1.;
    tiny.color = rounded({1e-30, 1e-30, 1e-30});
    inputs.push_back(tiny); // A tiny nonzero substrate still has probability one.
    Case horizon;
    horizon.kind = 1;
    horizon.wo = {1, 0, 0};
    inputs.push_back(horizon); // Exact tangent incidence is a null plastic event.
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.insert(data.end(),
                    {pack(c.color, c.kind), pack(c.absorption, c.alpha), pack(c.ng, c.eta), pack(c.ns, c.thickness),
                     pack(c.wo, c.component), pack(c.wi, c.u), float4{float(c.v), 0, 0, 0}});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto c = in.read(i * 7u), a = in.read(i * 7u + 1u), ng = in.read(i * 7u + 2u);
        const auto ns = in.read(i * 7u + 3u), wo = in.read(i * 7u + 4u), wi = in.read(i * 7u + 5u);
        const auto v = in.read(i * 7u + 6u);
        const sowilo::dsl::BsdfParameters m{cast<std::uint32_t>(extract<3>(c)),
                                            c.xyz(),
                                            a.xyz(),
                                            extract<3>(a),
                                            extract<3>(ng),
                                            extract<3>(ns)};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     ng.xyz(),
                                     ns.xyz(),
                                     wo.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto e = sowilo::dsl::evaluate_bsdf(m, s, wi.xyz());
        const auto importance =
            sowilo::dsl::evaluate_bsdf(m, s, wi.xyz(), sowilo::dsl::TransportMode::Importance);
        const auto sample = sowilo::dsl::sample_bsdf(m, s, extract<3>(wo), extract<3>(wi), extract<0>(v));
        out.write(i * 5u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, sowilo::dsl::pack(sample.wi, sample.pdf.value));
        out.write(i * 5u + 2u, sowilo::dsl::pack(sample.weight, cast<float>(sample.pdf.measure)));
        out.write(i * 5u + 3u, make_float4(sowilo::dsl::shading_correction(s, wi.xyz()),
                                           sowilo::dsl::shading_correction(s, wi.xyz(),
                                                                           sowilo::dsl::TransportMode::Importance),
                                           cast<float>(e.pdf.measure), sowilo::dsl::diffuse_fresnel(m.eta)));
        const auto co = runes::dsl::abs(runes::dsl::dot(s.wo, s.ns));
        out.write(i * 5u + 4u,
                  make_float4(sowilo::dsl::dielectric_fresnel(co, m.eta), sowilo::dsl::substrate_probability(m, co),
                              importance.pdf.value, extract<0>(importance.f)));
    };
    const auto values = run(device, kernel, data, static_cast<std::uint32_t>(inputs.size()), 5);
    unsigned rejected = 0, diffuse = 0, glossy = 0;
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &c = inputs[k];
        const auto expected = evaluate(c, c.wi);
        const auto got = values[k * 5], sampled = values[k * 5 + 1], sampled_weight = values[k * 5 + 2];
        const auto extras = values[k * 5 + 3], helper = values[k * 5 + 4];
        const auto label = "plastic/dispatch " + std::to_string(k);
        if (!reflection_hemisphere(c, c.wi))
            check(got[0] == 0.f && got[1] == 0.f && got[2] == 0.f && got[3] == 0.f &&
                      extras[2] == float(sowilo::dsl::PdfMeasure::None),
                  label + " geometric transmission must have zero f and no PDF");
        for (unsigned channel = 0; channel < 3; ++channel) near(got[channel], expected.f[channel], label + " eval f");
        near(got[3], expected.pdf, label + " mixture pdf");
        check(extras[2] == (expected.pdf > 0 ? float(sowilo::dsl::PdfMeasure::SolidAngle)
                                             : float(sowilo::dsl::PdfMeasure::None)),
              label + " eval measure");
        near(extras[0], 1., label + " radiance correction");
        near(extras[1], correction(c, c.wi, true), label + " importance correction");
        near(extras[3], fresnel_integral(c.eta), label + " diffuse Fresnel", 3e-4, 4e-7);
        near(helper[0], fresnel(std::abs(dot(c.wo, c.ns)), c.eta), label + " dielectric Fresnel");
        near(helper[1], substrate_probability(c, std::abs(dot(c.wo, c.ns))), label + " mixture probability");
        near(helper[2], expected.pdf, label + " mode-independent PDF");
        near(helper[3], expected.f.x * correction(c, c.wi, true), label + " importance evaluation");
        const auto reference_direction = sample(c);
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
        // Evaluate the uploaded material at the *actual* device direction; narrow
        // alpha=.001 lobes amplify tiny host/device trigonometric differences.
        const auto reference_sample = evaluate(c, direction);
        for (unsigned channel = 0; channel < 3; ++channel) {
            const auto weight = reference_sample.pdf > 0 ? reference_sample.f[channel] *
                                                               std::abs(dot(direction, c.ns)) / reference_sample.pdf
                                                         : 0.;
            near(sampled_weight[channel], weight, label + " sample/evaluate throughput weight", 2e-3);
        }
        near(sampled[3], reference_sample.pdf, label + " sample/evaluate pdf", 2e-3);
        check(sampled_weight[3] ==
                  (sampled[3] > 0 ? float(sowilo::dsl::PdfMeasure::SolidAngle) : float(sowilo::dsl::PdfMeasure::None)),
              label + " sample measure");
        if (sampled[3] == 0)
            ++rejected;
        else if (c.kind == 1 && c.component >= substrate_probability(c, std::abs(dot(c.wo, c.ns))))
            ++glossy;
        else
            ++diffuse;
    }
    check(diffuse > 0, "no diffuse sampling cases exercised");
    check(glossy > 0, "no coat sampling cases exercised");
    check(rejected > 0, "no below-surface VNDF samples exercised");
}

void microfacet_boundaries(Device &device) {
    const std::vector<float4> input{{.001f, 1.5f, 0, 0}, {.3f, .7f, 0, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto alpha = extract<0>(x), eta = extract<1>(x);
        out.write(i, make_float4(sowilo::dsl::ggx_D(Float3{float3{0, 0, 1}}, alpha),
                                 1.f / (1.f + sowilo::dsl::ggx_lambda(Float3{float3{1, 0, 0}}, alpha)),
                                 sowilo::dsl::dielectric_fresnel(Float{1.f}, eta),
                                 sowilo::dsl::ggx_D(Float3{float3{0, 0, -1}}, alpha)));
    };
    const auto actual = run(device, kernel, input, 2, 1);
    for (unsigned k = 0; k < input.size(); ++k) {
        near(actual[k][0], 1. / (pi * double(input[k][0]) * input[k][0]), "GGX normal distribution peak");
        check(actual[k][1] == 0.f, "GGX tangent-incidence masking must be exactly zero");
        near(actual[k][2], std::pow((double(input[k][1]) - 1.) / (double(input[k][1]) + 1.), 2),
             "normal-incidence Fresnel");
        check(actual[k][3] == 0.f, "GGX below-surface half-vector density must be zero");
    }
}

void ggx_lambda_symmetry(Device &device) {
    const auto above = std::nextafter(1e-8f, 1.f);
    const std::vector<float4> input{{1, 0, 0.f, .5f},    {1, 0, -0.f, .5f},
                                    {1, 0, 1e-8f, .5f}, {1, 0, -1e-8f, .5f},
                                    {1, 0, above, .5f}, {1, 0, -above, .5f},
                                    {.8f, 0, .6f, .5f}, {.8f, 0, -.6f, .5f}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto v = in.read(i);
        out.write(i, make_float4(sowilo::dsl::ggx_lambda(v.xyz(), v.w), 0.f, 0.f, 0.f));
    };
    const auto actual = run(device, kernel, input, static_cast<unsigned>(input.size()), 1u);
    for (unsigned i = 0; i < input.size(); i += 2) {
        const auto expected = lambda(unpack(input[i]), input[i][3]);
        check(actual[i][0] == actual[i + 1][0], "GGX lambda must be symmetric across the horizon");
        if (std::isinf(expected)) {
            check(actual[i][0] == std::numeric_limits<float>::infinity(),
                  "GGX grazing lambda must be positive infinity");
        } else {
            near(actual[i][0], expected, "GGX lambda above the grazing cutoff");
        }
    }
}

void energy_conservation(Device &device) {
    constexpr unsigned samples = 8192;
    std::vector<Case> materials;
    for (float cosine : {1.f, .1f})
        for (float alpha : {.001f, .1f, .6f}) {
            Case c;
            c.kind = 1;
            c.color = {1, 1, 1};
            c.alpha = alpha;
            c.wo = rounded({std::sqrt(1. - double(cosine) * cosine), 0., cosine});
            materials.push_back(c);
        }
    std::mt19937 random{0x49ea71u};
    std::vector<float4> input;
    for (const auto &c : materials)
        for (unsigned i = 0; i < samples; ++i) {
            auto uniform = [&] { return sowilo::sampling::unit_float(random()); };
            const auto component = uniform();
            const auto u = uniform();
            const auto v = uniform();
            input.emplace_back(component, u, v, float(c.alpha));
            input.push_back(pack(c.wo, c.eta));
        }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto draws = in.read(i * 2u), outgoing = in.read(i * 2u + 1u);
        const sowilo::dsl::BsdfParameters m{UInt{1u},          Float3{float3{1, 1, 1}}, Float3{float3{}},
                                            extract<3>(draws), extract<3>(outgoing),    Float{1.f}};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     Float3{float3{0, 0, 1}},
                                     Float3{float3{0, 0, 1}},
                                     outgoing.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto scattering =
            sowilo::dsl::sample_plastic(m, s, extract<0>(draws), extract<1>(draws), extract<2>(draws));
        out.write(i, sowilo::dsl::pack(scattering.weight, cast<float>(sowilo::dsl::valid_scatter_pdf(scattering))));
    };
    const auto output = run(device, kernel, input, static_cast<std::uint32_t>(materials.size() * samples), 1);
    for (unsigned material = 0; material < materials.size(); ++material) {
        double mean = 0., m2 = 0., reference_sum = 0.;
        unsigned nulls = 0;
        for (unsigned sample_index = 0; sample_index < samples; ++sample_index) {
            const auto index = material * samples + sample_index;
            const auto actual = output[index];
            for (unsigned channel = 0; channel < 3; ++channel)
                check(std::isfinite(actual[channel]) && actual[channel] >= 0.f,
                      "plastic energy estimator must be finite and nonnegative");
            near(actual[1], actual[0], "white-plastic RGB symmetry", 1e-6);
            near(actual[2], actual[0], "white-plastic RGB symmetry", 1e-6);
            check(actual[3] == 0.f || actual[3] == 1.f, "plastic energy event marker");
            if (actual[3] == 0.f) ++nulls;
            // Null VNDF samples contribute zero and remain in the denominator.
            const auto delta = double(actual[0]) - mean;
            mean += delta / (sample_index + 1);
            m2 += delta * (double(actual[0]) - mean);
            auto c = materials[material];
            const auto draws = input[index * 2];
            c.component = draws[0];
            c.u = draws[1];
            c.v = draws[2];
            const auto wi = sample(c);
            const auto evaluated = evaluate(c, wi);
            if (evaluated.pdf > 0) reference_sum += evaluated.f.x * std::abs(wi.z) / evaluated.pdf;
        }
        const auto standard_error = std::sqrt(m2 / (samples - 1) / samples);
        const auto upper = 1. + 5. * standard_error;
        const auto reference = reference_sum / samples;
        std::cout << "plastic energy alpha=" << materials[material].alpha << " cos_o=" << materials[material].wo.z
                  << " samples=" << samples << " mean=" << mean << " standard_error=" << standard_error
                  << " upper=" << upper << " CPU=" << reference << " nulls=" << nulls << '\n';
        near(mean, reference, "plastic device/reference integrated reflectance", 8e-4, 2e-5);
        check(mean > 0. && mean <= upper,
              "plastic hemispherical reflectance exceeds 1 plus five estimated standard errors");
    }
}

double conductor_channel(double cosine, double eta, double k) {
    cosine = std::clamp(cosine, 0., 1.);
    const auto c2 = cosine * cosine, s2 = std::max(0., 1. - c2);
    const auto eta2 = eta * eta, k2 = k * k;
    const auto t0 = eta2 - k2 - s2;
    const auto a2b2 = std::sqrt(std::max(0., t0 * t0 + 4. * eta2 * k2));
    const auto a = std::sqrt(std::max(0., .5 * (a2b2 + t0)));
    const auto t1 = a2b2 + c2, t2 = 2. * cosine * a;
    const auto rs = (t1 - t2) / (t1 + t2);
    const auto t3 = c2 * a2b2 + s2 * s2, t4 = t2 * s2;
    return .5 * (rs + rs * (t3 - t4) / (t3 + t4));
}

struct DeltaSample {
    V wi{};
    V weight{};
    double pdf = 0, eta = 1;
    unsigned flags = 0;
    bool delta = false;
};

DeltaSample sample_conductor_ref(const Case &c, bool radiance) {
    const auto n = dot(c.ns, c.wo) < 0. ? c.ns * -1. : c.ns;
    const auto cosine = std::clamp(dot(c.wo, n), 0., 1.);
    if (cosine <= 0.) return {};
    const auto wi = norm(n * (2. * cosine) - c.wo);
    if (!reflection_hemisphere(c, wi)) return {};
    const V f{conductor_channel(cosine, c.color.x, c.absorption.x),
              conductor_channel(cosine, c.color.y, c.absorption.y),
              conductor_channel(cosine, c.color.z, c.absorption.z)};
    return {wi, f * correction(c, wi, !radiance), 1., 1., unsigned(sowilo::dsl::ScatterFlags::Reflection), true};
}

DeltaSample sample_dielectric_ref(const Case &c, bool radiance) {
    auto n = c.ns;
    auto eta = c.eta;
    if (dot(c.wo, c.ng) < 0.) eta = 1. / eta;
    if (dot(c.wo, n) < 0.) n = n * -1.;
    if (eta == 1.) return {c.wo * -1., {1, 1, 1}, 1., 1., unsigned(sowilo::dsl::ScatterFlags::Transmission), true};
    const auto cosine = std::clamp(dot(c.wo, n), 0., 1.);
    if (cosine <= 0.) return {};
    const auto r = fresnel(cosine, eta);
    if (c.component < r || r >= 1.) {
        const auto wi = norm(n * (2. * cosine) - c.wo);
        if (!reflection_hemisphere(c, wi)) return {};
        const auto scale = correction(c, wi, !radiance);
        return {wi, {scale, scale, scale}, r, 1., unsigned(sowilo::dsl::ScatterFlags::Reflection), true};
    }
    const auto sin2_t = std::max(0., 1. - cosine * cosine) / (eta * eta);
    if (sin2_t >= 1.) return {};
    const auto wi = norm(c.wo * (-1. / eta) + n * (cosine / eta - std::sqrt(1. - sin2_t)));
    if (dot(c.ng, c.wo) * dot(c.ng, wi) >= 0.) return {};
    const auto scale = radiance ? 1. / (eta * eta) : correction(c, wi, true);
    return {wi, {scale, scale, scale}, 1. - r, eta, unsigned(sowilo::dsl::ScatterFlags::Transmission), true};
}

void conductor_dielectric_values(Device &device) {
    std::vector<Case> inputs;
    auto append = [&](Case c) {
        c.color = rounded(c.color);
        c.absorption = rounded(c.absorption);
        c.ng = rounded(c.ng);
        c.ns = rounded(c.ns);
        c.wo = rounded(c.wo);
        c.wi = rounded(c.wi);
        c.eta = float(c.eta);
        c.component = float(c.component);
        inputs.push_back(c);
    };
    Case silver;
    silver.kind = 2;
    silver.alpha = 0;
    silver.color = {.155, .142, .135};
    silver.absorption = {3.602, 4.183, 4.439};
    append(silver);
    silver.wo = rounded(norm({.3, -.2, 1}));
    append(silver);
    silver.wo = rounded(norm({.3, -.2, -1}));
    append(silver); // two-sided conductor
    silver = inputs.front();
    silver.ns = rounded(norm({.2, 0, 1}));
    silver.wo = rounded(norm({.1, .2, 1}));
    append(silver);
    Case glass;
    glass.alpha = 0.;
    glass.kind = 3;
    glass.eta = 1.5;
    glass.component = 0.;
    append(glass); // outside reflection
    glass.component = 1.;
    append(glass); // outside transmission
    glass.wo = rounded(norm({.2, 0, -1}));
    glass.component = 0.;
    append(glass); // inside reflection
    glass.component = 1.;
    append(glass); // inside transmission
    glass.wo = rounded(norm({.95, 0, -.3}));
    glass.component = 1.;
    append(glass); // inside TIR
    glass = {};
    glass.kind = 3;
    glass.alpha = 0.;
    glass.eta = 1.5;
    glass.wo = rounded(norm({.4, .1, 1}));
    glass.ns = rounded(norm({.25, -.1, 1}));
    glass.component = 1.;
    append(glass); // tilted ns transmission
    glass.component = 0.;
    append(glass); // tilted ns reflection
    glass.ns = norm({.99, 0, std::sqrt(.0199)});
    glass.wo = norm({-.9, 0, std::sqrt(.19)});
    glass.component = .99;
    append(glass); // ns and ng disagree about medium side
    glass.wo = glass.wo * -1.;
    append(glass); // reversed geometric side
    glass.eta = 1.;
    glass.wo = norm({1, 0, 1e-5});
    append(glass); // exact null interface at grazing
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.insert(data.end(), {pack(c.color, c.kind), pack(c.absorption, c.alpha), pack(c.ng, c.eta),
                                 pack(c.ns, c.thickness), pack(c.wo, c.component), pack(c.wi, 0)});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto c = in.read(i * 6u), a = in.read(i * 6u + 1u), ng = in.read(i * 6u + 2u);
        const auto ns = in.read(i * 6u + 3u), wo = in.read(i * 6u + 4u), wi = in.read(i * 6u + 5u);
        const sowilo::dsl::BsdfParameters m{cast<std::uint32_t>(extract<3>(c)),
                                            c.xyz(),
                                            a.xyz(),
                                            extract<3>(a),
                                            extract<3>(ng),
                                            extract<3>(ns)};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     ng.xyz(),
                                     ns.xyz(),
                                     wo.xyz(),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto e = sowilo::dsl::evaluate_bsdf(m, s, wi.xyz());
        const auto radiance = sowilo::dsl::sample_bsdf(m, s, extract<3>(wo), Float{0.f}, Float{0.f});
        const auto importance = sowilo::dsl::sample_bsdf(m, s, extract<3>(wo), Float{0.f}, Float{0.f},
                                                         sowilo::dsl::TransportMode::Importance);
        out.write(i * 5u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, sowilo::dsl::pack(radiance.wi, radiance.pdf.value));
        out.write(i * 5u + 2u, sowilo::dsl::pack(radiance.weight, radiance.eta));
        out.write(i * 5u + 3u, make_float4(cast<float>(radiance.flags), cast<float>(radiance.pdf.measure),
                                           cast<float>(sowilo::dsl::is_delta(radiance)),
                                           cast<float>(sowilo::dsl::transmits(radiance))));
        out.write(i * 5u + 4u, sowilo::dsl::pack(importance.weight, importance.eta));
    };
    const auto values = run(device, kernel, data, static_cast<std::uint32_t>(inputs.size()), 5);
    unsigned reflections = 0, transmissions = 0, inside_tir = 0;
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &c = inputs[k];
        const auto expected = c.kind == 2 ? sample_conductor_ref(c, true) : sample_dielectric_ref(c, true);
        const auto importance = c.kind == 2 ? sample_conductor_ref(c, false) : sample_dielectric_ref(c, false);
        const auto eval = values[k * 5], sampled = values[k * 5 + 1], weight = values[k * 5 + 2];
        const auto meta = values[k * 5 + 3], importance_weight = values[k * 5 + 4];
        const auto label = (c.kind == 2 ? "conductor " : "dielectric ") + std::to_string(k);
        check(eval[0] == 0.f && eval[1] == 0.f && eval[2] == 0.f && eval[3] == 0.f,
              label + " continuous evaluation of a delta lobe must be zero");
        const auto direction = unpack(sampled);
        if (expected.pdf == 0.) {
            check(sampled[0] == 0.f && sampled[1] == 0.f && sampled[2] == 0.f && sampled[3] == 0.f &&
                      weight[0] == 0.f && meta[2] == 0.f,
                  label + " rejected delta event stays null");
            continue;
        }
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(sampled[channel], expected.wi[channel], label + " sampled direction", 1e-4, 2e-5);
            near(weight[channel], expected.weight[channel], label + " radiance weight");
            near(importance_weight[channel], importance.weight[channel], label + " importance weight");
        }
        near(sampled[3], expected.pdf, label + " discrete probability");
        near(weight[3], expected.eta, label + " relative IOR");
        near(importance_weight[3], importance.eta, label + " importance relative IOR");
        check(meta[0] == float(expected.flags), label + " event flags");
        check(meta[1] == float(sowilo::dsl::PdfMeasure::Discrete), label + " discrete measure");
        check(meta[2] == 1.f, label + " delta classification follows the PDF measure");
        check(meta[3] == float(expected.flags == unsigned(sowilo::dsl::ScatterFlags::Transmission)),
              label + " transmission flag");
        if (expected.flags == unsigned(sowilo::dsl::ScatterFlags::Transmission)) {
            check(dot(c.ng, c.wo) * dot(c.ng, direction) < 0.,
                  label + " transmission must cross the geometric surface");
            ++transmissions;
        } else {
            check(reflection_hemisphere(c, direction), label + " reflection stays on the geometric surface");
            ++reflections;
            if (c.kind == 3 && dot(c.ng, c.wo) < 0. && expected.pdf == 1.) ++inside_tir;
        }
    }
    check(reflections > 0 && transmissions > 0 && inside_tir > 0,
          "delta fixtures must cover reflection, refraction and TIR (R=" + std::to_string(reflections) +
              " T=" + std::to_string(transmissions) + " TIR=" + std::to_string(inside_tir) + ")");
}

void stochastic_pdf_contract(Device &device) {
    Kernel1D kernel = [](BufferRead<float4>, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        Var<sowilo::Scatter> sample;
        sample.wi = float3{0, 0, 1};
        sample.weight = float3{.2f, .4f, .6f};
        sample.flags = unsigned(ScatterFlags::Reflection);
        sample.event_measure = unsigned(PdfMeasure::SolidAngle);
        sample.mis_density = solid_angle_pdf(Float{.1f});
        out.write(0u, sowilo::dsl::pack(sample.weight.load(), cast<float>(valid_scatter_pdf(sample.load()))));
        out.write(1u, make_float4(sample.pdf.value.load(), mis_pdf(sample.load()).value,
                                  cast<float>(is_delta(sample.load())), Float{0.f}));
        sample.event_measure = unsigned(PdfMeasure::Discrete);
        sample.mis_density = discrete_pdf(Float{1.f});
        out.write(2u, make_float4(cast<float>(is_delta(sample.load())),
                                  power_heuristic(mis_pdf(sample.load()), solid_angle_pdf(Float{10.f})),
                                  cast<float>(valid_scatter_pdf(null_scatter())), Float{0.f}));
    };
    const auto v = run(device, kernel, {{}}, 1, 3);
    near(v[0][0], .2, "MIS proxy never divides the complete stochastic weight");
    near(v[0][3], 1, "stochastic sample is valid without a marginal PDF");
    near(v[1][0], 0, "unknown marginal density stays absent");
    near(v[1][1], .1, "separate MIS proxy is retained");
    near(v[1][2], 0, "continuous stochastic sample classification");
    near(v[2][0], 1, "delta stochastic sample classification");
    near(v[2][1], 1, "delta sample never competes with a continuous light");
    near(v[2][2], 0, "null sample stays invalid");
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        shader_math_contract(device);
        named_record_contract(device);
        thin_glass_table(device);
        stochastic_pdf_contract(device);
        bsdf_values(device);
        microfacet_boundaries(device);
        ggx_lambda_symmetry(device);
        energy_conservation(device);
        conductor_dielectric_values(device);
        std::cout << checks << " plastic, conductor and dielectric BSDF numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
