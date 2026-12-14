#include "surface/bsdf.hpp"
#include "bsdf_test_support.hpp"

struct PrincipledQuery {
    sowilo::BsdfParameters material;
    sowilo::Surface surface;
    float3 incoming{}, random{};
};
struct PrincipledResult {
    sowilo::Evaluation evaluation, importance;
    sowilo::Scatter sample;
    sowilo::Evaluation sampled;
};
RUNES_STRUCT(PrincipledQuery, material, surface, incoming, random);
RUNES_STRUCT(PrincipledResult, evaluation, importance, sample, sampled);

namespace {
V vector(float3 x) { return {x[0], x[1], x[2]}; }
float3 floats(V v) { return {float(v.x), float(v.y), float(v.z)}; }
double fifth(double x) { return x * x * x * x * x; }
double fresnel(double c, double eta) {
    if (eta == 1.) return 0.;
    const double st2 = (1. - c * c) / (eta * eta);
    if (st2 >= 1.) return 1.;
    const double ct = std::sqrt(std::max(0., 1. - st2));
    const double rp = (eta * c - ct) / (eta * c + ct), rs = (c - eta * ct) / (c + eta * ct);
    return (rp * rp + rs * rs) * .5;
}
// FP64 reference from Burley's 2012 BRDF and 2015 BSDF equations, with the
// Walter refraction Jacobian expressed directly (not the implementation's
// rationalized Snell offset). The opaque diffuse term uses the original
// product formula, independently of the implementation's retro decomposition.
Eval reference(const PrincipledQuery &q, V world, bool importance = false) {
    const auto &m = q.material;
    const auto &p = m.principled;
    const V wo = vector(q.surface.wo), ng = vector(q.surface.ng), ns = vector(q.surface.ns);
    Frame frame{ns, wo};
    if (p.anisotropy > 0.f) {
        const V source = vector(q.surface.dpdu);
        const V t = source - frame.n * dot(source, frame.n);
        if (dot(t, t) > 1e-20) { frame.t = norm(t); frame.b = cross(frame.n, frame.t); }
    }
    const V o = frame.local(wo), i = frame.local(world), color = vector(m.color);
    if (o.z <= 1e-8 || std::abs(i.z) <= 1e-8 || dot(wo, ng) * dot(world, ng) * i.z <= 0.) return {};
    const double eta = !p.thin && dot(wo, ng) < 0. ? 1. / m.eta : m.eta;
    const double roughness = std::sqrt(m.alpha), aspect = std::sqrt(1. - .9 * p.anisotropy);
    const double dw = (1. - p.metallic) * (1. - p.specular_transmission);
    const double dt = p.thin ? p.diffuse_transmission * .5 : 0.;
    const double pf = dw * (1. - dt + roughness + p.sheen), pb = dw * dt;
    const double pt = (1. - p.metallic) * p.specular_transmission, pc = .25 * p.clearcoat;
    const double total = pf + pb + 1. + pt + pc;
    const double y = .3 * color.x + .6 * color.y + .1 * color.z;
    const V tint = y > 0. ? color * (1. / y) : V{1, 1, 1};
    auto d = [&](V h, double alpha) {
        const double ax = std::max(alpha / aspect, 1e-6), ay = std::max(alpha * aspect, 1e-6);
        const double denom = h.x * h.x / (ax * ax) + h.y * h.y / (ay * ay) + h.z * h.z;
        return 1. / (pi * ax * ay * denom * denom);
    };
    auto g1 = [&](V w, double alpha, bool coat = false) {
        const double ax = coat ? .25 : std::max(alpha / aspect, 1e-6);
        const double ay = coat ? .25 : std::max(alpha * aspect, 1e-6);
        return 2. / (1. + std::sqrt(1. + (ax * ax * w.x * w.x + ay * ay * w.y * w.y) / (w.z * w.z)));
    };
    V f{};
    double pdf{};
    if (i.z > 0.) {
        const V h = norm(o + i);
        const double c = dot(o, h), fl = fifth(1. - i.z), fv = fifth(1. - o.z), fh = fifth(1. - c);
        const double rr = 2. * roughness * c * c;
        double diffuse = (1. + (rr - .5) * fl) * (1. + (rr - .5) * fv);
        if (p.thin) {
            const double lambert = (1. - .5 * fl) * (1. - .5 * fv);
            const double fss90 = roughness * c * c;
            const double ss = 1.25 * ((1. + (fss90 - 1.) * fl) * (1. + (fss90 - 1.) * fv) *
                                     (1. / (i.z + o.z) - .5) + .5);
            diffuse += lambert * ((1. - dt) * (1. - p.flatness + p.flatness * ss) - 1.);
        }
        const V sheen = (V{1, 1, 1} * (1. - p.sheen_tint) + tint * p.sheen_tint) * (p.sheen * fh);
        f = (color * (diffuse / pi) + sheen) * dw;
        pdf = pf * i.z / pi;
        if (m.alpha > 0.f) {
            const double f0 = std::pow((eta - 1.) / (eta + 1.), 2);
            const V tinted = tint * (f0 * (1. - fh)) + V{fh, fh, fh};
            const double tint_weight = p.specular_tint * (1. - p.specular_transmission);
            const double fd = fresnel(c, eta) * (1. - tint_weight);
            const V dielectric = V{fd, fd, fd} + tinted * tint_weight;
            const V metal = color * (1. - fh) + V{fh, fh, fh};
            f = f + (dielectric * (1. - p.metallic) + metal * p.metallic) *
                    (d(h, m.alpha) * g1(o, m.alpha) * g1(i, m.alpha) / (4. * o.z * i.z));
            pdf += d(h, m.alpha) * g1(o, m.alpha) / (4. * o.z);
        }
        const double a = .1 * (1. - p.clearcoat_gloss) + .001 * p.clearcoat_gloss;
        const double dc = (a * a - 1.) / (pi * std::log(a * a) * (1. + (a * a - 1.) * h.z * h.z));
        const double coat = pc * dc * (.04 + .96 * fh) * g1(o, .25, true) * g1(i, .25, true) / (4. * o.z * i.z);
        f = f + V{coat, coat, coat};
        pdf += pc * dc * h.z / (4. * c);
    } else {
        f = color * (pb / pi);
        pdf = pb * (-i.z) / pi;
        if (m.alpha > 0.f && eta != 1.) {
            if (p.thin) {
                const V mirror{i.x, i.y, -i.z}, h = norm(o + mirror);
                const double alpha = m.alpha * std::pow(.65 * m.eta - .35, 2);
                const double density = d(h, alpha) * g1(o, alpha) / (4. * o.z);
                const double value = pt * (1. - fresnel(dot(o, h), eta)) * density * g1(mirror, alpha) / (-i.z);
                f = f + V{value, value, value}; pdf += pt * density;
            } else {
                V h = norm(o + i * eta);
                if (h.z < 0.) h = h * -1.;
                const double oh = dot(o, h), ih = dot(i, h);
                if (oh > 0. && ih < 0.) {
                    const double jacobian = std::abs(ih) * eta * eta / std::pow(oh + eta * ih, 2);
                    const double density = d(h, m.alpha) * g1(o, m.alpha) * oh / o.z * jacobian;
                    const double value = pt * (1. - fresnel(oh, eta)) * density * g1(i, m.alpha) / (-i.z) /
                                         (importance ? 1. : eta * eta);
                    f = f + V{value, value, value}; pdf += pt * density;
                }
            }
        }
    }
    Case c; c.wo = wo; c.ng = ng; c.ns = ns;
    return {f * correction(c, world, importance), pdf / total};
}
PrincipledQuery query() {
    PrincipledQuery q;
    q.material.kind = sowilo::material_tag(sowilo::MaterialKind::Principled);
    q.material.color = {.6f, .3f, .1f}; q.material.alpha = .36f; q.material.eta = 1.5f;
    q.surface.ng = q.surface.ns = q.surface.wo = {0, 0, 1};
    q.surface.dpdu = {1, 0, 0}; q.surface.dpdv = {0, 1, 0};
    q.incoming = {0, 0, 1}; q.random = {.3f, .4f, .7f};
    return q;
}
std::vector<PrincipledResult> execute(Device &device, const std::vector<PrincipledQuery> &queries) {
    const auto input = require(device.create_buffer<PrincipledQuery>(queries));
    auto output = device.create_buffer<PrincipledResult>(queries.size());
    Kernel1D kernel = [](BufferRead<PrincipledQuery> input, BufferWrite<PrincipledResult> output) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        const auto q = input.read(id);
        const DispatchCandidates candidates{std::array{sowilo::material_tag(sowilo::MaterialKind::Principled)}};
        const auto e = evaluate_bsdf(q.material, q.surface, q.incoming, TransportMode::Radiance, candidates);
        const auto importance = evaluate_bsdf(q.material, q.surface, q.incoming, TransportMode::Importance, candidates);
        const auto s = sample_bsdf(q.material, q.surface, extract<0>(q.random), extract<1>(q.random), extract<2>(q.random),
                                   TransportMode::Radiance, candidates);
        const auto sampled = evaluate_bsdf(q.material, q.surface, s.wi, TransportMode::Radiance, candidates);
        output.write(id, Value<PrincipledResult>{e, importance, s, sampled});
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), unsigned(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}
void contracts(Device &device) {
    std::mt19937 rng{984572};
    auto uniform = [&] { return (float(rng() >> 8) + .5f) / 16777216.f; };
    std::vector<PrincipledQuery> queries;
    std::vector<PrincipledQuery> models(12, query());
    models[1].material.principled = {.metallic = 1.f, .anisotropy = .75f};
    models[2].material.principled = {.specular_tint = 1.f, .clearcoat = 1.f, .clearcoat_gloss = .4f,
                                    .sheen = .8f, .sheen_tint = .75f};
    models[3].material.principled = {.specular_transmission = 1.f};
    models[4].material.principled = {.anisotropy = .7f, .specular_transmission = .8f, .thin = true};
    models[5].material.principled = {.sheen = 1.f, .diffuse_transmission = 2.f, .flatness = .6f, .thin = true};
    models[6].material.alpha = 0.f; models[6].material.principled.specular_transmission = .7f;
    models[7] = models[6]; models[7].material.principled.thin = true;
    models[8].material.eta = 1.f; models[8].material.principled.specular_transmission = 1.f;
    models[9] = models[3]; models[9].surface.wo = floats(norm({.9, 0, -.4})); // exiting / TIR
    models[10] = models[1];
    models[10].surface.dpdu = {0, 1, 0};
    models[11] = models[2]; models[11].material.principled.clearcoat_gloss = 1.f;
    for (unsigned model = 0; model < models.size(); ++model) {
        for (unsigned n = 0; n < 128; ++n) {
            auto q = models[model];
            if (n && model != 9) q.surface.wo = floats(norm({uniform() - .5, uniform() - .5, .1 + uniform()}));
            q.incoming = floats(norm({uniform() - .5, uniform() - .5, (n % 2 ? -1. : 1.) * (.02 + uniform())}));
            q.random = {uniform(), uniform(), uniform()};
            if (n == 0) q.incoming = q.surface.wo;
            if (n == 1) q.incoming = {1, 0, 0};
            if (n == 2) q.surface.ns = floats(norm({.7, .1, 1}));
            queries.push_back(q);
        }
    }
    // At grazing incidence FP32 can round 1 - cos^2 to one even at matched IOR.
    const auto grazing_start = queries.size();
    for (bool thin : {false, true}) {
        auto q = models[8];
        q.material.principled.thin = thin;
        q.surface.wo = {1.f, 0.f, 1e-4f};
        q.random[0] = .75f;
        queries.push_back(q);
    }
    // Four independent quadrature/statistics checks include null proposals.
    const auto statistical_start = queries.size();
    const std::array<unsigned, 4> indices{0, 1, 3, 4};
    constexpr unsigned draws = 8192;
    for (unsigned index : indices) for (unsigned n = 0; n < draws; ++n) {
        auto q = models[index]; q.random = {uniform(), uniform(), uniform()}; queries.push_back(q);
    }
    const auto results = execute(device, queries);
    for (auto n = grazing_start; n < statistical_start; ++n) {
        const auto &s = results[n].sample;
        check(s.pdf.measure == unsigned(sowilo::PdfMeasure::Discrete) && (s.flags & 2u),
              "index-matched grazing ray must transmit");
    }
    for (unsigned n = 0; n < queries.size(); ++n) {
        const auto &q = queries[n]; const auto &r = results[n];
        for (bool importance : {false, true}) {
            const auto expected = reference(q, vector(q.incoming), importance);
            const auto &e = importance ? r.importance : r.evaluation;
            for (unsigned c = 0; c < 3; ++c)
                near(e.f[c], expected.f[c], "principled source equation " + std::to_string(n), 1.5e-3, 4e-6);
            near(e.pdf.value, expected.pdf, "principled reference PDF", 1.5e-3, 4e-6);
        }
        const auto &s = r.sample;
        for (unsigned c = 0; c < 3; ++c) check(std::isfinite(s.weight[c]) && s.weight[c] >= 0.f, "finite nonnegative sample");
        if (s.pdf.measure == unsigned(sowilo::PdfMeasure::SolidAngle)) {
            const auto expected = reference(q, vector(s.wi));
            near(s.pdf.value, expected.pdf, "sample proposal versus independent density " + std::to_string(n), 3e-3, 5e-6);
            near(s.pdf.value, r.sampled.pdf.value, "sample/evaluate PDF");
            for (unsigned c = 0; c < 3; ++c)
                near(s.weight[c], expected.f[c] * std::abs(dot(vector(q.surface.ns), vector(s.wi))) / expected.pdf,
                     "sample throughput versus source equation", 3e-3, 1e-5);
            check((s.flags & 2u) == (dot(vector(q.surface.ng), vector(q.surface.wo)) * dot(vector(q.surface.ng), vector(s.wi)) < 0 ? 2u : 0u),
                  "sample crossed the wrong geometric hemisphere");
        } else if (s.pdf.measure == unsigned(sowilo::PdfMeasure::Discrete)) {
            check(q.material.alpha == 0.f || q.material.eta == 1.f, "unexpected delta");
            const bool t = (s.flags & 2u) != 0;
            const double eta = q.material.eta;
            const double f = fresnel(std::abs(dot(vector(q.surface.ns), vector(q.surface.wo))), eta);
            const double coefficient = t ? q.material.principled.specular_transmission * (1. - f) /
                                           (q.material.principled.thin ? 1. : eta * eta) : f;
            for (unsigned c = 0; c < 3; ++c) near(s.weight[c] * s.pdf.value, coefficient, "integrated delta contribution");
            near(s.eta, t && !q.material.principled.thin ? eta : 1., "delta boundary IOR");
            if (t && (q.material.principled.thin || eta == 1.))
                for (unsigned c = 0; c < 3; ++c) near(s.wi[c], -q.surface.wo[c], "thin/index matched direction");
        }
    }
    for (unsigned test = 0; test < indices.size(); ++test) {
        const auto q = models[indices[test]];
        std::array<SampleMoments, 5> stats{};
        for (unsigned n = 0; n < draws; ++n) {
            const auto &s = results[statistical_start + test * draws + n].sample;
            const bool valid = s.pdf.measure != unsigned(sowilo::PdfMeasure::None);
            stats[0].add(valid && s.wi[2] > 0.f); stats[1].add(valid && s.wi[2] < 0.f);
            for (unsigned c = 0; c < 3; ++c) stats[2 + c].add(s.weight[c]);
        }
        std::array<double, 5> integral{};
        constexpr unsigned nz = 512, np = 128;
        for (unsigned z = 0; z < nz; ++z) for (unsigned a = 0; a < np; ++a) {
            const double cosine = 2. * (z + .5) / nz - 1., phi = 2. * pi * (a + .5) / np;
            const double sine = std::sqrt(1. - cosine * cosine);
            const auto e = reference(q, {sine * std::cos(phi), sine * std::sin(phi), cosine});
            const double dw = 4. * pi / (nz * np);
            integral[cosine > 0. ? 0 : 1] += e.pdf * dw;
            for (unsigned c = 0; c < 3; ++c) integral[2 + c] += e.f[c] * std::abs(cosine) * dw;
        }
        for (unsigned c = 0; c < 5; ++c)
            check(std::abs(stats[c].mean() - integral[c]) < 6. * stats[c].error() + .004,
                  "sampling histogram/energy differs from independent spherical quadrature");
        if (indices[test] == 1 || indices[test] == 3 || indices[test] == 4)
            for (unsigned c = 2; c < 5; ++c) check(integral[c] <= 1.0001, "physical specular model exceeded energy bound");
    }
    std::cout << queries.size() << " principled queries; source equations, delta, histogram and energy checks passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try { auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter"); contracts(device); }
    catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
