#include "volume/direction_guide_sampling.hpp"
#include "volume/guide_domain.hpp"
#include "volume/guided_fluence.hpp"
#include "test_device.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
constexpr double pi = std::numbers::pi;
void check(bool c, const char *m) {
    if (!c) throw std::runtime_error(m);
}
void near(double v, double e, double t, const char *m) {
    if (!std::isfinite(v) || std::abs(v - e) > t) throw std::runtime_error(std::string(m) + ": " + std::to_string(v));
}
template <class F> void rejects(F &&f, const char *m) {
    bool c = false;
    try {
        f();
    } catch (const std::exception &) {
        c = true;
    }
    check(c, m);
}
EnvironmentDistribution environment(bool flat = false) {
    Environment e;
    e.image.width = 64;
    e.image.height = 32;
    for (unsigned y = 0; y < 32; ++y)
        for (unsigned x = 0; x < 64; ++x) {
            const auto phi = 2. * pi * (x + .5) / 64;
            const float v = flat ? 2.f : (std::cos(phi) > 0. ? 16.f : 1.f);
            e.image.pixels.push_back({v, v, v});
        }
    return make_environment_distribution(e);
}
DirectionGuideConfig one_cell() {
    DirectionGuideConfig c;
    c.resolution = {1, 1, 1};
    return c;
}
HostLightSet lights() {
    HostLightSet h;
    h.lights.push_back({LightKind::Area, 0, {-2.2f, 1.f, -.5f}, {-1.8f, 2.f, .5f}, 8.});
    for (auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional}) {
        const unsigned id = unsigned(h.analytic_position.size());
        h.analytic_position.push_back({3.f, 0.f, 0.f, float(kind)});
        h.analytic_direction.push_back({0.f, -1.f, 0.f, .7f});
        h.analytic_intensity.push_back({32.f, 32.f, 32.f, .9f});
        h.lights.push_back({LightKind::Analytic, id, {3, 0, 0}, {3, 0, 0}, 128. * pi});
    }
    return h;
}
void inspect(const HostDirectionGuide &g) {
    check(g.table.size() == direction_guide_header_rows + g.cell_count, "affine table is not one row per cell");
    bool nonuniform = false;
    for (unsigned i = 0; i < g.cell_count; ++i) {
        const auto r = g.table[direction_guide_header_rows + i];
        const double norm = std::sqrt(double(r[0]) * r[0] + double(r[1]) * r[1] + double(r[2]) * r[2]);
        check(norm <= direction_guide_max_slope && r[3] > 0.f && r[3] <= 1.f, "affine positivity/fluence failed");
        nonuniform = nonuniform || norm > 0.;
        // Integral of 1+b.omega is exactly 4*pi. Its minimum also bounds
        // the K1 production density ratio by 1/39 for any HG mixture mean.
        near((1. + r[0]) + (1. - r[0]), 2., 1e-14, "opposite-direction affine integral failed");
        check((1. - norm) / (1. + norm) > 0.0256, "affine K1 lower bound is unsafe");
    }
    check(nonuniform == g.angular_enabled, "prepared angular flag differs from rows");
}
void host_contract() {
    const VolumeBounds domain{{-1, -1, -1}, {1, 1, 1}};
    const auto black = make_direction_guide({}, {}, domain);
    check(black.enabled && !black.angular_enabled && black.bytes() == 8256, "black compact layout/bypass failed");
    inspect(black);
    const auto flat = make_direction_guide({}, environment(true), domain);
    check(flat.enabled && !flat.angular_enabled, "uniform environment did not strictly bypass angular guiding");
    inspect(flat);
    const auto bright = make_direction_guide({}, environment(), domain, one_cell());
    check(bright.angular_enabled, "nonuniform environment lost its first moment");
    inspect(bright);
    check(direction_guide_pdf(bright, {}, Vec3{1, 0, 0}) > direction_guide_pdf(bright, {}, Vec3{-1, 0, 0}),
          "affine environment direction convention is reversed");
    auto all = lights();
    auto delta = all;
    delta.lights.erase(delta.lights.begin());
    const auto delta_only = make_direction_guide(delta, {}, domain);
    check(delta_only.enabled && !delta_only.angular_enabled, "delta emitters contaminated continuation angular proxy");
    check(direction_guide_fluence(delta_only, domain.min) > 0.f, "delta emitter scalar fluence lost support");
    auto area = all;
    area.lights.resize(1);
    const auto area_only = make_direction_guide(area, {}, domain, one_cell());
    const auto area_delta = make_direction_guide(all, {}, domain, one_cell());
    const auto a = direction_guide_slope(area_only, {}), b = direction_guide_slope(area_delta, {});
    check(a.x == b.x && a.y == b.y && a.z == b.z, "delta emitters changed area angular moments");
    check(a.x < 0.f && a.y > 0.f, "finite area proxy used the opposite propagation direction");
    for (auto p : {domain.min, domain.max}) check(direction_guide_valid_at(bright, p), "boundary lookup failed");
    check(!direction_guide_valid_at(bright, {2, 0, 0}) && direction_guide_pdf(bright, {}, {}) == 0.f &&
              direction_guide_fluence(bright, {2, 0, 0}) == 0.f,
          "invalid guide lookup retained support");
    auto disabled = one_cell();
    disabled.enabled = false;
    check(make_direction_guide({}, {}, domain, disabled).table.empty(), "disabled guide allocated data");
    auto bad = one_cell();
    bad.resolution[0] = 0;
    rejects([&] { (void)make_direction_guide({}, {}, domain, bad); }, "zero resolution accepted");
    bad = one_cell();
    bad.max_bytes = 32;
    rejects([&] { (void)make_direction_guide({}, {}, domain, bad); }, "memory bound ignored");
    bad = one_cell();
    bad.minimum_fluence = 0.f;
    rejects([&] { (void)make_direction_guide({}, {}, domain, bad); }, "zero fluence floor accepted");
    bad = one_cell();
    bad.environment_subsamples = 0;
    rejects([&] { (void)make_direction_guide({}, {}, domain, bad); }, "zero environment strata accepted");
    auto negative = all;
    negative.lights[0].power = -1.;
    rejects([&] { (void)make_direction_guide(negative, {}, domain); }, "negative light accepted");
    auto nonfinite = environment();
    nonfinite.radiance_pdf[0][0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)make_direction_guide({}, nonfinite, domain); }, "nonfinite environment accepted");
    Medium m;
    m.sigma_s = {.1f, .2f, .3f};
    Volume r{.bounds = {{-1, -2, -3}, {1, 2, 3}}};
    r.object_to_world(0, 0) = 2.f;
    r.object_to_world(0, 1) = .5f;
    r.object_to_world(0, 3) = 4.f;
    const auto support = volume_guide_domain(std::array{m}, std::array{r});
    check(support && support->min.x <= 1.f && support->max.x >= 7.f, "placed affine physical support omitted");
    r.boundary_medium = true;
    check(!volume_guide_domain(std::array{m}, std::array{r}), "unbounded medium used finite guide support");
    std::cout << "affine host positivity, compact storage, flat/delta bypass and independent fluence passed\n";
}
void native_lookup(Device &device) {
    const std::array<Vec3, 6> directions{
        {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {1e30f, 1e30f, 1e30f}, {1e-30f, 0, 0}}};
    std::size_t nodes = 0;
    for (const auto resolution : {std::array{1u, 1u, 1u}, std::array{8u, 8u, 8u}}) {
        auto config = one_cell();
        config.resolution = resolution;
        const auto host = make_direction_guide({}, environment(), {{-1, -1, -1}, {1, 1, 1}}, config);
        const auto uploaded = upload_direction_guide(device, host);
        const auto output = device.create_buffer<float4>(directions.size() + 1);
        VolumeFluence zero;
        zero.environment = 0.f;
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace gpu;
            using namespace gpu::volume;
            const DirectionGuide guide(uploaded);
            const GuidedFluence cached(zero, uploaded, true), unchanged(zero, uploaded, false);
            const Float3 p = float3{}, outside = float3{3, 0, 0};
            for (unsigned i = 0; i < directions.size(); ++i)
                out.write(i, make_float4(guide.pdf(p, Float3{to_runes(directions[i])}).value,
                                         guide.pdf(outside, Float3{to_runes(directions[i])}).value,
                                         cast<float>(guide.valid_at(Float3{float3{1, 1, 1}})), guide.fluence(p)));
            out.write(unsigned(directions.size()), make_float4(cached.at(p), cached.at(outside), unchanged.at(outside),
                                                               guide.pdf(p, Float3{float3{}}).value));
        };
        check(!kernel.build_error() && kernel.captures().size() == 1, "affine lookup capture/recording failed");
        if (nodes) check(nodes == kernel.ir_function().nodes.size(), "affine IR grows with cell count");
        nodes = kernel.ir_function().nodes.size();
        const auto shader = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(shader(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < directions.size(); ++i) {
            near(values[i][0], direction_guide_pdf(host, {}, directions[i]), 2e-6,
                 "native affine PDF differs from host");
            check(values[i][1] == 0.f && values[i][2] == 1.f && values[i][3] > 0.f, "native domain/fluence failed");
        }
        const auto tail = values.back();
        check(tail[0] == direction_guide_fluence(host, {}) && tail[1] == 1.f && tail[2] == 0.f && tail[3] == 0.f,
              "positive functional support/phase-only fallback changed");
        auto malformed = host;
        malformed.table[4][0] = 1.1f;
        rejects([&] { (void)upload_direction_guide(device, malformed); }, "nonpositive affine model admitted");
        malformed = host;
        malformed.angular_enabled = false;
        rejects([&] { (void)upload_direction_guide(device, malformed); }, "inconsistent angular bypass admitted");
    }
    std::cout << "native affine lookup, compact fixed IR and fluence fallback passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        host_contract();
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        native_lookup(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
