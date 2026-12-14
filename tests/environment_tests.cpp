#include "light/environment_sampling.hpp"
#include "core/pcg.hpp"
#include "test_device.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>

namespace {
using sowilo::Vec3;
using sowilo::EnvironmentProjection;
using sowilo::test::require;
constexpr double pi = std::numbers::pi;
void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
void near(double a, double b, const std::string &message, double tolerance = 2e-5) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance * (1. + std::abs(b)),
          message + ": actual=" + std::to_string(a) + ", expected=" + std::to_string(b));
}
void near(Vec3 a, Vec3 b, const std::string &message, double tolerance = 2e-5) {
    near(a[0], b[0], message + " R/X", tolerance);
    near(a[1], b[1], message + " G/Y", tolerance);
    near(a[2], b[2], message + " B/Z", tolerance);
}
template <typename F> void rejects(F &&f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "invalid environment accepted");
}
Vec3 world(const std::array<float, 9> &r, Vec3 v) {
    return sowilo::checked_normalize({r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
                              r[6] * v[0] + r[7] * v[1] + r[8] * v[2]});
}
Vec3 center(unsigned x, unsigned y, unsigned width, unsigned height,
            EnvironmentProjection projection = EnvironmentProjection::LatLong) {
    if (projection == EnvironmentProjection::EqualArea)
        return sowilo::equal_area_direction({(x + .5f) / width, (y + .5f) / height});
    const double theta = pi * (y + .5) / height, phi = 2. * pi * (x + .5) / width;
    return {static_cast<float>(std::sin(theta) * std::cos(phi)), static_cast<float>(std::cos(theta)),
            static_cast<float>(std::sin(theta) * std::sin(phi))};
}
double area(unsigned y, unsigned width, unsigned height,
            EnvironmentProjection projection = EnvironmentProjection::LatLong) {
    if (projection == EnvironmentProjection::EqualArea) return 4. * pi / (double(width) * height);
    return (2. * pi / width) * (std::cos(pi * y / height) - std::cos(pi * (y + 1.) / height));
}
Vec3 latitude_direction(double u, double v) {
    return {float(std::sin(pi * v) * std::cos(2 * pi * u)), float(std::cos(pi * v)),
            float(std::sin(pi * v) * std::sin(2 * pi * u))};
}
std::array<double, 3> latitude_reference(const sowilo::Environment &source, double u, double v) {
    const auto w = int(source.image.width), h = int(source.image.height);
    const double x = u * w - .5, y = v * h - .5;
    const int ix = int(std::floor(x)), iy = int(std::floor(y));
    const double fx = x - ix, fy = y - iy;
    std::array<double, 3> result{};
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const auto p = source.image.pixels[std::clamp(iy + dy, 0, h - 1) * w + (ix + dx + w) % w] * source.scale;
            const double weight = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
            result[0] += weight * p[0];
            result[1] += weight * p[1];
            result[2] += weight * p[2];
        }
    return result;
}
std::array<double, 3> latitude_cell_integral(const sowilo::Environment &source, unsigned x, unsigned y) {
    // Independent quadrature of reconstructed radiance against spherical area.
    constexpr std::array nodes{-.9602898564975363, -.7966664774136267, -.5255324099163290, -.1834346424956498,
                               .1834346424956498,  .5255324099163290,  .7966664774136267,  .9602898564975363};
    constexpr std::array weights{.1012285362903763, .2223810344533745, .3137066458778873, .3626837833783620,
                                 .3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
    std::array<double, 3> result{};
    for (double dx : {.25, .75})
        for (int half = 0; half < 2; ++half)
            for (unsigned i = 0; i < nodes.size(); ++i) {
                const double u = (x + dx) / source.image.width,
                             v = (y + half * .5 + (nodes[i] + 1) * .25) / source.image.height;
                const auto value = latitude_reference(source, u, v);
                const double weight =
                    weights[i] * pi * pi * std::sin(pi * v) / (4. * source.image.width * source.image.height);
                for (unsigned c = 0; c < 3; ++c) result[c] += value[c] * weight;
            }
    return result;
}
double luminance(const std::array<double, 3> &v) { return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]; }
sowilo::Environment fixture() {
    sowilo::Environment source;
    source.image.width = 8;
    source.image.height = 6;
    source.scale = {2, .5f, 1};
    for (unsigned i = 0; i != 48; ++i) source.image.pixels.push_back({.1f + i * .02f, .3f + (i % 5), .2f + (i % 3)});
    return source;
}
void host_contracts(EnvironmentProjection projection) {
    auto source = fixture();
    source.projection = projection;
    auto env = sowilo::make_environment_distribution(source);
    check(env.alias_count == 64 && env.radiance_pdf.size() == 48 && env.alias.size() == env.alias_count &&
              env.alias_probability.size() == env.alias_count,
          "non-power-of-two environment must pad only the alias table");
    for (std::uint32_t i = 48; i < env.alias_count; ++i)
        check(env.alias_probability[i] == 0.f && env.alias[i] < 48, "padding bucket must alias a real pixel");
    double expected_integral = 0., normalization = 0.;
    for (unsigned y = 0; y != env.height; ++y)
        for (unsigned x = 0; x != env.width; ++x) {
            const auto value = source.image.pixels[y * env.width + x] * source.scale;
            expected_integral += projection == EnvironmentProjection::LatLong
                                     ? luminance(latitude_cell_integral(source, x, y))
                                     : (.2126 * value[0] + .7152 * value[1] + .0722 * value[2]) *
                                           area(y, env.width, env.height, projection);
            normalization += env.radiance_pdf[y * env.width + x][3] * area(y, env.width, env.height, projection);
        }
    near(env.integral, expected_integral, "exact spherical luminance integral", 1e-12);
    near(normalization, 1., "PDF integral", 1e-7);
    for (unsigned i = 0; i != env.radiance_pdf.size(); ++i) {
        const auto p = env.radiance_pdf[i];
        double cell_luminance = luminance(latitude_cell_integral(source, i % env.width, i / env.width)) /
                                area(i / env.width, env.width, env.height);
        if (projection == EnvironmentProjection::EqualArea) {
            // Midpoint quadrature is exact on each bilinear quarter-cell.
            cell_luminance = 0.;
            for (float dy : {.25f, .75f})
                for (float dx : {.25f, .75f}) {
                    const auto value = sowilo::environment_eval(
                        env, sowilo::equal_area_direction(
                                 {(i % env.width + dx) / env.width, (i / env.width + dy) / env.height}));
                    cell_luminance += (.2126 * value[0] + .7152 * value[1] + .0722 * value[2]) / 4.;
                }
        }
        near(p[3], cell_luminance / expected_integral, "conditional PDF follows cell-average luminance", 2e-7);
    }

    const std::array<std::array<float, 9>, 3> rotations{
        {{1, 0, 0, 0, 1, 0, 0, 0, 1},
         {0, 0, 1, 0, 1, 0, -1, 0, 0},
         // Exact inherited Shaderball metadata, including determinant -1.
         {-.386527f, -.922278f, 0, 0, 0, 1, .922278f, -.386527f, 0}}};
    for (const auto &rotation : rotations) {
        source.rotation = rotation;
        env = sowilo::make_environment_distribution(source);
        for (unsigned y = 0; y != env.height; ++y)
            for (unsigned x = 0; x != env.width; ++x) {
                const auto direction = world(rotation, center(x, y, env.width, env.height, projection));
                near(sowilo::environment_eval(env, direction), source.image.pixels[y * env.width + x] * source.scale,
                     "rotation/handedness texel lookup");
                near(sowilo::environment_pdf(env, direction), env.radiance_pdf[y * env.width + x][3],
                     "rotated PDF lookup");
            }
    }
    auto bright = fixture();
    bright.projection = projection;
    bright.scale = {1, 1, 1};
    bright.image.pixels.assign(48, {});
    bright.image.pixels[35] = {7, 7, 7};
    const auto spot = sowilo::make_environment_distribution(bright);
    sowilo::sampling::Pcg32 rng{7, 3, 1};
    double phi_mean = 0., cosine_mean = 0., energy = 0.;
    double expected_cosine = 0.;
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 8; ++x)
            expected_cosine += spot.radiance_pdf[y * 8 + x][3] * area(y, 8, 6) * .5 *
                               (std::cos(pi * y / 6) + std::cos(pi * (y + 1) / 6));
    for (unsigned i = 0; i != 20000; ++i) {
        const auto sample = sowilo::environment_sample(spot, rng.next(), rng.next(), rng.next());
        if (projection == EnvironmentProjection::EqualArea) {
            const auto uv = sowilo::equal_area_uv(sample.wi);
            const auto x = static_cast<unsigned>(uv[0] * 8), y = static_cast<unsigned>(uv[1] * 6);
            check(x >= 2 && x <= 4 && y >= 3 && y <= 5, "equal-area alias covers filtered neighbors");
            const auto mass = (x == 3 ? .75 : .125) * (y == 4 ? .75 : .125);
            near(sample.pdf, mass / area(4, 8, 6, projection), "filtered cell solid-angle PDF");
            const auto value = 7.f * std::max(0.f, 1.f - std::abs(uv[0] * 8.f - 3.5f)) *
                               std::max(0.f, 1.f - std::abs(uv[1] * 6.f - 4.5f));
            near(sample.radiance, {value, value, value}, "bilinear radiance inside the sampled cell");
            phi_mean += uv[0];
            cosine_mean += uv[1];
        } else {
            double phi = std::atan2(sample.wi[2], sample.wi[0]);
            if (phi < 0) phi += 2 * pi;
            const auto value =
                latitude_reference(bright, phi / (2 * pi), std::acos(std::clamp(double(sample.wi[1]), -1., 1.)) / pi);
            near(sample.radiance, {float(value[0]), float(value[1]), float(value[2])},
                 "latitude sample reconstructs the bright texel tent");
            check(sample.pdf > 0., "filtered latitude samples have positive PDF");
            phi_mean += phi;
            cosine_mean += sample.wi[1];
        }
        energy += sample.radiance[0] / sample.pdf;
    }
    near(energy / 20000, spot.integral, "importance samples recover all emitted energy", .02);
    near(phi_mean / 20000, projection == EnvironmentProjection::EqualArea ? 3.5 / 8 : 2. * pi * 3.5 / 8,
         "alias residual uniform horizontal coordinate", .004);
    near(cosine_mean / 20000, projection == EnvironmentProjection::EqualArea ? 4.5 / 6 : expected_cosine,
         "solid-angle vertical sampling coordinate", .004);

    for (const bool black : {false, true}) {
        auto uniform = fixture();
        uniform.scale = {1, 1, 1};
        uniform.projection = projection;
        uniform.image.pixels.assign(48, black ? Vec3{} : Vec3{2, 2, 2});
        const auto distribution = sowilo::make_environment_distribution(uniform);
        double y_mean = 0., y_squared = 0.;
        for (unsigned i = 0; i != 30000; ++i) {
            const auto sample = sowilo::environment_sample(distribution, rng.next(), rng.next(), rng.next());
            near(sample.pdf, 1. / (4. * pi), "constant/black uniform sphere PDF", 1e-7);
            near(sample.radiance, black ? Vec3{} : Vec3{2, 2, 2}, "uniform sphere radiance");
            y_mean += sample.wi[1];
            y_squared += sample.wi[1] * sample.wi[1];
        }
        near(y_mean / 30000, 0., "uniform sphere mean", .01);
        near(y_squared / 30000, 1. / 3., "uniform sphere second moment", .01);
    }
    sowilo::EnvironmentDistribution disabled;
    near(sowilo::environment_pdf(disabled, {1, 0, 0}), 0., "disabled PDF");
    near(sowilo::environment_eval(disabled, {1, 0, 0}), {}, "disabled radiance");
    rejects([&] {
        auto bad = source;
        bad.image.width = 0;
        (void)sowilo::make_environment_distribution(bad);
    });
    rejects([&] {
        auto bad = source;
        bad.image.pixels[0][0] = std::numeric_limits<float>::infinity();
        (void)sowilo::make_environment_distribution(bad);
    });
    rejects([&] {
        auto bad = source;
        bad.scale[0] = -1;
        (void)sowilo::make_environment_distribution(bad);
    });
    rejects([&] {
        auto bad = source;
        bad.rotation[0] = 2;
        (void)sowilo::make_environment_distribution(bad);
    });
    rejects([&] { (void)sowilo::environment_sample(env, 1.f, 0.f, 0.f); });
    rejects([&] { (void)sowilo::environment_sample(env, 0.f, 1.f, 0.f); });
    rejects([&] { (void)sowilo::environment_sample(env, 0.f, 0.f, 1.f); });
}

void filtered_sampling_support() {
    for (auto projection : {EnvironmentProjection::LatLong, EnvironmentProjection::EqualArea})
        for (const auto [width, height] : {std::pair{8u, 6u}, {1u, 4u}, {4u, 1u}, {1u, 1u}}) {
            sowilo::Environment source;
            source.projection = projection;
            source.image = {width, height, std::vector<Vec3>(width * height)};
            // Sparse maps exercise reflected seams and filtering into dark neighbors.
            for (const auto bright : {0u, width - 1, width * (height - 1), width * height - 1, width * height / 2}) {
                source.image.pixels[bright] = {7, 7, 7};
                const auto env = sowilo::make_environment_distribution(source);
                double integral = 0., normalization = 0.;
                for (unsigned y = 0; y < height; ++y)
                    for (unsigned x = 0; x < width; ++x)
                        for (float dy : {.25f, .75f})
                            for (float dx : {.25f, .75f}) {
                                const auto direction =
                                    projection == EnvironmentProjection::EqualArea
                                        ? sowilo::equal_area_direction({(x + dx) / width, (y + dy) / height})
                                        : latitude_direction((x + dx) / width, (y + dy) / height);
                                const auto radiance = sowilo::environment_eval(env, direction)[0];
                                const auto pdf = sowilo::environment_pdf(env, direction);
                                check(radiance == 0.f || pdf > 0.f, "filtered radiance must have sampling support");
                                if (projection == EnvironmentProjection::EqualArea)
                                    integral += radiance * pi / (width * height);
                                normalization += pdf * area(y, width, height, projection) / 4.;
                            }
                if (projection == EnvironmentProjection::LatLong)
                    for (unsigned y = 0; y < height; ++y)
                        for (unsigned x = 0; x < width; ++x)
                            integral += luminance(latitude_cell_integral(source, x, y));
                near(integral, env.integral, "filtered energy agrees with spherical quadrature");
                near(normalization, 1., "filtered sparse-map PDF normalization", 1e-7);
                source.image.pixels[bright] = {};
            }
        }
}

void latitude_polar_integrals() {
    // 157/158 straddle the analytic/Taylor switch; tall maps stress polar precision.
    for (const unsigned height : {157u, 158u, 4096u, 65536u}) {
        sowilo::Environment source;
        source.image = {1, height, std::vector<Vec3>(height)};
        for (const unsigned bright : {0u, 1u, height - 2, height - 1}) {
            source.image.pixels[bright] = {1, 1, 1};
            const auto env = sowilo::make_environment_distribution(source);
            const unsigned first = bright == 0 ? 0 : bright - 1;
            const unsigned last = std::min(bright + 1, height - 1);
            double integral = 0.;
            for (unsigned y = first; y <= last; ++y) integral += luminance(latitude_cell_integral(source, 0, y));
            near(env.integral / integral, 1., "polar energy relative to independent quadrature", 1e-10);
            double normalization = 0.;
            for (unsigned y = 0; y < height; ++y) {
                const double mass = env.radiance_pdf[y][3] * area(y, 1, height);
                const double expected =
                    y >= first && y <= last ? luminance(latitude_cell_integral(source, 0, y)) / integral : 0.;
                near(mass, expected, "polar cell probability agrees with quadrature", 1e-7);
                normalization += mass;
            }
            near(normalization, 1., "polar PDF normalization", 1e-7);
            source.image.pixels[bright] = {};
        }
    }
}

void equal_area_signed_seams(runes::Device &device) {
    using namespace runes;
    // All four corners sample the same filtered color. Compare the UVs directly
    // to verify that the sign bits select the same edge on host and device.
    const std::array<float3, 8> directions{{
        {0.f, 0.f, -1.f}, {-0.f, 0.f, -1.f}, {0.f, -0.f, -1.f}, {-0.f, -0.f, -1.f},
        {0.f, .6f, -.8f}, {-0.f, .6f, -.8f}, {.6f, 0.f, -.8f}, {.6f, -0.f, -.8f},
    }};
    const auto input = require(device.create_buffer<float3>(directions));
    auto output = device.create_buffer<float2>(directions.size());
    Kernel1D kernel = [](BufferRead<float3> in, BufferWrite<float2> out) {
        const auto id = dispatch_id().x;
        out.write(id, sowilo::dsl::equal_area_uv(in.read(id)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(directions.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < directions.size(); ++i) {
        const auto uv = sowilo::equal_area_uv(directions[i]);
        near(values[i][0], uv[0], "equal-area signed seam U");
        near(values[i][1], uv[1], "equal-area signed seam V");
    }
}

void equal_area_mapping(runes::Device &device) {
    using namespace runes;
    const std::array<sowilo::Vec2, 6> axes{{{.5f, .5f}, {1, 1}, {1, .5f}, {0, .5f}, {.5f, 1}, {.5f, 0}}};
    const std::array<Vec3, 6> directions{{{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}};
    for (unsigned i = 0; i < axes.size(); ++i)
        near(sowilo::equal_area_direction(axes[i]), directions[i], "equal-area pole/axis convention");
    sowilo::sampling::Pcg32 rng{73, 11, 5};
    for (unsigned i = 0; i < 2000; ++i) {
        const sowilo::Vec2 uv{rng.next(), rng.next()};
        const auto d = sowilo::equal_area_direction(uv);
        const auto recovered = sowilo::equal_area_uv(d);
        near(sowilo::length(d), 1, "equal-area unit direction");
        near(recovered[0], uv[0], "equal-area inverse U");
        near(recovered[1], uv[1], "equal-area inverse V");
    }
    for (auto uv : {sowilo::Vec2{.63f, .72f}, {.12f, .21f}, {.17f, .85f}, {.75f, .34f}}) {
        constexpr float h = .001f;
        const auto du =
            (sowilo::equal_area_direction({uv[0] + h, uv[1]}) - sowilo::equal_area_direction({uv[0] - h, uv[1]})) / (2 * h);
        const auto dv =
            (sowilo::equal_area_direction({uv[0], uv[1] + h}) - sowilo::equal_area_direction({uv[0], uv[1] - h})) / (2 * h);
        near(sowilo::length(sowilo::cross(du, dv)), 4 * pi, "equal-area Jacobian", .001);
    }
    sowilo::Environment source;
    source.projection = EnvironmentProjection::EqualArea;
    source.image.width = source.image.height = 4;
    for (unsigned i = 0; i < 16; ++i) source.image.pixels.push_back({float(i), .3f * i, 2.f * i});
    const auto distribution = sowilo::make_environment_distribution(source);
    const auto env = sowilo::upload_environment(device, distribution);
    const std::array<sowilo::Vec2, 8> seams{
        {{0, .375f}, {1, .375f}, {.375f, 0}, {.375f, 1}, {0, 0}, {0, 1}, {1, 0}, {1, 1}}};
    const std::array<float, 8> expected{{6, 9, 1.5f, 13.5f, 7.5f, 7.5f, 7.5f, 7.5f}};
    std::vector<float2> coordinates;
    for (const auto uv : seams) coordinates.push_back({uv[0], uv[1]});
    const auto input = require(device.create_buffer<float2>(coordinates));
    auto output = device.create_buffer<float3>(seams.size());
    Kernel1D kernel = [&](BufferRead<float2> uv, BufferWrite<float3> result) {
        const auto id = dispatch_id().x;
        result.write(id, sowilo::dsl::environment_eval(env, sowilo::dsl::equal_area_direction(uv.read(id))));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(seams.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < seams.size(); ++i) {
        const Vec3 value{expected[i], .3f * expected[i], 2.f * expected[i]};
        near(sowilo::environment_eval(distribution, sowilo::equal_area_direction(seams[i])), value,
             "host seam reflects adjacent texels");
        near({values[i][0], values[i][1], values[i][2]}, value, "device seam reflects adjacent texels");
    }
}

void latitude_reconstruction(runes::Device &device) {
    using namespace runes;
    sowilo::Environment source;
    source.image.width = 4;
    source.image.height = 2;
    for (unsigned i = 0; i < 8; ++i) source.image.pixels.push_back({float(i), float(i), float(i)});
    const auto distribution = sowilo::make_environment_distribution(source);
    const auto env = sowilo::upload_environment(device, distribution);
    const std::array<sowilo::Vec2, 8> uv{
        {{0, .25f}, {1, .25f}, {.25f, .25f}, {.125f, .5f}, {.125f, .01f}, {.125f, .99f}, {0, .75f}, {.25f, .5f}}};
    const std::array<float, 8> expected{{1.5f, 1.5f, .5f, 2, 0, 4, 5.5f, 2.5f}};
    std::vector<float3> directions;
    for (auto p : uv) {
        const auto d = latitude_direction(p[0], p[1]);
        directions.push_back({d[0], d[1], d[2]});
    }
    const auto input = require(device.create_buffer<float3>(directions));
    auto output = device.create_buffer<float3>(uv.size());
    Kernel1D kernel = [&](BufferRead<float3> in, BufferWrite<float3> out) {
        const auto id = dispatch_id().x;
        out.write(id, sowilo::dsl::environment_eval(env, in.read(id)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(uv.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < uv.size(); ++i) {
        const Vec3 value{expected[i], expected[i], expected[i]};
        near(sowilo::environment_eval(distribution, latitude_direction(uv[i][0], uv[i][1])), value,
             "latitude host interpolation, wrapped seam and clamped poles");
        near({values[i][0], values[i][1], values[i][2]}, value,
             "latitude device interpolation, wrapped seam and clamped poles");
    }
}

void device_contracts(runes::Device &device, EnvironmentProjection projection, bool grouped = false) {
    using namespace runes;
    auto source = fixture();
    source.projection = projection;
    source.rotation = {-.386527f, -.922278f, 0, 0, 0, 1, .922278f, -.386527f, 0};
    if (grouped) {
        source.image.width = 7;
        source.image.height = 5;
        source.image.pixels.resize(35);
    }
    const auto distribution = sowilo::make_environment_distribution(source, grouped ? 16u : 1u << 24);
    if (grouped) {
        check(distribution.proposal_stride == 2 && distribution.proposal_width == 4 &&
                  distribution.proposal_height == 3 && distribution.alias_count == 16,
              "odd image dimensions require partial edge cells");
        const auto full = sowilo::make_environment_distribution(source);
        near(distribution.integral, full.integral, "coarsening retains integrated radiance");
        double mass = 0.;
        for (unsigned y = 0; y < 5; ++y)
            for (unsigned x = 0; x < 7; ++x) {
                const auto direction = world(source.rotation, center(x, y, 7, 5, projection));
                const auto pdf = sowilo::environment_pdf(distribution, direction);
                mass += pdf * area(y, 7, 5, projection);
                double full_mass = 0., cell_area = 0.;
                for (auto j = y / 2 * 2; j < std::min(5u, y / 2 * 2 + 2); ++j)
                    for (auto i = x / 2 * 2; i < std::min(7u, x / 2 * 2 + 2); ++i) {
                        cell_area += area(j, 7, 5, projection);
                        full_mass += full.radiance_pdf[j * 7 + i][3] * area(j, 7, 5, projection);
                    }
                near(pdf, full_mass / cell_area, "merged proposal density");
            }
        near(mass, 1., "merged proposal mass");
        auto black = source;
        black.image.pixels.assign(35, {});
        const auto dark = sowilo::make_environment_distribution(black, 16);
        for (auto pdf : dark.proposal_pdf) near(pdf, 1. / (4. * pi), "uniform dark proposals");
        rejects([&] { (void)sowilo::make_environment_distribution(source, 0); });
        rejects([&] { (void)sowilo::make_environment_distribution(source, 17); });
    }
    const auto env = sowilo::upload_environment(device, distribution);
    std::vector<float3> randoms;
    sowilo::sampling::Pcg32 rng{13, 6, 1};
    for (unsigned i = 0; i != 2048; ++i) randoms.push_back({rng.next(), rng.next(), rng.next()});
    auto inputs = require(device.create_buffer<float3>(randoms));
    auto directions = device.create_buffer<float4>(randoms.size()),
         radiances = device.create_buffer<float4>(randoms.size());
    Kernel1D sample = [&](BufferRead<float3> input, BufferWrite<float4> wi_pdf, BufferWrite<float4> radiance_measure) {
        const auto id = dispatch_id().x;
        const auto uv = input.read(id);
        const auto value = sowilo::dsl::environment_sample(env, extract<0>(uv), extract<1>(uv), extract<2>(uv));
        wi_pdf.write(id, sowilo::dsl::pack(value.wi, value.pdf.value));
        radiance_measure.write(id, sowilo::dsl::pack(value.radiance, cast<float>(value.pdf.measure)));
    };
    auto pipeline = require(device.compile(sample));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(inputs, directions, radiances), static_cast<unsigned>(randoms.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto wi_pdf = require(directions.download()), emitted = require(radiances.download());
    for (unsigned i = 0; i != randoms.size(); ++i) {
        const auto expected = sowilo::environment_sample(distribution, randoms[i][0], randoms[i][1], randoms[i][2]);
        near({wi_pdf[i][0], wi_pdf[i][1], wi_pdf[i][2]}, expected.wi, "device environment sample direction", 4e-5);
        near(wi_pdf[i][3], expected.pdf, "device conditional PDF");
        near({emitted[i][0], emitted[i][1], emitted[i][2]}, expected.radiance, "device radiance");
        check(emitted[i][3] == static_cast<float>(sowilo::dsl::PdfMeasure::SolidAngle),
              "environment PDF lost solid-angle measure");
    }
    std::vector<float3> lookup_directions;
    for (unsigned y = 0; y != env.height; ++y)
        for (unsigned x = 0; x != env.width; ++x) {
            const auto v = world(env.rotation, center(x, y, env.width, env.height, projection));
            lookup_directions.push_back({v[0], v[1], v[2]});
        }
    auto lookup_input = require(device.create_buffer<float3>(lookup_directions));
    auto lookup_output = device.create_buffer<float4>(lookup_directions.size());
    Kernel1D evaluate = [&](BufferRead<float3> input, BufferWrite<float4> output) {
        const auto id = dispatch_id().x;
        const auto wi = input.read(id);
        output.write(
            id, sowilo::dsl::pack(sowilo::dsl::environment_eval(env, wi), sowilo::dsl::environment_pdf(env, wi).value));
    };
    auto lookup_pipeline = require(device.compile(evaluate));
    CommandEncoder lookup;
    require(
        lookup.dispatch(lookup_pipeline(lookup_input, lookup_output), static_cast<unsigned>(lookup_directions.size())));
    require(require(device.submit(std::move(lookup))).wait());
    const auto evaluated = require(lookup_output.download());
    for (unsigned i = 0; i != evaluated.size(); ++i) {
        for (unsigned c = 0; c != 3; ++c)
            near(evaluated[i][c], distribution.radiance_pdf[i][c], "device radiance at original resolution");
        near(evaluated[i][3], sowilo::environment_pdf(distribution, lookup_directions[i]),
             "device eval/PDF cell agreement");
    }
    if (grouped) return;

    auto dark_source = fixture();
    dark_source.image.pixels.assign(48, {});
    dark_source.projection = projection;
    const auto dark = sowilo::upload_environment(device, sowilo::make_environment_distribution(dark_source));
    const sowilo::EnvironmentResources disabled;
    auto edge_output = device.create_buffer<float4>(3u);
    Kernel1D edge_cases = [&](BufferWrite<float4> output) {
        const auto black = sowilo::dsl::environment_sample(dark, Float{0.f}, Float{0.f}, Float{0.f});
        output.write(0u, sowilo::dsl::pack(black.radiance, black.pdf.value));
        const auto end =
            sowilo::dsl::environment_sample(dark, Float{0x1.fffffep-1f}, Float{0x1.fffffep-1f}, Float{0x1.fffffep-1f});
        output.write(1u, sowilo::dsl::pack(end.radiance, end.pdf.value));
        const auto none = sowilo::dsl::environment_sample(disabled, Float{.5f}, Float{.5f}, Float{.5f});
        output.write(2u, sowilo::dsl::pack(none.radiance, cast<float>(none.pdf.measure)));
    };
    auto edge_pipeline = require(device.compile(edge_cases));
    CommandEncoder edge_commands;
    require(edge_commands.dispatch(edge_pipeline(edge_output), 1u));
    require(require(device.submit(std::move(edge_commands))).wait());
    const auto edges = require(edge_output.download());
    for (unsigned i = 0; i != 2; ++i) {
        near({edges[i][0], edges[i][1], edges[i][2]}, {}, "black environment boundary radiance");
        near(edges[i][3], 1. / (4. * pi), "black environment boundary density");
    }
    check(edges[2] == float4{}, "disabled environment read an unallocated buffer or kept a PDF measure");
}

void large_map_alias_precision(runes::Device &device, std::uint32_t width, std::uint32_t height) {
    using namespace runes;
    // Cover both the Shaderball HDR's power-of-two cell count and a larger
    // non-power-of-two image. Alternating azimuthal columns have identical
    // spherical areas. Bilinear cell averages have probability 0.4/0.6.
    sowilo::Environment source;
    source.image.width = width;
    source.image.height = height;
    const std::uint32_t count = source.image.width * source.image.height;
    source.image.pixels.resize(count);
    for (std::uint32_t i = 0; i != count; ++i) {
        const float value = (i & 1u) ? .7f : .3f;
        source.image.pixels[i] = {value, value, value};
    }
    const auto distribution = sowilo::make_environment_distribution(source);
    if (distribution.alias_count != count) {
        // Exhaust every possible sampler uniform. Multiplication by the
        // padded power of two is exact, so every bucket gets the same number
        // of inputs even when the real image has six million pixels.
        constexpr std::uint32_t draws = 1u << 24;
        std::vector<std::uint8_t> original_counts(count), padded_counts(distribution.alias_count);
        for (std::uint32_t i = 0; i < draws; ++i) {
            const float u = static_cast<float>(i) * 0x1p-24f;
            const auto original = static_cast<std::uint32_t>(u * count);
            const auto padded = static_cast<std::uint32_t>(u * distribution.alias_count);
            check(original < count && padded < distribution.alias_count, "24-bit alias bucket exceeds storage");
            ++original_counts[original];
            ++padded_counts[padded];
        }
        const auto [minimum, maximum] = std::minmax_element(original_counts.begin(), original_counts.end());
        check(*minimum != *maximum, "non-power-of-two fixture must expose unequal raw bucket probabilities");
        for (const auto bucket : padded_counts)
            check(bucket == draws / distribution.alias_count, "padded alias buckets are not exactly equiprobable");
        std::cout << count << " real pixels: old bucket multiplicities " << unsigned(*minimum) << ".."
                  << unsigned(*maximum) << ", padded buckets exactly " << draws / distribution.alias_count << " each\n";
    }
    double correct_mass = 0., old_split_mass = 0.;
    for (std::uint32_t i = 0; i != distribution.alias_count; ++i) {
        const double q = distribution.alias_probability[i];
        // Exact enumeration of the residual values available when a 24-bit
        // PCG uniform is multiplied by the bucket count. This is the old bug's
        // analytic expectation, without sampling noise or trig roundoff.
        const double residual_values = (1u << 24) / distribution.alias_count;
        const double old_q = std::ceil(q * residual_values) / residual_values;
        check(distribution.alias[i] < count, "alias points outside real image");
        if (i >= count) check(q == 0., "padding bucket has nonzero mass");
        if (i < count && (i & 1u) == 0) {
            correct_mass += q / distribution.alias_count;
            old_split_mass += old_q / distribution.alias_count;
        }
        if ((distribution.alias[i] & 1u) == 0) {
            correct_mass += (1. - q) / distribution.alias_count;
            old_split_mass += (1. - old_q) / distribution.alias_count;
        }
    }
    near(correct_mass, .4, "stored alias table low-column probability", 1e-7);
    check(std::abs(old_split_mass - correct_mass) > .01,
          "large-map fixture does not expose the old residual split bias");
    constexpr std::uint32_t samples = 65536;
    std::vector<float3> randoms;
    randoms.reserve(samples);
    sowilo::sampling::Pcg32 rng{91, 19, 7};
    std::uint32_t host_low = 0;
    for (std::uint32_t i = 0; i != samples; ++i) {
        // Renderer sampler precision, with three independent 24-bit draws.
        const float u_index = rng.next(), u_alias_phi = rng.next(), v_cos = rng.next();
        randoms.push_back({u_index, u_alias_phi, v_cos});
        const auto sampled = sowilo::environment_sample(distribution, u_index, u_alias_phi, v_cos);
        host_low += sampled.pdf < 1. / (4 * pi);
    }
    const auto environment = sowilo::upload_environment(device, distribution);
    auto input = require(device.create_buffer<float3>(randoms));
    auto output = device.create_buffer<float2>(samples);
    Kernel1D kernel = [&](BufferRead<float3> uniforms, BufferWrite<float2> radiance) {
        const auto id = dispatch_id().x;
        const auto u = uniforms.read(id);
        const auto sampled = sowilo::dsl::environment_sample(environment, extract<0>(u), extract<1>(u), extract<2>(u));
        radiance.write(id, make_float2(extract<0>(sampled.radiance), sampled.pdf.value));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), samples));
    require(require(device.submit(std::move(commands))).wait());
    std::uint32_t device_low = 0;
    for (auto value : require(output.download())) {
        check(value[0] >= .3f - 1e-6f && value[0] <= .7f + 1e-6f, "large-map sample returned invalid radiance");
        device_low += value[1] < 1. / (4 * pi);
    }
    const double host_mass = static_cast<double>(host_low) / samples;
    const double device_mass = static_cast<double>(device_low) / samples;
    near(host_mass, correct_mass, "24-bit host alias selection probability", .006);
    near(device_mass, correct_mass, "24-bit device alias selection probability", .006);
    std::cout << count << "-cell low-column mass: expected=" << correct_mass << ", old split=" << old_split_mass
              << ", host=" << host_mass << ", device=" << device_mass << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        filtered_sampling_support();
        for (auto projection : {EnvironmentProjection::LatLong, EnvironmentProjection::EqualArea}) {
            host_contracts(projection);
            device_contracts(device, projection);
            device_contracts(device, projection, true);
        }
        equal_area_mapping(device);
        equal_area_signed_seams(device);
        latitude_reconstruction(device);
        latitude_polar_integrals();
        large_map_alias_precision(device, 2048, 1024);
        large_map_alias_precision(device, 3000, 2000);
        std::cout
            << "environment normalization, alias sampling, rotations, solid-angle PDFs and CPU/device agreement passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
