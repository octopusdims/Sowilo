#include "light/environment_distribution.hpp"
#include "core/runes.hpp"
#include "light/equal_area.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace sowilo {
namespace {
constexpr double pi = std::numbers::pi;
double solid_angle(std::uint32_t y, std::uint32_t width, std::uint32_t height, EnvironmentProjection projection) {
    if (projection == EnvironmentProjection::EqualArea) return 4. * pi / (double(width) * height);
    // This sine product avoids cancellation in the polar rows.
    return (2. * pi / width) * 2. * std::sin(pi * (y + .5) / height) * std::sin(pi * .5 / height);
}
void valid(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(std::string{"environment distribution: "} + message);
}
Vec3 rotate(const std::array<float, 9> &r, Vec3 v, bool transpose) {
    return transpose ? Vec3{r[0] * v[0] + r[3] * v[1] + r[6] * v[2], r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
                            r[2] * v[0] + r[5] * v[1] + r[8] * v[2]}
                     : Vec3{r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
                            r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
}
Vec3 local_direction(const EnvironmentDistribution &env, Vec3 world) {
    valid(finite(world) && length(world) > 0.f, "lookup direction must be finite and nonzero");
    return checked_normalize(rotate(env.rotation, checked_normalize(world), true));
}
std::size_t latlong_texel(int x, int y, std::uint32_t width, std::uint32_t height) {
    x = (x + static_cast<int>(width)) % static_cast<int>(width);
    y = std::clamp(y, 0, static_cast<int>(height) - 1);
    return std::size_t(y) * width + x;
}
std::size_t texel(const EnvironmentDistribution &env, int x, int y) {
    return env.projection == EnvironmentProjection::EqualArea ? equal_area_texel(x, y, env.width, env.height)
                                                              : latlong_texel(x, y, env.width, env.height);
}
// Integrals of the three vertical reconstruction weights over a latitude cell.
// For t measured from the cell center, the next-row tent is t/step on [0, half].
// Its integral against sin(center+t) splits into cosine and sine moments;
// the previous-row tent has the opposite sine moment.
std::array<double, 3> latitude_weights(std::uint32_t y, std::uint32_t height) {
    const double step = pi / height, half = step / 2., center = (y + .5) * step;
    const double cosine_moment = (half * std::sin(half) - 2. * std::pow(std::sin(half / 2.), 2)) / step;
    const double h2 = half * half;
    // sin(h)-h*cos(h) loses precision for small h. Below .01, the omitted
    // Taylor term has relative magnitude h^6/15120 < 7e-17.
    const double sine_moment =
        (half < .01 ? half * h2 * (1. / 3. - h2 / 30. + h2 * h2 / 840.) : std::sin(half) - half * std::cos(half)) /
        step;
    const double previous = std::sin(center) * cosine_moment - std::cos(center) * sine_moment;
    const double next = std::sin(center) * cosine_moment + std::cos(center) * sine_moment;
    const double total = 2. * std::sin(center) * std::sin(half);
    return {previous, total - previous - next, next};
}
std::array<double, 2> image_position(const EnvironmentDistribution &env, Vec3 world) {
    const auto local = local_direction(env, world);
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local);
        return {uv[0] * env.width, uv[1] * env.height};
    }
    double phi = std::atan2(static_cast<double>(local[2]), static_cast<double>(local[0]));
    if (phi < 0.) phi += 2. * pi;
    return {phi / (2. * pi) * env.width,
            std::acos(std::clamp(static_cast<double>(local[1]), -1., 1.)) / pi * env.height};
}
std::size_t cell(const EnvironmentDistribution &env, Vec3 world) {
    const auto [u, v] = image_position(env, world);
    const auto x = std::min(static_cast<std::uint32_t>(u), env.width - 1);
    const auto y = std::min(static_cast<std::uint32_t>(v), env.height - 1);
    return static_cast<std::size_t>(y) * env.width + x;
}

std::vector<double> integrated_luminance(const EnvironmentDistribution &env) {
    std::vector<double> luminance(env.radiance_pdf.size());
    for (std::size_t i = 0; i < luminance.size(); ++i) {
        const auto &p = env.radiance_pdf[i];
        luminance[i] = sowilo::luminance({p[0], p[1], p[2]});
    }
    // Integrate each bilinear tent over the cell, including neighboring texels.
    constexpr std::array horizontal{.125, .75, .125};
    const bool latlong = env.projection == EnvironmentProjection::LatLong;
    const double area_scale = latlong ? 2. * pi / env.width : 4. * pi / luminance.size();
    std::vector<double> weights(env.alias_count);
    for (int y = 0; y < static_cast<int>(env.height); ++y) {
        const auto vertical = latlong ? latitude_weights(y, env.height) : horizontal;
        for (int x = 0; x < static_cast<int>(env.width); ++x)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    weights[std::size_t(y) * env.width + x] +=
                        area_scale * horizontal[dx + 1] * vertical[dy + 1] * luminance[texel(env, x + dx, y + dy)];
    }
    return weights;
}
template <typename T> runes::ImmutableBuffer<T> upload(const runes::Device &device, const std::vector<T> &values) {
    return check_runes(device.create_immutable_buffer<T>(std::span<const T>{values}), "upload environment");
}
} // namespace

EnvironmentDistribution make_environment_distribution(const Environment &source) {
    const std::uint64_t count = static_cast<std::uint64_t>(source.image.width) * source.image.height;
    valid(source.image.width && source.image.height && count == source.image.pixels.size(),
          "invalid image dimensions or pixel count");
    // The renderer's random draws and device arithmetic have 24-bit float precision.
    valid(count <= (1u << 24), "image exceeds the 24-bit alias sampling address range");
    valid(source.projection == EnvironmentProjection::LatLong || source.projection == EnvironmentProjection::EqualArea,
          "unsupported projection");
    valid(finite(source.scale) && source.scale[0] >= 0.f && source.scale[1] >= 0.f && source.scale[2] >= 0.f,
          "scale must be finite and nonnegative");
    for (const float value : source.rotation) valid(std::isfinite(value), "rotation must be finite");
    for (unsigned a = 0; a != 3; ++a)
        for (unsigned b = 0; b != 3; ++b) {
            double dot = 0.;
            for (unsigned k = 0; k != 3; ++k)
                dot += static_cast<double>(source.rotation[a * 3 + k]) * source.rotation[b * 3 + k];
            valid(std::abs(dot - (a == b ? 1. : 0.)) <= 1e-4, "rotation must be orthonormal (either handedness)");
        }
    EnvironmentDistribution env;
    env.enabled = true;
    env.width = source.image.width;
    env.height = source.image.height;
    env.rotation = source.rotation;
    env.projection = source.projection;
    env.alias_count = std::bit_ceil(static_cast<std::uint32_t>(count));
    env.radiance_pdf.resize(count);
    env.alias_probability.resize(env.alias_count, 1.f);
    env.alias.resize(env.alias_count);
    for (std::size_t i = 0; i != count; ++i) {
        const Vec3 value = source.image.pixels[i] * source.scale;
        valid(finite(value) && value[0] >= 0.f && value[1] >= 0.f && value[2] >= 0.f,
              "scaled radiance must be finite and nonnegative");
        env.radiance_pdf[i] = {value[0], value[1], value[2], 0.f};
    }
    auto weights = integrated_luminance(env);
    env.integral = std::accumulate(weights.begin(), weights.end(), 0.);
    if (env.integral == 0.) {
        for (std::size_t i = 0; i != count; ++i)
            weights[i] = solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height, env.projection);
    }
    const double total = env.integral > 0. ? env.integral : 4. * pi;
    std::vector<double> scaled(env.alias_count);
    std::vector<std::uint32_t> small, large;
    for (std::uint32_t i = 0; i != env.alias_count; ++i) {
        env.alias[i] = i;
        scaled[i] = weights[i] / total * env.alias_count;
        (scaled[i] < 1. ? small : large).push_back(i);
    }
    while (!small.empty() && !large.empty()) {
        const auto a = small.back();
        small.pop_back();
        const auto b = large.back();
        large.pop_back();
        env.alias_probability[a] = static_cast<float>(std::clamp(scaled[a], 0., 1.));
        env.alias[a] = b;
        scaled[b] -= 1. - scaled[a];
        (scaled[b] < 1. ? small : large).push_back(b);
    }
    // Recover probabilities from the stored float thresholds so the PDF describes
    // the actual alias table, including its final floating-point rounding.
    std::fill(weights.begin(), weights.end(), 0.);
    for (std::size_t i = 0; i != env.alias_count; ++i) {
        const double p = env.alias_probability[i];
        weights[i] += p / env.alias_count;
        weights[env.alias[i]] += (1. - p) / env.alias_count;
    }
    for (std::size_t i = 0; i != count; ++i)
        env.radiance_pdf[i][3] = static_cast<float>(
            weights[i] / solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height, env.projection));
    return env;
}

EnvironmentResources upload_environment(const runes::Device &device, const EnvironmentDistribution &env) {
    EnvironmentResources result;
    if (!env.enabled) return result;
    result.enabled = true;
    result.width = env.width;
    result.height = env.height;
    result.rotation = env.rotation;
    result.projection = env.projection;
    result.alias_count = env.alias_count;
    result.radiance_pdf = upload(device, env.radiance_pdf);
    result.alias_probability = upload(device, env.alias_probability);
    result.alias = upload(device, env.alias);
    return result;
}
Vec3 environment_eval(const EnvironmentDistribution &env, Vec3 world) {
    if (!env.enabled) return {};
    const auto [u, v] = image_position(env, world);
    const double x = u - .5, y = v - .5;
    const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
    const float fx = static_cast<float>(x - ix), fy = static_cast<float>(y - iy);
    auto pixel = [&](int px, int py) {
        const auto &p = env.radiance_pdf[texel(env, px, py)];
        return Vec3{p[0], p[1], p[2]};
    };
    return (pixel(ix, iy) * (1.f - fx) + pixel(ix + 1, iy) * fx) * (1.f - fy) +
           (pixel(ix, iy + 1) * (1.f - fx) + pixel(ix + 1, iy + 1) * fx) * fy;
}
float environment_pdf(const EnvironmentDistribution &env, Vec3 world) {
    return env.enabled ? env.radiance_pdf[cell(env, world)][3] : 0.f;
}
EnvironmentSample environment_sample(const EnvironmentDistribution &env, float u_index, float u_alias_phi,
                                     float v_cos) {
    if (!env.enabled) return {};
    valid(u_index >= 0.f && u_index < 1.f && u_alias_phi >= 0.f && u_alias_phi < 1.f && v_cos >= 0.f && v_cos < 1.f,
          "samples must lie in [0,1)");
    const float position = u_index * static_cast<float>(env.alias_count);
    auto index = std::min(static_cast<std::uint32_t>(position), env.alias_count - 1);
    const float threshold = env.alias_probability[index];
    float jitter;
    if (u_alias_phi < threshold)
        jitter = u_alias_phi / threshold;
    else {
        jitter = (u_alias_phi - threshold) / (1.f - threshold);
        index = env.alias[index];
    }
    const auto x = index % env.width, y = index / env.width;
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto local = equal_area_direction({(x + jitter) / env.width, (y + v_cos) / env.height});
        const auto world = checked_normalize(rotate(env.rotation, local, false));
        return {world, environment_eval(env, world), environment_pdf(env, world)};
    }
    const double phi = 2. * pi * (x + static_cast<double>(jitter)) / env.width;
    const double top = std::cos(pi * y / env.height), bottom = std::cos(pi * (y + 1.) / env.height);
    const double cosine = top + static_cast<double>(v_cos) * (bottom - top);
    const double sine = std::sqrt(std::max(0., 1. - cosine * cosine));
    const Vec3 local{static_cast<float>(sine * std::cos(phi)), static_cast<float>(cosine),
                     static_cast<float>(sine * std::sin(phi))};
    const Vec3 world = checked_normalize(rotate(env.rotation, local, false));
    return {world, environment_eval(env, world), environment_pdf(env, world)};
}
} // namespace sowilo
