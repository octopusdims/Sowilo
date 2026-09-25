#include "light/environment_distribution.hpp"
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
    if (projection == EnvironmentProjection::EqualArea) return 4.*pi/(double(width)*height);
    // This sine product avoids cancellation in the polar rows.
    return (2. * pi / width) * 2. * std::sin(pi * (y + .5) / height) * std::sin(pi * .5 / height);
}
void valid(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(std::string{"environment distribution: "} + message);
}
Vec3 rotate(const std::array<float, 9> &r, Vec3 v, bool transpose) {
    return transpose ? Vec3{r[0] * v.x + r[3] * v.y + r[6] * v.z,
                            r[1] * v.x + r[4] * v.y + r[7] * v.z,
                            r[2] * v.x + r[5] * v.y + r[8] * v.z}
                     : Vec3{r[0] * v.x + r[1] * v.y + r[2] * v.z,
                            r[3] * v.x + r[4] * v.y + r[5] * v.z,
                            r[6] * v.x + r[7] * v.y + r[8] * v.z};
}
Vec3 local_direction(const EnvironmentDistribution &env, Vec3 world) {
    valid(finite(world) && length(world) > 0.f, "lookup direction must be finite and nonzero");
    return normalize(rotate(env.rotation,normalize(world),true));
}
std::size_t latlong_texel(int x, int y, std::uint32_t width, std::uint32_t height) {
    x = (x + static_cast<int>(width)) % static_cast<int>(width);
    y = std::clamp(y, 0, static_cast<int>(height) - 1);
    return std::size_t(y) * width + x;
}
// Integrals of the three vertical reconstruction weights over a latitude cell.
// Include sin(theta), and avoid cancellation for narrow cells near the poles.
std::array<double, 3> latitude_weights(std::uint32_t y, std::uint32_t height) {
    const double step = pi / height, half = step / 2., center = (y + .5) * step;
    const double a = (half * std::sin(half) - 2. * std::pow(std::sin(half / 2.), 2)) / step;
    const double h2 = half * half;
    const double b = (half < .01 ? half * h2 * (1./3. - h2/30. + h2*h2/840.) :
                      std::sin(half) - half * std::cos(half)) / step;
    const double previous = std::sin(center) * a - std::cos(center) * b;
    const double next = std::sin(center) * a + std::cos(center) * b;
    const double total = 2. * std::sin(center) * std::sin(half);
    return {previous, total - previous - next, next};
}
std::size_t cell(const EnvironmentDistribution &env, Vec3 world) {
    const auto local = local_direction(env,world);
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local);
        const auto x = std::min(static_cast<std::uint32_t>(uv.x*env.width),env.width-1);
        const auto y = std::min(static_cast<std::uint32_t>(uv.y*env.height),env.height-1);
        return std::size_t(y)*env.width+x;
    }
    double phi = std::atan2(static_cast<double>(local.z), static_cast<double>(local.x));
    if (phi < 0.) phi += 2. * pi;
    const auto x = std::min(static_cast<std::uint32_t>(phi / (2. * pi) * env.width), env.width - 1);
    const auto y = std::min(static_cast<std::uint32_t>(std::acos(std::clamp(static_cast<double>(local.y), -1., 1.)) / pi * env.height), env.height - 1);
    return static_cast<std::size_t>(y) * env.width + x;
}
template<typename T> runes::Buffer<T> upload(const runes::Device &device, const std::vector<T> &values) {
    auto result = device.create_buffer<T>(std::span<const T>{values});
    if (!result) throw std::runtime_error("upload environment: " + result.error().describe());
    return std::move(*result);
}
} // namespace

EnvironmentDistribution make_environment_distribution(const Environment &source) {
    const std::uint64_t count = static_cast<std::uint64_t>(source.image.width) * source.image.height;
    valid(source.image.width && source.image.height && count == source.image.pixels.size(), "invalid image dimensions or pixel count");
    // The renderer's random draws and device arithmetic have 24-bit float precision.
    valid(count <= (1u << 24), "image exceeds the 24-bit alias sampling address range");
    valid(source.projection == EnvironmentProjection::LatLong || source.projection == EnvironmentProjection::EqualArea,
          "unsupported projection");
    valid(finite(source.scale) && source.scale.x >= 0.f && source.scale.y >= 0.f && source.scale.z >= 0.f,
          "scale must be finite and nonnegative");
    for (const float value : source.rotation) valid(std::isfinite(value), "rotation must be finite");
    for (unsigned a = 0; a != 3; ++a) for (unsigned b = 0; b != 3; ++b) {
        double dot = 0.;
        for (unsigned k = 0; k != 3; ++k) dot += static_cast<double>(source.rotation[a * 3 + k]) * source.rotation[b * 3 + k];
        valid(std::abs(dot - (a == b ? 1. : 0.)) <= 1e-4, "rotation must be orthonormal (either handedness)");
    }
    EnvironmentDistribution env;
    env.enabled = true; env.width = source.image.width; env.height = source.image.height; env.rotation = source.rotation;
    env.projection = source.projection;
    env.alias_count = std::bit_ceil(static_cast<std::uint32_t>(count));
    env.radiance_pdf.resize(count); env.alias_probability.resize(env.alias_count, 1.f); env.alias.resize(env.alias_count);
    std::vector<double> weights(env.alias_count);
    for (std::size_t i = 0; i != count; ++i) {
        const Vec3 value = source.image.pixels[i] * source.scale;
        valid(finite(value) && value.x >= 0.f && value.y >= 0.f && value.z >= 0.f,
              "scaled radiance must be finite and nonnegative");
        env.radiance_pdf[i] = {value.x, value.y, value.z, 0.f};
        weights[i] = (.2126 * value.x + .7152 * value.y + .0722 * value.z) * solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height,env.projection);
        env.integral += weights[i];
    }
    if (env.projection == EnvironmentProjection::EqualArea && env.integral > 0.) {
        // Integrate the bilinear tent over each cell, including reflected seams.
        // Center-only weights would miss radiance filtered into dark neighbors.
        constexpr std::array kernel{.125, .75, .125};
        std::vector<double> filtered(env.alias_count);
        for (int y = 0; y < static_cast<int>(env.height); ++y)
            for (int x = 0; x < static_cast<int>(env.width); ++x)
                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
                    filtered[std::size_t(y) * env.width + x] += kernel[dx + 1] * kernel[dy + 1] *
                        weights[equal_area_texel(x + dx, y + dy, env.width, env.height)];
        weights = std::move(filtered);
    }
    if (env.projection == EnvironmentProjection::LatLong && env.integral > 0.) {
        // Bilinear reconstruction has support in adjacent cells. Integrate its
        // tent against solid angle so both the alias PDF and light power match it.
        constexpr std::array horizontal{.125, .75, .125};
        for (std::size_t i = 0; i < count; ++i)
            weights[i] /= solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height, env.projection);
        std::vector<double> filtered(env.alias_count);
        for (int y = 0; y < static_cast<int>(env.height); ++y) {
            const auto vertical = latitude_weights(y, env.height);
            for (int x = 0; x < static_cast<int>(env.width); ++x)
                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
                    filtered[std::size_t(y) * env.width + x] += (2. * pi / env.width) *
                        horizontal[dx + 1] * vertical[dy + 1] *
                        weights[latlong_texel(x + dx, y + dy, env.width, env.height)];
        }
        weights = std::move(filtered);
        env.integral = std::accumulate(weights.begin(), weights.end(), 0.);
    }
    if (env.integral == 0.) {
        for (std::size_t i = 0; i != count; ++i) weights[i] = solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height,env.projection);
    }
    const double total = env.integral > 0. ? env.integral : 4. * pi;
    std::vector<double> scaled(env.alias_count);
    std::vector<std::uint32_t> small, large;
    for (std::uint32_t i = 0; i != env.alias_count; ++i) {
        env.alias[i] = i; scaled[i] = weights[i] / total * env.alias_count;
        (scaled[i] < 1. ? small : large).push_back(i);
    }
    while (!small.empty() && !large.empty()) {
        const auto a = small.back(); small.pop_back();
        const auto b = large.back(); large.pop_back();
        env.alias_probability[a] = static_cast<float>(std::clamp(scaled[a], 0., 1.)); env.alias[a] = b;
        scaled[b] -= 1. - scaled[a];
        (scaled[b] < 1. ? small : large).push_back(b);
    }
    // Recover probabilities from the stored float thresholds so the PDF describes
    // the actual alias table, including its final floating-point rounding.
    std::fill(weights.begin(), weights.end(), 0.);
    for (std::size_t i = 0; i != env.alias_count; ++i) {
        const double p = env.alias_probability[i];
        weights[i] += p / env.alias_count; weights[env.alias[i]] += (1. - p) / env.alias_count;
    }
    for (std::size_t i = 0; i != count; ++i)
        env.radiance_pdf[i][3] = static_cast<float>(weights[i] / solid_angle(static_cast<std::uint32_t>(i / env.width), env.width, env.height,env.projection));
    return env;
}

GpuEnvironment upload_environment(const runes::Device &device, const EnvironmentDistribution &env) {
    GpuEnvironment result;
    if (!env.enabled) return result;
    result.enabled = true; result.width = env.width; result.height = env.height; result.rotation = env.rotation;
    result.projection = env.projection;
    result.alias_count = env.alias_count;
    result.radiance_pdf = upload(device, env.radiance_pdf);
    result.alias_probability = upload(device, env.alias_probability);
    result.alias = upload(device, env.alias);
    return result;
}
Vec3 environment_eval(const EnvironmentDistribution &env, Vec3 world) {
    if (!env.enabled) return {};
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local_direction(env,world));
        const auto x = uv.x*env.width-.5f, y = uv.y*env.height-.5f;
        const auto ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
        const auto fx = x-ix, fy = y-iy;
        auto pixel = [&](int u, int v) {
            const auto p = env.radiance_pdf[equal_area_texel(u,v,env.width,env.height)];
            return Vec3{p[0],p[1],p[2]};
        };
        return (pixel(ix,iy)*(1.f-fx)+pixel(ix+1,iy)*fx)*(1.f-fy) +
               (pixel(ix,iy+1)*(1.f-fx)+pixel(ix+1,iy+1)*fx)*fy;
    }
    const auto local = local_direction(env, world);
    double phi = std::atan2(static_cast<double>(local.z), static_cast<double>(local.x));
    if (phi < 0.) phi += 2. * pi;
    const double x = phi / (2. * pi) * env.width - .5;
    const double y = std::acos(std::clamp(static_cast<double>(local.y), -1., 1.)) / pi * env.height - .5;
    const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
    const float fx = static_cast<float>(x - std::floor(x)), fy = static_cast<float>(y - std::floor(y));
    auto pixel = [&](int u, int v) {
        const auto p = env.radiance_pdf[latlong_texel(u, v, env.width, env.height)];
        return Vec3{p[0], p[1], p[2]};
    };
    return (pixel(ix,iy)*(1.f-fx)+pixel(ix+1,iy)*fx)*(1.f-fy) +
           (pixel(ix,iy+1)*(1.f-fx)+pixel(ix+1,iy+1)*fx)*fy;
}
float environment_pdf(const EnvironmentDistribution &env, Vec3 world) {
    return env.enabled ? env.radiance_pdf[cell(env, world)][3] : 0.f;
}
EnvironmentSample environment_sample(const EnvironmentDistribution &env,
    float u_index, float u_alias_phi, float v_cos) {
    if (!env.enabled) return {};
    valid(u_index >= 0.f && u_index < 1.f && u_alias_phi >= 0.f && u_alias_phi < 1.f &&
          v_cos >= 0.f && v_cos < 1.f, "samples must lie in [0,1)");
    const float position = u_index * static_cast<float>(env.alias_count);
    auto index = std::min(static_cast<std::uint32_t>(position), env.alias_count - 1);
    const float threshold = env.alias_probability[index];
    float jitter;
    if (u_alias_phi < threshold) jitter = u_alias_phi / threshold;
    else { jitter = (u_alias_phi - threshold) / (1.f - threshold); index = env.alias[index]; }
    const auto x = index % env.width, y = index / env.width;
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto local = equal_area_direction({(x+jitter)/env.width,(y+v_cos)/env.height});
        const auto world = normalize(rotate(env.rotation,local,false));
        return {world,environment_eval(env,world),environment_pdf(env,world)};
    }
    const double phi = 2. * pi * (x + static_cast<double>(jitter)) / env.width;
    const double top = std::cos(pi * y / env.height), bottom = std::cos(pi * (y + 1.) / env.height);
    const double cosine = top + static_cast<double>(v_cos) * (bottom - top);
    const double sine = std::sqrt(std::max(0., 1. - cosine * cosine));
    const Vec3 local{static_cast<float>(sine * std::cos(phi)), static_cast<float>(cosine), static_cast<float>(sine * std::sin(phi))};
    const Vec3 world = normalize(rotate(env.rotation, local, false));
    return {world, environment_eval(env, world), environment_pdf(env, world)};
}
} // namespace sowilo
