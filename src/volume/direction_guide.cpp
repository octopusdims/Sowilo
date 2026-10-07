#include "volume/direction_guide.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace sowilo {
namespace {
constexpr double pi = std::numbers::pi;
using D3 = std::array<double, 3>;
struct AngularMoments {
    double mass{};
    D3 first{};
};
void valid(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(std::string{"volume direction guide: "} + message);
}
D3 vector(Vec3 v) { return {v.x, v.y, v.z}; }
D3 minus(const D3 &a, const D3 &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double norm(const D3 &a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
void add(AngularMoments &m, double mass, const D3 &mean) {
    valid(std::isfinite(mass) && mass >= 0., "nonfinite illumination proxy");
    m.mass += mass;
    for (unsigned a = 0; a < 3; ++a) m.first[a] += mass * mean[a];
}
void validate_environment(const EnvironmentDistribution &e) {
    if (!e.enabled) return;
    valid(e.width && e.height && std::uint64_t(e.width) * e.height == e.radiance_pdf.size(),
          "invalid environment storage");
    valid(e.projection == EnvironmentProjection::LatLong || e.projection == EnvironmentProjection::EqualArea,
          "invalid environment projection");
    for (float r : e.rotation) valid(std::isfinite(r), "nonfinite environment rotation");
    for (const auto &p : e.radiance_pdf)
        for (unsigned c = 0; c < 3; ++c) valid(std::isfinite(p[c]) && p[c] >= 0.f, "invalid environment radiance");
}
AngularMoments environment_moments(const EnvironmentDistribution &e, unsigned subsamples) {
    AngularMoments result;
    if (!e.enabled) return result;
    // Constant environments have an exact zero first moment. Detect this from
    // radiance data, not scene names or measurements, so uniform guiding is a
    // strict phase identity instead of a small quadrature perturbation.
    bool constant = true;
    for (const auto &p : e.radiance_pdf)
        for (unsigned c = 0; c < 3; ++c) constant = constant && (p[c] == e.radiance_pdf.front()[c]);
    if (constant) {
        const auto &p = e.radiance_pdf.front();
        result.mass = 4. * pi * luminance({p[0], p[1], p[2]});
        return result;
    }
    constexpr unsigned columns = 16, rows = 8;
    const double area = 4. * pi / (double(columns) * rows * subsamples * subsamples);
    for (unsigned y = 0; y < rows; ++y)
        for (unsigned x = 0; x < columns; ++x)
            for (unsigned j = 0; j < subsamples; ++j)
                for (unsigned i = 0; i < subsamples; ++i) {
                    const auto mu = (y + (j + .5) / subsamples) * (2. / rows) - 1.;
                    const auto phi = (x + (i + .5) / subsamples) * (2. * pi / columns);
                    const auto radial = std::sqrt(std::max(0., 1. - mu * mu));
                    const D3 wi{radial * std::cos(phi), mu, radial * std::sin(phi)};
                    const auto value = environment_eval(e, {float(wi[0]), float(wi[1]), float(wi[2])});
                    valid(finite(value) && value.x >= 0.f && value.y >= 0.f && value.z >= 0.f,
                          "invalid reconstructed environment radiance");
                    add(result, luminance(value) * area, wi);
                }
    return result;
}
std::size_t cell(const HostDirectionGuide &g, Vec3 position) {
    const auto low = g.table[0], inverse = g.table[2];
    const std::array<float, 3> p{position.x, position.y, position.z};
    std::array<unsigned, 3> index{};
    for (unsigned a = 0; a < 3; ++a)
        index[a] = static_cast<unsigned>(
            std::clamp((p[a] - low[a]) * inverse[a] * g.resolution[a], 0.f, float(g.resolution[a] - 1)));
    return (std::size_t(index[2]) * g.resolution[1] + index[1]) * g.resolution[0] + index[0];
}
} // namespace
HostDirectionGuide make_direction_guide(const HostLightSet &lights, const EnvironmentDistribution &environment,
                                        const VolumeBounds &bounds, const DirectionGuideConfig &config) {
    HostDirectionGuide result;
    if (!config.enabled) return result;
    valid(finite(bounds.min) && finite(bounds.max), "cache bounds must be finite");
    valid(config.environment_subsamples > 0 && config.environment_subsamples <= 32,
          "environment subsamples must be in [1,32]");
    valid(std::isfinite(config.minimum_fluence) && config.minimum_fluence > 0.f && config.minimum_fluence <= 1.f,
          "minimum fluence must lie in (0,1]");
    const auto lo = vector(bounds.min), hi = vector(bounds.max);
    D3 extent{}, inverse{}, cell_extent{};
    std::uint64_t cells = 1;
    for (unsigned a = 0; a < 3; ++a) {
        valid(config.resolution[a] > 0 && config.resolution[a] <= (1u << 24), "invalid cache resolution");
        valid(cells <= std::numeric_limits<std::uint32_t>::max() / config.resolution[a],
              "cache cell count exceeds address range");
        cells *= config.resolution[a];
        extent[a] = hi[a] - lo[a];
        valid(extent[a] > 0. && extent[a] <= std::numeric_limits<float>::max(), "invalid cache extent");
        inverse[a] = 1. / extent[a];
        valid(std::isfinite(float(inverse[a])) && float(inverse[a]) > 0.f, "unrepresentable inverse extent");
        cell_extent[a] = extent[a] / config.resolution[a];
    }
    const auto rows = direction_guide_header_rows + cells;
    valid(rows <= std::numeric_limits<std::uint32_t>::max() && rows <= config.max_bytes / sizeof(runes::float4),
          "cache exceeds memory budget");
    validate_environment(environment);
    for (const auto &light : lights.lights) {
        valid(light.kind == LightKind::Area || light.kind == LightKind::Environment ||
                  light.kind == LightKind::Analytic,
              "invalid light kind");
        valid(std::isfinite(light.power) && light.power >= 0., "invalid light power");
        if (light.kind == LightKind::Environment) continue;
        valid(finite(light.lower) && finite(light.upper) && light.lower.x <= light.upper.x &&
                  light.lower.y <= light.upper.y && light.lower.z <= light.upper.z,
              "invalid light bounds");
        if (light.kind == LightKind::Analytic) {
            valid(light.index < lights.analytic_position.size() && light.index < lights.analytic_direction.size() &&
                      light.index < lights.analytic_intensity.size(),
                  "invalid analytic light index");
            const auto &p = lights.analytic_position[light.index], &d = lights.analytic_direction[light.index];
            const auto &i = lights.analytic_intensity[light.index];
            for (unsigned c = 0; c < 4; ++c)
                valid(std::isfinite(p[c]) && std::isfinite(d[c]) && std::isfinite(i[c]), "nonfinite analytic light");
            valid(i[0] >= 0.f && i[1] >= 0.f && i[2] >= 0.f, "negative analytic intensity");
            valid(p[3] == float(AnalyticLightKind::Point) || p[3] == float(AnalyticLightKind::Spot) ||
                      p[3] == float(AnalyticLightKind::Directional),
                  "invalid analytic light kind");
            if (p[3] != float(AnalyticLightKind::Point))
                valid(norm({d[0], d[1], d[2]}) > 0., "zero analytic direction");
            if (p[3] == float(AnalyticLightKind::Spot))
                valid(d[3] >= -1.f && d[3] <= i[3] && i[3] <= 1.f, "invalid spotlight cone");
        }
    }
    const auto env = environment_moments(environment, config.environment_subsamples);
    const auto cell_radius = norm(cell_extent) * .5;
    std::vector<AngularMoments> angular(cells, env);
    std::vector<double> fluence(cells, env.mass);
    double maximum_fluence = 0.;
    for (unsigned z = 0; z < config.resolution[2]; ++z)
        for (unsigned y = 0; y < config.resolution[1]; ++y)
            for (unsigned x = 0; x < config.resolution[0]; ++x) {
                const auto id = (std::size_t(z) * config.resolution[1] + y) * config.resolution[0] + x;
                const D3 position{lo[0] + (x + .5) * cell_extent[0], lo[1] + (y + .5) * cell_extent[1],
                                  lo[2] + (z + .5) * cell_extent[2]};
                for (const auto &light : lights.lights) {
                    if (light.kind == LightKind::Environment || !(light.power > 0.)) continue;
                    if (light.kind == LightKind::Analytic &&
                        lights.analytic_position[light.index][3] == float(AnalyticLightKind::Directional)) {
                        const auto &i = lights.analytic_intensity[light.index];
                        fluence[id] += luminance({i[0], i[1], i[2]});
                        continue;
                    }
                    const auto lower = vector(light.lower), upper = vector(light.upper);
                    const D3 center{(lower[0] + upper[0]) * .5, (lower[1] + upper[1]) * .5, (lower[2] + upper[2]) * .5};
                    const auto displacement = minus(center, position);
                    const auto distance = norm(displacement);
                    const auto radius = norm(minus(upper, lower)) * .5 + cell_radius;
                    const auto strength = (light.power / (4. * pi)) / std::max(distance * distance, radius * radius);
                    fluence[id] += strength;
                    // Delta emitters cannot be reached by a continuous continuation
                    // ray. Their fluence may still propose functional distances.
                    if (light.kind != LightKind::Area) continue;
                    D3 mean{};
                    if (distance > radius) {
                        const auto sine = std::min(radius / distance, 1.);
                        const auto cosine = std::sqrt(std::max(0., 1. - sine * sine));
                        const auto cap_mean = (1. + cosine) * .5;
                        for (unsigned a = 0; a < 3; ++a) mean[a] = displacement[a] / distance * cap_mean;
                    }
                    add(angular[id], strength, mean);
                }
                valid(std::isfinite(fluence[id]) && fluence[id] >= 0., "fluence proxy overflow");
                maximum_fluence = std::max(maximum_fluence, fluence[id]);
            }
    result.enabled = true;
    result.bounds = bounds;
    result.resolution = config.resolution;
    result.cell_count = static_cast<std::uint32_t>(cells);
    result.table.resize(rows);
    result.table[0] = {bounds.min.x, bounds.min.y, bounds.min.z, float(config.resolution[0])};
    result.table[1] = {bounds.max.x, bounds.max.y, bounds.max.z, float(config.resolution[1])};
    result.table[2] = {float(inverse[0]), float(inverse[1]), float(inverse[2]), float(config.resolution[2])};
    for (std::size_t id = 0; id < cells; ++id) {
        D3 slope{};
        if (angular[id].mass > 0.)
            for (unsigned a = 0; a < 3; ++a) slope[a] = 3. * angular[id].first[a] / angular[id].mass;
        const auto length = norm(slope);
        valid(std::isfinite(length), "angular moment overflow");
        // Positive affine projection is deliberately broad; it cannot reproduce
        // a narrow HDR lobe, visibility or multiply-scattered incident radiance.
        if (length > direction_guide_max_slope)
            for (auto &v : slope) v *= direction_guide_max_slope / length;
        // Leave room for FP32 rounding of the uploaded vector's length.
        const auto bound = std::nextafter(direction_guide_max_slope, 0.f);
        Vec3 b{float(slope[0]), float(slope[1]), float(slope[2])};
        const auto represented = norm(vector(b));
        if (represented > bound) b = b * float(double(bound) / represented);
        result.angular_enabled = result.angular_enabled || !is_zero(b);
        const auto scalar =
            maximum_fluence > 0. ? float(std::max(double(config.minimum_fluence), fluence[id] / maximum_fluence)) : 1.f;
        result.table[direction_guide_header_rows + id] = {b.x, b.y, b.z, scalar};
    }
    result.table[3] = {float(direction_guide_rows_per_cell), float(cells), result.angular_enabled ? 1.f : 0.f, 0.f};
    return result;
}
GpuDirectionGuide upload_direction_guide(const runes::Device &device, const HostDirectionGuide &host) {
    GpuDirectionGuide result;
    if (!host.enabled) return result;
    valid(host.cell_count > 0 &&
              std::uint64_t(host.resolution[0]) * host.resolution[1] * host.resolution[2] == host.cell_count,
          "invalid prepared dimensions");
    valid(host.table.size() == direction_guide_header_rows + std::size_t(host.cell_count), "invalid prepared storage");
    for (const auto &row : host.table)
        for (unsigned c = 0; c < 4; ++c) valid(std::isfinite(row[c]), "nonfinite prepared data");
    const auto lower = vector(host.bounds.min), upper = vector(host.bounds.max);
    for (unsigned a = 0; a < 3; ++a)
        valid(host.table[0][a] == lower[a] && host.table[1][a] == upper[a] && upper[a] > lower[a] &&
                  host.table[2][a] == float(1. / (upper[a] - lower[a])) && host.table[2][a] > 0.f,
              "invalid prepared spatial metadata");
    valid(host.table[0][3] == float(host.resolution[0]) && host.table[1][3] == float(host.resolution[1]) &&
              host.table[2][3] == float(host.resolution[2]) &&
              host.table[3][0] == float(direction_guide_rows_per_cell) && host.table[3][1] == float(host.cell_count) &&
              host.table[3][2] == (host.angular_enabled ? 1.f : 0.f),
          "invalid prepared header");
    bool angular = false;
    for (unsigned id = 0; id < host.cell_count; ++id) {
        const auto row = host.table[direction_guide_header_rows + id];
        valid(norm({row[0], row[1], row[2]}) <= double(direction_guide_max_slope) && row[3] > 0.f && row[3] <= 1.f,
              "invalid prepared affine slope/fluence");
        angular = angular || (row[0] != 0.f || row[1] != 0.f || row[2] != 0.f);
    }
    valid(angular == host.angular_enabled, "angular metadata differs from prepared rows");
    result.enabled = true;
    result.angular_enabled = host.angular_enabled;
    result.table = check_gpu(device.create_buffer<runes::float4>(std::span<const runes::float4>{host.table}),
                             "upload volume direction guide");
    result.upload_bytes = host.bytes();
    return result;
}
bool direction_guide_valid_at(const HostDirectionGuide &g, Vec3 p) {
    return g.enabled && finite(p) && p.x >= g.bounds.min.x && p.x <= g.bounds.max.x && p.y >= g.bounds.min.y &&
           p.y <= g.bounds.max.y && p.z >= g.bounds.min.z && p.z <= g.bounds.max.z;
}
Vec3 direction_guide_slope(const HostDirectionGuide &g, Vec3 p) {
    if (!direction_guide_valid_at(g, p)) return {};
    const auto row = g.table[direction_guide_header_rows + cell(g, p)];
    return {row[0], row[1], row[2]};
}
float direction_guide_pdf(const HostDirectionGuide &g, Vec3 p, Vec3 wi) {
    if (!direction_guide_valid_at(g, p) || !finite(wi) || is_zero(wi)) return 0.f;
    const auto extent = std::max({std::abs(wi.x), std::abs(wi.y), std::abs(wi.z)});
    const auto direction = normalize(wi / extent);
    const auto b = direction_guide_slope(g, p);
    return (1.f + dot(b, direction)) / (4.f * std::numbers::pi_v<float>);
}
float direction_guide_fluence(const HostDirectionGuide &g, Vec3 p) {
    if (!direction_guide_valid_at(g, p)) return 0.f;
    return g.table[direction_guide_header_rows + cell(g, p)][3];
}
} // namespace sowilo
