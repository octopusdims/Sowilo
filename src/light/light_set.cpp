#include "light/prepare_lights.hpp"
#include "core/runes.hpp"
#include "core/math.hpp"
#include "core/spectral_resources.hpp"
#include <algorithm>
#include <limits>
#include <numbers>

namespace sowilo {
LightSetPreparation::LightSetPreparation() {
    const auto inf = std::numeric_limits<float>::infinity();
    result_.scene_lower = {inf, inf, inf};
    result_.scene_upper = {-inf, -inf, -inf};
}
std::uint32_t LightSetPreparation::add_instance(const Mesh &mesh, const Bounds &local_bounds,
                                                const Mat4 &object_to_world, Vec3 velocity, float shutter_open,
                                                float shutter_close) {
    const auto index = static_cast<std::uint32_t>(result_.instance_offsets.size());
    result_.instance_offsets.push_back(invalid_light_id);
    if (!mesh.vertices.empty() || !mesh.curve_controls.empty()) {
        const auto world = local_bounds.transformed(object_to_world);
        if (!finite(world.lower) || !finite(world.upper))
            throw std::invalid_argument("light bounds require finite world-space positions");
        for (float time : {shutter_open, shutter_close}) {
            const auto offset = velocity * time;
            if (!finite(world.lower + offset) || !finite(world.upper + offset))
                throw std::invalid_argument("light motion bounds must be finite");
            result_.scene_lower = min(result_.scene_lower, world.lower + offset);
            result_.scene_upper = max(result_.scene_upper, world.upper + offset);
        }
        has_bounds_ = true;
    }
    return index;
}
void LightSetPreparation::add_area_emitter(std::uint32_t instance_id, const Mesh &mesh, const Mat4 &object_to_world,
                                           Vec3 velocity, float shutter_open, float shutter_close,
                                           const AreaEmitter &emitter) {
    if (!nonnegative(emitter.radiance))
        throw std::invalid_argument("area emitter radiance must be finite and nonnegative");
    const double luminance = emitter.radiance_spectrum ? spectral_curve_luminance(*emitter.radiance_spectrum)
                                                       : sowilo::luminance(emitter.radiance);
    if (luminance == 0) return;
    if (mesh.triangles.size() > (1u << 24) - result_.lights.size())
        throw std::invalid_argument("light count exceeds supported selection range");
    result_.instance_offsets.at(instance_id) = static_cast<std::uint32_t>(result_.area_triangles.size());
    SpectralCurveRef spectrum{};
    if (emitter.radiance_spectrum) spectrum = append_spectral_curve(result_.spectral_knots, *emitter.radiance_spectrum);
    for (std::uint32_t primitive = 0; primitive < mesh.triangles.size(); ++primitive) {
        const auto &triangle = mesh.triangles[primitive];
        const auto a = mesh.vertices.at(triangle[0]).position;
        const auto b = mesh.vertices.at(triangle[1]).position;
        const auto c = mesh.vertices.at(triangle[2]).position;
        const auto &m = object_to_world;
        const float area = .5f * length(cross(transform_vector(m, b - a), transform_vector(m, c - a)));
        if (!(area > 0.f) || !std::isfinite(area) || !std::isfinite(1.f / area))
            throw std::invalid_argument("area emitter has invalid world-space area");
        const auto p = transform_point(m, a), q = transform_point(m, b), r = transform_point(m, c);
        const auto offset0 = velocity * shutter_open, offset1 = velocity * shutter_close;
        const auto lo = min(p, min(q, r)) + min(offset0, offset1), hi = max(p, max(q, r)) + max(offset0, offset1);
        const auto light_id = static_cast<std::uint32_t>(result_.lights.size());
        const auto area_index = static_cast<std::uint32_t>(result_.area_triangles.size());
        result_.area_triangles.push_back({instance_id, primitive});
        result_.lights.push_back({LightKind::Area, area_index, lo, hi,
                                  area * std::numbers::pi * luminance * (emitter.double_sided ? 2. : 1.)});
        result_.triangle_lights.push_back(light_id);
        result_.light_links.push_back(emitter.light_link_mask);
        result_.triangle_light_links.push_back(emitter.light_link_mask);
        result_.triangle_emission.push_back(
            {emitter.radiance[0], emitter.radiance[1], emitter.radiance[2], emitter.double_sided ? 1.f : 0.f});
        result_.triangle_inverse_area.push_back(1.f / area);
        if (spectrum.count) {
            result_.area_spectra.resize(result_.area_triangles.size());
            result_.area_spectra.back() = {spectrum.offset, spectrum.count};
        }
    }
}
void LightSetPreparation::include_volume_corner(Vec3 p) {
    if (!finite(p)) throw std::invalid_argument("volume light bounds exceed finite world coordinates");
    result_.scene_lower = min(result_.scene_lower, p);
    result_.scene_upper = max(result_.scene_upper, p);
    has_bounds_ = true;
}
HostLightSet LightSetPreparation::finish(std::span<const AnalyticLight> lights,
                                         const EnvironmentDistribution &environment) && {
    if (!has_bounds_) {
        result_.scene_lower = {-1, -1, -1};
        result_.scene_upper = {1, 1, 1};
    }
    for (const auto &light : lights) {
        validate_analytic_light(light);
        const double luminance = light.intensity_spectrum ? spectral_curve_luminance(*light.intensity_spectrum)
                                                          : sowilo::luminance(light.intensity);
        if (luminance == 0) continue;
        const auto direction = light.kind == AnalyticLightKind::Point ? Vec3{} : checked_normalize(light.direction);
        const float inner = std::cos(light.inner_angle * std::numbers::pi_v<float> / 180.f);
        const float outer = std::cos(light.outer_angle * std::numbers::pi_v<float> / 180.f);
        double power = 4 * std::numbers::pi * luminance;
        auto lo = light.position, hi = light.position;
        if (light.kind == AnalyticLightKind::Spot)
            power = 2 * std::numbers::pi * luminance * (1 - inner + (inner - outer) / 5);
        if (light.kind == AnalyticLightKind::Directional) {
            lo = result_.scene_lower;
            hi = result_.scene_upper;
            const double dx = double(hi[0]) - lo[0], dy = double(hi[1]) - lo[1], dz = double(hi[2]) - lo[2];
            power = std::numbers::pi * std::max((dx * dx + dy * dy + dz * dz) * .25, 1e-12) * luminance;
        }
        const auto index = static_cast<std::uint32_t>(result_.analytic_position.size());
        result_.lights.push_back({LightKind::Analytic, index, lo, hi, power});
        result_.light_links.push_back(light.light_link_mask);
        result_.analytic_position.push_back(
            {light.position[0], light.position[1], light.position[2], float(light.kind)});
        result_.analytic_direction.push_back({direction[0], direction[1], direction[2], outer});
        result_.analytic_intensity.push_back({light.intensity[0], light.intensity[1], light.intensity[2], inner});
        if (light.intensity_spectrum) {
            const auto spectrum = append_spectral_curve(result_.spectral_knots, *light.intensity_spectrum);
            result_.analytic_spectra.resize(result_.analytic_intensity.size());
            result_.analytic_spectra.back() = {spectrum.offset, spectrum.count};
        }
    }
    if (environment.enabled) {
        const double dx = static_cast<double>(result_.scene_upper[0]) - result_.scene_lower[0];
        const double dy = static_cast<double>(result_.scene_upper[1]) - result_.scene_lower[1];
        const double dz = static_cast<double>(result_.scene_upper[2]) - result_.scene_lower[2];
        const double radius2 = std::max((dx * dx + dy * dy + dz * dz) * .25, 1e-12);
        result_.environment_id = static_cast<std::uint32_t>(result_.lights.size());
        result_.lights.push_back({LightKind::Environment, 0u, result_.scene_lower, result_.scene_upper,
                                  environment.integral * std::numbers::pi * radius2});
        result_.light_links.push_back(0u);
    }
    if (result_.lights.size() > (1u << 24))
        throw std::invalid_argument("light count exceeds supported selection range");
    if (!result_.area_spectra.empty()) result_.area_spectra.resize(result_.area_triangles.size());
    if (!result_.analytic_spectra.empty()) result_.analytic_spectra.resize(result_.analytic_intensity.size());
    return std::move(result_);
}

LightResources upload_light_set(const runes::Device &device, const HostLightSet &host,
                                const EnvironmentDistribution &environment) {
    if (environment.enabled != (host.environment_id != invalid_light_id))
        throw std::invalid_argument("environment does not match prepared light set");
    LightResources result;
    result.count = static_cast<std::uint32_t>(host.lights.size());
    auto upload_links = [&](const auto &links, std::size_t count) {
        if (!links.empty() && links.size() != count)
            throw std::invalid_argument("light-link table size does not match light records");
        runes::ImmutableBuffer<std::uint32_t> buffer;
        if (std::ranges::any_of(links, [](auto value) { return value != 0u; }))
            buffer = check_runes(device.create_immutable_buffer<std::uint32_t>(links));
        return buffer;
    };
    result.light_links = upload_links(host.light_links, host.lights.size());
    result.area.light_links = upload_links(host.triangle_light_links, host.area_triangles.size());
    result.environment_id = host.environment_id;
    result.environment = upload_environment(device, environment);
    result.analytic_count = static_cast<std::uint32_t>(host.analytic_position.size());
    if (result.analytic_count) {
        result.analytic_position = check_runes(device.create_immutable_buffer<runes::float4>(host.analytic_position));
        result.analytic_direction = check_runes(device.create_immutable_buffer<runes::float4>(host.analytic_direction));
        result.analytic_intensity = check_runes(device.create_immutable_buffer<runes::float4>(host.analytic_intensity));
    }
    result.area.count = static_cast<std::uint32_t>(host.area_triangles.size());
    if (result.area.count) {
        result.area.instance_offsets =
            check_runes(device.create_immutable_buffer<std::uint32_t>(host.instance_offsets));
        result.area.triangles = check_runes(device.create_immutable_buffer<runes::uint2>(host.area_triangles));
        result.area.emission = check_runes(device.create_immutable_buffer<runes::float4>(host.triangle_emission));
        result.area.inverse_area = check_runes(device.create_immutable_buffer<float>(host.triangle_inverse_area));
    }
    if (result.count) {
        std::vector<runes::uint2> references;
        references.reserve(host.lights.size());
        for (const auto &light : host.lights)
            references.push_back({static_cast<std::uint32_t>(light.kind), light.index});
        result.references = check_runes(device.create_immutable_buffer<runes::uint2>(references));
    }
    if (!host.triangle_lights.empty())
        result.triangle_lights = check_runes(device.create_immutable_buffer<std::uint32_t>(host.triangle_lights));
    if (!host.spectral_knots.empty()) {
        const auto knots = upload_spectral_curves(device, host.spectral_knots);
        if (!host.area_spectra.empty())
            result.area.spectra = {check_runes(device.create_immutable_buffer<runes::uint2>(host.area_spectra)), knots};
        if (!host.analytic_spectra.empty())
            result.analytic_spectra = {check_runes(device.create_immutable_buffer<runes::uint2>(host.analytic_spectra)),
                                       knots};
    }
    return result;
}
} // namespace sowilo
