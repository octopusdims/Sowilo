#include "core/shader.hpp"
#include "integrator/sppm.hpp"
#include "camera/perspective.hpp"
#include "core/numerical_diagnostics.hpp"
#include "core/warp.hpp"
#include "film/response_sampling.hpp"
#include "geometry/ray_offset.hpp"
#include "integrator/light_sampling.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/ray_cone.hpp"
#include "integrator/visibility.hpp"
#include "surface/bsdf.hpp"
#include "surface/mapping.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::sppm {
using namespace sowilo::dsl;

namespace {
struct Path {
    Var<runes::float3> origin = runes::float3{}, direction = runes::float3{}, beta = runes::float3{};
    Var<float> width = 0.f, spread = 0.f;
    Var<std::uint32_t> invalid = 0u;
};

struct Vertex {
    dsl::Surface surface;
    UInt index;
    dsl::BsdfParameters bsdf;
};

Vertex intersected_vertex(const Transport &c, Path &path, const dsl::Hit &hit, const dsl::Ray &ray) {
    const auto &materials = c.resources.materials;
    path.width += hit.t * path.spread;
    const auto derivatives = mask_of({MaterialFeature::SurfaceMapping, MaterialFeature::Anisotropic});
    Var surface = surface_interaction(c.scene, hit, ray, path.width, (materials.features & derivatives) != 0);
    const auto index = c.scene.instance_materials->read(hit.instance_index);
    map_surface(materials, index, surface);
    return {surface, index, material_parameters(materials, index, surface)};
}

// The supported leaves are entirely continuous or entirely discrete. Decide
// from the material before sampling a lobe so the camera and photon agree.
Bool mergeable(const dsl::BsdfParameters &m) {
    const auto glossy = any(m.kind == material_tag(MaterialKind::Conductor),
                            all(m.kind == material_tag(MaterialKind::Dielectric), m.eta != 1.f));
    return any(m.kind == material_tag(MaterialKind::Matte), m.kind == material_tag(MaterialKind::Plastic),
               all(glossy, m.alpha > 0.f));
}

void scatter_path(const Transport &c, Path &path, const Vertex &vertex, Float component, Float u, Float v,
                  TransportMode mode, UInt bounce, Float roulette) {
    const auto &surface = vertex.surface;
    const auto &materials = c.resources.materials;
    const auto sample = sample_bsdf(vertex.bsdf, surface, component, u, v, mode, materials.bsdf_candidates);
    $if (any(!valid_scatter_pdf(sample), maximum_component(sample.weight) <= 0.f)) {
        $break;
    };
    const auto length2 = dot(sample.wi, sample.wi);
    const auto beta = path.beta * sample.weight;
    $if (SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic,
                                     any(!(length2 > 0.f), !isfinite(length2), !finite3(beta)))) {
        $break;
    };
    $if (maximum_component(beta) <= 0.f) {
        $break;
    };
    // Use the relative throughput here: a photon's initial flux depends on
    // scene scale and emitter power. Undo the temporary eta^2 factor only
    // for the survival decision on radiance paths.
    const auto old_weight = maximum_component(path.beta);
    path.beta = beta;
    $if (bounce >= 2u) {
        const auto correction = mode == TransportMode::Radiance ? sample.eta * sample.eta : Float{1.f};
        const auto survive = clamp((maximum_component(beta) / old_weight) * correction, .05f, 1.f);
        $if (roulette >= survive) {
            $break;
        };
        path.beta *= (1.f / survive);
    };
    path.direction = sample.wi * (1.f / sqrt(length2));
    path.origin = offset_ray_origin(surface.position, surface.ng, path.direction, surface.position_error);
    scatter_ray_cone(path.width, path.spread, surface, sample,
                     scattered_cone_spread(materials.features, vertex.bsdf, path.spread));
}

void direct_lighting(const Transport &c, Path &path, const Vertex &vertex, const path_sampling::BounceSamples &random,
                     Var<runes::float3> &radiance) {
    const auto &r = c.resources;
    if (!r.lights.count) return;
    using enum path_sampling::BounceDimension;
    const auto light =
        sample_light(r.lights, r.light_sampler, c.scene, vertex.surface, random.selection_raw,
                     random[unsigned(light_index)], random[unsigned(light_u)], random[unsigned(light_v)], path.invalid);
    const dsl::Pdf pdf = light.pdf;
    $if (all(light.valid, any(has_measure(pdf, PdfMeasure::SolidAngle), has_measure(pdf, PdfMeasure::Discrete)))) {
        const auto f =
            evaluate_bsdf(vertex.bsdf, vertex.surface, light.wi, TransportMode::Radiance, r.materials.bsdf_candidates);
        $if (maximum_component(f.f) > 0.f) {
            $if (unoccluded(c.scene, r.materials, light.shadow, path.width, path.spread, random.shadow_cutout_raw)) {
                // NEE is the only direct estimator here. The camera path stops
                // and no photon from a light's first intersection is deposited.
                const auto cosine = abs(dot(vertex.surface.ns, light.wi));
                radiance += path.beta * f.f * light.radiance * (cosine / pdf.value);
            };
        };
    };
}

void emit_photon(const Transport &c, Sampler &sampler, Path &path) {
    const auto &lights = c.resources.lights;
    const auto selected = sample_light_source(c.emission_sampler, Float3{0.f}, sampler.next_raw());
    const auto source = lights.references->read(selected.id);
    const auto kind = source.x, index = source.y;
    const auto direction = sampler.next_2d();
    const auto u = direction.x, v = direction.y;
    if (lights.area.count)
        $if (kind == unsigned(LightKind::Area)) {
            const auto uv = sampler.next_2d();
            const auto area = sample_area(lights.area, c.scene, index, uv.x, uv.y);
            const dsl::Pdf pdf = area.pdf;
            $if (has_measure(pdf, PdfMeasure::Area)) {
                Var n = clone(area.normal);
                Var sides = 1.f;
                $if (area.double_sided) {
                    sides = 2.f;
                    $if (sampler.next_1d() < .5f) {
                        n = -n;
                    };
                };
                path.direction = normalize_safe(Frame{n}.world(cosine_hemisphere(u, v)), 1e-30f);
                path.origin = offset_ray_origin(area.position, area.normal, path.direction, area.position_error);
                // Le |cos| / (p_light p_area p_side p_direction), with cosine sampling.
                path.beta = area.radiance * (pi * sides / (selected.pmf * pdf.value));
            };
        };
    if (lights.analytic_count)
        $if (kind == unsigned(LightKind::Analytic)) {
            // Point sources sample the whole sphere. Ray transport accounts
            // for the geometric falloff through the density of arriving paths.
            const auto z = 1.f - 2.f * u, radius = sqrt(max(1.f - z * z, 0.f));
            const auto phi = (2.f * pi) * v;
            path.direction = make_float3(radius * cos(phi), radius * sin(phi), z);
            path.origin = lights.analytic_position->read(index).xyz();
            path.beta = lights.analytic_intensity->read(index).xyz() * ((4.f * pi) / selected.pmf);
        };
}
} // namespace

void trace_camera(const Transport &c, const BindingGroup<CameraArgs> &args, UInt pixel) {
    const auto &r = c.resources;
    const auto &camera = r.camera_settings;
    auto sampler = r.sampler.create(pixel, args.iteration);
    if (camera.shutter_close > camera.shutter_open) (void)sampler.next_1d();
    const auto jitter = sampler.next_2d();
    const auto dx = sample_filter(r.filter, jitter.x), dy = sample_filter(r.filter, jitter.y);
    const auto weight = dx.weight * dy.weight;
    const auto lens = r.thin_lens ? sampler.next_2d() : Float2{.5f};
    const auto id = dispatch_id(), size = dispatch_size();
    const auto primary = camera_ray(camera.kind, r.camera, id.x, id.y, size.x, size.y, dx.offset, dy.offset,
                                    r.thin_lens, lens.x, lens.y);
    const auto ray = camera.clipping_range ? clip_camera_ray(primary.ray, camera.kind, r.camera) : primary.ray;
    Path path;
    path.beta = runes::float3{1.f, 1.f, 1.f};
    path.origin = ray.origin + ray.direction * ray.t_min;
    path.direction = ray.direction;
    path.width = primary.cone_width + ray.t_min * primary.cone_spread;
    path.spread = primary.cone_spread;
    Var limit = ray.t_max - ray.t_min;
    Var radiance = runes::float3{};
    Var bounce = 0u;
    if (c.scene.accel.valid())
        $while (bounce <= args.depth) {
            const auto random = path_sampling::sample_bounce(sampler);
            const Ray segment{path.origin, path.direction, 0.f, limit};
            const auto first = bounce == 0u;
            const auto hit = trace_accepted(c.scene, r.materials, segment, path.width, path.spread, random.cutout_raw,
                                            nullptr, &first);
            $if (!hit.hit) {
                $break;
            };
            if (r.lights.area.count)
                radiance += path.beta * surface_radiance(r.lights, c.scene, hit, -segment.direction);
            $if (bounce == args.depth) {
                $break;
            };
            const auto vertex = intersected_vertex(c, path, hit, segment);
            $if (mergeable(vertex.bsdf)) {
                direct_lighting(c, path, vertex, random, radiance);
                save_visible(args, pixel, hit, segment.origin, segment.direction, path.width, vertex.index,
                             path.beta * weight, bounce);
                $break;
            };
            using enum path_sampling::BounceDimension;
            scatter_path(c, path, vertex, random[unsigned(bsdf_component)], random[unsigned(bsdf_u)],
                         random[unsigned(bsdf_v)], TransportMode::Radiance, bounce, random[unsigned(roulette)]);
            limit = ray_max;
            bounce += 1u;
        };
    const auto value = film_response(r.film, radiance) * weight;
    SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic, !finite3(value));
    save_direct(args, pixel, value, path.invalid);
}

void trace_photon(const Transport &c, const BindingGroup<PhotonArgs> &args, UInt local_index) {
    Path path;
    if (c.scene.accel.valid() && c.resources.lights.count) {
        auto sampler = c.photon_sampler.create(args.first + local_index, args.iteration);
        emit_photon(c, sampler, path);
        SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic, !finite3(path.beta));
        Var bounce = 0u;
        $while (all(bounce < args.depth, maximum_component(path.beta) > 0.f)) {
            const Ray ray{path.origin, path.direction, 0.f, ray_max};
            const auto hit = trace_scene(c.scene, ray);
            $if (!hit.hit) {
                $break;
            };
            const auto vertex = intersected_vertex(c, path, hit, ray);
            $if (all(bounce > 0u, mergeable(vertex.bsdf))) {
                save_photon(args, local_index, bounce, vertex.surface.position, vertex.surface.ng, -ray.direction,
                            path.beta);
            };
            $if (bounce + 1u == args.depth) {
                $break;
            };
            const auto component = sampler.next_1d();
            const auto uv = sampler.next_2d();
            scatter_path(c, path, vertex, component, uv.x, uv.y, TransportMode::Importance, bounce, sampler.next_1d());
            bounce += 1u;
        };
    }
#if SOWILO_ENABLE_NUMERICAL_CHECKS
    $if (path.invalid != 0u) {
        (void)args.invalid.atomic_fetch_add(0u, 1u);
    };
#endif
}
} // namespace sowilo::sppm
