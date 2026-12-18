#include "integrator/path_tracing.hpp"
#include "integrator/medium_boundary.hpp"
#include "core/warp.hpp"
#include "surface/conductor.hpp"
#include "surface/mapping.hpp"
#include "surface/dielectric.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::path_tracing::manifold {
namespace {
using namespace sowilo::dsl;
// The same conditional budget must be used by both strategies. A tiny
// source is hard for a BSDF to hit, even if the manifold basin is small.
// Use its unprojected solid angle as a conservative size proxy.
UInt area_probes(const PathEnvironment &env, const Hit &hit, Float3 delta) {
    const auto &lights = env.resources.lights.area;
    Var probes = 8u;
    if (lights.count) {
        const auto triangle = area_id(lights, hit);
        $if(triangle < lights.count) {
            $if(dot(delta, delta) * lights.inverse_area->read(triangle) > 1.e5f) { probes = 256u; };
        };
    }
    return probes;
}
constexpr float root_angle = 1.e-4f;

void count(const PathEnvironment &env, Counter which, UInt amount = 1u, UInt high = 0u) {
    const auto &stats = env.manifold.counters;
    if (!stats.empty()) {
        const auto offset = 2u * static_cast<unsigned>(which);
        const auto old = stats->atomic_fetch_add(offset, amount);
        $if(any(old + amount < old, high != 0u)) {
            Var carry = high;
            $if(old + amount < old) { carry += 1u; };
            (void)stats->atomic_fetch_add(offset + 1u, carry);
        };
    }
}

UInt lesser(UInt a, UInt b) {
    Var value = a;
    $if(a > b) { value = b; };
    return value;
}

UInt extend(UInt topology, UInt instance) { return sampling::pcg_hash(topology ^ (instance + 1u)); }

struct Target {
    Var<runes::float3> p = runes::float3{}, n = runes::float3{}, error = runes::float3{}, traversal = runes::float3{};
    Var<bool> distant = false, area = false, valid = false;
    Var<unsigned> id = 0u, index = 0u;
    Var<float> inv_pdf = 0.f;
    HitState hit;
};

Target endpoint(const PathEnvironment &env, const SampleContext &sample, Float3 position, Var<unsigned> &rng) {
    const auto &lights = env.resources.lights;
    Target target;
    // A uniform component supports sources visible only by reflection.
    target.id = lesser(cast<unsigned>(random(rng) * float(lights.count)), lights.count - 1u);
    target.inv_pdf = float(lights.count);
    if (lights.area.count && lights.count > 1) {
        // Retain uniform support even if the receiver BVH culls a source.
        $if(random(rng) < .875f) {
            target.id = sample_light_source(env.resources.light_sampler, position, sampling::pcg_step(rng)).id;
        };
        const auto pmf = light_source_pmf(env.resources.light_sampler, target.id, position);
        target.inv_pdf = 1.f / (.875f * pmf + .125f / float(lights.count));
    }
    const auto source = lights.references->read(target.id);
    target.index = source.y;
    if (lights.area.count) $if(source.x == static_cast<unsigned>(LightKind::Area)) {
            const auto u = random(rng);
            const auto v = random(rng);
            const auto area = sample_area(lights.area, env.scene, source.y, u, v, sample.shutter());
            target.p = area.position;
            target.n = area.normal;
            target.error = area.position_error;
            target.traversal = area.traversal_error;
            target.hit = area.hit;
            target.area = true;
            target.valid = area.pdf.value > 0.f;
            target.inv_pdf = target.inv_pdf / area.pdf.value;
        };
    if (lights.analytic_count) $if(source.x == static_cast<unsigned>(LightKind::Analytic)) {
            const auto p = lights.analytic_position->read(source.y);
            target.distant = p.w == float(AnalyticLightKind::Directional);
            target.p = p.xyz();
            $if(target.distant) { target.p = -lights.analytic_direction->read(source.y).xyz(); };
            target.valid = true;
        };
    return target;
}

// A configuration fixes the first instance, real bounce count and event
// choices. Inside a solve, freeze the complete instance sequence as well.
struct Configuration {
    UInt first, triangles, length, mask;
    Float transmission_mix;
};

Float3 seed_direction(const GeometryResources &scene, const Receiver &receiver, const Target &target,
                      const Configuration &config, UInt key, bool spectral) {
    Var rng = key;
    Var d = target.p - receiver.position;
    $if(target.distant) { d = target.p; };
    const auto strategy = random(rng);
    // Triangle seeds are close to grazing on a very large interface
    // just above the receiver. Give local directions their own support.
    $if(all(target.area, strategy < .5f, dot(receiver.normal, receiver.normal) > .5f)) {
        const auto u = random(rng);
        const auto v = random(rng);
        Var axis = receiver.normal;
        $if(dot(axis, d) < 0.f) { axis = -axis; };
        d = Frame{axis}.world(cosine_hemisphere(u, v));
    }
    $elif(any(strategy < .6f, all(target.area, strategy < .75f))) {
        auto draw = [&] {
            return lesser(cast<unsigned>(random(rng) * cast<float>(config.triangles)), config.triangles - 1u);
        };
        Var index = draw();
        // A bevel can occupy dozens of triangles and almost no solid angle.
        // Resample a small reservoir by apparent area. Keep uniform draws
        // for grazing facets. Return trials run the identical seed program.
        if (spectral) $if(all(strategy > .1f, config.triangles > 4u, !target.area)) {
                Var total = 0.f;
                $for(i, 6u) {
                    const auto candidate = draw();
                    const auto face = world_triangle(scene, config.first, candidate);
                    const auto center = face.point(1.f / 3.f, 1.f / 3.f) - receiver.position;
                    const auto dist2 = max(dot(center, center), 1.e-20f);
                    const auto weight = min(abs(dot(cross(face.e1, face.e2), center)) / (dist2 * sqrt(dist2)), 4.f);
                    total += weight;
                    $if(random(rng) * total < weight) { index = candidate; };
                };
            };
        const auto tri = world_triangle(scene, config.first, index);
        const auto u = sqrt(random(rng));
        const auto v = random(rng);
        d = tri.point(u * (1.f - v), u * v) - receiver.position;
    };
    return normalize_safe(d, 1e-30f);
}

// Differentiate the normalized, barycentrically interpolated world normal.
// Derivatives use geometric tangents even for singular UV charts.
struct NormalGradient {
    Float3 gu, gv;
    Var<runes::float3> nu = runes::float3{}, nv = runes::float3{};
    NormalGradient(const WorldTriangle &t, const TriangleNormals &ns, Float2 uv, Float3 n)
        : gu{cross(t.e2, t.normal()) / length(cross(t.e1, t.e2))},
          gv{cross(t.normal(), t.e1) / length(cross(t.e1, t.e2))} {
        const auto scale = max(absolute_max(ns.n0), max(absolute_max(ns.n1), absolute_max(ns.n2)));
        $if(scale > 0.f) {
            const auto a = ns.n0 / scale, b = ns.n1 / scale, c = ns.n2 / scale;
            const auto v = a * (1.f - uv.x - uv.y) + b * uv.x + c * uv.y;
            const auto m = absolute_max(v);
            $if(m > 0.f) {
                const auto signed_length = dot(v / m, n);
                auto project = [&](Float3 delta) { return ((delta - n * dot(n, delta)) / m) / signed_length; };
                nu = project(b - a);
                nv = project(c - a);
            };
        };
    }
    Float3 operator()(Float3 dp) const { return nu * dot(gu, dp) + nv * dot(gv, dp); }
};

// The texture filter is part of the specular constraint. Carry its footprint
// and two angular derivatives from the receiver through refractions.
struct Cone {
    Var<float> width, spread;
    Var<runes::float2> dw = runes::float2{}, ds = runes::float2{};
    explicit Cone(const Receiver &r) : width{r.width}, spread{r.spread} {}
    void advance(Float t, Float2 dt) {
        dw += ds * t + dt * spread;
        width += t * spread;
    }
    void refract(Float ci, Float ct, Float eta, Float2 dci) {
        const auto mu = 1.f / eta;
        const auto a = max(ci, 1.e-6f), b = max(ct, 1.e-6f);
        Var slope = 0.f;
        $if(ct > 1.e-6f) { slope += mu * mu * ci / (ct * ct); };
        $if(ci > 1.e-6f) { slope -= 1.f / ci; };
        $if(b > a) { dw += dci * (width * slope); };
        $if(a > b) { ds -= dci * (spread * slope); };
        const auto w = max(1.f, b / a), s = max(mu, mu * a / b);
        width *= w;
        spread *= s;
        dw *= w;
        ds *= s;
    }
};

// Hold the primitive fixed in a single linearization. Evaluate the filtered
// tangent normal and its symmetric angular differences in one texture loop.
// Smooth geometry without a map stays on the analytic derivative path.
void mapped_frame(const GeometryResources &scene, const MaterialResources &materials, UInt index, const Hit &hit,
                  const Cone &cone, Float3 d, Float3 pu, Float3 pv, Float3 du, Float3 dv, Var<sowilo::Surface> &surface,
                  Var<runes::float3> &nu, Var<runes::float3> &nv) {
    const auto program = materials.mappings->read(index).normal;
    $if(program.count > 0u) {
        const auto data = triangle_hit_data(scene, hit, true);
        const Float3 base = surface.ns, au = nu, av = nv;
        Var previous = runes::float3{};
        $for(k, 5u) {
            Var dp = pu, dd = du, dn = au;
            Var dw = cone.dw.x + 0.f;
            $if(k > 2u) {
                dp = pv;
                dd = dv;
                dn = av;
                dw = cone.dw.y;
            };
            const auto delta = make_float2(dot(data.grad_u, dp), dot(data.grad_v, dp));
            // Limit excursions in UV near grazing hits and small triangles.
            const auto h = .000244140625f / max(1.f, max(abs(delta.x), abs(delta.y)));
            Var offset = h;
            $if(k == 0u) { offset = 0.f; }
            $elif((k & 1u) == 0u) { offset = -h; };
            const auto w = max(0.f, cone.width + offset * dw) / max(abs(dot(surface.ng, d + dd * offset)), 1.e-6f);
            Var ns = base;
            $if(k != 0u) { ns = normalize_safe(base + dn * offset, 1.e-30f); };
            Var tangent = cross(cross(ns, data.dpdu), ns);
            $if(dot(tangent, tangent) < 1.e-20f) { tangent = Frame{ns}.tangent; };
            const auto m =
                tangent_space_normal(materials.textures, program, data.uv + delta * offset, w * length(data.grad_u),
                                     w * length(data.grad_v), ns, tangent,
                                     projected_uv_metric(data.grad_u, data.grad_v, surface.ng, d + dd * offset,
                                                         max(0.f, cone.width + offset * dw)));
            $if(all(finite3(m), dot(m, m) > 1.e-20f)) {
                ns = normalize_safe(m, 1.e-30f);
                $if(dot(ns, surface.ng) < 0.f) { ns = -ns; };
            };
            $if(k == 0u) { surface.ns = ns; }
            $elif((k & 1u) != 0u) { previous = ns; }
            $elif(k == 2u) { nu = (previous - ns) * (.5f / h); }
            $else { nv = (previous - ns) * (.5f / h); };
        };
    };
}

struct Root {
    Var<bool> valid = false, reversed = false;
    Var<unsigned> topology = 0u, reflections = 0u, last = 0u;
    Var<runes::float3> wi = runes::float3{}, wo = runes::float3{}, weight = runes::float3{};
    Var<float> density = 0.f;
};

Bool near(Float3 a, Float3 b) { return dot(a - b, a - b) < root_angle * root_angle; }

// Use a plane perpendicular to the final ray, held fixed during each
// linearization. Its determinant is projected area / receiver solid angle.
// For distant sources both the residual and the Jacobian are angular.
Root solve(const PathEnvironment &env, const SampleContext &sample, const Receiver &r, const Target &target,
           const Configuration &config, UInt key, Var<unsigned> &invalid, bool visibility, Bool report) {
    const auto &scene = env.scene;
    const auto &resources = env.resources;
    const bool cutouts = visibility && has_feature(resources.materials.features, MaterialFeature::Cutouts);
    const bool track_cone = scene.has_mapped_casters || cutouts;
    Root result;
    Var direction = seed_direction(scene, r, target, config, key, sample.spectral() != nullptr);
    Var best = clone(direction), step = runes::float3{};
    Var error = 3.4e38f;
    Var singular = false;
    Var checking = false;
    runes::Array<unsigned, max_chain> instances;
    $for(iteration, 65u) {
        $if(all(iteration == 64u, !checking)) { $break; };
        const Frame basis{direction};
        Var p = r.position, n = r.normal, pe = r.error, d = clone(direction);
        Var pu = runes::float3{}, pv = runes::float3{};
        Var du = clone(basis.tangent), dv = clone(basis.bitangent);
        Cone cone{r};
        Var weight = runes::float3{1, 1, 1};
        Var topology = 0u, events = 0u, vertices = 0u, last = 0u;
        Var probability = 1.f;
        Var glass_reflected = false;
        Var medium = r.medium;
        if (r.hit && scene.has_medium_interfaces) medium = medium_on_side(scene, *r.hit, n, d, medium);
        Var shadow_rng = sampling::pcg_hash(key ^ 0xbc718449u);
        auto segment = [&](const Ray &ray, Float start_width) {
            if (visibility) {
                const auto cutout = sampling::pcg_step(shadow_rng);
                const auto volume = sampling::pcg_step(shadow_rng);
                weight *= connection_transmittance(
                    scene, resources.materials, resources.volumes, ray, start_width, cone.spread, cutout, volume,
                    medium, invalid, env.settings.transmittance, {}, sample.shutter(), sample.spectral(), &medium);
            }
        };
        $while(vertices < config.length) {
            const auto origin = offset_ray_origin(p, n, d, pe);
            const auto hit = scene.accel->trace_closest(Ray{origin, d, 0.f, ray_max}, 0x80u);
            $if(!hit.hit) { $break; };
            const auto id = hit.instance_index;
            $if(all(vertices == 0u, id != config.first)) { $break; };
            $if(iteration == 0u) { instances.write(vertices, id); }
            $else {
                $if(instances.read(vertices) != id) { $break; };
            };
            const auto tri = world_triangle(scene, id, hit.primitive_index);
            const auto uv = hit.barycentrics;
            const auto ns = triangle_normals(scene, id, tri, uv.x, uv.y);
            const auto distance = dot(tri.point(uv.x, uv.y) - p, d);
            const auto cosine = dot(tri.normal(), d);
            $if(abs(cosine) < 1.e-8f) { $break; };
            const auto u = pu + du * distance, v = pv + dv * distance;
            const auto tu = -dot(tri.normal(), u) / cosine, tv = -dot(tri.normal(), v) / cosine;
            pu = u + d * tu;
            pv = v + d * tv;
            // Visibility measures cutout distances from the start of the
            // segment. The caster's own textures need the footprint at its end.
            const auto start_width = clone(cone.width);
            if (track_cone) cone.advance(hit.t, make_float2(tu, tv));
            Var surface = triangle_surface(scene, hit, -d, cone.width);
            const auto index = scene.instance_materials->read(id);
            Var material = material_parameters(resources.materials, index, surface, sample.spectral());
            const auto glass = material.kind == material_tag(MaterialKind::Dielectric);
            if (scene.has_medium_interfaces) {
                const auto boundary = scene.instance_media->read(id);
                $if((boundary.w & 1u) != 0u) {
                    surface.ng = boundary_normal(scene, hit);
                    $if(dot(surface.ns, surface.ng) < 0.f) { surface.ns = -surface.ns; };
                    $if(glass) { material.eta = bitcast<float>(boundary.z); };
                };
            }
            const NormalGradient grad{tri, ns, uv, surface.ns};
            Var nu = grad(pu), nv = grad(pv);
            if (scene.has_mapped_casters)
                mapped_frame(scene, resources.materials, index, hit, cone, d, pu, pv, du, dv, surface, nu, nv);
            const auto reflect = any(!glass, ((config.mask >> vertices) & 1u) != 0u);
            Var scatter = null_scatter();
            $if(glass) {
                Var component = 1.f;
                $if(reflect) {
                    component = 0.f;
                    glass_reflected = true;
                    probability *= .25f;
                }
                $else { probability *= .75f; };
                scatter = sample_smooth_dielectric(material, surface, component, TransportMode::Radiance);
            }
            $else { scatter = sample_smooth_conductor(material, surface); };
            $if(any(!is_delta(scatter), transmits(scatter) == reflect, !(scatter.pdf.value > 0.f))) { $break; };
            const Float3 q = surface.position;
            if (visibility) $if(checking) {
                    segment(
                        area_shadow_ray(p, n, q, surface.ng, d, pe, surface.position_error, surface.traversal_error),
                        start_width);
                };
            Var face = clone(surface.ns);
            $if(dot(d, face) > 0.f) {
                face = -face;
                nu = -nu;
                nv = -nv;
            };
            const auto ci = -dot(d, face);
            const auto ct = -dot(scatter.wi, face);
            $if(all(!reflect, !(ct > 0.f))) { $break; };
            if (track_cone) $if(all(!reflect, scatter.eta != 1.f)) {
                    const auto dc = make_float2(-dot(nu, d) - dot(face, du), -dot(nv, d) - dot(face, dv));
                    cone.refract(ci, ct, scatter.eta, dc);
                };
            auto propagate = [&](Float3 dd, Float3 dn) -> Float3 {
                const auto dc = -dot(dn, d) - dot(face, dd);
                Var result = dd + 2.f * (dn * ci + face * dc);
                $if(!reflect) {
                    const auto mu = 1.f / scatter.eta;
                    result = dd * mu + dn * (mu * ci - ct) + face * ((mu - mu * mu * ci / ct) * dc);
                };
                return result;
            };
            du = propagate(du, nu);
            dv = propagate(dv, nv);
            weight *= scatter.weight * scatter.pdf.value;
            p = q;
            n = surface.ng;
            pe = surface.position_error;
            d = scatter.wi;
            medium = medium_on_side(scene, hit, n, d, medium);
            topology = extend(topology, id);
            $if(reflect) { events |= 1u << vertices; };
            last = id;
            vertices += 1u;
        };
        $if(vertices == config.length) {
            const auto delta = target.p - p;
            const auto distance = dot(d, delta);
            Var residual = d * distance - delta;
            Var u = pu + du * distance, v = pv + dv * distance;
            Var scale = max(length(target.p - r.position), length(delta));
            $if(target.distant) {
                residual = d - target.p;
                u = du;
                v = dv;
                scale = 1.f;
            };
            const auto e = dot(residual, residual) / (scale * scale);
            $if(all(any(all(!target.distant, distance > 0.f), all(target.distant, dot(target.p, d) > 0.f)),
                    any(e < error, checking))) {
                const Frame plane{d};
                const auto a = dot(plane.tangent, u), b = dot(plane.tangent, v);
                const auto c = dot(plane.bitangent, u), f = dot(plane.bitangent, v);
                const auto x = dot(plane.tangent, residual), y = dot(plane.bitangent, residual);
                const auto det = a * f - b * c;
                $if(any(!isfinite(det), det == 0.f, !isfinite(1.f / abs(det)))) {
                    singular = true;
                    $break;
                };
                const auto dx = (b * y - f * x) / det, dy = (c * x - a * y) / det;
                $if(all(e < 4.e-12f, dx * dx + dy * dy < 4.e-12f)) {
                    if (visibility) $if(!checking) {
                            checking = true;
                            $continue;
                        };
                    if (visibility) {
                        RayState shadow;
                        $if(target.distant) { shadow = Ray{offset_ray_origin(p, n, d, pe), d, 0.f, ray_max}; }
                        $else {
                            shadow = area_shadow_ray(p, n, target.p, target.n, d, pe, target.error, target.traversal);
                        };
                        segment(shadow, cone.width);
                        if (cutouts && resources.lights.area.count) $if(target.area) {
                                // Sampled light hits have no traversal distance. Advance
                                // the footprint explicitly to the emitter.
                                const Ray incoming{p, d, 0.f, distance};
                                const auto width = cone.width + distance * cone.spread;
                                weight *= cutout_coverage(scene, resources.materials, target.hit, width, 0.f, incoming,
                                                          sample.shutter());
                            };
                    }
                    result.valid = true;
                    result.reversed = det < 0.f;
                    result.wi = direction;
                    result.wo = d;
                    result.weight = weight;
                    result.topology = topology;
                    result.reflections = events;
                    result.last = last;
                    // Marginalize the mixture over glass events only. Conductors
                    // always reflect, even in the all-transmission proposal.
                    probability *= 1.f - config.transmission_mix;
                    $if(!glass_reflected) { probability += config.transmission_mix; };
                    result.density = (1.f / abs(det)) / probability;
                    $break;
                };
                $if(checking) { $break; };
                best = direction;
                error = e;
                step = basis.tangent * dx + basis.bitangent * dy;
                direction = normalize_safe(best + step, 1.e-30f);
                $continue;
            };
        };
        $if(any(iteration == 0u, checking, dot(step, step) < 1.e-15f)) { $break; };
        step *= .5f;
        direction = normalize_safe(best + step, 1.e-30f);
    };
    if (!env.manifold.counters.empty()) $if(report) {
            count(env, Candidates);
            $if(result.valid) { count(env, Converged); }
            $else {
                $if(singular) { count(env, Singular); }
                $else {
                    $if(error == 3.4e38f) { count(env, Missed); }
                    $else { count(env, Stalled); };
                };
            };
        };
    return result;
}

Float3 evaluate_light(const PathEnvironment &env, SampleContext &sample, const Target &target, const Root &root) {
    const auto &lights = env.resources.lights;
    Var value = runes::float3{};
    Var links = 0u;
    if (!env.scene.instance_light_links.empty()) links = env.scene.instance_light_links->read(root.last);
    if (lights.area.count) $if(target.area) {
            const UInt mask = links;
            value = area_emission(lights.area, env.scene, target.hit, -root.wo, sample.shutter(), sample.spectral(),
                                  &mask) *
                    abs(dot(target.n, root.wo));
        };
    if (lights.analytic_count) $if(!target.area) {
            const UInt id = target.index;
            const auto p = lights.analytic_position->read(id);
            const auto d = lights.analytic_direction->read(id);
            const auto intensity = lights.analytic_intensity->read(id);
            value = intensity.xyz();
            if (sample.spectral())
                value = Float3{emission_spectrum(lights.analytic_spectra, id, value, *sample.spectral())};
            // The projected determinant already contains distance falloff.
            $if(p.w == float(AnalyticLightKind::Spot)) {
                const auto cosine = dot(-root.wo, d.xyz());
                $if(intensity.w == d.w) {
                    $if(cosine < d.w) { value = runes::float3{}; };
                }
                $else {
                    const auto t = clamp((cosine - d.w) / (intensity.w - d.w), 0.f, 1.f);
                    value *= t * t * t * t;
                };
            };
            if (!lights.light_links.empty()) {
                const auto group = lights.light_links->read(target.id);
                $if(all(group != 0u, (group & links) == 0u)) { value = runes::float3{}; };
            }
        };
    return value;
}

// Favor two-interface chains while keeping support for every allowed length.
struct LengthSample {
    Var<unsigned> length = 1u;
    Var<float> probability = 1.f;
    LengthSample(UInt available, Var<unsigned> &rng, float pair_mass) {
        const auto n = lesser(available, max_chain);
        $if(n > 1u) {
            length = lesser(cast<unsigned>(random(rng) * cast<float>(n)) + 1u, n);
            $if(random(rng) < pair_mass) { length = 2u; };
            probability = (1.f - pair_mass) / cast<float>(n);
            $if(length == 2u) { probability += pair_mass; };
        };
    }
};
} // namespace

void History::begin(Float3 p, Float3 n, Float3 e, Float3 d, Float cone_width, Float cone_spread) {
    width = cone_width;
    spread = cone_spread;
    active = true;
    position = p;
    normal = n;
    error = e;
    direction = d;
    first = ~0u;
    count = 0u;
    reflections = 0u;
    topology = 0u;
}

void History::scatter(const GeometryResources &scene, UInt instance, Bool reflect) {
    $if(all(active, count < max_chain, (scene.instance_flags->read(instance) & ManifoldCaster) != 0u)) {
        $if(count == 0u) { first = instance; };
        $if(reflect) { reflections |= 1u << count; };
        topology = extend(topology, instance);
        count += 1u;
    }
    $else { active = false; };
}

Estimate connect(const PathEnvironment &env, SampleContext &sample, const Receiver &receiver, UInt bounce,
                 Var<unsigned> &invalid) {
    auto &progress = *sample.progress;
    Estimate result;
    $if(all(bounce >= progress.resume, bounce + 1u < env.settings.depth)) {
        const auto key = sampling::pcg_hash(progress.key ^ bounce);
        Var rng = sampling::pcg_hash(key ^ 0xb421ce63u);
        const auto target = endpoint(env, sample, receiver.position, rng);
        $if(target.valid) {
            const auto nc = static_cast<unsigned>(env.manifold.casters.size());
            const auto caster = env.manifold.casters->read(lesser(cast<unsigned>(random(rng) * float(nc)), nc - 1u));
            LengthSample length{env.settings.depth - bounce - 1u, rng, sample.spectral() ? .75f : .5f};
            const auto a = sampling::pcg_step(rng);
            // Keep the original independent bit pairs for short paths. The
            // remaining events use disjoint bits from two further draws.
            const auto b = sampling::pcg_step(rng);
            const auto c = sampling::pcg_step(rng);
            Var mask = (a & (a >> 8u) & 255u) | (b & c & 0xffffff00u);
            Var transmission_mix = 0.f;
            $if(length.length > 8u) { transmission_mix = .5f; };
            if (sample.spectral()) $if(all(!target.area, length.length == 2u)) {
                    transmission_mix = .75f;
                };
            $if(random(rng) < transmission_mix) { mask = 0u; };
            const Configuration config{caster.x, caster.y, length.length, mask, transmission_mix};
            const auto initial = all(progress.low == 0u, progress.high == 0u);
            const auto root = solve(env, sample, receiver, target, config, sampling::pcg_hash(key ^ 0x5e6dba51u),
                                    invalid, true, initial);
            $if(root.valid) {
                const auto source = evaluate_light(env, sample, target, root);
                const auto throughput = root.weight * source;
                $if(absolute_max(throughput) > 0.f) {
                    Var inverse = 1.f;
                    // A geometric waiting time estimates 1 / P(this root | configuration).
                    // Every failure counts. The queue stores the trial ordinal, so the
                    // independent trial stream is invariant to dispatch boundaries.
                    {
                        Var found = false;
                        Var batch = env.settings.mnee_trial_batch;
                        $if(target.area) { batch = area_probes(env, target.hit, target.p - receiver.position) - 1u; };
                        if (env.manifold.replay()) {
                            // Sparse queues can assign adjacent trial ranges to parallel
                            // workers. Only the owner reduces results, in ordinal order.
                            $if(all(!progress.worker, progress.stride > 0u)) {
                                $for(i, progress.stride) {
                                    const auto hit = env.manifold.trials->read(progress.slot * progress.stride + i);
                                    $if(hit > 0u) {
                                        progress.advance(hit);
                                        found = true;
                                        $break;
                                    };
                                    progress.advance(batch);
                                };
                                progress.stride = 0u;
                            };
                            $if(progress.worker) {
                                progress.advance((progress.slot % progress.stride) * batch);
                                env.manifold.trials->write(progress.slot, 0u);
                            };
                        }
                        $if(!found) {
                            $for(trial, batch) {
                                progress.advance(1u);
                                const auto retry =
                                    sampling::sample_seed<UInt>(key ^ 0x86de2719u, progress.high, progress.low);
                                const auto other =
                                    solve(env, sample, receiver, target, config, retry, invalid, false, false);
                                $if(all(other.valid, other.reversed == root.reversed, other.topology == root.topology,
                                        other.reflections == root.reflections, near(other.wi, root.wi))) {
                                    found = true;
                                    if (env.manifold.replay()) $if(progress.worker) {
                                            env.manifold.trials->write(progress.slot, trial + 1u);
                                        };
                                    $break;
                                };
                            };
                        };
                        $if(target.area) {
                            // E[min(T,K)] = (1-(1-q)^K)/q. The complementary
                            // PT probe bank below keeps a fraction (1-q)^K.
                            inverse = cast<float>(progress.low);
                            $if(!found) { inverse = cast<float>(batch + 1u); };
                            progress.low = 0u;
                        }
                        $elif(progress.worker) { progress.pending = true; }
                        $elif(found) {
                            count(env, InverseTrials, progress.low, progress.high);
                            inverse = cast<float>(progress.high) * 4294967296.f + cast<float>(progress.low);
                            $if(inverse > 16.f) { count(env, LongChains); };
                            progress.low = 0u;
                            progress.high = 0u;
                        }
                        $else {
                            progress.pending = true;
                            progress.resume = bounce;
                            count(env, Resumes);
                        };
                    };
                    $if(!progress.pending) {
                        result.direction = root.wi;
                        result.radiance =
                            throughput * (root.density * inverse * target.inv_pdf * float(nc) / length.probability);
                        count(env, Deposits);
                    };
                }
                $else { count(env, Blocked); };
            };
        };
    };
    return result;
}

// Evaluate independent copies of the same proposal at the BSDF endpoint.
// Unreachable roots, unsupported chains and direct camera hits keep PT.
Bool owns(const PathEnvironment &env, SampleContext &sample, const History &history, const Hit &hit, Float3 endpoint,
          UInt bounce) {
    Var owned = false;
    $if(all(history.active, history.count > 0u)) {
        Var triangles = 0u;
        $for(i, static_cast<unsigned>(env.manifold.casters.size())) {
            const auto caster = env.manifold.casters->read(i);
            $if(caster.x == history.first) {
                triangles = caster.y;
                $break;
            };
        };
        $if(triangles > 0u) {
            const Configuration config{history.first, triangles, history.count, history.reflections, 0.f};
            const Receiver receiver{history.position, history.normal, history.error, 0u,
                                    nullptr,          history.width,  history.spread};
            Target target;
            target.p = endpoint;
            target.area = true;
            Var unused = 0u;
            $for(i, area_probes(env, hit, endpoint - history.position)) {
                const auto key = sampling::sample_seed<UInt>(sample.progress->key ^ 0xadf21375u, bounce, i);
                const auto probe = solve(env, sample, receiver, target, config, key, unused, false, false);
                $if(all(probe.valid, probe.topology == history.topology, probe.reflections == history.reflections,
                        near(probe.wi, history.direction))) {
                    owned = true;
                    $break;
                };
            };
            $if(all(owned, bounce > sample.progress->resume)) { count(env, Owned); };
        };
    };
    return owned;
}
} // namespace sowilo::path_tracing::manifold
