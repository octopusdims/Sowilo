#include "integrator/path_tracing.hpp"
#include "integrator/medium_boundary.hpp"
#include "core/warp.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::path_tracing::manifold {
namespace {
using namespace sowilo::dsl;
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

// A configuration fixes the first instance, real bounce count and event
// choices. Inside a solve, freeze the complete instance sequence as well.
struct Configuration {
    UInt first, triangles, length, mask;
};

Float3 seed_direction(const GeometryResources &scene, const Receiver &receiver, const Target &target,
                      const Configuration &config, UInt key) {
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
        const auto index = lesser(cast<unsigned>(random(rng) * cast<float>(config.triangles)), config.triangles - 1u);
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
    Root result;
    Var direction = seed_direction(scene, r, target, config, key);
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
        Var weight = runes::float3{1, 1, 1};
        Var topology = 0u, events = 0u, vertices = 0u, last = 0u;
        Var probability = 1.f;
        Var medium = r.medium;
        if (r.hit && scene.has_medium_interfaces) medium = medium_on_side(scene, *r.hit, n, d, medium);
        Var shadow_rng = sampling::pcg_hash(key ^ 0xbc718449u);
        auto segment = [&](const Ray &ray) {
            if (visibility) {
                const auto cutout = sampling::pcg_step(shadow_rng);
                const auto volume = sampling::pcg_step(shadow_rng);
                weight *= connection_transmittance(scene, resources.materials, resources.volumes, ray, 0.f, 0.f, cutout,
                                                   volume, medium, invalid, env.settings.transmittance, {},
                                                   sample.shutter(), sample.spectral(), &medium);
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
            Var surface = triangle_surface(scene, hit, -d, 0.f);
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
            const auto reflect = any(!glass, ((config.mask >> vertices) & 1u) != 0u);
            Var scatter = null_scatter();
            $if(glass) {
                Var component = 1.f;
                $if(reflect) {
                    component = 0.f;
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
                        area_shadow_ray(p, n, q, surface.ng, d, pe, surface.position_error, surface.traversal_error));
                };
            const auto distance = dot(q - p, d);
            const auto cosine = dot(surface.ng, d);
            $if(abs(cosine) < 1.e-8f) { $break; };
            auto project = [&](Float3 delta) { return delta - d * (dot(surface.ng, delta) / cosine); };
            pu = project(pu + du * distance);
            pv = project(pv + dv * distance);
            Var face = clone(surface.ns);
            $if(dot(d, face) > 0.f) { face = -face; };
            const NormalGradient grad{tri, ns, uv, face};
            const auto ci = -dot(d, face);
            const auto ct = -dot(scatter.wi, face);
            $if(all(!reflect, !(ct > 0.f))) { $break; };
            auto propagate = [&](Float3 dd, Float3 dp) -> Float3 {
                const auto dn = grad(dp);
                const auto dc = -dot(dn, d) - dot(face, dd);
                Var result = dd + 2.f * (dn * ci + face * dc);
                $if(!reflect) {
                    const auto mu = 1.f / scatter.eta;
                    result = dd * mu + dn * (mu * ci - ct) + face * ((mu - mu * mu * ci / ct) * dc);
                };
                return result;
            };
            du = propagate(du, pu);
            dv = propagate(dv, pv);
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
                        segment(shadow);
                    }
                    result.valid = true;
                    result.reversed = det < 0.f;
                    result.wi = direction;
                    result.wo = d;
                    result.weight = weight;
                    result.topology = topology;
                    result.reflections = events;
                    result.last = last;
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

} // namespace

void History::begin(Float3 p, Float3 n, Float3 e, Float3 d) {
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
} // namespace sowilo::path_tracing::manifold
