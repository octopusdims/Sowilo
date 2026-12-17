#include "core/shader.hpp"
#include "integrator/sppm.hpp"
#include "core/numerical_diagnostics.hpp"
#include "film/response_sampling.hpp"
#include "surface/bsdf.hpp"
#include "surface/mapping.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::sppm {
namespace {
// Coordinates relative to the scene center keep precision at large offsets.
struct Cell {
    UInt x, y, z;
};
Cell cell(const Value<Grid> &grid, Float3 p) {
    const auto relative = (p - grid.center) * grid.inverse_radius;
    const auto integer = [](Float x) { return bitcast<std::uint32_t>(cast<std::int32_t>(floor(x))); };
    return {integer(relative.x), integer(relative.y), integer(relative.z)};
}
UInt bucket(const Value<Grid> &grid, Cell key) {
    return ((key.x * 73856093u) ^ (key.y * 19349663u) ^ (key.z * 83492791u)) & grid.bucket_mask;
}
template <class Args> void accumulate_status(const BindingGroup<Args> &c, UInt pixel, UInt invalid) {
    if constexpr (numerical_checks) c.invalid.write(pixel, c.invalid.read(pixel) | invalid);
}
} // namespace

void save_visible(const BindingGroup<CameraArgs> &c, UInt p, const Hit &hit, Float3 origin, Float3 direction,
                  Float cone_width, UInt index, Float3 beta, UInt bounce) {
    const auto ids = make_uint4(hit.instance_index, hit.primitive_index, index, bounce + 1u);
    const auto h = make_float4(hit.barycentrics.x, hit.barycentrics.y, hit.t, cone_width);
    c.visible.write(p, Value<Visible>{ids, h, origin, direction, beta});
}
void save_direct(const BindingGroup<CameraArgs> &c, UInt p, Float3 value, UInt invalid) {
    FilmSum total{c.direct.read(p), c.compensation.read(p)};
    const auto valid = total.add(value);
    if constexpr (numerical_checks)
        $if (!valid) {
            accumulate_status(c, p, failure_bit(NumericalFailure::PathArithmetic));
        };
    c.direct.write(p, total.sum);
    c.compensation.write(p, total.residual);
    accumulate_status(c, p, invalid);
}
void camera_pass(const Transport &transport, const BindingGroup<CameraArgs> &c, UInt p) {
    c.visible.write(p, Value<Visible>{Visible{}});
    c.matches.write(p, 0u);
    c.phi.write(p, runes::float3{});
    $if (c.iteration == 0u) {
        c.state.write(p, make_float2(0.f, c.initial_radius2));
    };
    trace_camera(transport, c, p);
}

void clear_grid(const BindingGroup<ClearArgs> &c, UInt id) {
    c.counts.write(id, 0u);
    $if (id < c.ranks.size()) {
        c.ranks.write(id, runes::uint2{});
    };
    $if (id == 0u) {
        c.allocated.write(0u, 0u);
    };
}
void save_photon(const BindingGroup<PhotonArgs> &c, UInt local, UInt bounce, Float3 position, Float3 ng, Float3 wi,
                 Float3 beta) {
    // There is room for every non-primary intersection in this block. The
    // slot also encodes the number of scattering events before the deposit.
    const auto slot = local + (bounce - 1u) * c.grid.block_size;
    const auto b = bucket(c.grid, cell(c.grid, position));
    const auto rank = c.counts.atomic_fetch_add(b, 1u);
    c.photons.write(slot, Value<Photon>{position, ng, wi, beta});
    c.ranks.write(slot, make_uint2(b + 1u, rank));
}
void allocate_buckets(const BindingGroup<AllocateArgs> &c, UInt group) {
    // One atomic reservation per nonempty range. Bucket boundaries use
    // explicit counts because adjacent ranges need not be contiguous.
    const auto first = group * buckets_per_group;
    Var total = 0u;
    $for (i, buckets_per_group) {
        total += c.counts.read(first + i);
    };
    $if (total != 0u) {
        Var offset = c.allocated.atomic_fetch_add(0u, total);
        $for (i, buckets_per_group) {
            c.base.write(first + i, offset);
            offset += c.counts.read(first + i);
        };
    };
}
void scatter(const BindingGroup<ScatterArgs> &c, UInt slot) {
    const auto rank = c.ranks.read(slot);
    $if (rank.x != 0u) {
        const auto b = rank.x - 1u;
        c.indices.write(c.base.read(b) + rank.y, slot);
    };
}

void gather(const Transport &transport, const BindingGroup<GatherArgs> &c, UInt p) {
    const auto v = c.visible.read(p);
    const auto depth = v.indices.w;
    $if (all(depth > 0u, depth < c.depth)) {
        const auto material_id = v.indices.z;
        const auto &materials = transport.resources.materials;
        const Hit hit{true, v.hit.z, v.indices.x, v.indices.y, v.hit.xy()};
        const Ray ray{v.origin, v.direction, 0.f, hit.t};
        const auto derivatives = mask_of({MaterialFeature::SurfaceMapping, MaterialFeature::Anisotropic});
        Var surface_state =
            surface_interaction(transport.scene, hit, ray, v.hit.w, (materials.features & derivatives) != 0);
        map_surface(materials, material_id, surface_state);
        const dsl::Surface surface = surface_state;
        const auto material = material_parameters(materials, material_id, surface);
        const auto radius2 = c.state.read(p).y;
        const auto extent = Float3{sqrt(radius2)};
        const auto lo = cell(c.grid, surface.position - extent);
        const auto hi = cell(c.grid, surface.position + extent);
        Var m = c.matches.read(p);
        FilmSum phi{c.phi.read(p), Float3{0.f}};
        Var invalid = 0u;
        $for (iz, hi.z - lo.z + 1u) {
            $for (iy, hi.y - lo.y + 1u) {
                $for (ix, hi.x - lo.x + 1u) {
                    const Cell target{lo.x + ix, lo.y + iy, lo.z + iz};
                    const auto b = bucket(c.grid, target);
                    const auto count = c.counts.read(b);
                    const auto start = c.base.read(b);
                    $for (i, count) {
                        const auto slot = c.indices.read(start + i);
                        const auto photon = c.photons.read(slot);
                        const auto delta = photon.position - surface.position;
                        const auto photon_depth = slot / c.grid.block_size + 1u;
                        // Compare actual cells too: two adjacent cells can
                        // hash to the same bucket. Never count a photon twice.
                        const auto key = cell(c.grid, photon.position);
                        const auto inside =
                            all(dot(delta, delta) <= radius2, key.x == target.x, key.y == target.y, key.z == target.z);
                        $if (all(inside, photon_depth + depth <= c.depth, dot(surface.ng, photon.ng) > 0.f)) {
                            const auto f = evaluate_bsdf(material, surface, photon.wi, TransportMode::Radiance,
                                                         materials.bsdf_candidates)
                                               .f;
                            // Incidence is already represented by photon density.
                            const auto valid = phi.add(f * photon.flux);
                            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
                            m += 1u;
                        };
                    };
                };
            };
        };
        c.phi.write(p, phi.sum + phi.residual);
        c.matches.write(p, m);
        accumulate_status(c, p, invalid);
    };
}

void update(const FilmResponse &film, const BindingGroup<UpdateArgs> &c, UInt p) {
    const auto old = c.state.read(p);
    Var radius2 = old.y;
    Var tau = c.tau.read(p);
    const auto m = c.matches.read(p);
    $if (m != 0u) {
        const auto n = old.x, count = cast<float>(m);
        const auto next = n + c.alpha * count;
        const auto ratio = next / (n + count);
        radius2 *= ratio;
        const auto beta = c.visible.read(p).beta;
        tau = (tau + beta * c.phi.read(p)) * ratio;
        c.tau.write(p, tau);
        c.state.write(p, make_float2(next, radius2));
        const auto hits = c.hits.read(p);
        const auto low = hits.x + m;
        Var high = hits.y;
        $if (low < m) {
            high += 1u;
        };
        c.hits.write(p, make_uint2(low, high));
    };
    // Film divides this single estimate by completed iterations. Do not
    // average previous progressively refined estimates a second time.
    const auto indirect = tau * (1.f / (pi * radius2 * cast<float>(c.photons_per_iteration)));
    FilmSum output{c.direct.read(p), c.compensation.read(p)};
    const auto valid = output.add(film_response(film, indirect));
    Var bad = 0u;
    SOWILO_NUMERICAL_FAILURE_IF(bad, NumericalFailure::PathArithmetic,
                                any(!valid, !(radius2 > 0.f), !finite3(indirect)));
    accumulate_status(c, p, bad);
    c.sums.write(p, output.sum);
    c.residuals.write(p, output.residual);
}
} // namespace sowilo::sppm
