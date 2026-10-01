#pragma once
#include "volume/gpu_volume_tables.hpp"
#include "volume/aggregate.hpp"
#include "volume/emitter_query_types.hpp"
#include "volume/tracking_common.hpp"

namespace sowilo::gpu::volume {
struct TableEmitter {
    const GpuVolumeTables &tables;
    UInt nodes, node_count, value_base;
    TableEmitter(const GpuVolumeTables &t, U id) : tables(t), nodes(0u), node_count(0u), value_base(0u) {
        const auto header = tables.meta->read(2u);
        const auto row = tables.meta->read(extract<0>(header) + id);
        nodes = extract<0>(row);
        node_count = extract<1>(row);
        value_base = extract<2>(row);
    }
    Float4 node(U index) const { return tables.values->read(nodes + index); }
    Float4 properties() const { return tables.values->read(value_base + 6u); }
    Float3 to_unit(V3 p, bool point = true) const { return table_transform(tables, value_base + 3u, p, point); }
    Float3 to_world(V3 p) const { return table_transform(tables, value_base, p); }
};

// The emitter aggregate contains finite proposal boxes with emitter IDs in
// additive root zero. Physical boundary activation never restricts q_V: its
// marginal includes every proposed emitter, including unbounded boundary media
// carrying finite proposal boxes and independent source-only regions.
inline Pdf runtime_emission_direction_pdf(const GpuVolumeTables &tables, const GpuVolumeAggregate &emitter_aggregate,
                                          V3 reference, V3 wi, UInt &invalid) {
    Float pdf = 0.f;
    const auto emitters = extract<1>(tables.meta->read(2u));
    if_((emitters > 0u) & (!finite3(reference) | !finite3(wi) | !(emission_max_abs(wi) > 0.f)), [&] {
        tracking_failure(invalid, NumericalFailure::VolumeProposal);
    });
    if_(invalid == 0u, [&] {
    visit_aggregate_ray(emitter_aggregate, reference, wi, Float{ray_max}, UInt{0u}, [&](UInt id, F, F) {
        const TableEmitter emitter(tables, id);
        const auto origin = emitter.to_unit(reference), local_direction = emitter.to_unit(wi, false);
        const auto rate = emission_max_abs(local_direction);
        if_else((rate > 0.f) & isfinite(rate) & finite3(origin), [&] {
            const auto direction = scale(local_direction, 1.f / rate);
            Float enter = 0.f, exit = ray_max;
            Bool intersects = true;
            auto axis = [&](F p, F d) {
                if_else(d == 0.f, [&] { if_((p < 0.f) | (p > 1.f), [&] { intersects = false; }); }, [&] {
                    const auto a = -p / d, b = (1.f - p) / d;
                    enter = maximum(enter, minimum(a, b));
                    exit = minimum(exit, maximum(a, b));
                });
            };
            axis(extract<0>(origin), extract<0>(direction));
            axis(extract<1>(origin), extract<1>(direction));
            axis(extract<2>(origin), extract<2>(direction));
            if_(intersects & (exit > enter), [&] {
                // Combine scales before cubing, preserving tiny/large emitter
                // angular Jacobians without forming an FP32 world volume.
                const auto scaled_rate = rate * extract<2>(emitter.properties());
                const auto jacobian = scaled_rate * scaled_rate * scaled_rate;
                if_(!(jacobian > 0.f) | !isfinite(jacobian), [&] {
                    tracking_failure(invalid, NumericalFailure::VolumeProposal);
                });
                Float t = enter;
                while_([&] { return (t < exit) & (invalid == 0u); }, [&] {
                    const auto point = origin + scale(direction, t);
                    UInt index = 0u;
                    Float3 lower = runes::float3{}, upper = runes::float3{1, 1, 1};
                    auto node = emitter.node(index);
                    while_([&] { return bitcast<unsigned>(extract<3>(node)) != 0u; }, [&] {
                        const auto middle = scale(lower + upper, .5f);
                        UInt child = 0u;
                        auto high = [&](F p, F m, F d) { return (p > m) | ((p == m) & (d >= 0.f)); };
                        if_(high(extract<0>(point), extract<0>(middle), extract<0>(direction)), [&] { child += 4u; });
                        if_(high(extract<1>(point), extract<1>(middle), extract<1>(direction)), [&] { child += 2u; });
                        if_(high(extract<2>(point), extract<2>(middle), extract<2>(direction)), [&] { child += 1u; });
                        emitter_child_bounds(child, lower, upper);
                        index = bitcast<unsigned>(extract<3>(node)) + child;
                        node = emitter.node(index);
                    });
                    Float end = exit;
                    auto end_axis = [&](F p, F d, F lo, F hi) {
                        if_(d > 0.f, [&] { end = minimum(end, (hi - p) / d); });
                        if_(d < 0.f, [&] { end = minimum(end, (lo - p) / d); });
                    };
                    end_axis(extract<0>(origin), extract<0>(direction), extract<0>(lower), extract<0>(upper));
                    end_axis(extract<1>(origin), extract<1>(direction), extract<1>(lower), extract<1>(upper));
                    end_axis(extract<2>(origin), extract<2>(direction), extract<2>(lower), extract<2>(upper));
                    if_(end > t, [&] {
                        pdf += extract<2>(node) * ((end - t) / jacobian) * (t * t + t * end + end * end) / 3.f;
                    });
                    t = maximum(end, maximum(next_float_up(t), 0x1p-126f));
                });
            });
        }, [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    });
    });
    if_(!isfinite(pdf), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    return solid_angle_pdf(pdf);
}

inline EmissionDirectionSample runtime_sample_emission_direction(const GpuVolumeTables &tables,
                                                                 const GpuVolumeAggregate &emitter_aggregate,
                                                                 V3 reference, UInt &state, UInt &invalid) {
    EmissionDirectionSample result;
    // The random-stream contract remains four draws, including empty proposals.
    const auto choice = random(state), x = random(state), y = random(state), z = random(state);
    const auto header = tables.meta->read(2u);
    UInt lower = 0u, upper = extract<1>(header);
    // Global emitter CDF intervals are ordered and contiguous after packing.
    while_([&] { return lower < upper; }, [&] {
        const auto middle = lower + (upper - lower) / 2u;
        const TableEmitter emitter(tables, middle);
        if_else(choice >= extract<1>(emitter.properties()), [&] { lower = middle + 1u; }, [&] { upper = middle; });
    });
    if_(lower < extract<1>(header), [&] {
        const TableEmitter emitter(tables, lower);
        const auto properties = emitter.properties();
        if_((choice >= extract<0>(properties)) & (choice < extract<1>(properties)), [&] {
            auto node = emitter.node(UInt{0u});
            Float3 lo = runes::float3{}, hi = runes::float3{1, 1, 1};
            while_([&] { return bitcast<unsigned>(extract<3>(node)) != 0u; }, [&] {
                const auto first = bitcast<unsigned>(extract<3>(node));
                UInt child = 0u;
                while_([&] { return (child < 7u) & (choice >= extract<1>(emitter.node(first + child))); }, [&] { child += 1u; });
                emitter_child_bounds(child, lo, hi);
                node = emitter.node(first + child);
            });
            const auto point = lo + (hi - lo) * make_float3(x, y, z);
            const auto delta = emitter.to_world(point) - reference;
            const auto magnitude = emission_max_abs(delta);
            if_(!finite3(delta), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
            if_(magnitude > 0.f, [&] {
                result.wi = normalized(scale(delta, 1.f / magnitude));
                result.valid = true;
            });
        });
    });
    if_(result.valid, [&] {
        result.pdf = runtime_emission_direction_pdf(tables, emitter_aggregate, reference, result.wi, invalid);
        result.valid = (result.pdf.value > 0.f) & (invalid == 0u);
    });
    return result;
}
} // namespace sowilo::gpu::volume
