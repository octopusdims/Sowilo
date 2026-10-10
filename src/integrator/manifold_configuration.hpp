#pragma once

#include "integrator/manifold_chain.hpp"
#include "integrator/manifold_seeds.hpp"

namespace sowilo::gpu::sms {

// Rejection removes modulo bias. This is a separate configuration stream, so
// variable draw counts cannot move any root, allocation or BSDF dimensions.
inline UInt uniform_index(Var<std::uint32_t> &rng, U count) {
    const auto threshold = (UInt{0u} - count) % count;
    Var<std::uint32_t> word = sampling::pcg_step(rng);
    while_([&] { return word.load() < threshold; }, [&] { word.store(sampling::pcg_step(rng)); });
    return word.load() % count;
}

inline manifold::Configuration sample_configuration(const GpuScene &scene, const GpuMaterials &materials,
                                                    const ManifoldSeeds &seeds, U budget, U seed) {
    manifold::Configuration result;
    if (!seeds.caster_count) return result;
    Var<std::uint32_t> limit = budget, rng = seed;
    if_(limit.load() > manifold::max_chain_vertices, [&] { limit.store(manifold::max_chain_vertices); });
    if_(limit.load() > 0u, [&] {
        result.count.store(uniform_index(rng, limit.load()) + 1u);
        result.probability.store(1.f / cast<float>(limit.load()));
        for_(result.count.load(), [&](UInt i) {
            const auto caster = uniform_index(rng, UInt{seeds.caster_count});
            if_(i == 0u, [&] { result.first_caster.store(caster); });
            const auto instance = seeds.casters->read(caster);
            result.instances.write(i, instance);
            result.probability.store(result.probability.load() / float(seeds.caster_count));
            Var<std::uint32_t> event = static_cast<unsigned>(manifold::Event::Reflection);
            const auto material = materials.kinds->read(scene.instance_materials->read(instance));
            if_(material == material_tag(MaterialKind::Dielectric), [&] {
                event.store(sampling::pcg_step(rng) & 1u);
                result.probability.store(result.probability.load() * .5f);
            });
            result.events.store(result.events.load() | (event.load() << i));
        });
    });
    return result;
}

} // namespace sowilo::gpu::sms
