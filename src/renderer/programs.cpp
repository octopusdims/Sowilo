#include "renderer/programs.hpp"
#include "integrator/path_resources.hpp"
#include "scene/render_settings.hpp"

namespace sowilo {
void RenderBindings::sampler(const PreparedSampler &s) {
    specialize(s.kind(), s.seed());
    resources(s.directions());
}

void RenderBindings::light_sampler(const PreparedLightSampler &s) {
    specialize(s.count, s.distribution.index());
    std::visit([&]<class T>(const T &d) {
        if constexpr (std::is_same_v<T, PowerLightDistribution>) {
            specialize(d.root);
            resources(d.links, d.left_probability, d.pmf);
        } else if constexpr (std::is_same_v<T, BvhLightDistribution>) {
            specialize(d.root, d.environment, d.coordinate_scale);
            resources(d.lower_power, d.upper, d.links, d.leaves);
        }
    }, s.distribution);
}

void RenderBindings::path(const PathResources &p, const RenderSettings &s) {
    specialize(s.depth, s.aovs, s.transmittance, s.volume_statistics, s.color_mode, s.volume_multiple_scattering);
    specialize(s.mnee);
    if (s.mnee) specialize(s.mnee_trial_batch, s.mnee_statistics);
    const auto &c = p.camera_settings;
    specialize(p.thin_lens, c.kind, c.clipping_range.has_value(), c.shutter_open < c.shutter_close,
               !is_zero(c.velocity), p.camera_medium);
    resources(p.camera, p.boundaries, p.spectral.observer, p.spectral.rgb_scale, p.spectral.rgb_coefficients);
    const auto &f = p.filter.settings;
    specialize(f.kind, f.radius, f.alpha, f.b, f.c, p.filter.integral);
    resources(p.filter.cdf);
    specialize(p.film.scale, p.film.max_component, p.film.white_balance.has_value());
    if (p.film.white_balance)
        for (float component : *p.film.white_balance) specialize(component);
    sampler(p.sampler);
    light_sampler(p.light_sampler);

    const auto &m = p.materials;
    specialize(m.features, m.mix_depth, m.layer_stack_depth, m.bsdf_candidates.unrestricted(), m.bsdf_candidates.tags().size());
    for (auto tag : m.bsdf_candidates.tags()) specialize(tag);
    resources(m.coefficients, m.bindings, m.mappings, m.transmission, m.alpha_programs, m.stack_nodes,
              m.stack_interfaces, m.stack_media, m.axes, m.mixes, m.spectra, m.principled, m.spectral_knots);
    const auto &i = m.textures.images;
    specialize(i.bank_size, i.packed.size(), i.anisotropic);
    resources(m.textures.checkers, m.textures.instructions, i.info, i.levels, i.transforms, i.pixels, i.srgb);
    for (const auto &bank : i.packed) resources(bank);

    const auto &l = p.lights;
    const auto &a = l.area;
    specialize(l.count, l.environment_id, l.analytic_count, a.count);
    resources(l.references, l.triangle_lights, l.analytic_position, l.analytic_direction, l.analytic_intensity,
              l.analytic_spectra.ranges, l.analytic_spectra.knots, l.light_links, a.instance_offsets,
              a.emission, a.spectra.ranges, a.spectra.knots, a.light_links, a.triangles, a.inverse_area);
    for (auto *e : {&l.environment, &l.camera_environment}) {
        specialize(e->enabled, e->width, e->height, e->alias_count, e->proposal_width, e->proposal_height,
                   e->proposal_stride, e->projection);
        for (float component : e->rotation) specialize(component);
        resources(e->radiance_pdf, e->proposal_pdf, e->alias_probability, e->alias);
    }

    specialize(bool(p.volumes.runtime));
    if (const auto &v = p.volumes.runtime) {
        const auto &t = v->tables;
        const auto &cap = t.recording;
        specialize(v->region_count, v->emitter_count, v->scattering, v->emissive, cap.max_field_nodes,
                   cap.region_count, cap.may_overflow_region_cache, cap.spectral_spatial, cap.spectral_thermal);
        const auto &fields = t.programs.fields;
        resources(fields.words, fields.assets, fields.fields, fields.instructions, fields.ramps,
                  t.programs.materials, t.programs.cells, t.programs.blackbody, t.regions, t.emitters, t.emitter_nodes,
                  t.spectral_coefficients, t.spectral_curves, t.spectral_diameters, v->aggregate.meta,
                  v->aggregate.bounds, v->emitter_aggregate.meta, v->emitter_aggregate.bounds);
    }
}
} // namespace sowilo
