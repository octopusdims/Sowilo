#include "geometry/mesh.hpp"
#include "scene/io/scene_parser.hpp"
#include "assets/obj_loader.hpp"
#include "assets/ply_loader.hpp"
#include "geometry/bounds.hpp"
#include "surface/material_graph.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>

namespace sowilo::scene_io {
Mesh load_curves(const std::filesystem::path &path);

void SceneParser::parse_geometry() {
    const auto &geometries = list(document, "geometry", root);
    const auto geometry_where = root + "/geometry";
    scene.meshes.resize(geometries.size());
    mesh_names.reserve(geometries.size());
    unsigned file_meshes = 0;
    for (std::size_t i = 0; i < geometries.size(); ++i) {
        insert(mesh_names, word(geometries[i], "id", geometry_where), i, geometry_where);
        const auto type = word(geometries[i], "type", geometry_where);
        file_meshes += type == "obj" || type == "ply" || type == "bspline_curves";
    }
    const auto load_geometry = [&](std::size_t i) {
        const auto &geometry = geometries[i];
        const auto &where = geometry_where;
        const auto type = word(geometry, "type", where);
        Mesh mesh;
        if (type == "obj" || type == "ply") {
            if (type == "obj")
                fields(geometry, {"id", "type", "filename", "normal", "uv"}, where);
            else
                fields(geometry, {"id", "type", "filename", "normal", "degenerate", "uv"}, where);
            const auto normal = geometry.contains("normal") ? word(geometry, "normal", where) : "source";
            if (normal != "source" && normal != "source_weighted")
                fail(where, "mesh normal must be source or source_weighted");
            const auto filename = asset_path(source, required(geometry, "filename", where), where + "/filename");
            if (type == "obj")
                mesh = load_obj(filename, normal == "source_weighted");
            else {
                const auto degenerate =
                    geometry.contains("degenerate") ? word(geometry, "degenerate", where) : "reject";
                if (degenerate != "reject" && degenerate != "discard")
                    fail(where, "PLY degenerate must be reject or discard");
                StartupTimer ply{metrics, "ply_load"};
                mesh = load_ply(filename, {.preserve_normal_magnitude = normal == "source_weighted",
                                           .discard_degenerate = degenerate == "discard"});
            }
            const auto uv = geometry.contains("uv") ? word(geometry, "uv", where) : "zero";
            if (uv != "zero" && uv != "triangle") fail(where, "missing UV mode must be zero or triangle");
            mesh.triangle_uvs = uv == "triangle";
        } else if (type == "bspline_curves") {
            fields(geometry, {"id", "type", "filename"}, where);
            mesh = load_curves(asset_path(source, required(geometry, "filename", where), where + "/filename"));
        } else if (type == "quad") {
            fields(geometry, {"id", "type", "p0", "p1", "p2", "p3"}, where);
            const auto p0 = vec3(required(geometry, "p0", where), where + "/p0");
            const auto p1 = vec3(required(geometry, "p1", where), where + "/p1");
            const auto p2 = vec3(required(geometry, "p2", where), where + "/p2");
            const auto p3 = vec3(required(geometry, "p3", where), where + "/p3");
            mesh = guarded<SceneError>([&] { return make_quad_mesh(p0, p1, p2, p3); }, where);
        } else if (type == "box") {
            fields(geometry, {"id", "type", "min", "max"}, where);
            const auto minimum = vec3(required(geometry, "min", where), where + "/min");
            const auto maximum = vec3(required(geometry, "max", where), where + "/max");
            mesh = guarded<SceneError>([&] { return make_box_mesh(minimum, maximum); }, where);
        } else
            fail(where, "unsupported geometry type '" + type + "'");
        mesh.name = word(geometry, "id", where);
        scene.meshes[i] = std::move(mesh);
    };
    if (file_meshes < 2) {
        for (std::size_t i = 0; i < geometries.size(); ++i) load_geometry(i);
    } else {
        // Fixed result slots preserve geometry IDs and error order. Each PLY
        // task uses at most a 1 MiB read buffer; mesh storage is final output.
        const auto count = std::min({4u, std::max(1u, std::thread::hardware_concurrency()), file_meshes});
        std::atomic_size_t next{};
        std::vector<std::exception_ptr> errors(geometries.size());
        const auto work = [&] {
            for (auto i = next.fetch_add(1); i < geometries.size(); i = next.fetch_add(1)) {
                try {
                    load_geometry(i);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            }
        };
        {
            std::vector<std::jthread> workers;
            for (unsigned i = 1; i < count; ++i) workers.emplace_back(work);
            work();
        }
        for (const auto &error : errors)
            if (error) std::rethrow_exception(error);
    }
}

std::optional<MediumInterface> SceneParser::parse_medium_interface(
    const Json &record, std::uint32_t material_index, const MaterialGraph &graph, const std::string &where) {
    const auto &material = scene.materials[material_index];
    if (!record.contains("interior") && !record.contains("exterior")) {
        if (material.kind == MaterialKind::Interface) fail(where, "interface surface requires interior/exterior media");
        return {};
    }
    MediumInterface boundary{medium_reference(required(record, "interior", where), where + "/interior"),
                             medium_reference(required(record, "exterior", where), where + "/exterior")};
    guarded([&] { validate_dispersive_boundary(material); }, where);
    if (material.kind == MaterialKind::ThinDielectric ||
        (material.kind == MaterialKind::Principled && material.principled.thin))
        fail(where, "thin surface cannot define medium boundaries");
    if (record.contains("alpha_texture") || material.alpha_texture)
        fail(where, "medium boundary cannot have cutout coverage");
    auto ior = [&](std::uint32_t id) { return id == ~0u ? 1.f : scene.media[id].ior; };
    if (is_layered_or_mix(material.kind))
        guarded([&] { validate_layered_boundary(graph, material_index, ior(boundary.interior) / ior(boundary.exterior)); }, where);
    if (material.kind == MaterialKind::Interface && ior(boundary.interior) != ior(boundary.exterior))
        fail(where, "interface surface requires matching medium IORs");
    return boundary;
}

void SceneParser::parse_instances(const MaterialGraph &material_graph) {
    StartupTimer instances{metrics, "instance_conversion"};
    const auto &instance_records = list(document, "instances", root);
    const auto where = root + "/instances";
    scene.instances.reserve(instance_records.size());
    instance_names.reserve(instance_records.size());
    for (const auto &instance : instance_records) {
        fields(instance,
               {"id", "geometry", "surface", "area_emitter", "alpha_texture", "matrix", "translate", "scale",
                "rotate_x", "rotate_y", "rotate_z", "orientation", "reverse_orientation", "interior", "exterior",
                "velocity", "light_links", "camera_visible", "mnee_caster"},
               where);
        Instance value;
        value.name = word(instance, "id", where);
        if (instance.contains("velocity"))
            value.velocity = vec3(instance.at("velocity"), where + "/velocity") * scene.source_meters_per_unit;
        const auto orientation = instance.contains("orientation") ? word(instance, "orientation", where) : "winding";
        if (orientation != "winding" && orientation != "source") fail(where, "orientation must be winding or source");
        value.source_orientation = orientation == "source";
        value.reverse_orientation = flag(instance, "reverse_orientation", false, where);
        value.mesh_index = reference(mesh_names, word(instance, "geometry", where), where + "/geometry");
        value.material_index = reference(material_names, word(instance, "surface", where), where + "/surface");
        value.light_link_mask = receiver_light_links(instance, where);
        value.mnee_caster = flag(instance, "mnee_caster", false, where);
        value.camera_visible = flag(instance, "camera_visible", true, where);
        if (instance.contains("area_emitter"))
            value.emitter_index =
                reference(emitter_names, word(instance, "area_emitter", where), where + "/area_emitter");
        if (instance.contains("alpha_texture")) value.alpha_texture = float_texture(instance, "alpha_texture", where);
        const auto &material = scene.materials[value.material_index];
        value.medium_interface = parse_medium_interface(instance, value.material_index, material_graph, where);
        if (!value.camera_visible && value.medium_interface) fail(where, "camera-invisible medium boundaries are unsupported");
        if (value.medium_interface) {
            if (!is_zero(value.velocity)) fail(where, "moving medium boundaries are unsupported");
        }
        if (material.kind == MaterialKind::Interface) {
            if (!value.medium_interface) fail(where, "interface surface requires interior/exterior media");
            if (value.emitter_index) fail(where, "interface surface cannot be an area emitter");
        }
        const auto matrices = unit_scaled_transform(instance, scene.source_meters_per_unit, where);
        value.object_to_world = matrices.forward;
        value.world_to_object = matrices.inverse;
        if (!finite(value.velocity)) fail(where, "instance velocity must be finite");
        if (!is_zero(value.velocity)) {
            const auto bounds = mesh_bounds(scene.meshes[value.mesh_index]).transformed(value.object_to_world);
            for (float time : {scene.camera.shutter_open, scene.camera.shutter_close})
                if (!finite(bounds.lower + value.velocity * time) || !finite(bounds.upper + value.velocity * time))
                    fail(where, "instance motion endpoints must be finite");
        }
        insert(instance_names, value.name, scene.instances.size(), where);
        scene.instances.push_back(value);
    }
    parse_point_instance_batches(material_graph);
    for (const auto &v : scene.instances)
        if (v.mnee_caster && !smooth_manifold_caster(v, scene.meshes[v.mesh_index], scene.materials[v.material_index]))
            fail(
                root + "/instances",
                "mnee_caster '" + v.name +
                    "' requires a static smooth dielectric or conductor triangle mesh without normal, bump or coverage maps");
    instances.finish();
    if (metrics) {
        metrics->count("scene_instances", scene.instances.size());
        metrics->count("scene_meshes", scene.meshes.size());
    }
    if (scene.instances.empty() && scene.volumes.empty())
        fail(root + "/instances", "scene must contain an instance or volume");
}

} // namespace sowilo::scene_io
