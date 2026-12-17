#include "scene/scene.hpp"
#include "scene/upload_geometry.hpp"
#include "core/runes.hpp"
#include "surface/material_graph.hpp"
#include <runes/algorithms/host.hpp>
#include "geometry/bounds.hpp"

#include <chrono>
#include <bit>
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace sowilo {
namespace {
template <typename T>
void upload_range(const runes::Device &device, runes::Buffer<T> &result, std::span<const std::type_identity_t<T>> values,
                  std::size_t target_offset, const std::string &name, StartupMetrics *metrics) {
    constexpr std::size_t chunk = (32 * 1024 * 1024) / sizeof(T);
    for (std::size_t offset = 0; offset < values.size(); offset += chunk) {
        const auto data = values.subspan(offset, std::min(chunk, values.size() - offset));
        runes::CommandEncoder commands;
        StartupTimer record{metrics, "geometry_upload_record"};
        check_runes(commands.upload(result, data, target_offset + offset), "record " + name);
        record.finish();
        StartupTimer submit{metrics, "geometry_upload_submit"};
        auto submission = check_runes(device.submit(std::move(commands)), "submit " + name);
        submit.finish();
        StartupTimer wait{metrics, "geometry_upload_wait"};
        auto completed = submission.wait();
        wait.finish();
        check_runes(std::move(completed), "complete " + name);
        if (metrics) {
            metrics->count("geometry_upload_bytes", data.size_bytes());
            metrics->count("geometry_upload_submissions");
            const auto profile = check_runes(submission.profile(), "profile " + name);
            if (profile.gpu_ms) metrics->gpu("geometry_upload", *profile.gpu_ms);
        }
    }
}
template <typename T>
runes::Buffer<T> upload(const runes::Device &device, const std::vector<T> &values, const std::string &name,
                        StartupMetrics *metrics, runes::BufferUsage usage = runes::BufferUsage::ordinary) {
    StartupTimer allocate{metrics, "geometry_buffer_allocate"};
    auto result = device.create_buffer<T>(values.size(), usage);
    allocate.finish();
    upload_range(device, result, values, 0, name, metrics);
    return result;
}
template <typename T>
runes::Buffer<T> upload_and_release(const runes::Device &device, std::vector<T> &values, const std::string &name,
                                    StartupMetrics *metrics) {
    auto result = upload(device, values, name, metrics);
    std::vector<T>().swap(values);
    return result;
}
struct MeshHash {
    std::size_t operator()(const Mesh *mesh) const {
        std::size_t hash = mesh->vertices.size();
        auto combine = [&](auto value) {
            hash ^= std::hash<decltype(value)>{}(value) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
        };
        for (const auto &vertex : mesh->vertices) {
            combine(vertex.position[0]);
            combine(vertex.position[1]);
            combine(vertex.position[2]);
        }
        for (const auto &triangle : mesh->triangles)
            for (auto index : triangle) combine(index);
        return hash;
    }
};
struct MeshEqual {
    bool operator()(const Mesh *a, const Mesh *b) const {
        return a->triangles == b->triangles &&
               std::equal(a->vertices.begin(), a->vertices.end(), b->vertices.begin(), b->vertices.end(),
                          [](const Vertex &a, const Vertex &b) { return a.position == b.position; });
    }
};
void valid(bool condition, const std::string &message) {
    if (!condition) throw std::invalid_argument("geometry upload: " + message);
}
Vec3 abs_product(const Mat4 &m, Vec3 p) {
    return {std::abs(m(0, 0)) * p[0] + std::abs(m(0, 1)) * p[1] + std::abs(m(0, 2)) * p[2],
            std::abs(m(1, 0)) * p[0] + std::abs(m(1, 1)) * p[1] + std::abs(m(1, 2)) * p[2],
            std::abs(m(2, 0)) * p[0] + std::abs(m(2, 1)) * p[1] + std::abs(m(2, 2)) * p[2]};
}
double frobenius(const Mat4 &m) {
    double sum = 0;
    for (unsigned r = 0; r < affine_rows; ++r)
        for (unsigned c = 0; c < affine_rows; ++c) sum += double(m(r, c)) * m(r, c);
    return std::sqrt(sum);
}
struct MeshRange {
    Vec3 position_bound{};
    double min_area{INFINITY}, max_edge{}, max_normal{};
};
// Bound instance arithmetic using mesh statistics instead of revisiting every
// triangle of every instance. Edges are transformed as vectors on the device so
// translations cannot collapse small triangles through vertex subtraction.
MeshRange validate_mesh(const Mesh &mesh) {
    const auto label = "mesh '" + mesh.name + "'";
    const auto check = [&](bool condition, const char *reason) {
        if (!condition) throw std::invalid_argument("geometry upload: " + label + reason);
    };
    if (!mesh.curve_spans.empty()) {
        check(mesh.vertices.empty() && mesh.triangles.empty(), " mixes triangles and curves in one geometry");
        check(mesh.curve_normals.empty() || mesh.curve_normals.size() == mesh.curve_controls.size(),
              " has a mismatched curve normal count");
        check(mesh.source_face_ids.empty(), " cannot attach triangle face IDs to curves");
        for (auto first : mesh.curve_spans)
            check(std::uint64_t(first) + 4 <= mesh.curve_controls.size(), " has an invalid curve span");
        for (const auto &control : mesh.curve_controls)
            check(finite(Vec3{control[0], control[1], control[2]}) && std::isfinite(control[3]) && control[3] >= 0.f,
                  " has an invalid curve control or radius");
        for (const auto &normal : mesh.curve_normals)
            check(finite(normal) && !is_zero(normal), " has an invalid curve normal");
        MeshRange range;
        const auto bounds = mesh_bounds(mesh);
        range.position_bound = max(abs(bounds.lower), abs(bounds.upper));
        check(finite(range.position_bound), " has invalid curve bounds");
        return range;
    }
    check(mesh.curve_controls.empty() && mesh.curve_normals.empty(), " has curve data without spans");
    check(!mesh.vertices.empty() && !mesh.triangles.empty(), " is empty");
    check(mesh.source_face_ids.empty() || mesh.source_face_ids.size() == mesh.triangles.size(),
          " needs one source face ID per triangle");
    MeshRange range;
    for (const auto &v : mesh.vertices) {
        check(finite(v.position), " contains a non-finite position");
        range.position_bound = max(range.position_bound, abs(v.position));
        if (v.has_normal) {
            const double length = std::hypot(double(v.normal[0]), double(v.normal[1]), double(v.normal[2]));
            check(finite(v.normal) && (mesh.preserve_normal_magnitude || length > 0), " contains an invalid normal");
            range.max_normal = std::max(range.max_normal, length);
        }
        check(!v.has_uv || finite(v.uv), " contains a non-finite UV");
    }
    for (const auto &t : mesh.triangles) {
        for (const auto i : t) check(i < mesh.vertices.size(), " triangle index is out of range");
        const auto a = mesh.vertices[t[0]].position, b = mesh.vertices[t[1]].position, c = mesh.vertices[t[2]].position;
        const auto u = b - a, v = c - a;
        check(finite(u) && finite(v), " exceeds finite edge range");
        const double area =
            std::hypot(double(u[1]) * v[2] - double(u[2]) * v[1], double(u[2]) * v[0] - double(u[0]) * v[2],
                       double(u[0]) * v[1] - double(u[1]) * v[0]);
        check(area > 0, " contains a degenerate triangle");
        range.min_area = std::min(range.min_area, area);
        range.max_edge = std::max({range.max_edge, std::hypot(double(u[0]), double(u[1]), double(u[2])),
                                   std::hypot(double(v[0]), double(v[1]), double(v[2]))});
    }
    return range;
}
void append_rows(std::vector<runes::float4> &rows, const Mat4 &m) {
    for (const auto &r : pack_affine_rows(m)) rows.push_back(r);
}
float packed_vertex_attributes(const Vertex &vertex) {
    unsigned mask = 0;
    if (vertex.has_normal) mask |= authored_normal_bit;
    if (vertex.has_uv) mask |= authored_uv_bit;
    return float(mask);
}

std::optional<runes::raytracing::TriangleMesh> build_host_triangles(
    const runes::raytracing::Device &device, const Mesh &mesh, const std::vector<runes::float3> &positions) {
    auto result = device.create_host_mesh(positions, mesh.triangles);
    if (!result && result.error().code == runes::ErrorCode::unsupported) return std::nullopt;
    return check_runes(std::move(result), "build host mesh '" + mesh.name + "'");
}
} // namespace

GeometryResources upload_geometry(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics) {
    if (scene.instances.empty() && !scene.volumes.empty()) return {};
    StartupTimer validation{metrics, "geometry_validation"};
    valid(!scene.meshes.empty() && !scene.instances.empty(), "meshes and instances must be nonempty");
    valid(scene.instances.size() <= std::numeric_limits<std::uint32_t>::max() / affine_rows, "too many instances");
    std::uint64_t vertex_count = 0, triangle_count = 0;
    std::vector<MeshRange> ranges;
    std::vector<std::uint32_t> mesh_offsets, mesh_curve_offsets;
    std::uint64_t curve_controls = 0, curve_spans = 0;
    for (const auto &mesh : scene.meshes) {
        mesh_offsets.push_back(static_cast<std::uint32_t>(triangle_count));
        mesh_curve_offsets.push_back(static_cast<std::uint32_t>(curve_spans));
        vertex_count += mesh.vertices.size();
        triangle_count += mesh.triangles.size();
        curve_controls += mesh.curve_controls.size();
        curve_spans += mesh.curve_spans.size();
        valid(vertex_count <= std::numeric_limits<std::uint32_t>::max() &&
                  triangle_count <= std::numeric_limits<std::uint32_t>::max() &&
                  curve_controls <= std::numeric_limits<std::uint32_t>::max() &&
                  curve_spans <= std::numeric_limits<std::uint32_t>::max(),
              "unique geometry exceeds uint32 addressing");
        ranges.push_back(validate_mesh(mesh));
    }
    validation.finish();
    StartupTimer instance_prepare{metrics, "geometry_instance_prepare"};
    bool has_camera_invisible = false;
    std::vector<std::uint32_t> offsets, materials, flags, curve_offsets;
    offsets.reserve(scene.instances.size());
    materials.reserve(scene.instances.size());
    flags.reserve(scene.instances.size());
    if (curve_spans) curve_offsets.reserve(scene.instances.size());
    std::vector<runes::float4> transforms, inverses;
    transforms.reserve(scene.instances.size() * affine_rows);
    inverses.reserve(scene.instances.size() * affine_rows);
    std::vector<runes::float3> traversal;
    traversal.reserve(scene.instances.size());
    std::vector<runes::uint4> media;
    std::optional<MaterialGraph> material_graph;
    const bool has_medium_interfaces = std::ranges::any_of(
        scene.instances, [](const Instance &instance) { return instance.medium_interface.has_value(); });
    if (has_medium_interfaces) media.reserve(scene.instances.size());
    for (const auto &instance : scene.instances) {
        valid(instance.mesh_index < scene.meshes.size(), "instance mesh index is out of range");
        valid(instance.material_index < scene.materials.size(), "instance material index is out of range");
        valid(!instance.emitter_index || *instance.emitter_index < scene.emitters.size(),
              "instance emitter index is out of range");
        const auto &material = scene.materials[instance.material_index];
        const auto &mesh = scene.meshes[instance.mesh_index];
        const bool is_curve = !mesh.curve_spans.empty();
        if (is_curve) {
            valid(!instance.medium_interface && !instance.emitter_index,
                  "native curves cannot emit area light or form medium boundaries");
        }
        const bool invisible = material.kind == MaterialKind::Interface;
        auto medium_ior = [&](std::uint32_t id) {
            if (id == ~0u) return 1.f;
            valid(id < scene.media.size(), "boundary medium index is out of range");
            const auto ior = scene.media[id].ior;
            valid(std::isfinite(ior) && ior > 0.f, "medium IOR must be finite and positive");
            return ior;
        };
        runes::uint4 boundary{};
        if (instance.medium_interface) {
            valid(material.kind != MaterialKind::ThinDielectric, "thin dielectric cannot define medium boundaries");
            valid(material.kind != MaterialKind::Principled || !material.principled.thin,
                  "thin principled surface cannot define medium boundaries");
            const auto &b = *instance.medium_interface;
            const auto eta = medium_ior(b.interior) / medium_ior(b.exterior);
            valid(std::isfinite(eta) && eta > 0.f && std::isfinite(1.f / eta), "medium IOR ratio exceeds FP32 range");
            if (is_layered_or_mix(material.kind)) {
                if (!material_graph) material_graph = inspect_material_graph(scene.materials);
                validate_layered_boundary(*material_graph, instance.material_index, eta);
            }
            valid(!invisible || eta == 1.f, "interface surface requires matching medium IORs");
            valid(!instance.alpha_texture && !material.alpha_texture, "medium boundary cannot have cutout coverage");
            boundary = {b.interior + 1u, b.exterior + 1u, std::bit_cast<std::uint32_t>(eta), 1u};
        }
        valid(!invisible || instance.medium_interface.has_value(),
              "interface surface requires interior/exterior media");
        valid(!invisible || !instance.emitter_index, "interface surface cannot be an area emitter");
        if (invisible) boundary[3] |= 2u;
        if (has_medium_interfaces) media.push_back(boundary);
        const auto &m = instance.object_to_world;
        const auto inverse = inverse_affine(m);
        const auto &range = ranges[instance.mesh_index];
        const auto check = [&](bool condition, const char *reason) {
            if (!condition) valid(false, "instance '" + instance.name + "'" + reason);
        };
        const auto magnitude = frobenius(m), inverse_magnitude = frobenius(inverse);
        const double area_limit = std::sqrt(double(std::numeric_limits<float>::max()) / 4);
        check(range.min_area / (inverse_magnitude * inverse_magnitude) >
                      std::sqrt(double(std::numeric_limits<float>::min())) &&
                  std::pow(range.max_edge * magnitude, 2) < area_limit,
              " exceeds representable world area range");
        check(range.max_normal * inverse_magnitude < std::sqrt(double(std::numeric_limits<float>::max())),
              " exceeds finite normal range");
        const auto world_bound = abs_product(m, range.position_bound) + abs(Vec3{m(0, 3), m(1, 3), m(2, 3)});
        check(finite(world_bound * 8.f), " exceeds finite world position range");
        const auto traversal_error = abs_product(m, abs_product(inverse, {1, 1, 1})) * gamma(4);
        const auto inverse_translation = abs(Vec3{inverse(0, 3), inverse(1, 3), inverse(2, 3)});
        check(finite(traversal_error * world_bound) && finite(abs_product(m, inverse_translation)),
              " exceeds finite ray error bounds");
        offsets.push_back(mesh_offsets[instance.mesh_index]);
        if (curve_spans) curve_offsets.push_back(mesh_curve_offsets[instance.mesh_index]);
        materials.push_back(instance.material_index);
        const double determinant = linear_determinant(m);
        flags.push_back(
            (mesh.preserve_normal_magnitude ? WeightedNormals : 0u) | (mesh.triangle_uvs ? TriangleUVs : 0u) |
            (instance.source_orientation ? SourceOrientation : 0u) |
            (instance.reverse_orientation ? ReverseOrientation : 0u) | (determinant < 0 ? SwapsHandedness : 0u) |
            (is_curve ? NativeCurves : 0u) | (!instance.camera_visible ? CameraInvisible : 0u));
        has_camera_invisible |= !instance.camera_visible;
        valid(instance.camera_visible || !instance.medium_interface, "camera-invisible medium boundaries are unsupported");
        append_rows(transforms, m);
        append_rows(inverses, inverse);
        traversal.push_back(traversal_error);
    }
    instance_prepare.finish();
    GeometryResources result;
    for (std::uint32_t i = 0; i < scene.instances.size(); ++i) {
        const auto &instance = scene.instances[i];
        if (!instance.mnee_caster) continue;
        const auto &material = scene.materials.at(instance.material_index);
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        valid(smooth_manifold_caster(instance, mesh, material),
              "mnee_caster '" + instance.name +
                  "' requires static smooth dielectric or conductor triangles without bump or coverage maps");
        result.has_mapped_casters |= material.normal_texture.has_value();
        flags[i] |= ManifoldCaster;
        result.manifold_casters.push_back({i, static_cast<std::uint32_t>(mesh.triangles.size())});
    }
    result.has_camera_invisible = has_camera_invisible;
    if (!std::isfinite(scene.camera.shutter_open) || !std::isfinite(scene.camera.shutter_close) ||
        scene.camera.shutter_close < scene.camera.shutter_open)
        throw std::invalid_argument("motion shutter must be finite and ordered");
    const bool has_motion = std::ranges::any_of(
        scene.instances, [](const Instance &instance) { return !is_zero(instance.velocity); });
    std::vector<runes::float3> velocities;
    if (has_motion) velocities.reserve(scene.instances.size());
    for (const auto &instance : scene.instances) {
        if (!finite(instance.velocity)) throw std::invalid_argument("instance velocity must be finite");
        if (instance.medium_interface && (!is_zero(instance.velocity)))
            throw std::invalid_argument("moving medium boundaries are unsupported");
        if (!is_zero(instance.velocity)) {
            const auto bounds = mesh_bounds(scene.meshes.at(instance.mesh_index)).transformed(instance.object_to_world);
            for (float time : {scene.camera.shutter_open, scene.camera.shutter_close})
                if (!finite(bounds.lower + instance.velocity * time) ||
                    !finite(bounds.upper + instance.velocity * time))
                    throw std::invalid_argument("instance motion endpoints must be finite");
        }
        if (has_motion) velocities.push_back({instance.velocity[0], instance.velocity[1], instance.velocity[2]});
    }
    if (has_motion) result.velocities = upload_and_release(device, velocities, "instance velocities", metrics);
    else std::vector<runes::float3>().swap(velocities);
    result.has_medium_interfaces = has_medium_interfaces;
    if (has_medium_interfaces)
        result.instance_media = upload_and_release(device, media, "instance medium interfaces", metrics);
    else std::vector<runes::uint4>().swap(media);
    result.triangle_count = static_cast<std::uint32_t>(triangle_count);
    result.instance_offsets = upload_and_release(device, offsets, "instance triangle offsets", metrics);
    result.instance_materials = upload_and_release(device, materials, "instance materials", metrics);
    result.instance_flags = upload_and_release(device, flags, "instance flags", metrics);
    if (std::ranges::any_of(scene.instances, [](const Instance &v) { return v.light_link_mask != 0u; })) {
        std::vector<std::uint32_t> links;
        links.reserve(scene.instances.size());
        for (const auto &instance : scene.instances) links.push_back(instance.light_link_mask);
        result.instance_light_links = upload_and_release(device, links, "instance light links", metrics);
    }
    result.transforms = upload_and_release(device, transforms, "instance transforms", metrics);
    result.inverses = upload_and_release(device, inverses, "instance inverses", metrics);
    result.traversal_error = upload_and_release(device, traversal, "instance traversal errors", metrics);
    if (vertex_count) {
        const auto capacity = std::min<std::uint64_t>(vertex_count, 1 << 18);
        const bool authored_uvs = std::ranges::any_of(scene.meshes, [](const Mesh &mesh) {
            return std::ranges::any_of(mesh.vertices, [](const Vertex &vertex) { return vertex.has_uv; });
        });
        result.positions = device.create_buffer<runes::float3>(vertex_count);
        result.normals = device.create_buffer<runes::float4>(vertex_count);
        if (authored_uvs) result.uvs = device.create_buffer<runes::float2>(vertex_count);
        std::vector<runes::float3> positions(capacity);
        std::vector<runes::float4> normals(capacity);
        std::vector<runes::float2> uvs(capacity);
        std::size_t offset = 0;
        std::size_t filled = 0;
        const auto flush = [&] {
            upload_range(device, result.positions, std::span{positions}.first(filled), offset, "positions", metrics);
            upload_range(device, result.normals, std::span{normals}.first(filled), offset, "normals", metrics);
            if (authored_uvs)
                upload_range(device, result.uvs, std::span{uvs}.first(filled), offset, "UVs", metrics);
            offset += filled;
            filled = 0;
        };
        for (const auto &mesh : scene.meshes) {
            auto vertices = std::span<const Vertex>{mesh.vertices};
            while (!vertices.empty()) {
                const auto n = std::min(vertices.size(), positions.size() - filled);
                StartupTimer pack{metrics, "geometry_attribute_pack"};
                runes::algorithms::host_map(
                    std::tuple{vertices.first(n)},
                    std::tuple{std::span{positions}.subspan(filled, n), std::span{normals}.subspan(filled, n),
                               std::span{uvs}.subspan(filled, n)},
                    [](const Vertex &v) {
                        const auto normal = v.has_normal ? v.normal : Vec3{};
                        return std::tuple{v.position,
                                          runes::float4{normal[0], normal[1], normal[2], packed_vertex_attributes(v)},
                                          v.has_uv ? v.uv : Vec2{}};
                    });
                pack.finish();
                filled += n;
                vertices = vertices.subspan(n);
                if (filled == positions.size()) flush();
            }
        }
        if (filled) flush();
    }
    if (triangle_count) {
        constexpr std::size_t capacity = 1 << 18;
        std::vector<runes::uint3> triangles;
        triangles.reserve(std::min<std::uint64_t>(capacity, triangle_count));
        result.triangles = device.create_buffer<runes::uint3>(triangle_count);
        std::vector<std::uint32_t> face_ids;
        const bool has_face_ids =
            std::ranges::any_of(scene.meshes, [](const Mesh &mesh) { return !mesh.source_face_ids.empty(); });
        if (has_face_ids) {
            face_ids.reserve(triangles.capacity());
            result.source_face_ids = device.create_buffer<std::uint32_t>(triangle_count);
        }
        std::uint32_t offset = 0;
        std::size_t uploaded = 0;
        const auto flush = [&] {
            upload_range(device, result.triangles, triangles, uploaded, "triangle indices", metrics);
            if (has_face_ids)
                upload_range(device, result.source_face_ids, face_ids, uploaded, "source face IDs", metrics);
            uploaded += triangles.size();
            triangles.clear();
            face_ids.clear();
        };
        for (const auto &mesh : scene.meshes) {
            std::uint32_t first = 0;
            while (first < mesh.triangles.size()) {
                const auto end = static_cast<std::uint32_t>(std::min(mesh.triangles.size(),
                                                                   first + capacity - triangles.size()));
                StartupTimer pack{metrics, "geometry_attribute_pack"};
                for (auto i = first; i < end; ++i) {
                    const auto &t = mesh.triangles[i];
                    triangles.push_back({t[0] + offset, t[1] + offset, t[2] + offset});
                    if (has_face_ids) face_ids.push_back(mesh.source_face_ids.empty() ? i : mesh.source_face_ids[i]);
                }
                pack.finish();
                first = end;
                if (triangles.size() == capacity) flush();
            }
            offset += static_cast<std::uint32_t>(mesh.vertices.size());
        }
        if (!triangles.empty()) flush();
    }
    if (curve_spans) {
        std::vector<runes::float4> controls, normals;
        std::vector<std::uint32_t> indices;
        controls.reserve(curve_controls);
        normals.reserve(curve_controls);
        indices.reserve(curve_spans);
        for (const auto &mesh : scene.meshes) {
            const auto offset = static_cast<std::uint32_t>(controls.size());
            for (auto span : mesh.curve_spans) indices.push_back(offset + span);
            controls.insert(controls.end(), mesh.curve_controls.begin(), mesh.curve_controls.end());
            if (mesh.curve_normals.empty())
                normals.resize(controls.size());
            else
                for (const auto &n : mesh.curve_normals) normals.push_back({n[0], n[1], n[2], 1.f});
        }
        result.curve_controls = upload(device, controls, "curve controls", metrics);
        result.curve_normals = upload(device, normals, "curve normals", metrics);
        result.curve_spans = upload(device, indices, "curve spans", metrics);
        result.instance_curve_offsets = upload(device, curve_offsets, "instance curve offsets", metrics);
        if (metrics) metrics->count("curve_spans", curve_spans);
    }
    return result;
}

namespace {
GeometryResources upload_scene_impl(const runes::Device &device, const HostScene &scene, HostScene *consumed,
                                    StartupMetrics *metrics) {
    if (scene.instances.empty() && !scene.volumes.empty()) return {};
    const auto start = std::chrono::steady_clock::now();
    auto rt = check_runes(runes::raytracing::create_device(device), "create native ray tracing extension");
    auto result = upload_geometry(device, scene, metrics);
    result.meshes.resize(scene.meshes.size());
    std::unordered_map<const Mesh *, runes::raytracing::TriangleMesh, MeshHash, MeshEqual> mesh_cache;
    std::vector<std::size_t> order(scene.meshes.size());
    std::iota(order.begin(), order.end(), 0);
    if (consumed) {
        const auto size = [&](std::size_t index) {
            const auto &mesh = scene.meshes[index];
            return mesh.vertices.size() * sizeof(Vertex) + mesh.triangles.size() * sizeof(mesh.triangles.front()) +
                   mesh.curve_controls.size() * sizeof(runes::float4);
        };
        std::ranges::sort(order, std::greater{}, size);
    } else {
        mesh_cache.reserve(scene.meshes.size());
    }
    for (const auto index : order) {
        const auto &mesh = scene.meshes[index];
        if (!mesh.curve_spans.empty()) {
            const auto build_start = std::chrono::steady_clock::now();
            result.meshes[index] = check_runes(
                rt.create_bspline_curves(mesh.curve_controls, mesh.curve_spans, mesh.curve_normals),
                "build curves '" + mesh.name + "'");
            result.as_build_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
            if (consumed) consumed->meshes[index] = {};
            continue;
        }
        const auto build = [&] {
            StartupTimer pack{metrics, "geometry_attribute_pack"};
            std::vector<runes::float3> positions;
            positions.reserve(mesh.vertices.size());
            for (const auto &vertex : mesh.vertices) positions.push_back(vertex.position);
            if (consumed) {
                pack.finish();
                const auto build_start = std::chrono::steady_clock::now();
                if (const auto native = build_host_triangles(rt, mesh, positions)) {
                    result.as_build_ms += std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - build_start).count();
                    return *native;
                }
            }
            std::vector<std::uint32_t> indices;
            indices.reserve(mesh.triangles.size() * 3);
            for (const auto &triangle : mesh.triangles) indices.insert(indices.end(), triangle.begin(), triangle.end());
            pack.finish();
            const auto v = upload(device, positions, mesh.name + " vertices", metrics,
                                  runes::BufferUsage::acceleration_build_input);
            const auto i =
                upload(device, indices, mesh.name + " indices", metrics, runes::BufferUsage::acceleration_build_input);
            const auto build_start = std::chrono::steady_clock::now();
            auto native = check_runes(rt.create_mesh(v, i), "build mesh '" + mesh.name + "'");
            result.as_build_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
            return native;
        };
        if (consumed) {
            result.meshes[index] = build();
            consumed->meshes[index] = {};
        } else {
            auto [cached, inserted] = mesh_cache.try_emplace(&mesh);
            if (inserted) cached->second = build();
            result.meshes[index] = cached->second;
        }
    }
    if (consumed) std::vector<Mesh>().swap(consumed->meshes);
    StartupTimer instances_prepare{metrics, "accel_instance_prepare"};
    std::vector<runes::raytracing::Instance> instances;
    instances.reserve(scene.instances.size());
    for (const auto &source : scene.instances) {
        runes::raytracing::Instance instance{.mesh = result.meshes[source.mesh_index]};
        // Ordinary rays see both sets. Projection rays use the high bit
        // and never need to march through unrelated mesh or curve hits.
        if (!source.mnee_caster) instance.mask = 0x7fu;
        for (unsigned r = 0; r < 4; ++r)
            for (unsigned c = 0; c < 4; ++c) instance.object_to_world.columns[c][r] = source.object_to_world(r, c);
        if (!is_zero(source.velocity)) {
            const auto build_start = std::chrono::steady_clock::now();
            const auto accel = check_runes(rt.create_accel(std::span{&instance, 1}), "build moving instance");
            result.as_build_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
            result.moving.push_back({accel, static_cast<std::uint32_t>(instances.size()), source.velocity});
            instance.mask = 0u;
        }
        instances.push_back(std::move(instance));
    }
    instances_prepare.finish();
    if (consumed) std::vector<Instance>().swap(consumed->instances);
    const auto build_start = std::chrono::steady_clock::now();
    result.accel = check_runes(rt.create_accel(instances), "build scene instances");
    result.as_build_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
    result.upload_build_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace

GeometryResources upload_scene(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics) {
    return upload_scene_impl(device, scene, nullptr, metrics);
}

GeometryResources upload_scene_consuming_geometry(const runes::Device &device, HostScene &scene,
                                                  StartupMetrics *metrics) {
    return upload_scene_impl(device, scene, &scene, metrics);
}
} // namespace sowilo
