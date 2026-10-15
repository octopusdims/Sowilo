#include "camera/camera.hpp"
#include "film/film.hpp"
#include "film/response.hpp"
#include "geometry/mesh.hpp"
#include "medium/material_table.hpp"
#include "medium/validation.hpp"
#include "renderer/session.hpp"
#include "scene/scene.hpp"
#include "surface/material.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
}
int main() {
    using namespace sowilo;
    try {
        HostScene scene;
        scene.camera.target = {0, 0, 1};
        validate_camera(scene.camera);
        const auto response = prepare_film_response(scene.film);
        check(response.scale > 0.f, "film response must be usable without codecs");
        scene.meshes.push_back(make_box_mesh({-1, -1, -1}, {1, 1, 1}));
        check(scene.meshes.front().triangles.size() == 12, "CPU geometry construction");
        const Film film(1, 1, {{2, 4, 6}}, 2);
        check(film.average(0).y == 2.f, "CPU film resolution");
        RenderSessionState session(4, 100.);
        check(session.next_batch_count() > 0, "CPU session scheduling");

        Medium medium{.kind = MediumKind::Homogeneous, .sigma_a = {.1f, .2f, .3f}};
        validate_medium(medium);
        PackedTableStorage storage;
        std::vector<runes::uint4> assets, fields, materials;
        std::map<const FieldAsset *, std::uint32_t> asset_ids;
        std::map<FieldKey, std::uint32_t> field_ids;
        std::map<MaterialKey, std::uint32_t> material_ids;
        std::map<std::array<std::uint32_t, 4>, std::uint32_t> constants;
        std::uint64_t asset_bytes{}, field_bytes{}, cell_bytes{};
        AssetTableCursor asset_cursor{storage, assets, asset_ids, asset_bytes};
        FieldTableCursor field_cursor{storage, fields, field_ids, constants, field_bytes, asset_cursor};
        MaterialTableCursor material_cursor{storage, materials, material_ids, field_cursor};
        const auto signed_field = field_constant(-2.f);
        const auto id = encode_field(field_cursor, signed_field, {});
        check(storage.values.at(fields.at(id)[2])[0] == -2.f, "signed field encoding");
        check(encode_field(field_cursor, field_constant(-2.f), {}) == id, "constant encoding deduplication");
        MediumMaterial material{.extinction = {.2f, .3f, .4f}};
        check(encode_material(material_cursor, material, {}) == 0u, "independent material encoding");
        check(materials.size() == volume_table::material_meta_stride, "material record layout");
        std::map<CellKey, std::pair<std::uint32_t, std::uint32_t>> cells;
        CellTableCursor cell_cursor{storage, cells, cell_bytes};
        bool rejected = false;
        try {
            (void)encode_homogeneous_cell(cell_cursor, {}, {}, 1., nullptr);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "missing estimator preparation policy");
        std::cout << "CPU descriptions, validation, encoding, geometry, film and scheduling passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
