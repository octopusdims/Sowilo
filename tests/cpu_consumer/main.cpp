#include "camera/camera.hpp"
#include "film/film.hpp"
#include "film/response.hpp"
#include "geometry/mesh.hpp"
#include "medium/material_table.hpp"
#include "medium/validation.hpp"
#include "renderer/session.hpp"
#include "scene/scene.hpp"
#include "surface/validation.hpp"
#include "surface/scattering_types.hpp"
#include "surface/material_types.hpp"
#include "texture/adopt_image.hpp"
#include "transport/settings.hpp"
#include "integrator/settings.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
} // namespace
int main() {
    using namespace sowilo;
    try {
        static_assert(runes::RegisteredStruct<Surface> && runes::RegisteredStruct<BsdfParameters> &&
                      runes::RegisteredStruct<Pdf> && runes::RegisteredStruct<Evaluation> &&
                      runes::RegisteredStruct<Scatter>);
        static_assert(runes::RegisteredStruct<MaterialCoefficients> && runes::RegisteredStruct<MaterialTextures> &&
                      runes::RegisteredStruct<TextureProgram> && runes::RegisteredStruct<TextureInstruction>);
        check(MaterialTextures{}.checker == ~0u && MaterialTextures{}.remap_roughness &&
                  MaterialAxes{}.roughness[1] == -1.f && TextureProgram{}.count == 0u,
              "resource record defaults remain available without Runtime");
        check(BsdfParameters{}.alpha_v == -1.f && BsdfParameters{}.substrate_alpha == .1f && Scatter{}.eta == 1.f &&
                  Pdf{}.measure == static_cast<unsigned>(PdfMeasure::None),
              "scattering record defaults remain available without Runtime");
        Material surface;
        validate_material(surface, 0, 0);
        bool rejected_surface = false;
        surface.roughness = 2;
        try {
            validate_material(surface, 0, 0);
        } catch (const std::invalid_argument &) {
            rejected_surface = true;
        }
        check(rejected_surface, "standalone surface validation");
        validate_volume_direct_sampling(TransportSettings{});
        TransportSettings bad_transport;
        bad_transport.volume_sampling = static_cast<VolumeSamplingKind>(99);
        bool rejected_transport = false;
        try {
            validate_volume_direct_sampling(bad_transport);
        } catch (const std::invalid_argument &) {
            rejected_transport = true;
        }
        check(rejected_transport, "standalone transport validation");
        validate_configured_path_depth(max_path_depth);
        bool rejected_depth = false;
        try {
            validate_configured_path_depth(max_path_depth + 1);
        } catch (const std::invalid_argument &) {
            rejected_depth = true;
        }
        check(rejected_depth, "configured depth boundary");
        ImageFile file;
        file.width = file.height = 1;
        file.pixels = {{2, 3, 4}};
        const auto image = adopt_image(std::move(file), false);
        check(image.pixel(0)[0] == 2 && image_statistics(image).lower[2] == 4,
              "image adoption works without codecs and preserves HDR bounds");
        HostScene scene;
        scene.camera.target = {0, 0, 1};
        validate_camera(scene.camera);
        const auto response = prepare_film_response(scene.film);
        check(response.scale > 0.f, "film response must be usable without codecs");
        scene.meshes.push_back(make_box_mesh({-1, -1, -1}, {1, 1, 1}));
        check(scene.meshes.front().triangles.size() == 12, "CPU geometry construction");
        const Film film(1, 1, {{2, 4, 6}}, 2);
        check(film.average(0)[1] == 2.f, "CPU film resolution");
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
        const auto id = encode_field(field_cursor, signed_field, runes::identity_matrix<4>());
        check(storage.values.at(fields.at(id)[2])[0] == -2.f, "signed field encoding");
        check(encode_field(field_cursor, field_constant(-2.f), runes::identity_matrix<4>()) == id,
              "constant encoding deduplication");
        MediumMaterial material{.extinction = {.2f, .3f, .4f}};
        check(encode_material(material_cursor, material, runes::identity_matrix<4>()) == 0u,
              "independent material encoding");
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
