#include "scene/io/scene_parser.hpp"

#include <bit>
#include <cmath>
#include <fstream>
#include <limits>

namespace sowilo::scene_io {
namespace {
using Matrix = std::array<double, 16>;
constexpr Matrix identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

Matrix affine_matrix(const Json &record, const std::string &where) {
    if (!record.contains("matrix")) return identity;
    const auto &values = record.at("matrix");
    if (!values.is_array() || values.size() != 16) fail(where, "expected a 16-element row-major matrix");
    Matrix matrix;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        if (!values[i].is_number()) fail(where, "expected finite matrix values");
        matrix[i] = values[i].get<double>();
        if (!std::isfinite(matrix[i])) fail(where, "expected finite matrix values");
    }
    if (!std::equal(matrix.begin() + 12, matrix.end(), identity.begin() + 12))
        fail(where, "point-instance matrix must be affine");
    return matrix;
}

Matrix compose(const Matrix &a, const Matrix &b) {
    Matrix result = identity;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col)
            result[4 * row + col] = a[4 * row] * b[col] + a[4 * row + 1] * b[4 + col] +
                                    a[4 * row + 2] * b[8 + col] + (col == 3 ? a[4 * row + 3] : 0);
    return result;
}

template <typename UInt> UInt little_endian(const unsigned char *data) {
    UInt result{};
    for (std::size_t i = 0; i < sizeof(UInt); ++i) result |= static_cast<UInt>(data[i]) << (i * 8);
    return result;
}

struct PrototypePart {
    Instance instance;
    Matrix matrix;
};
} // namespace

void SceneParser::parse_point_instance_batches(const MaterialGraph &material_graph) {
    for (const auto &batch : list(document, "point_instance_batches", root)) {
        const auto where = root + "/point_instance_batches";
        fields(batch, {"filename", "matrix", "prototypes", "light_links", "camera_visible"}, where);
        const auto batch_links = receiver_light_links(batch, where);
        const auto batch_camera_visible = flag(batch, "camera_visible", true, where);
        const auto parent = affine_matrix(batch, where);
        const auto path = asset_path(source, required(batch, "filename", where), where);
        const auto at = where + "/" + utf8_path(path);
        std::vector<std::vector<PrototypePart>> prototypes;
        for (const auto &prototype : list(batch, "prototypes", where)) {
            if (!prototype.is_array()) fail(at, "prototype must be an array of geometry parts");
            auto &parts = prototypes.emplace_back();
            for (const auto &part : prototype) {
                fields(part,
                       {"geometry", "surface", "matrix", "orientation", "reverse_orientation", "interior", "exterior",
                        "light_links", "camera_visible", "mnee_caster"},
                       at);
                PrototypePart converted;
                converted.instance.mesh_index = reference(mesh_names, word(part, "geometry", at), at);
                converted.instance.material_index = reference(material_names, word(part, "surface", at), at);
                converted.instance.light_link_mask = batch_links | receiver_light_links(part, at);
                const auto part_camera_visible = flag(part, "camera_visible", true, at);
                converted.instance.mnee_caster = flag(part, "mnee_caster", false, at);
                converted.instance.camera_visible = batch_camera_visible && part_camera_visible;
                converted.instance.medium_interface =
                    parse_medium_interface(part, converted.instance.material_index, material_graph, at);
                if (!converted.instance.camera_visible && converted.instance.medium_interface)
                    fail(at, "camera-invisible medium boundaries are unsupported");
                const auto orientation = part.contains("orientation") ? word(part, "orientation", at) : "winding";
                if (orientation != "source" && orientation != "winding") fail(at, "unsupported orientation mode");
                converted.instance.source_orientation = orientation == "source";
                converted.instance.reverse_orientation = flag(part, "reverse_orientation", false, at);
                converted.matrix = affine_matrix(part, at);
                parts.push_back(std::move(converted));
            }
        }
        if (prototypes.empty()) fail(at, "point-instance batch requires prototype slots");

        constexpr std::size_t record_size = 4 + 12 * 8;
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const auto size = static_cast<std::streamoff>(input.tellg());
        constexpr std::string_view magic = "SOWPT001";
        if (size < static_cast<std::streamoff>(magic.size()) ||
            (size - static_cast<std::streamoff>(magic.size())) % record_size != 0)
            fail(at, "invalid point-instance stream length");
        const auto records = (size - static_cast<std::streamoff>(magic.size())) / record_size;
        input.seekg(0);
        std::array<char, magic.size()> signature;
        if (!input.read(signature.data(), signature.size()) ||
            std::string_view(signature.data(), signature.size()) != magic)
            fail(at, "invalid point-instance stream signature");

        std::array<unsigned char, record_size> record;
        for (std::uint64_t index = 0; index < records; ++index) {
            if (!input.read(reinterpret_cast<char *>(record.data()), record.size()))
                fail(at, "truncated point-instance stream");
            const auto slot = little_endian<std::uint32_t>(record.data());
            if (slot == std::numeric_limits<std::uint32_t>::max()) continue; // Authored USD presence mask.
            if (slot >= prototypes.size()) fail(at, "unknown prototype slot at point " + std::to_string(index));
            Matrix point = identity;
            for (int i = 0; i < 12; ++i) {
                point[i] = std::bit_cast<double>(little_endian<std::uint64_t>(record.data() + 4 + i * 8));
                if (!std::isfinite(point[i])) fail(at, "non-finite transform at point " + std::to_string(index));
            }
            const auto placed = compose(parent, point);
            for (const auto &part : prototypes[slot]) {
                if (scene.instances.size() == std::numeric_limits<std::uint32_t>::max())
                    fail(at, "point instances exceed uint32 addressing");
                auto instance = part.instance;
                const auto composed = compose(placed, part.matrix);
                std::array<float, 16> transform;
                for (std::size_t i = 0; i < transform.size(); ++i) {
                    const auto value = i < 12 ? composed[i] * scene.source_meters_per_unit : composed[i];
                    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                        fail(at, "point transform exceeds the renderer's finite range");
                    transform[i] = static_cast<float>(value);
                }
                instance.object_to_world = runes::matrix_from_rows<4>(transform);
                try {
                    instance.world_to_object = inverse_affine(instance.object_to_world);
                } catch (const std::exception &error) {
                    fail(at, "point " + std::to_string(index) + ": " + error.what());
                }
                scene.instances.push_back(std::move(instance));
            }
        }
    }
}
} // namespace sowilo::scene_io
