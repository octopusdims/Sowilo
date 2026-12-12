#include "assets/mesh.hpp"
#include "scene/io/json.hpp"

#include <bit>
#include <fstream>
#include <limits>

namespace sowilo::scene_io {
namespace {
std::uint32_t read_u32(std::ifstream &stream, const std::string &where) {
    std::array<unsigned char, 4> bytes;
    if (!stream.read(reinterpret_cast<char *>(bytes.data()), bytes.size())) fail(where, "truncated curve asset");
    return std::uint32_t(bytes[0]) | (std::uint32_t(bytes[1]) << 8) | (std::uint32_t(bytes[2]) << 16) |
           (std::uint32_t(bytes[3]) << 24);
}
float read_float(std::ifstream &stream, const std::string &where) {
    return std::bit_cast<float>(read_u32(stream, where));
}
} // namespace

Mesh load_curves(const std::filesystem::path &path) {
    const auto where = utf8_path(path);
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(stream.tellg());
    stream.seekg(0);
    std::array<char, 8> signature;
    if (!stream.read(signature.data(), signature.size()) ||
        std::string_view(signature.data(), signature.size()) != "SOWCV001")
        fail(where, "invalid B-spline curve asset signature");
    const auto curve_count = read_u32(stream, where);
    const auto control_count = read_u32(stream, where);
    const auto oriented = read_u32(stream, where);
    const std::uint64_t expected = 20u + 4ull * curve_count + (16ull + 12ull * oriented) * control_count;
    if (!curve_count || std::uint64_t(control_count) < 4ull * curve_count || oriented > 1u ||
        expected != static_cast<std::uint64_t>(size))
        fail(where, "invalid B-spline curve asset counts or length");

    Mesh mesh;
    mesh.curve_spans.reserve(control_count - 3u * curve_count);
    std::uint32_t offset = 0;
    for (std::uint32_t curve = 0; curve < curve_count; ++curve) {
        const auto controls = read_u32(stream, where);
        if (controls < 4 || controls > control_count - offset) fail(where, "invalid control count for curve");
        for (std::uint32_t start = 0; start < controls - 3u; ++start) mesh.curve_spans.push_back(offset + start);
        offset += controls;
    }
    if (offset != control_count) fail(where, "curve counts do not consume all controls");
    mesh.curve_controls.reserve(control_count);
    for (std::uint32_t i = 0; i < control_count; ++i) {
        const Vec3 position{read_float(stream, where), read_float(stream, where), read_float(stream, where)};
        const auto width = read_float(stream, where);
        if (!finite(position) || !std::isfinite(width) || width < 0.f) fail(where, "invalid curve control or width");
        mesh.curve_controls.push_back({position[0], position[1], position[2], width * .5f});
    }
    if (oriented) {
        mesh.curve_normals.reserve(control_count);
        for (std::uint32_t i = 0; i < control_count; ++i) {
            const Vec3 normal{read_float(stream, where), read_float(stream, where), read_float(stream, where)};
            if (!finite(normal) || is_zero(normal)) fail(where, "invalid oriented curve normal");
            mesh.curve_normals.push_back(normal);
        }
    }
    return mesh;
}
} // namespace sowilo::scene_io
