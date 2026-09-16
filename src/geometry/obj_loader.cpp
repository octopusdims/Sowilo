#include "geometry/obj_loader.hpp"

#include <charconv>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace sowilo {
namespace {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
std::string location(const std::filesystem::path &path) {
    const auto utf8 = path.generic_u8string();
    return {utf8.begin(), utf8.end()};
}
std::uint32_t index(std::size_t size, const std::string &where) {
    if (size >= std::numeric_limits<std::uint32_t>::max()) fail(where, "too many records for uint32 indices");
    return static_cast<std::uint32_t>(size);
}
std::string trim(std::string line) {
    if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return line.substr(first, line.find_last_not_of(" \t\r\n") - first + 1);
}
void no_extra(std::istringstream &stream, const std::string &where) {
    std::string extra;
    if (stream >> extra) fail(where, "unexpected extra data");
}
struct ObjCorner {
    int position{}, uv{-1}, normal{-1};
    bool operator==(const ObjCorner &) const = default;
};
struct ObjHash {
    std::size_t operator()(ObjCorner c) const {
        auto h = static_cast<std::size_t>(c.position);
        h = h * 16777619u ^ static_cast<std::size_t>(c.uv + 1);
        return h * 16777619u ^ static_cast<std::size_t>(c.normal + 1);
    }
};
int obj_index(std::string_view token, std::size_t count, const std::string &where) {
    int result{};
    const auto parsed = std::from_chars(token.data(), token.data() + token.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || result == 0)
        fail(where, "invalid OBJ index '" + std::string(token) + "'");
    const std::int64_t resolved = result > 0 ? static_cast<std::int64_t>(result) - 1 : static_cast<std::int64_t>(count) + result;
    if (resolved < 0 || resolved >= static_cast<std::int64_t>(count) || resolved > std::numeric_limits<int>::max())
        fail(where, "OBJ index is out of bounds");
    return static_cast<int>(resolved);
}

// Each product of two finite FP32 coordinates is exact and finite in FP64.
// Error-free TwoSum expansion then preserves cancellation across all six
// determinant terms, even when subtracting positions would lose small edges.
bool zero_projected_area(double ax, double ay, double bx, double by, double cx, double cy) {
    const std::array terms{ax * by, -ay * bx, bx * cy, -by * cx, cx * ay, -cy * ax};
    std::array<double, 6> expansion{};
    unsigned count = 0;
    for (double term : terms) {
        std::array<double, 6> next{};
        unsigned size = 0;
        for (unsigned i = 0; i < count; ++i) {
            const double value = expansion[i];
            const double sum = term + value;
            const double virtual_value = sum - term;
            const double virtual_term = sum - virtual_value;
            const double error = (term - virtual_term) + (value - virtual_value);
            if (error != 0.) next[size++] = error;
            term = sum;
        }
        next[size++] = term;
        expansion = next;
        count = size;
    }
    for (unsigned i = 0; i < count; ++i) if (expansion[i] != 0.) return false;
    return true;
}

} // namespace

Mesh load_obj(const std::filesystem::path &path, bool preserve_normal_magnitude) {
    const auto label = location(path);
    std::ifstream input(path);
    if (!input) fail(label, "cannot open OBJ");
    if (std::filesystem::file_size(path) > (512ull << 20u)) fail(label, "OBJ exceeds 512 MiB limit");
    Mesh mesh; mesh.name = location(path.stem());
    mesh.preserve_normal_magnitude = preserve_normal_magnitude;
    std::vector<Vec3> positions, normals;
    std::vector<Vec2> uvs;
    std::unordered_map<ObjCorner, std::uint32_t, ObjHash> corners;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line_number == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        line = trim(std::move(line));
        if (line.empty()) continue;
        const auto where = label + ":" + std::to_string(line_number);
        std::istringstream stream(line); stream.imbue(std::locale::classic());
        std::string command; stream >> command;
        if (command == "v" || command == "vn") {
            Vec3 v;
            if (!(stream >> v.x >> v.y >> v.z) || !finite(v)) fail(where, "expected finite OBJ vector");
            no_extra(stream, where);
            if (command == "vn") {
                if (!std::isfinite(length(v)) || (!preserve_normal_magnitude && !(length(v) > 0.f)))
                    fail(where, preserve_normal_magnitude ? "source normal must have finite length" :
                         "source normal must have finite nonzero length");
                normals.push_back(v);
            } else positions.push_back(v);
        } else if (command == "vt") {
            Vec2 v;
            if (!(stream >> v.x >> v.y) || !std::isfinite(v.x) || !std::isfinite(v.y)) fail(where, "expected finite OBJ UV");
            no_extra(stream, where); uvs.push_back(v);
        } else if (command == "f") {
            std::array<std::uint32_t, 3> triangle;
            std::array<ObjCorner, 3> keys;
            for (unsigned corner = 0; corner != 3; ++corner) {
                std::string token;
                if (!(stream >> token)) fail(where, "only triangular OBJ faces are supported");
                const auto slash = token.find('/');
                ObjCorner key;
                key.position = obj_index(std::string_view(token).substr(0, slash), positions.size(), where);
                if (slash != std::string::npos) {
                    const auto second = token.find('/', slash + 1);
                    const std::string_view uv = std::string_view(token).substr(slash + 1, second == std::string::npos ? second : second - slash - 1);
                    if (!uv.empty()) key.uv = obj_index(uv, uvs.size(), where);
                    if (second != std::string::npos) {
                        const auto normal = std::string_view(token).substr(second + 1);
                        if (normal.empty()) fail(where, "missing OBJ normal index after slash");
                        key.normal = obj_index(normal, normals.size(), where);
                    } else if (uv.empty()) fail(where, "missing OBJ texture index after slash");
                }
                keys[corner] = key;
                const auto [found, added] = corners.emplace(key, index(mesh.vertices.size(), where));
                if (added) mesh.vertices.push_back({positions[key.position], key.normal < 0 ? Vec3{} : normals[key.normal],
                    key.uv < 0 ? Vec2{} : uvs[key.uv], key.normal >= 0, key.uv >= 0});
                triangle[corner] = found->second;
            }
            no_extra(stream, where);
            for (unsigned i = 1; i != 3; ++i)
                if ((keys[i].normal < 0) != (keys[0].normal < 0) || (keys[i].uv < 0) != (keys[0].uv < 0))
                    fail(where, "each triangle must consistently supply normals and UVs");
            const auto a = positions[keys[0].position], b = positions[keys[1].position], c = positions[keys[2].position];
            // No area epsilon: the GPU upload separately requires a positive,
            // representable FP32 world area after the instance transform.
            if (zero_projected_area(a.x, a.y, b.x, b.y, c.x, c.y) &&
                zero_projected_area(a.y, a.z, b.y, b.z, c.y, c.z) &&
                zero_projected_area(a.z, a.x, b.z, b.x, c.z, c.x))
                fail(where, "degenerate OBJ triangle has zero area; use an explicit asset repair before loading");
            mesh.triangles.push_back(triangle);
        } else if (command == "s") {
            std::string mode;
            stream >> mode;
            if (mode != "off" && mode != "0") fail(where, "OBJ smoothing groups require unsupported normal generation; supply explicit source normals");
            no_extra(stream, where);
        } else if (command != "o" && command != "g") {
            fail(where, "unsupported OBJ statement '" + command + "' (materials are bound by the scene)");
        }
    }
    if (!input.eof()) fail(label, "failed while reading OBJ");
    if (mesh.triangles.empty()) fail(label, "OBJ contains no triangles");
    return mesh;
}

} // namespace sowilo
