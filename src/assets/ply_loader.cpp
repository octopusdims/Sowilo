#include "assets/ply_loader.hpp"
#include "core/path.hpp"
#include "assets/mesh_validation.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>

namespace sowilo {
namespace {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
struct Property {
    unsigned attribute{}, offset{}, bytes{};
};
struct Header {
    std::uint32_t vertices{}, faces{};
    std::vector<Property> properties;
    unsigned vertex_stride{}, count_bytes{};
    bool signed_indices{};
    bool face_ids{}, signed_face_ids{}, face_ids_first{};
    bool normals{}, uvs{};
};
std::uint32_t count(const std::string &text, const std::string &where) {
    std::uint32_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0)
        fail(where, "expected positive uint32 element count");
    return value;
}
enum class HeaderElement { None, Vertex, Face };

void parse_vertex_property(const std::vector<std::string> &words, const std::string &at, Header &result,
                          std::array<bool, 8> &attributes) {
    if (words.size() != 3) fail(at, "expected a scalar vertex property");
    const auto size = words[1] == "float" || words[1] == "float32"    ? 4u
                      : words[1] == "double" || words[1] == "float64" ? 8u
                                                                      : 0u;
    if (!size) fail(at, "vertex attributes must be float32 or float64");
    auto name = words[2];
    if (name == "s" || name == "texture_u" || name == "texture_s") name = "u";
    if (name == "t" || name == "texture_v" || name == "texture_t") name = "v";
    constexpr std::array names{"x", "y", "z", "nx", "ny", "nz", "u", "v"};
    const auto found = std::find(names.begin(), names.end(), name);
    if (found == names.end()) fail(at, "unsupported vertex property '" + name + "'");
    const auto index = static_cast<unsigned>(found - names.begin());
    if (attributes[index]) fail(at, "duplicate vertex property '" + name + "'");
    attributes[index] = true;
    result.properties.push_back({index, result.vertex_stride, size});
    result.vertex_stride += size;
}
void parse_face_property(const std::vector<std::string> &words, const std::string &at, Header &result) {
    if (words.size() == 3 && words[2] == "face_indices") {
        if (result.face_ids) fail(at, "duplicate face_indices property");
        result.signed_face_ids = words[1] == "int" || words[1] == "int32";
        if (!result.signed_face_ids && words[1] != "uint" && words[1] != "uint32")
            fail(at, "face_indices requires a scalar int32 or uint32");
        result.face_ids = true;
        result.face_ids_first = !result.count_bytes;
        return;
    }
    if (result.count_bytes || words.size() != 5 || words[1] != "list" || words[4] != "vertex_indices")
        fail(at, "expected one vertex_indices face list");
    result.count_bytes = words[2] == "uchar" || words[2] == "uint8"   ? 1u
                         : words[2] == "uint" || words[2] == "uint32" ? 4u
                                                                      : 0u;
    result.signed_indices = words[3] == "int" || words[3] == "int32";
    if (!result.count_bytes || (!result.signed_indices && words[3] != "uint" && words[3] != "uint32"))
        fail(at, "face lists require uint8/uint32 counts and int32/uint32 indices");
}
Header read_header(std::istream &input, const std::string &where) {
    Header result;
    unsigned bytes = 0, line_number = 0;
    auto element = HeaderElement::None;
    bool format = false;
    std::array<bool, 8> attributes{};
    for (;;) {
        // Bound header reads before allocation, including a missing newline.
        std::string line;
        char c;
        while (input.get(c)) {
            if (++bytes > 65536) fail(where, "PLY header exceeds 64 KiB");
            if (c == '\n') break;
            if (c != '\r') line += c;
        }
        if (!input) fail(where, "truncated PLY header");
        ++line_number;
        std::istringstream stream(line);
        stream.imbue(std::locale::classic());
        std::vector<std::string> words;
        for (std::string word; stream >> word;) words.push_back(std::move(word));
        const auto at = where + ":" + std::to_string(line_number);
        if (line_number == 1) {
            if (line != "ply") fail(at, "expected PLY signature");
            continue;
        }
        if (words.empty()) fail(at, "empty PLY header statement");
        const auto &op = words[0];
        if (op == "comment" || op == "obj_info") continue;
        if (op == "format") {
            if (format || element != HeaderElement::None ||
                words != std::vector<std::string>{"format", "binary_little_endian", "1.0"})
                fail(at, "expected binary_little_endian PLY 1.0");
            format = true;
        } else if (op == "element") {
            if (!format || words.size() != 3) fail(at, "invalid PLY element");
            if (element == HeaderElement::None && words[1] == "vertex") {
                result.vertices = count(words[2], at);
                element = HeaderElement::Vertex;
            } else if (element == HeaderElement::Vertex && words[1] == "face") {
                result.faces = count(words[2], at);
                element = HeaderElement::Face;
            } else
                fail(at, "expected vertex then face elements");
        } else if (op == "property" && element == HeaderElement::Vertex) {
            parse_vertex_property(words, at, result, attributes);
        } else if (op == "property" && element == HeaderElement::Face) {
            parse_face_property(words, at, result);
        } else if (op == "end_header" && words.size() == 1)
            break;
        else
            fail(at, "unsupported PLY header statement");
    }
    if (!format || !result.vertices || !result.faces || !result.count_bytes || !attributes[0] || !attributes[1] ||
        !attributes[2])
        fail(where, "PLY requires positions and triangle faces");
    if (attributes[3] != attributes[4] || attributes[3] != attributes[5] || attributes[6] != attributes[7])
        fail(where, "incomplete PLY normal or UV attributes");
    result.normals = attributes[3];
    result.uvs = attributes[6];
    return result;
}
template <typename T> T little_integer(const char *data) {
    T value;
    std::memcpy(&value, data, sizeof(T));
    if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
    return value;
}
template <typename Function>
void records(std::istream &input, std::uint32_t count, unsigned stride, const std::string &where, Function &&consume) {
    const auto chunk = std::min<std::uint32_t>(count, (1u << 20) / stride);
    std::vector<char> bytes(std::size_t(chunk) * stride);
    for (std::uint64_t first = 0; first < count; first += chunk) {
        const auto size = std::min<std::uint64_t>(chunk, count - first);
        if (!input.read(bytes.data(), static_cast<std::streamsize>(size * stride))) fail(where, "truncated PLY data");
        for (std::uint32_t i = 0; i < size; ++i)
            consume(static_cast<std::uint32_t>(first + i), bytes.data() + std::size_t(i) * stride);
    }
}
} // namespace

Mesh load_ply(const std::filesystem::path &path, PlyOptions options) {
    const auto where = utf8_path(path);
    std::ifstream input(path, std::ios::binary);
    if (!input) fail(where, "cannot open PLY");
    const auto h = read_header(input, where);
    const auto face_stride = h.count_bytes + 12 + (h.face_ids ? 4 : 0);
    const auto payload = std::uint64_t(h.vertices) * h.vertex_stride + std::uint64_t(h.faces) * face_stride;
    const auto offset = static_cast<std::uint64_t>(input.tellg());
    // Check the complete payload before allocating from untrusted counts.
    if (std::filesystem::file_size(path) != offset + payload)
        fail(where, "PLY size does not match declared triangle data");
    Mesh mesh;
    mesh.name = utf8_path(path.stem());
    mesh.preserve_normal_magnitude = options.preserve_normal_magnitude;
    mesh.vertices.resize(h.vertices);
    mesh.triangles.reserve(h.faces);
    if (h.face_ids) mesh.source_face_ids.reserve(h.faces);
    records(input, h.vertices, h.vertex_stride, where, [&](std::uint32_t i, const char *record) {
        std::array<float, 8> values{};
        for (const auto &p : h.properties) {
            const auto value = p.bytes == 4
                                   ? double(std::bit_cast<float>(little_integer<std::uint32_t>(record + p.offset)))
                                   : std::bit_cast<double>(little_integer<std::uint64_t>(record + p.offset));
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                fail(where, "non-finite PLY attribute");
            values[p.attribute] = static_cast<float>(value);
        }
        auto &v = mesh.vertices[i];
        v = {{values[0], values[1], values[2]},
             {values[3], values[4], values[5]},
             {values[6], values[7]},
             h.normals,
             h.uvs};
        if (h.normals &&
            (!std::isfinite(length(v.normal)) || (!options.preserve_normal_magnitude && !(length(v.normal) > 0))))
            fail(where, "invalid PLY source normal");
    });
    records(input, h.faces, face_stride, where, [&](std::uint32_t, const char *record) {
        const auto *list = record + (h.face_ids_first ? 4 : 0);
        const auto count =
            h.count_bytes == 1 ? static_cast<unsigned char>(list[0]) : little_integer<std::uint32_t>(list);
        if (count != 3) fail(where, "PLY faces must be triangles");
        const auto face_id = h.face_ids
                                 ? little_integer<std::uint32_t>(record + (h.face_ids_first ? 0 : h.count_bytes + 12))
                                 : 0u;
        if (h.signed_face_ids && face_id > INT32_MAX) fail(where, "PLY face index must be nonnegative");
        std::array<std::uint32_t, 3> triangle;
        for (unsigned j = 0; j < 3; ++j) {
            triangle[j] = little_integer<std::uint32_t>(list + h.count_bytes + 4 * j);
            if (triangle[j] >= h.vertices || (h.signed_indices && triangle[j] > INT32_MAX))
                fail(where, "PLY vertex index is out of bounds");
        }
        if (degenerate_triangle(mesh.vertices[triangle[0]].position, mesh.vertices[triangle[1]].position,
                                mesh.vertices[triangle[2]].position)) {
            if (!options.discard_degenerate) fail(where, "degenerate PLY triangle; explicit discard policy required");
        } else {
            mesh.triangles.push_back(triangle);
            if (h.face_ids) mesh.source_face_ids.push_back(face_id);
        }
    });
    if (mesh.triangles.empty()) fail(where, "PLY contains no nondegenerate triangles");
    return mesh;
}
} // namespace sowilo
