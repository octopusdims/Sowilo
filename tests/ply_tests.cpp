#include "assets/ply_loader.hpp"
#include "assets/mesh_validation.hpp"
#include "scene/scene.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <string_view>
#include <utility>

namespace {
using namespace sowilo;
unsigned checks{};
void check(bool ok, const char *message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
struct TemporaryDirectory {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("sowilo-ply-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directory(path); }
    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};
template <typename T> void little(std::string &bytes, T value) {
    const auto bits = std::bit_cast<std::array<unsigned char, sizeof(T)>>(value);
    for (unsigned i = 0; i < bits.size(); ++i)
        bytes += char(bits[std::endian::native == std::endian::little ? i : bits.size() - 1 - i]);
}
void write(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), bytes.size());
    check(bool(file), "fixture write");
}
const std::array<Vec3, 3> positions{{{0, 0, 0}, {2, 0, 0}, {0, 3, 0}}};
std::string fixture(bool attributes = true, bool degenerate = false) {
    std::string bytes =
        "ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n";
    if (attributes)
        bytes += "property float nx\nproperty float ny\nproperty float nz\nproperty float u\nproperty float v\n";
    bytes +=
        "element face " + std::to_string(degenerate ? 2 : 1) + "\nproperty list uint8 int vertex_indices\nend_header\n";
    for (unsigned i = 0; i < 3; ++i) {
        little(bytes, positions[i][0]);
        little(bytes, positions[i][1]);
        little(bytes, positions[i][2]);
        if (attributes)
            for (float v : {0.f, 0.f, float(i + 2), i == 1 ? 1.f : 0.f, i == 2 ? 1.f : 0.f}) little(bytes, v);
    }
    bytes += char(3);
    for (unsigned i : {0, 1, 2}) little(bytes, i);
    if (degenerate) {
        bytes += char(3);
        for (unsigned i : {0, 1, 1}) little(bytes, i);
    }
    return bytes;
}
template <typename Function> void rejects(Function &&function, const char *message) {
    bool rejected = false;
    try {
        function();
    } catch (const SceneError &) {
        rejected = true;
    }
    check(rejected, message);
}
void loading(const std::filesystem::path &path) {
    write(path, fixture());
    const auto mesh = load_ply(path, {.preserve_normal_magnitude = true});
    check(mesh.vertices.size() == 3 && mesh.triangles == std::vector<std::array<unsigned, 3>>{{0, 1, 2}},
          "indexed PLY geometry");
    check(mesh.vertices[1].position[0] == 2 && mesh.vertices[2].position[1] == 3,
          "positions preserve source coordinates");
    check(mesh.vertices[1].normal[2] == 3 && mesh.vertices[2].normal[2] == 4 && mesh.preserve_normal_magnitude,
          "source normal weights remain unnormalized");
    check(mesh.vertices[1].uv[0] == 1 && mesh.vertices[2].uv[1] == 1 && mesh.vertices[0].has_uv, "authored UVs");
    auto aliases = fixture();
    aliases.replace(aliases.find("property float u"), 16, "property float texture_s");
    aliases.replace(aliases.find("property float v"), 16, "property float texture_t");
    write(path, aliases);
    check(load_ply(path).vertices[2].uv[1] == 1, "UV property aliases retain the source channel");
    write(path, fixture(false));
    const auto bare = load_ply(path);
    check(!bare.vertices[0].has_normal && !bare.vertices[0].has_uv, "absent attributes remain absent");
    check(bare.source_face_ids.empty(), "unlabeled triangles require no source face IDs");
    write(path, fixture(true, true));
    rejects([&] { (void)load_ply(path); }, "zero area requires explicit policy");
    check(load_ply(path, {.discard_degenerate = true}).triangles.size() == 1, "discard removes only zero-area faces");
    for (bool label_first : {false, true}) {
        auto labeled = fixture(false, true);
        constexpr std::string_view list = "property list uint8 int vertex_indices\n";
        const auto first = labeled.size() - 26;
        const auto valid = labeled.substr(first, 13);
        const auto degenerate = labeled.substr(first + 13, 13);
        labeled.resize(first);
        labeled.replace(labeled.find("element face 2"), 14, "element face 3");
        labeled.insert(labeled.find(list) + (label_first ? 0 : list.size()), "property int face_indices\n");
        for (const auto &[record, id] :
             std::array{std::pair{valid, 27u}, std::pair{degenerate, 90u}, std::pair{valid, 27u}}) {
            if (label_first) little(labeled, id);
            labeled += record;
            if (!label_first) little(labeled, id);
        }
        write(path, labeled);
        check(load_ply(path, {.discard_degenerate = true}).source_face_ids == std::vector<std::uint32_t>{27, 27},
              "triangles retain shared authored face IDs after degenerate-face discard");
        labeled[labeled.size() - (label_first ? 14 : 1)] = char(0xff);
        write(path, labeled);
        rejects([&] { (void)load_ply(path, {.discard_degenerate = true}); }, "negative signed face ID rejected");
    }
    auto zero = fixture();
    const auto offset = zero.find("end_header\n") + 11;
    zero.replace(offset + 5 * 4, 4, std::string(4, '\0'));
    write(path, zero);
    rejects([&] { (void)load_ply(path); }, "zero normals rejected in ordinary mode");
    check(load_ply(path, {.preserve_normal_magnitude = true}).vertices[0].has_normal,
          "zero weighted normals are authored");

    std::string wide =
        "ply\r\nformat binary_little_endian 1.0\r\nelement vertex 3\r\nproperty double z\r\nproperty float64 x\r\nproperty double y\r\nelement face 1\r\nproperty list uint uint32 vertex_indices\r\nend_header\r\n";
    for (auto p : positions) {
        little(wide, double(p[2]));
        little(wide, double(p[0]));
        little(wide, double(p[1]));
    }
    little(wide, 3u);
    for (unsigned i : {0, 1, 2}) little(wide, i);
    write(path, wide);
    check(load_ply(path).vertices[2].position[1] == 3, "CRLF, reordered float64 attributes and uint32 counts");
    for (auto points : {std::array<Vec3, 3>{{{0, 0, 0}, {1, 0, 0}, {1, 1e-30f, 0}}},
                        std::array<Vec3, 3>{{{1e30f, 1e30f, 0}, {0, 0, 0}, {1, 2, 0}}}}) {
        auto narrow = fixture(false);
        const auto start = narrow.find("end_header\n") + 11;
        std::string coordinates;
        for (auto p : points) {
            little(coordinates, p[0]);
            little(coordinates, p[1]);
            little(coordinates, p[2]);
        }
        narrow.replace(start, coordinates.size(), coordinates);
        write(path, narrow);
        check(load_ply(path, {.discard_degenerate = true}).triangles.size() == 1,
              "discard has no area epsilon or cancellation loss");
    }
}
void chunked_loading(const std::filesystem::path &path) {
    constexpr unsigned count = 90000;
    std::string bytes =
        "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(count) +
        "\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    for (unsigned i = 0; i < count; ++i) {
        const auto p = positions[i % 3];
        little(bytes, p[0]);
        little(bytes, p[1]);
        little(bytes, p[2]);
    }
    bytes += char(3);
    for (unsigned i = count - 3; i < count; ++i) little(bytes, i);
    write(path, bytes);
    const auto mesh = load_ply(path);
    check(mesh.vertices.size() == count && mesh.triangles[0][2] == count - 1 && mesh.vertices.back().position[1] == 3,
          "streaming retains final partial chunk and global vertex indices");
}
void malformed(const std::filesystem::path &path) {
    const auto valid = fixture();
    auto bad = [&](std::string bytes) {
        write(path, bytes);
        rejects([&] { (void)load_ply(path); }, "malformed PLY accepted");
    };
    bad(valid.substr(0, valid.size() - 1));
    bad(valid + "unexpected");
    for (const auto &[from, to] :
         std::array<std::pair<std::string, std::string>, 7>{{{"binary_little_endian", "ascii"},
                                                             {"vertex 3", "vertex 4294967295"},
                                                             {"property float z", "property float x"},
                                                             {"property float nz\n", ""},
                                                             {"property float v\n", ""},
                                                             {"property float x", "property int x"},
                                                             {"vertex_indices", "unknown"}}}) {
        auto text = valid;
        text.replace(text.find(from), from.size(), to);
        bad(text);
    }
    auto indices = valid;
    indices.replace(indices.size() - 4, 4, std::string(4, char(255)));
    bad(indices);
    auto count = valid;
    count[count.size() - 13] = 4;
    bad(count);
    auto nan = valid;
    std::string bits;
    little(bits, std::numeric_limits<float>::quiet_NaN());
    nan.replace(nan.find("end_header\n") + 11, 4, bits);
    bad(nan);
    bad("ply\ncomment " + std::string(65536, 'x'));
}
void scene_integration(const std::filesystem::path &directory) {
    std::ifstream source(std::filesystem::path(SOWILO_SOURCE_DIR) / "scenes/cornell_box/scene.json");
    auto json = nlohmann::json::parse(source);
    const auto id = json["geometry"][0]["id"];
    json["geometry"][0] = {{"id", id},
                           {"type", "ply"},
                           {"filename", "mesh.ply"},
                           {"normal", "source_weighted"},
                           {"degenerate", "discard"}};
    write(directory / "mesh.ply", fixture(true, true));
    write(directory / "scene.json", json.dump());
    const auto scene = load_scene(directory / "scene.json");
    check(scene.meshes[0].triangles.size() == 1 && scene.meshes[0].preserve_normal_magnitude,
          "native scene selects explicit PLY options");
    json["geometry"][0]["uv"] = "triangle";
    json["instances"][0]["orientation"] = "source";
    json["instances"][0]["reverse_orientation"] = true;
    write(directory / "scene.json", json.dump());
    const auto oriented = load_scene(directory / "scene.json");
    check(oriented.meshes[0].triangle_uvs && oriented.instances[0].source_orientation &&
              oriented.instances[0].reverse_orientation,
          "source orientation and missing UV options parsed");
    json["instances"][0]["orientation"] = "unknown";
    write(directory / "scene.json", json.dump());
    rejects([&] { (void)load_scene(directory / "scene.json"); }, "unknown orientation rejected");
    json["instances"][0]["orientation"] = "source";
    json["geometry"][0]["uv"] = "unknown";
    write(directory / "scene.json", json.dump());
    rejects([&] { (void)load_scene(directory / "scene.json"); }, "unknown missing UV mode rejected");
    json["geometry"][0]["uv"] = "triangle";
    json["geometry"][0]["degenerate"] = "repair";
    write(directory / "scene.json", json.dump());
    rejects([&] { (void)load_scene(directory / "scene.json"); }, "unknown degeneracy policy rejected");
}
void parallel_loading(const std::filesystem::path &directory) {
    std::ifstream source(std::filesystem::path(SOWILO_SOURCE_DIR) / "scenes/cornell_box/scene.json");
    auto json = nlohmann::json::parse(source);
    const auto surface = json["instances"][0]["surface"];
    json["geometry"] = nlohmann::json::array();
    json["instances"] = nlohmann::json::array();
    for (unsigned i = 0; i < 12; ++i) {
        const auto name = "parallel-" + std::to_string(i);
        auto bytes = fixture();
        std::string x;
        little(x, float(i) * .01f);
        bytes.replace(bytes.find("end_header\n") + 11, 4, x);
        write(directory / (name + ".ply"), bytes);
        json["geometry"].push_back({{"id", name}, {"type", "ply"}, {"filename", name + ".ply"}});
        json["instances"].push_back({{"id", name}, {"geometry", name}, {"surface", surface}});
    }
    const auto path = directory / "parallel.json";
    write(path, json.dump());
    const auto scene = load_scene(path);
    for (unsigned i = 0; i < 12; ++i) {
        const auto name = "parallel-" + std::to_string(i);
        const auto serial = load_ply(directory / (name + ".ply"));
        check(scene.meshes[i].name == name && scene.instances[i].mesh_index == i, "parallel mesh indices changed");
        check(scene.meshes[i].triangles == serial.triangles &&
                  scene.meshes[i].vertices[0].position[0] == serial.vertices[0].position[0],
              "parallel load changed geometry");
    }
    write(directory / "parallel-2.ply", "bad");
    write(directory / "parallel-8.ply", "bad");
    try {
        (void)load_scene(path);
        throw std::runtime_error("parallel load swallowed errors");
    } catch (const SceneError &error) {
        check(std::string{error.what()}.find("parallel-2.ply") != std::string::npos, "parallel error order changed");
    }
}
// The original unfiltered expansion is retained as an independent oracle.
bool exact_zero(double ax, double ay, double bx, double by, double cx, double cy) {
    const std::array terms{ax * by, -ay * bx, bx * cy, -by * cx, cx * ay, -cy * ax};
    std::array<double, 6> expansion{};
    unsigned count = 0;
    for (double term : terms) {
        std::array<double, 6> next{};
        unsigned size = 0;
        for (unsigned i = 0; i < count; ++i) {
            const double value = expansion[i], sum = term + value;
            const double virtual_value = sum - term, virtual_term = sum - virtual_value;
            const double error = (term - virtual_term) + (value - virtual_value);
            if (error != 0.) next[size++] = error;
            term = sum;
        }
        next[size++] = term;
        expansion = next;
        count = size;
    }
    for (unsigned i = 0; i < count; ++i)
        if (expansion[i] != 0.) return false;
    return true;
}
void filtered_area() {
    auto compare = [](const std::array<float, 6> &v) {
        check(detail::zero_projected_area(v[0], v[1], v[2], v[3], v[4], v[5]) ==
                  exact_zero(v[0], v[1], v[2], v[3], v[4], v[5]),
              "area filter differs from exact expansion");
    };
    std::mt19937 random{73019};
    for (unsigned i = 0; i < 100000; ++i) {
        std::array<float, 6> v;
        for (auto &x : v) {
            auto bits = static_cast<std::uint32_t>(random());
            if ((bits & 0x7f800000u) == 0x7f800000u) bits ^= 0x00800000u;
            x = std::bit_cast<float>(bits);
        }
        compare(v);
        compare({v[0], v[1], v[2], v[3], v[0], v[1]});
        compare({v[0], v[0], v[2], v[2], v[4], v[4]});
    }
    for (int e = -149; e <= 127; ++e) {
        const float x = std::ldexp(1.f, e);
        compare({x, x, 0, 0, std::numeric_limits<float>::denorm_min(), 0});
        compare({x, x, 0, 0, x, std::nextafter(x, 0.f)});
    }
}
} // namespace
int main() {
    try {
        TemporaryDirectory directory;
        loading(directory.path / std::filesystem::path{u8"\u6811.ply"});
        malformed(directory.path / "mesh.ply");
        chunked_loading(directory.path / "chunked.ply");
        scene_integration(directory.path);
        filtered_area();
        parallel_loading(directory.path);
        std::cout << checks << " PLY checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
