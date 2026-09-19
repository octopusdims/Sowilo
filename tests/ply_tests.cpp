#include "geometry/ply_loader.hpp"
#include "scene/scene.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>

namespace {
using namespace sowilo;
unsigned checks{};
void check(bool ok, const char *message) { ++checks; if (!ok) throw std::runtime_error(message); }
struct TemporaryDirectory {
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("sowilo-ply-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directory(path); }
    ~TemporaryDirectory() { std::error_code error; std::filesystem::remove_all(path,error); }
};
template<typename T> void little(std::string &bytes, T value) {
    const auto bits = std::bit_cast<std::array<unsigned char,sizeof(T)>>(value);
    for (unsigned i = 0; i < bits.size(); ++i) bytes += char(bits[std::endian::native == std::endian::little ? i : bits.size()-1-i]);
}
void write(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream file(path,std::ios::binary); file.write(bytes.data(),bytes.size());
    check(bool(file),"fixture write");
}
const std::array<Vec3,3> positions{{{0,0,0},{2,0,0},{0,3,0}}};
std::string fixture(bool attributes = true, bool degenerate = false) {
    std::string bytes = "ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n";
    if (attributes) bytes += "property float nx\nproperty float ny\nproperty float nz\nproperty float u\nproperty float v\n";
    bytes += "element face "+std::to_string(degenerate ? 2 : 1)+"\nproperty list uint8 int vertex_indices\nend_header\n";
    for (unsigned i = 0; i < 3; ++i) {
        little(bytes,positions[i].x); little(bytes,positions[i].y); little(bytes,positions[i].z);
        if (attributes) for (float v : {0.f,0.f,float(i+2),i == 1 ? 1.f : 0.f,i == 2 ? 1.f : 0.f}) little(bytes,v);
    }
    bytes += char(3); for (unsigned i : {0,1,2}) little(bytes,i);
    if (degenerate) { bytes += char(3); for (unsigned i : {0,1,1}) little(bytes,i); }
    return bytes;
}
template<typename Function> void rejects(Function &&function, const char *message) {
    bool rejected = false;
    try { function(); } catch (const SceneError &) { rejected = true; }
    check(rejected,message);
}
void loading(const std::filesystem::path &path) {
    write(path,fixture());
    const auto mesh = load_ply(path,{.preserve_normal_magnitude=true});
    check(mesh.vertices.size() == 3 && mesh.triangles == std::vector<std::array<unsigned,3>>{{0,1,2}},"indexed PLY geometry");
    check(mesh.vertices[1].position.x == 2 && mesh.vertices[2].position.y == 3,"positions preserve source coordinates");
    check(mesh.vertices[1].normal.z == 3 && mesh.vertices[2].normal.z == 4 && mesh.preserve_normal_magnitude,"source normal weights remain unnormalized");
    check(mesh.vertices[1].uv.x == 1 && mesh.vertices[2].uv.y == 1 && mesh.vertices[0].has_uv,"authored UVs");
    auto aliases = fixture();
    aliases.replace(aliases.find("property float u"),16,"property float texture_s");
    aliases.replace(aliases.find("property float v"),16,"property float texture_t");
    write(path,aliases);
    check(load_ply(path).vertices[2].uv.y == 1,"UV property aliases retain the source channel");
    write(path,fixture(false));
    const auto bare = load_ply(path);
    check(!bare.vertices[0].has_normal && !bare.vertices[0].has_uv,"absent attributes remain absent");
    write(path,fixture(true,true));
    rejects([&] { (void)load_ply(path); },"zero area requires explicit policy");
    check(load_ply(path,{.discard_degenerate=true}).triangles.size() == 1,"discard removes only zero-area faces");
    auto zero = fixture();
    const auto offset = zero.find("end_header\n")+11;
    zero.replace(offset+5*4,4,std::string(4,'\0')); write(path,zero);
    rejects([&] { (void)load_ply(path); },"zero normals rejected in ordinary mode");
    check(load_ply(path,{.preserve_normal_magnitude=true}).vertices[0].has_normal,"zero weighted normals are authored");

    std::string wide = "ply\r\nformat binary_little_endian 1.0\r\nelement vertex 3\r\nproperty double z\r\nproperty float64 x\r\nproperty double y\r\nelement face 1\r\nproperty list uint uint32 vertex_indices\r\nend_header\r\n";
    for (auto p : positions) { little(wide,double(p.z)); little(wide,double(p.x)); little(wide,double(p.y)); }
    little(wide,3u); for (unsigned i : {0,1,2}) little(wide,i); write(path,wide);
    check(load_ply(path).vertices[2].position.y == 3,"CRLF, reordered float64 attributes and uint32 counts");
    for (auto points : {std::array<Vec3,3>{{{0,0,0},{1,0,0},{1,1e-30f,0}}},
                        std::array<Vec3,3>{{{1e30f,1e30f,0},{0,0,0},{1,2,0}}}}) {
        auto narrow = fixture(false); const auto start = narrow.find("end_header\n")+11;
        std::string coordinates;
        for (auto p : points) { little(coordinates,p.x); little(coordinates,p.y); little(coordinates,p.z); }
        narrow.replace(start,coordinates.size(),coordinates); write(path,narrow);
        check(load_ply(path,{.discard_degenerate=true}).triangles.size() == 1,"discard has no area epsilon or cancellation loss");
    }
}
void chunked_loading(const std::filesystem::path &path) {
    constexpr unsigned count = 90000;
    std::string bytes = "ply\nformat binary_little_endian 1.0\nelement vertex "+std::to_string(count)+
        "\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    for (unsigned i = 0; i < count; ++i) {
        const auto p = positions[i%3]; little(bytes,p.x); little(bytes,p.y); little(bytes,p.z);
    }
    bytes += char(3); for (unsigned i = count-3; i < count; ++i) little(bytes,i);
    write(path,bytes);
    const auto mesh = load_ply(path);
    check(mesh.vertices.size() == count && mesh.triangles[0][2] == count-1 && mesh.vertices.back().position.y == 3,
          "streaming retains final partial chunk and global vertex indices");
}
void malformed(const std::filesystem::path &path) {
    const auto valid = fixture();
    auto bad = [&](std::string bytes) { write(path,bytes); rejects([&] { (void)load_ply(path); },"malformed PLY accepted"); };
    bad(valid.substr(0,valid.size()-1)); bad(valid+"unexpected");
    for (const auto &[from,to] : std::array<std::pair<std::string,std::string>,7>{{
        {"binary_little_endian","ascii"}, {"vertex 3","vertex 4294967295"},
        {"property float z","property float x"}, {"property float nz\n",""},
        {"property float v\n",""}, {"property float x","property int x"}, {"vertex_indices","unknown"}}}) {
        auto text = valid; text.replace(text.find(from),from.size(),to); bad(text);
    }
    auto indices = valid; indices.replace(indices.size()-4,4,std::string(4,char(255))); bad(indices);
    auto count = valid; count[count.size()-13] = 4; bad(count);
    auto nan = valid; std::string bits; little(bits,std::numeric_limits<float>::quiet_NaN());
    nan.replace(nan.find("end_header\n")+11,4,bits); bad(nan);
    bad("ply\ncomment "+std::string(65536,'x'));
}
void scene_integration(const std::filesystem::path &directory) {
    std::ifstream source(std::filesystem::path(SOWILO_SOURCE_DIR)/"scenes/cornell_box/scene.json");
    auto json = nlohmann::json::parse(source);
    const auto id = json["geometry"][0]["id"];
    json["geometry"][0] = {{"id",id},{"type","ply"},{"filename","mesh.ply"},{"normal","source_weighted"},{"degenerate","discard"}};
    write(directory/"mesh.ply",fixture(true,true)); write(directory/"scene.json",json.dump());
    const auto scene = load_scene(directory/"scene.json");
    check(scene.meshes[0].triangles.size() == 1 && scene.meshes[0].preserve_normal_magnitude,"native scene selects explicit PLY options");
    json["geometry"][0]["uv"] = "triangle";
    json["instances"][0]["orientation"] = "source"; json["instances"][0]["reverse_orientation"] = true;
    write(directory/"scene.json",json.dump());
    const auto oriented = load_scene(directory/"scene.json");
    check(oriented.meshes[0].triangle_uvs && oriented.instances[0].source_orientation && oriented.instances[0].reverse_orientation,
          "source orientation and missing UV options parsed");
    json["instances"][0]["orientation"] = "unknown"; write(directory/"scene.json",json.dump());
    rejects([&] { (void)load_scene(directory/"scene.json"); },"unknown orientation rejected");
    json["instances"][0]["orientation"] = "source";
    json["geometry"][0]["uv"] = "unknown"; write(directory/"scene.json",json.dump());
    rejects([&] { (void)load_scene(directory/"scene.json"); },"unknown missing UV mode rejected");
    json["geometry"][0]["uv"] = "triangle";
    json["geometry"][0]["degenerate"] = "repair"; write(directory/"scene.json",json.dump());
    rejects([&] { (void)load_scene(directory/"scene.json"); },"unknown degeneracy policy rejected");
}
} // namespace
int main() {
    try {
        TemporaryDirectory directory;
        loading(directory.path/std::filesystem::path{u8"树.ply"}); malformed(directory.path/"mesh.ply");
        chunked_loading(directory.path/"chunked.ply"); scene_integration(directory.path);
        std::cout << checks << " PLY checks passed\n"; return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
