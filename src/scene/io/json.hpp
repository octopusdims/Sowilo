#pragma once
#include "core/error.hpp"
#include "core/math.hpp"
#include "core/path.hpp"
#include "core/spectral_curve.hpp"
#include "core/startup_metrics.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace sowilo::scene_io {
using Json = nlohmann::json;
using Names = std::unordered_map<std::string, std::uint32_t>;
[[noreturn]] void fail(const std::string &where, const std::string &message);
template <typename Error = std::invalid_argument, typename Work>
decltype(auto) guarded(Work work, const std::string &where) {
    try {
        return work();
    } catch (const Error &error) {
        fail(where, error.what());
    }
}

[[nodiscard]] Json read_document(const std::filesystem::path &source, const std::string &root, StartupMetrics *metrics);
bool nano_vdb_grid(const std::filesystem::path &path, const std::string &where);
void fields(const Json &value, std::initializer_list<std::string_view> allowed, const std::string &where);
const Json &required(const Json &value, std::string_view key, const std::string &where);
float number(const Json &value, const std::string &where);
float scalar(const Json &value, std::string_view key, float fallback, const std::string &where);
std::string text(const Json &value, const std::string &where);
std::string word(const Json &value, std::string_view key, const std::string &where);
bool flag(const Json &value, std::string_view key, bool fallback, const std::string &where);
template <std::size_t N> std::array<float, N> array(const Json &value, const std::string &where) {
    if (!value.is_array() || value.size() != N) fail(where, "expected array of " + std::to_string(N) + " numbers");
    std::array<float, N> result;
    for (std::size_t i = 0; i < N; ++i) result[i] = number(value[i], where + "/" + std::to_string(i));
    return result;
}
Vec3 vec3(const Json &value, const std::string &where);
Vec2 vec2(const Json &value, const std::string &where);
Vec3 color(const Json &value, const std::string &where, bool reflectance);
SpectralCurve spectral_curve(const Json &value, const std::string &where);
const Json &list(const Json &value, std::string_view key, const std::string &where);
void insert(Names &names, const std::string &name, std::size_t size, const std::string &where);
std::uint32_t reference(const Names &names, const std::string &name, const std::string &where);
std::filesystem::path asset_path(const std::filesystem::path &scene, const Json &value, const std::string &where);
Mat4 scale_matrix(Vec3 value);
Mat4 transform(const Json &value, const std::string &where);
struct ScaledTransform {
    Mat4 forward = runes::identity_matrix<4>(), inverse = runes::identity_matrix<4>();
};
ScaledTransform unit_scaled_transform(const Json &value, float unit, const std::string &where);
} // namespace sowilo::scene_io
