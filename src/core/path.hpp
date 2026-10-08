#pragma once
#include <filesystem>
#include <string>

namespace sowilo {
// JSON and log records use UTF-8 and portable separators on every platform.
[[nodiscard]] inline std::string utf8_path(const std::filesystem::path &path) {
    const auto bytes = path.generic_u8string();
    return {bytes.begin(), bytes.end()};
}
} // namespace sowilo
