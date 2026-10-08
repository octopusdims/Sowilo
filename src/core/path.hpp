#pragma once
#include <filesystem>
#include <string>

namespace sowilo {
// A file name is one non-empty component, never a directory or root.
[[nodiscard]] inline bool is_file_name(const std::filesystem::path &path) {
    return !path.empty() && !path.has_root_path() && !path.has_parent_path() && !path.filename().empty() &&
           path != "." && path != "..";
}

// JSON and log records use UTF-8 and portable separators on every platform.
[[nodiscard]] inline std::string utf8_path(const std::filesystem::path &path) {
    const auto bytes = path.generic_u8string();
    return {bytes.begin(), bytes.end()};
}
} // namespace sowilo
