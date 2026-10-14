#pragma once
#include <cctype>
#include <cwctype>
#include <filesystem>
#include <string>
#include <system_error>

namespace sowilo {
// A file name is one non-empty component, never a directory or root.
[[nodiscard]] inline bool is_file_name(const std::filesystem::path &path) {
    return !path.empty() && !path.has_root_path() && !path.has_parent_path() && !path.filename().empty() &&
           path != "." && path != "..";
}

// Compare locations even when the final components do not exist. Windows
// comparisons conservatively ignore case; normalized spellings stay internal.
[[nodiscard]] inline bool paths_alias(const std::filesystem::path &a, const std::filesystem::path &b) {
    const auto normalize = [](const std::filesystem::path &path) {
        const auto absolute = std::filesystem::absolute(path);
        std::error_code error;
        auto result = std::filesystem::weakly_canonical(absolute, error);
        if (error) result = absolute.lexically_normal();
#ifdef _WIN32
        auto text = result.native();
        for (auto &character : text) character = static_cast<wchar_t>(std::towlower(character));
        result = text;
#endif
        return result;
    };
    if (normalize(a) == normalize(b)) return true;
    std::error_code error;
    return std::filesystem::equivalent(a, b, error) && !error;
}

// A proposed file must not occupy any of another path's parent directories.
[[nodiscard]] inline bool file_is_parent(const std::filesystem::path &file, const std::filesystem::path &child) {
    auto parent = std::filesystem::absolute(child).parent_path();
    while (!parent.empty()) {
        if (paths_alias(file, parent)) return true;
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
    return false;
}

// ctype classification is defined on unsigned char, not on a possibly negative char.
[[nodiscard]] inline std::string ascii_lowercase(std::string text) {
    for (auto &character : text)
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    return text;
}

// JSON and log records use UTF-8 and portable separators on every platform.
[[nodiscard]] inline std::string utf8_path(const std::filesystem::path &path) {
    const auto bytes = path.generic_u8string();
    return {bytes.begin(), bytes.end()};
}
} // namespace sowilo
