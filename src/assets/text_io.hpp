#pragma once
#include "core/error.hpp"

#include <sstream>
#include <string>

namespace sowilo::detail {

inline std::string strip_comment_and_trim(std::string line) {
    if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return line.substr(first, line.find_last_not_of(" \t\r\n") - first + 1);
}

inline void reject_extra_tokens(std::istringstream &stream, const std::string &where) {
    std::string extra;
    if (stream >> extra) throw SceneError(where + ": unexpected extra data");
}

} // namespace sowilo::detail
