#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sowilo {

class SceneError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

inline std::uint32_t checked_index(std::size_t size, const std::string &where) {
    if (size >= std::numeric_limits<std::uint32_t>::max())
        throw SceneError(where + ": too many records for uint32 indices");
    return static_cast<std::uint32_t>(size);
}

} // namespace sowilo
