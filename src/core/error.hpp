#pragma once

#include <stdexcept>

namespace sowilo {

class SceneError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

} // namespace sowilo
