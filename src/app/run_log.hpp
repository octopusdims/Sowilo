#pragma once
#include <filesystem>
#include <fstream>
#include <iosfwd>
#include <string_view>

namespace sowilo {
class RunLog {
  public:
    explicit RunLog(std::ostream &errors);
    RunLog(std::ostream &errors, std::ostream &sink);
    void open(const std::filesystem::path &);
    void record(std::string_view level, std::string_view category, std::string_view message);

  private:
    std::ostream &errors_;
    std::ofstream file_;
    std::ostream *sink_{};
    std::filesystem::path path_;
    bool failed_{};
};
} // namespace sowilo
