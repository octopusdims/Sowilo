#include "app/run_log.hpp"
#include "core/path.hpp"
#include <chrono>
#include <ctime>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace sowilo {
namespace {
std::string clean(std::string_view value) {
    std::string text;
    for (const unsigned char c : value) {
        if (c == '\n')
            text += "\\n";
        else if (c == '\r')
            text += "\\r";
        else if (c >= 32 && c != 127)
            text += static_cast<char>(c);
    }
    return text;
}
std::string timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &time);
#else
    gmtime_r(&time, &utc);
#endif
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::ostringstream result;
    result << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms << 'Z';
    return result.str();
}
} // namespace
RunLog::RunLog(std::ostream &errors) : errors_(errors) {}
RunLog::RunLog(std::ostream &errors, std::ostream &sink) : errors_(errors), sink_(&sink), path_("<stream>") {}
void RunLog::open(const std::filesystem::path &path) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    path_ = path;
    failed_ = false;
    file_.open(path, std::ios::binary | std::ios::trunc);
    if (!file_) throw std::runtime_error("cannot open log: " + utf8_path(path));
    sink_ = &file_;
}
void RunLog::record(std::string_view level, std::string_view category, std::string_view message) {
    if (!sink_ || failed_) return;
    try {
        *sink_ << timestamp() << " [" << clean(level) << "] [" << clean(category) << "] " << clean(message) << '\n';
        sink_->flush();
    } catch (const std::ios_base::failure &) {
        failed_ = true;
    }
    if (failed_ || !*sink_) {
        failed_ = true;
        errors_ << "\n[ERROR] [log] failed to write " << utf8_path(path_) << "; continuing without file logging\n"
                << std::flush;
        if (file_.is_open()) file_.close();
    }
}
} // namespace sowilo
