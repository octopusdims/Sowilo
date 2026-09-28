#include "app/progress.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace sowilo {
Progress::Progress(std::ostream &out, bool interactive, bool disabled, Now now)
    : out_(out), interactive_(interactive), disabled_(disabled), now_(std::move(now)) {}
void Progress::start(std::uint32_t target) {
    if (!target) throw std::invalid_argument("progress target must be positive");
    target_ = target;
    completed_ = 0;
    active_ = true;
    painted_ = false;
    start_ = now_();
    update(0, true);
}
ProgressState Progress::state() const {
    ProgressState result{completed_,
                         target_,
                         std::max(0., std::chrono::duration<double>(now_() - start_).count()),
                         target_ ? static_cast<double>(completed_) / target_ : 0.,
                         {}};
    if (completed_) result.eta = result.elapsed * (target_ - completed_) / completed_;
    return result;
}
void Progress::update(std::uint32_t completed, bool force) {
    if (!active_) return;
    const auto next = std::max(completed_, std::min(completed, target_));
    if (!force && painted_ && next == completed_) return;
    completed_ = next;
    if (disabled_) return;
    const auto value = state();
    std::ostringstream line;
    constexpr unsigned width = 32;
    const auto position = static_cast<unsigned>(value.fraction * width);
    line << '[';
    for (unsigned i = 0; i < width; ++i)
        line << (i < position ? '=' : (i == position && completed_ < target_ ? '>' : ' '));
    line << "] " << completed_ << '/' << target_ << " SPP | " << std::fixed << std::setprecision(1)
         << value.fraction * 100. << "% | elapsed " << value.elapsed << "s | ETA ";
    if (value.eta)
        line << *value.eta << 's';
    else
        line << "--";
    if (interactive_)
        out_ << '\r' << line.str() << "      ";
    else
        out_ << line.str() << '\n';
    out_.flush();
    painted_ = true;
}
void Progress::finish(std::uint32_t completed) {
    if (!active_) return;
    update(completed);
    if (!disabled_ && interactive_) out_ << '\n' << std::flush;
    active_ = false;
}
bool progress_disabled() {
    const char *value = std::getenv("SOWILO_NO_PROGRESS");
    return value && *value && std::string_view(value) != "0";
}
bool interactive_stderr() {
#ifdef _WIN32
    return _isatty(2) != 0;
#else
    return isatty(2) != 0;
#endif
}
} // namespace sowilo
