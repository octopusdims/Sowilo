#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>

namespace sowilo {
struct ProgressState {
    std::uint32_t completed{}, target{};
    double elapsed{}, fraction{};
    std::optional<double> eta;
};
class Progress {
public:
    using Clock = std::chrono::steady_clock;
    using Now = std::function<Clock::time_point()>;
    Progress(std::ostream &, bool interactive, bool disabled, Now now = Clock::now);
    void start(std::uint32_t target);
    void update(std::uint32_t completed, bool force = false);
    void finish(std::uint32_t completed);
    [[nodiscard]] ProgressState state() const;
private:
    std::ostream &out_;
    bool interactive_, disabled_, active_{}, painted_{};
    Now now_;
    Clock::time_point start_{}, last_{};
    std::uint32_t completed_{}, target_{};
};
[[nodiscard]] bool progress_disabled();
[[nodiscard]] bool interactive_stderr();
} // namespace sowilo
