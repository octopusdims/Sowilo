#pragma once
#include <chrono>
#include <exception>
#include <functional>
#include <optional>
#include <string_view>

namespace sowilo {
using PreparationObserver = std::function<void(std::string_view, std::optional<double>, bool)>;
// A missing duration starts a phase. Destruction also reports interrupted phases
// during exception unwinding, retaining preparation timings on render failure.
class PreparationPhase {
    const PreparationObserver &observer_;
    std::string_view name_;
    std::chrono::steady_clock::time_point start_;
    int exceptions_ = std::uncaught_exceptions();
    bool finished_{};

  public:
    PreparationPhase(const PreparationObserver &observer, std::string_view name)
        : observer_(observer), name_(name), start_(std::chrono::steady_clock::now()) {
        if (observer_) observer_(name_, std::nullopt, false);
    }
    void finish() {
        if (finished_) return;
        finished_ = true;
        if (observer_)
            observer_(name_,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count(),
                      std::uncaught_exceptions() > exceptions_);
    }
    ~PreparationPhase() {
        try {
            finish();
        } catch (...) {
        }
    }
    PreparationPhase(const PreparationPhase &) = delete;
    PreparationPhase &operator=(const PreparationPhase &) = delete;
    PreparationPhase(PreparationPhase &&) = delete;
    PreparationPhase &operator=(PreparationPhase &&) = delete;
};
} // namespace sowilo
