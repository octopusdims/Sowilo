#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace sowilo {
// Repeated operation durations are wall time; nested/parallel intervals overlap.
class StartupMetrics {
  public:
    struct Snapshot {
        std::map<std::string, double> cpu_ms, gpu_ms;
        std::map<std::string, std::uint64_t> counts;
    };

  private:
    mutable std::mutex mutex_;
    Snapshot values_;

  public:
    void cpu(std::string_view name, double ms) {
        std::scoped_lock lock{mutex_};
        values_.cpu_ms[std::string(name)] += ms;
    }
    void gpu(std::string_view name, double ms) {
        std::scoped_lock lock{mutex_};
        values_.gpu_ms[std::string(name)] += ms;
    }
    void count(std::string_view name, std::uint64_t n = 1) {
        std::scoped_lock lock{mutex_};
        values_.counts[std::string(name)] += n;
    }
    void peak(std::string_view name, std::uint64_t n) {
        std::scoped_lock lock{mutex_};
        auto &v = values_.counts[std::string(name)];
        v = std::max(v, n);
    }
    [[nodiscard]] Snapshot snapshot() const {
        std::scoped_lock lock{mutex_};
        return values_;
    }
};
class StartupTimer {
    StartupMetrics *metrics_;
    std::string_view name_;
    std::chrono::steady_clock::time_point start_;

  public:
    StartupTimer(StartupMetrics *metrics, std::string_view name)
        : metrics_(metrics), name_(name),
          start_(metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    void finish() {
        if (!metrics_) return;
        auto *metrics = std::exchange(metrics_, nullptr);
        metrics->cpu(name_,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count());
    }
    ~StartupTimer() {
        try {
            finish();
        } catch (...) {
        }
    }
    StartupTimer(const StartupTimer &) = delete;
    StartupTimer &operator=(const StartupTimer &) = delete;
    StartupTimer(StartupTimer &&) = delete;
    StartupTimer &operator=(StartupTimer &&) = delete;
};
} // namespace sowilo
