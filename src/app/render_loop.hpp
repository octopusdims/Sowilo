#pragma once
#include "renderer/session.hpp"
#include <chrono>
#include <functional>
#include <optional>
#include <cstdint>

namespace sowilo {
inline constexpr double render_batch_budget(bool preview) { return preview ? 16. : 100.; }
struct SessionCallbacks {
    std::function<void(std::uint32_t)> submit;
    // Returns successful backend completion, waking early when ready; no result on timeout.
    std::function<std::optional<BatchStatistics>(std::chrono::milliseconds)> wait;
    std::function<bool()> cancelled;
    // False requests cancellation; called even while sampling is in flight.
    std::function<bool()> poll_events;
    std::function<bool()> present;
    std::function<void(const BatchStatistics &)> completed;
    std::function<void(std::uint32_t, bool force)> progress;
    std::function<void(std::uint32_t, double elapsed_ms)> presented;
    // Optional final-frame retry hooks. Hidden windows do not delay completion.
    std::function<bool()> presentation_visible;
    std::function<void(std::chrono::milliseconds)> idle;
    // Progressive integrators with global iteration state may require a smaller batch.
    std::uint32_t max_batch_size{AutoBatchPolicy::max_samples};
};
struct SessionResult {
    std::uint32_t submitted_spp{}, completed_spp{}, displayed_spp{};
    bool cancelled{};
};
// The session alone schedules work. Observers cannot alter the batch policy.
class RenderLoop {
  public:
    using Clock = std::chrono::steady_clock;
    using Now = std::function<Clock::time_point()>;
    static constexpr auto poll_interval = std::chrono::milliseconds{5};
    static constexpr auto progress_interval = std::chrono::milliseconds{100};
    static constexpr double preview_hz = 30.;
    static constexpr auto final_present_budget = std::chrono::milliseconds{500};
    static constexpr unsigned final_present_max_attempts = 100;
    RenderLoop(std::uint32_t target, bool preview, SessionCallbacks, Now now = Clock::now);
    [[nodiscard]] SessionResult run();

  private:
    std::uint32_t target_;
    bool preview_;
    SessionCallbacks callbacks_;
    Now now_;
};
} // namespace sowilo
