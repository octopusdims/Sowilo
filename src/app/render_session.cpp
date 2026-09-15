#include "app/render_session.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace sowilo {
void AutoBatchPolicy::observe(const BatchStatistics &batch) {
    previous_ = std::clamp(batch.sample_count, 1u, max_samples);
    const auto value = batch.sample_count ? batch.elapsed_ms / batch.sample_count : 0.;
    if (!batch.sample_count || !std::isfinite(value) || value <= 0.) {
        sample_ms_.reset();
        return;
    }
    sample_ms_ = sample_ms_ ? (1. - smoothing) * *sample_ms_ + smoothing * value : value;
}
std::uint32_t AutoBatchPolicy::next(std::uint32_t remaining) const {
    if (!remaining) return 0;
    if (!sample_ms_) return 1;
    const auto estimate = static_cast<std::uint32_t>(std::clamp(std::floor(budget_ms_ / *sample_ms_), 1., double(max_samples)));
    return std::min({estimate, remaining, previous_ * 2u});
}
RenderSession::RenderSession(std::uint32_t target, bool preview, SessionCallbacks callbacks, Now now, Sleep sleep)
    : target_{target}, preview_{preview}, callbacks_{std::move(callbacks)}, now_{std::move(now)}, sleep_{std::move(sleep)} {
    if (!target_ || !callbacks_.submit || !callbacks_.poll || !now_ || (preview_ && !callbacks_.present))
        throw std::invalid_argument("render session requires a target, renderer and optional preview presenter");
    if (!sleep_) sleep_ = [](auto duration) { std::this_thread::sleep_for(duration); };
}
SessionResult RenderSession::run() {
    SessionResult result;
    AutoBatchPolicy policy{preview_};
    const auto start = now_();
    auto progress_time = start;
    auto next_present = start;
    const auto present_interval = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>{1. / preview_hz});
    const auto check_stop = [&] {
        if (callbacks_.poll_events && !callbacks_.poll_events()) result.cancelled = true;
        if (callbacks_.cancelled && callbacks_.cancelled()) result.cancelled = true;
    };
    if (callbacks_.progress) callbacks_.progress(0, true);
    while (result.completed_spp < target_) {
        check_stop();
        if (result.cancelled) break;
        const auto count = policy.next(target_ - result.completed_spp);
        callbacks_.submit(count);
        result.submitted_spp += count;
        std::optional<BatchStatistics> batch;
        for (;;) {
            check_stop();
            batch = callbacks_.poll();
            if (batch) break;
            sleep_(poll_interval);
        }
        if (batch->first_sample != result.completed_spp || batch->sample_count != count ||
            batch->completed_spp != result.submitted_spp)
            throw std::logic_error("renderer returned an inconsistent completed sample range");
        result.completed_spp = batch->completed_spp;
        policy.observe(*batch);
        if (callbacks_.completed) callbacks_.completed(*batch);
        check_stop();
        const auto now = now_();
        if (callbacks_.progress && now - progress_time >= progress_interval && result.completed_spp < target_) {
            callbacks_.progress(result.completed_spp, false);
            progress_time = now_();
        }
        if (preview_ && !result.cancelled &&
            (!result.displayed_spp || result.completed_spp == target_ || now_() >= next_present)) {
            if (callbacks_.present()) {
                result.displayed_spp = result.completed_spp;
                const auto presented = now_();
                next_present = presented + present_interval;
                if (callbacks_.presented) callbacks_.presented(result.displayed_spp,
                    std::chrono::duration<double, std::milli>(presented - start).count());
            }
        }
        if (result.cancelled) break;
    }
    if (callbacks_.progress) callbacks_.progress(result.completed_spp, true);
    return result;
}
} // namespace sowilo
