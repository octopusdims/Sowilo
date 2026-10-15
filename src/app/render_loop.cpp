#include "app/render_loop.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sowilo {
RenderLoop::RenderLoop(std::uint32_t target, bool preview, SessionCallbacks callbacks, Now now)
    : target_{target}, preview_{preview}, callbacks_{std::move(callbacks)}, now_{std::move(now)} {
    if (!target_ || !callbacks_.submit || !callbacks_.wait || !now_ || (preview_ && !callbacks_.present))
        throw std::invalid_argument("render session requires a target, renderer and optional preview presenter");
}
SessionResult RenderLoop::run() {
    RenderSessionState state{target_, render_batch_budget(preview_)};
    std::uint32_t displayed_spp = 0;
    const auto result = [&] {
        return SessionResult{state.submitted_spp(), state.completed_spp(), displayed_spp, state.cancelled()};
    };
    const auto start = now_();
    auto progress_time = start;
    auto next_present = start;
    const auto present_interval =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>{1. / preview_hz});
    const auto check_stop = [&] {
        if (callbacks_.poll_events && !callbacks_.poll_events()) state.request_stop();
        if (callbacks_.cancelled && callbacks_.cancelled()) state.request_stop();
    };
    const auto present_completed = [&] {
        if (!callbacks_.present()) return false;
        displayed_spp = state.completed_spp();
        const auto presented = now_();
        next_present = presented + present_interval;
        if (callbacks_.presented)
            callbacks_.presented(displayed_spp, std::chrono::duration<double, std::milli>(presented - start).count());
        return true;
    };
    if (callbacks_.progress) callbacks_.progress(0, true);
    while (state.completed_spp() < target_) {
        check_stop();
        if (state.cancelled()) break;
        const auto count = state.next_batch_count();
        callbacks_.submit(count);
        state.note_submitted(count);
        std::optional<BatchStatistics> batch;
        for (;;) {
            check_stop();
            if (state.cancelled() && callbacks_.cancel_pending && callbacks_.cancel_pending()) {
                if (callbacks_.progress) callbacks_.progress(state.completed_spp(), true);
                return result();
            }
            batch = callbacks_.wait(poll_interval);
            if (batch) break;
        }
        state.note_completed(*batch);
        if (callbacks_.completed) callbacks_.completed(*batch);
        check_stop();
        const auto now = now_();
        if (callbacks_.progress && now - progress_time >= progress_interval && state.completed_spp() < target_) {
            callbacks_.progress(state.completed_spp(), false);
            progress_time = now_();
        }
        if (preview_ && !state.cancelled() &&
            (!displayed_spp || state.completed_spp() == target_ || now_() >= next_present))
            present_completed();
        if (state.cancelled()) break;
    }
    // A transient missing drawable at the final completion otherwise has no
    // later session tick. Retry only presentation; completed Film remains fixed.
    if (preview_ && !state.cancelled() && state.completed_spp() == target_ && displayed_spp < state.completed_spp() &&
        callbacks_.presentation_visible && callbacks_.idle) {
        check_stop();
        const auto deadline = now_() + final_present_budget;
        for (unsigned attempt = 0; attempt < final_present_max_attempts && !state.cancelled() &&
                                   callbacks_.presentation_visible() && now_() < deadline;
             ++attempt) {
            callbacks_.idle(poll_interval);
            check_stop();
            if (state.cancelled() || !callbacks_.presentation_visible() || now_() >= deadline) break;
            if (present_completed()) break;
        }
    }
    if (callbacks_.progress) callbacks_.progress(state.completed_spp(), true);
    return result();
}
} // namespace sowilo
