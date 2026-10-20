#include "app/render_loop.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace sowilo;
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <typename F> void rejects(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid session operation succeeded");
}
void policy_tests() {
    rejects([] { AutoBatchPolicy invalid{0.}; });
    rejects([] { AutoBatchPolicy invalid{std::numeric_limits<double>::infinity()}; });
    AutoBatchPolicy policy{16.};
    check(policy.next(100) == 1 && policy.next(0) == 0, "initial submission is not one sample");
    for (unsigned n : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
        policy.observe({0, n, n, 0, {}, n * .01});
        check(policy.next(100) == std::min(n * 2, 64u), "growth or upper bound violated");
    }
    check(policy.next(3) == 3, "tail exceeded target");
    policy.observe({0, 64, 64, 0, {}, 64000.});
    check(policy.next(100) == 1, "scheduler failed to shrink immediately");
    for (double invalid :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        policy.observe({0, 64, 64, 0, {}, invalid});
        check(policy.next(100) == 1, "invalid timing did not fall back to one");
    }
    policy.observe({0, 0, 0, 0, {}, 1.});
    check(policy.next(100) == 1, "empty timing observation was accepted");
    AutoBatchPolicy smooth{100.};
    smooth.observe({0, 16, 16, 0, {}, 160.});  // 10 ms/sample
    smooth.observe({16, 16, 32, 0, {}, 320.}); // EWMA = 12.5
    check(smooth.next(100) == 8, "wrong smoothing or headless budget");
    AutoBatchPolicy interactive{16.};
    interactive.observe({0, 8, 8, 0, {}, 64.});
    check(interactive.next(100) == 2, "wrong preview budget");
    RenderSessionState state{3, 16.};
    state.note_submitted(1);
    check(state.next_batch_count() == 0 && state.completed_spp() == 0, "pending session advanced");
    rejects([&] { state.note_submitted(1); });
    rejects([&] { state.note_completed({0, 2, 2}); });
    check(state.completed_spp() == 0, "invalid completion advanced progress");
    state.request_stop();
    state.note_completed({0, 1, 1});
    check(state.cancelled() && state.completed_spp() == 1 && state.next_batch_count() == 0,
          "stop failed to drain the submitted batch");
    rejects([&] { state.note_submitted(1); });
}
struct Fake {
    RenderLoop::Clock::time_point time{}, ready{};
    unsigned completed{}, pending{}, event_calls{}, pending_events{}, waits{}, presents{};
    bool stop{}, visible{true}, fail{}, quiet{}, stop_in_flight{};
    double per_sample_ms{1.};
    std::vector<unsigned> counts, images, progress;
    std::vector<double> image_times, progress_times;

    SessionCallbacks callbacks() {
        return {.submit =
                    [&](unsigned n) {
                        check(!pending, "overlapping submissions");
                        pending = n;
                        counts.push_back(n);
                        ready = time + std::chrono::microseconds{static_cast<long long>(n * per_sample_ms * 1000)};
                    },
                .wait = [&](auto timeout) -> std::optional<BatchStatistics> {
                    check(pending > 0, "wait without pending work");
                    check(timeout == std::chrono::milliseconds{5}, "wrong event timeout");
                    ++waits;
                    time = std::min(ready, time + timeout);
                    if (time < ready) return {};
                    if (fail) throw std::runtime_error("submission failure");
                    const auto n = pending, first = completed;
                    pending = 0;
                    completed += n;
                    return BatchStatistics{first, n, completed, 0, {}, n * per_sample_ms};
                },
                .cancelled = [&] { return stop; },
                .poll_events =
                    [&] {
                        ++event_calls;
                        if (pending) {
                            ++pending_events;
                            if (stop_in_flight) stop = true;
                        }
                        return true;
                    },
                .present =
                    [&] {
                        check(!pending, "displayed in-flight sums");
                        ++presents;
                        return visible;
                    },
                .completed = [&](const auto &s) { check(s.completed_spp == completed, "published before validation"); },
                .progress =
                    [&](unsigned n, bool) {
                        if (!quiet) {
                            progress.push_back(n);
                            progress_times.push_back(ms());
                        }
                    },
                .presented =
                    [&](unsigned n, double t) {
                        images.push_back(n);
                        image_times.push_back(t);
                    }};
    }
    double ms() const { return std::chrono::duration<double, std::milli>(time.time_since_epoch()).count(); }
    SessionResult run(unsigned target, bool preview, SessionCallbacks callbacks) {
        RenderLoop session{target, preview, std::move(callbacks), [&] { return time; }};
        return session.run();
    }
    SessionResult run(unsigned target, bool preview) { return run(target, preview, callbacks()); }
};
void cadence_tests() {
    Fake visible;
    const auto result = visible.run(500, true);
    check(result.completed_spp == 500 && result.submitted_spp == 500 && result.displayed_spp == 500 &&
              !result.cancelled,
          "incorrect final result");
    check(visible.images.front() == 1 && visible.images.back() == 500, "first or final preview missing");
    for (std::size_t i = 1; i + 1 < visible.image_times.size(); ++i)
        check(visible.image_times[i] - visible.image_times[i - 1] >= 1000. / 30. - 1e-5, "preview exceeded 30 Hz");
    check(visible.images.size() < visible.counts.size() && visible.pending_events > 0 && visible.waits > 0,
          "display not throttled or events blocked");
    check(visible.progress.front() == 0 && visible.progress.back() == 500, "progress endpoints missing");
    for (std::size_t i = 1; i + 1 < visible.progress_times.size(); ++i)
        check(visible.progress_times[i] - visible.progress_times[i - 1] >= 100., "progress exceeded 10 Hz");
    check(visible.image_times.front() == 1., "first frame waited beyond submission completion");
    check(visible.ms() == 500., "completion waiting inserted idle time");
    Fake fast;
    fast.per_sample_ms = .1;
    (void)fast.run(100, false);
    check(std::abs(fast.ms() - 10.) < 1e-6, "sub-millisecond work waited until event deadline");
    Fake quiet;
    quiet.quiet = true;
    (void)quiet.run(500, true);
    check(visible.counts == quiet.counts && visible.images == quiet.images && quiet.progress.empty(),
          "quiet flag altered scheduling");
    Fake final;
    (void) final.run(4, true);
    check(final.images == std::vector<unsigned>{1, 4} &&
              final.image_times.back() - final.image_times.front() < 1000. / 30.,
          "final frame did not bypass preview throttle");
    Fake slow;
    slow.per_sample_ms = 120.;
    (void)slow.run(3, true);
    check(slow.images == std::vector<unsigned>{1, 2, 3} && slow.pending_events >= 72,
          "slow samples blocked UI polling");
    Fake no_window;
    (void)no_window.run(20, false);
    check(no_window.presents == 0, "headless session presented");
}
void cancellation_and_failure_tests() {
    Fake early;
    early.stop = true;
    const auto first = early.run(100, true);
    check(first.cancelled && !first.completed_spp && early.counts.empty(), "early cancel submitted work");
    Fake late;
    late.stop_in_flight = true;
    const auto stopped = late.run(100, true);
    check(stopped.cancelled && stopped.completed_spp == 1 && late.counts.size() == 1 && late.images.empty(),
          "cancel failed to drain exactly one submission");
    Fake closing;
    auto close_callbacks = closing.callbacks();
    close_callbacks.poll_events = [&] { return closing.pending == 0; };
    const auto closed = closing.run(100, true, close_callbacks);
    check(closed.cancelled && closed.completed_spp == 1 && closing.counts.size() == 1,
          "window close failed to drain pending work");
    Fake deferred;
    deferred.stop_in_flight = true;
    auto deferred_callbacks = deferred.callbacks();
    deferred_callbacks.cancel_pending = [&] {
        deferred.pending = 0u;
        return true;
    };
    const auto cancelled = deferred.run(100, true, deferred_callbacks);
    check(cancelled.cancelled && cancelled.completed_spp == 0u && cancelled.submitted_spp == 1u &&
              deferred.images.empty() && deferred.waits == 0u,
          "deferred cancellation preserves incomplete status");
    Fake failed;
    failed.fail = true;
    rejects([&] { (void)failed.run(100, true); });
    check(failed.completed == 0 && failed.images.empty(), "failure published invalid samples");
    Fake later_failure;
    auto failure_callbacks = later_failure.callbacks();
    failure_callbacks.completed = [&](const auto &) { later_failure.fail = true; };
    rejects([&] { (void)later_failure.run(100, true, failure_callbacks); });
    check(later_failure.completed == 1 && later_failure.images == std::vector<unsigned>{1},
          "failed submission published a new frame");
    Fake bad_range;
    auto bad_callbacks = bad_range.callbacks();
    bad_callbacks.wait = [wait = bad_callbacks.wait](auto timeout) mutable {
        auto batch = wait(timeout);
        if (batch) ++batch->first_sample;
        return batch;
    };
    rejects([&] { (void)bad_range.run(5, true, bad_callbacks); });
    check(bad_range.images.empty(), "inconsistent completion was displayed");
    rejects([&] { RenderLoop invalid{0, false, {}}; });
}
void drawable_tests() {
    Fake minimized;
    minimized.visible = false;
    const auto hidden = minimized.run(50, true);
    check(hidden.completed_spp == 50 && hidden.displayed_spp == 0, "missing drawable stalled sampling");
    Fake restore;
    restore.visible = false;
    auto callbacks = restore.callbacks();
    callbacks.completed = [&](const auto &s) {
        if (s.completed_spp >= 7) restore.visible = true;
    };
    const auto restored = restore.run(50, true, callbacks);
    check(restored.completed_spp == 50 && restore.images.front() == 7 && restore.images.back() == 50,
          "restore did not use latest completed image");
}
void final_present_retry_tests() {
    constexpr unsigned target = 4;
    Fake reference;
    const auto reference_result = reference.run(target, true);
    check(reference_result.displayed_spp == target, "retry reference did not publish its final image");
    const auto same_sampling = [&](const Fake &f) {
        check(f.counts == reference.counts && f.waits == reference.waits && f.completed == target && !f.pending,
              "final presentation retry changed sampling or waited without pending work");
    };
    const auto retry_callbacks = [target](Fake &f, unsigned &idles, bool advance = true) {
        auto callbacks = f.callbacks();
        callbacks.presentation_visible = [&f] { return f.visible; };
        callbacks.idle = [&f, &idles, advance, target](auto timeout) {
            check(timeout == RenderLoop::poll_interval, "final presentation used a long event sleep");
            check(!f.pending && f.completed == target, "presentation retry idled before final completion");
            ++idles;
            if (advance) f.time += timeout;
        };
        return callbacks;
    };

    Fake transient;
    unsigned transient_idles{}, transient_final_attempts{};
    auto transient_callbacks = retry_callbacks(transient, transient_idles);
    transient_callbacks.present = [&, present = transient_callbacks.present] {
        const auto drawable = present();
        return drawable && (transient.completed != target || ++transient_final_attempts > 2);
    };
    const auto recovered = transient.run(target, true, transient_callbacks);
    same_sampling(transient);
    check(recovered.submitted_spp == target && recovered.completed_spp == target && recovered.displayed_spp == target &&
              !recovered.cancelled,
          "transient drawable failure did not publish the completed final Film");
    check(transient_idles == 2 && transient_final_attempts == 3 && transient.images == reference.images &&
              transient.image_times.front() == reference.image_times.front() &&
              transient.image_times.back() == reference.image_times.back() + 2 * RenderLoop::poll_interval.count(),
          "transient retry published early, duplicated a frame or altered the sampling cadence");

    // Both hooks are required. Older callers and callers supplying only one keep the one-attempt behavior.
    for (unsigned hooks = 0; hooks != 3; ++hooks) {
        Fake legacy;
        unsigned legacy_idles{};
        auto callbacks = legacy.callbacks();
        callbacks.present = [&, present = callbacks.present] { return present() && legacy.completed != target; };
        if (hooks == 1) callbacks.presentation_visible = [&] { return legacy.visible; };
        if (hooks == 2) callbacks.idle = [&](auto) { ++legacy_idles; };
        const auto unchanged = legacy.run(target, true, callbacks);
        same_sampling(legacy);
        check(unchanged.completed_spp == target && unchanged.displayed_spp == 1 && !unchanged.cancelled &&
                  !legacy_idles && legacy.presents == reference.presents && legacy.ms() == reference.ms() &&
                  legacy.images == std::vector<unsigned>{1},
              "missing retry hooks changed the existing one-attempt contract");
    }

    Fake immediate;
    unsigned immediate_idles{};
    const auto immediate_result = immediate.run(target, true, retry_callbacks(immediate, immediate_idles));
    same_sampling(immediate);
    check(immediate_result.displayed_spp == target && !immediate_result.cancelled && !immediate_idles &&
              immediate.presents == reference.presents && immediate.image_times == reference.image_times,
          "successful final presentation inserted retry work");

    Fake hidden;
    hidden.visible = false;
    unsigned hidden_idles{};
    const auto hidden_result = hidden.run(target, true, retry_callbacks(hidden, hidden_idles));
    same_sampling(hidden);
    check(hidden_result.submitted_spp == target && hidden_result.completed_spp == target &&
              !hidden_result.displayed_spp && !hidden_result.cancelled && !hidden_idles && hidden.images.empty() &&
              hidden.ms() == reference.ms(),
          "permanently minimized preview waited or reported an image that was never presented");

    Fake expired;
    unsigned expired_idles{};
    auto expired_callbacks = retry_callbacks(expired, expired_idles);
    expired_callbacks.present = [&, present = expired_callbacks.present] {
        return present() && expired.completed != target;
    };
    // Advance more than the requested interval to model an overslept UI thread and exercise the time bound alone.
    expired_callbacks.idle = [&](auto timeout) {
        check(timeout == RenderLoop::poll_interval && !expired.pending && expired.completed == target,
              "deadline retry slept while sampling was pending");
        ++expired_idles;
        expired.time += std::chrono::milliseconds{50};
    };
    const auto expired_result = expired.run(target, true, expired_callbacks);
    same_sampling(expired);
    check(expired_result.completed_spp == target && expired_result.displayed_spp == 1 && !expired_result.cancelled &&
              expired.images == std::vector<unsigned>{1} && expired_idles == 10 &&
              expired_idles < RenderLoop::final_present_max_attempts &&
              expired.ms() - reference.ms() == RenderLoop::final_present_budget.count(),
          "unavailable final drawable did not honor its elapsed-time budget");

    Fake frozen;
    unsigned frozen_idles{}, frozen_final_attempts{};
    auto frozen_callbacks = retry_callbacks(frozen, frozen_idles, false);
    frozen_callbacks.present = [&, present = frozen_callbacks.present] {
        const auto drawable = present();
        if (frozen.completed == target) ++frozen_final_attempts;
        return drawable && frozen.completed != target;
    };
    const auto frozen_result = frozen.run(target, true, frozen_callbacks);
    same_sampling(frozen);
    check(frozen_result.completed_spp == target && frozen_result.displayed_spp == 1 && !frozen_result.cancelled &&
              frozen_idles == RenderLoop::final_present_max_attempts &&
              frozen_final_attempts == RenderLoop::final_present_max_attempts + 1 && frozen.ms() == reference.ms() &&
              frozen.images == std::vector<unsigned>{1},
          "nonadvancing presentation clock escaped the retry-attempt bound");

    // Stop requests delivered during idle must be observed before another presentation attempt.
    for (unsigned interruption = 0; interruption != 3; ++interruption) {
        Fake interrupted;
        unsigned interrupted_idles{}, interrupted_final_attempts{};
        bool closed{};
        auto callbacks = retry_callbacks(interrupted, interrupted_idles);
        callbacks.present = [&, present = callbacks.present] {
            const auto drawable = present();
            if (interrupted.completed == target) ++interrupted_final_attempts;
            return drawable && interrupted.completed != target;
        };
        callbacks.poll_events = [&, poll = callbacks.poll_events] { return poll() && !closed; };
        callbacks.idle = [&](auto timeout) {
            check(timeout == RenderLoop::poll_interval && !interrupted.pending && interrupted.completed == target,
                  "interrupted presentation retry idled with pending sampling");
            ++interrupted_idles;
            interrupted.time += timeout;
            if (interruption == 0) interrupted.stop = true;
            if (interruption == 1) closed = true;
            if (interruption == 2) interrupted.visible = false;
        };
        const auto stopped = interrupted.run(target, true, callbacks);
        same_sampling(interrupted);
        check(stopped.submitted_spp == target && stopped.completed_spp == target && stopped.displayed_spp == 1 &&
                  stopped.cancelled == (interruption != 2) && interrupted_idles == 1 &&
                  interrupted_final_attempts == 1 && interrupted.images == std::vector<unsigned>{1},
              "cancel, close or minimize during idle was ignored before the next presentation");
    }

    Fake headless;
    unsigned headless_idles{};
    const auto headless_result = headless.run(target, false, retry_callbacks(headless, headless_idles));
    same_sampling(headless);
    check(headless_result.completed_spp == target && !headless_result.displayed_spp && !headless_result.cancelled &&
              !headless_idles && !headless.presents && headless.images.empty() && headless.ms() == reference.ms(),
          "headless rendering performed presentation retry work");
}

} // namespace
int main() {
    try {
        policy_tests();
        cadence_tests();
        cancellation_and_failure_tests();
        drawable_tests();
        final_present_retry_tests();
        std::cout << "Automatic scheduling, UI polling, preview cadence, cancellation and failures passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
