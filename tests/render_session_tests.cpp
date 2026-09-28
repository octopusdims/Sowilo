#include "app/render_session.hpp"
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
    AutoBatchPolicy policy{true};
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
    AutoBatchPolicy smooth{false};
    smooth.observe({0, 16, 16, 0, {}, 160.});  // 10 ms/sample
    smooth.observe({16, 16, 32, 0, {}, 320.}); // EWMA = 12.5
    check(smooth.next(100) == 8, "wrong smoothing or headless budget");
    AutoBatchPolicy interactive{true};
    interactive.observe({0, 8, 8, 0, {}, 64.});
    check(interactive.next(100) == 2, "wrong preview budget");
}
struct Fake {
    RenderSession::Clock::time_point time{}, ready{};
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
                    if (fail) throw std::runtime_error("GPU failure");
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
        RenderSession session{target, preview, std::move(callbacks), [&] { return time; }};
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
    check(visible.image_times.front() == 1., "first frame waited beyond GPU completion");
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
    rejects([&] { RenderSession invalid{0, false, {}}; });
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
} // namespace
int main() {
    try {
        policy_tests();
        cadence_tests();
        cancellation_and_failure_tests();
        drawable_tests();
        std::cout << "Automatic scheduling, UI polling, preview cadence, cancellation and failures passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
