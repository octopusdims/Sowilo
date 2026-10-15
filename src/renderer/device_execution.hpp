#pragma once
#include "core/runes.hpp"
#include <chrono>
#include <utility>

namespace sowilo::render_device {
// Compile and submit recorded compute work. ready() and wait_for() also
// become true when a batch fails, so sample counts must follow wait()'s status.
template <class Kernel>
auto compile_recorded(const runes::Device &device, Kernel &&kernel, runes::CompileOptions options = {}) {
    return check_gpu(device.compile(std::forward<Kernel>(kernel), options));
}
inline runes::Submission submit_commands(const runes::Device &device, runes::CommandEncoder commands) {
    return check_gpu(device.submit(std::move(commands)));
}
inline bool completion_published(const runes::Submission &submission, std::chrono::nanoseconds timeout) {
    return submission.wait_for(timeout);
}
inline runes::SubmissionProfile require_success(const runes::Submission &submission) {
    check_gpu(submission.wait());
    return check_gpu(submission.profile());
}
template <class Buffer> auto download_buffer(const Buffer &buffer) { return check_gpu(buffer.download()); }
} // namespace sowilo::render_device
