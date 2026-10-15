#include "renderer/session.hpp"
#include <stdexcept>

namespace sowilo {
RenderSessionState::RenderSessionState(std::uint32_t target, double budget_ms) : target_(target), policy_(budget_ms) {
    if (!target) throw std::invalid_argument("render session requires a positive sample target");
}
std::uint32_t RenderSessionState::next_batch_count() const {
    if (stopped_ || pending_count_) return 0;
    return policy_.next(target_ - completed_);
}
void RenderSessionState::note_submitted(std::uint32_t count) {
    if (stopped_ || pending_count_ || !count || count > target_ - submitted_)
        throw std::logic_error("invalid session submission");
    pending_count_ = count;
    submitted_ += count;
}
void RenderSessionState::note_completed(const BatchStatistics &batch) {
    if (!pending_count_ || batch.first_sample != completed_ || batch.sample_count != pending_count_ ||
        batch.completed_spp != submitted_)
        throw std::logic_error("renderer returned an inconsistent completed sample range");
    completed_ = batch.completed_spp;
    pending_count_ = 0;
    policy_.observe(batch);
}
} // namespace sowilo
