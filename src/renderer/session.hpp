#pragma once
#include "renderer/batch_policy.hpp"
#include <cstdint>

namespace sowilo {
// CPU scheduling state. Completion is accepted from the execution owner;
// window events, presentation cadence and displayed progress belong to app.
class RenderSessionState {
    std::uint32_t target_, submitted_{}, completed_{}, pending_count_{};
    bool stopped_{};
    AutoBatchPolicy policy_;

  public:
    RenderSessionState(std::uint32_t target, double budget_ms);
    [[nodiscard]] std::uint32_t next_batch_count() const;
    void note_submitted(std::uint32_t count);
    void note_completed(const BatchStatistics &batch);
    void request_stop() { stopped_ = true; }
    [[nodiscard]] bool cancelled() const { return stopped_; }
    [[nodiscard]] std::uint32_t submitted_spp() const { return submitted_; }
    [[nodiscard]] std::uint32_t completed_spp() const { return completed_; }
};
} // namespace sowilo
