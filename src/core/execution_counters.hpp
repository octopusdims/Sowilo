#pragma once
#include "core/runes.hpp"
#include <runes/dsl.hpp>

namespace sowilo::gpu {
// Per-dispatch, per-pixel execution counts. These deliberately include replayed
// work; accepted inverse estimates are reported separately by the scheduler.
struct ExecutionCounters {
    static constexpr unsigned count = 16u;
    runes::BufferReadWrite<std::uint32_t> buffer;
    runes::UInt base;
    void add(runes::UInt index) const {
        const auto previous = buffer.atomic_fetch_add(base + index, 1u);
        runes::if_(previous == ~0u, [&] { buffer.write(base + 15u, 1u); });
    }
};
} // namespace sowilo::gpu
