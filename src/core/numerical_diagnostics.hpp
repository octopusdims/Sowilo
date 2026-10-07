#pragma once
#include "core/dsl_math.hpp"
#include "core/numerical_status.hpp"

// Disabled checks do not evaluate arguments or record diagnostic expressions.
#if SOWILO_ENABLE_NUMERICAL_CHECKS
namespace sowilo::gpu {
inline Bool numerical_failure_if(Var<bool> &status, const Bool &failed) {
    status.store(status.load() | failed);
    return failed;
}
inline Bool numerical_failure_if(Var<std::uint32_t> &status, NumericalFailure reason, const Bool &failed) {
    if_(failed, [&] {
        const auto category = reason == NumericalFailure::PathArithmetic ? 0u : volume_failure_flag;
        status.store(status.load() | category | failure_bit(reason));
    });
    return failed;
}
} // namespace sowilo::gpu
#define SOWILO_NUMERICAL_FAILURE_IF(...) ::sowilo::gpu::numerical_failure_if(__VA_ARGS__)
#else
#define SOWILO_NUMERICAL_FAILURE_IF(...)                                                                               \
    ::sowilo::gpu::Bool { false }
#endif
