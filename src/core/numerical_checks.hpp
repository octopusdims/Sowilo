#pragma once

// Match Runes' NDEBUG convention unless the build explicitly overrides it.
#ifndef SOWILO_ENABLE_NUMERICAL_CHECKS
#ifdef NDEBUG
#define SOWILO_ENABLE_NUMERICAL_CHECKS 0
#else
#define SOWILO_ENABLE_NUMERICAL_CHECKS 1
#endif
#endif

namespace sowilo {
inline constexpr bool numerical_checks = SOWILO_ENABLE_NUMERICAL_CHECKS != 0;
}
