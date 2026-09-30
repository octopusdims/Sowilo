# Compensated Film validation

This records the Film checkpoint based on Sowilo
`e6fbf738a8fcfb1b135ff3577fa42738de20d955`, with unchanged Runes
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`. The candidate was isolated from
later volume changes in a managed checkout with locally cloned, pinned
submodules. Clang 22.1.8/Ninja builds use `--parallel 1`. Native execution is
Vulkan only, with `RUNES_VULKAN_VALIDATION=1`, `VK_LAYER_VALIDATE_SYNC=1` and
the existing task-local Khronos validation layer. Interpreter and Metal were
not executed.

| Check | Observed result | Evidence |
|---|---|---|
| Release Film/response/display/AOV/path/preview/session/CLI selection | 8 passed; 71.91 s | `out/film-precision-validation-2026-10-01/release-tests.log` |
| Debug same selection | 8 passed; 181.15 s | `out/film-precision-validation-2026-10-01/debug-tests.log` |
| Release volume batching, URM publication, both direct-mode URM replays, emissive MIS | All four commands exited successfully | `release-transport-batches.log`, `release-urm-publication.log`, `release-direct-replay.log`, `release-volume-light.log` in the same output directory |
| Debug same four volume commands | All four commands exited successfully | Corresponding `debug-transport-batches.log`, `debug-urm-publication.log`, `debug-direct-replay.log`, `debug-volume-light.log` |

The response test integrates 131071 GPU inputs per pixel against an independent
FP64 sum of the actual FP32 inputs. The maximum observed relative error of the
complete compensated pair was `4.16074e-13` in Release. The fixture separately
exposes naive FP32 drift, bright/dim loss and signed cancellation, and checks
invalid additions preserve both prior components. This is finite test evidence,
not a general error bound or an exact-summation claim.

The production path test checks 8191 samples of constant emission against an
independent FP64 reference, including requested normal AOVs and GPU/CPU Film
round trips. Whole/split, statistics and URM comparisons check leading sums,
residuals and resolved averages. The CLI selection exercises headless and
preview rendering/export. Both components persist through candidate retries and
are committed together.

The extra persistent storage is 12 bytes per pixel per beauty/requested AOV,
plus matching residual candidate storage for URM. This is a logical buffer
accounting figure; driver allocations and an end-to-end performance comparison
are not inferred from correctness-test durations. High-sample volume efficiency
measurements must use this Film implementation and retain its source/binary
provenance.

The candidate Release executable SHA-256 is
`3b30fdccb6454032193097187b5acc7d50b27cac094afec44548298695b037d5`; Debug is
`c103c16cf9d364f5c664dac9903c726a41e2c2cae4b047e1cba6eda3e50159d6`.
