# Architecture implementation and acceptance

## Latest bounded if-conversion integration on 2026-10-04

The tested production integration is Sowilo `16b0d077aa64e8dd6b10c59b4b6615b8cf75e6d7`
with Runes `eda8638ca2515aaa371bf49436ccbfb0bd611cda`.
Runes emits `OpSelect` for small branches that assign the same scalar/vector
local. Each arm has a conservative IR budget of 16; resource accesses, effects,
division/remainder, floating arithmetic and unsafe conversions retain their
conditional execution. The change is in SPIR-V emission, without a new optimizer
dependency or runtime configuration.

The fixed production Functional/URM probe (32x32, 8 SPP, depth 4, seed 310019)
was measured twice per final variant on the RTX 4060 Laptop GPU:

| Measurement | Runes 172c4f6 baseline | Bounded selection |
| --- | --- | --- |
| Native pipeline creation, two runs | 146.23 / 151.48 s | 141.30 / 132.79 s |
| Mean native pipeline creation | 148.85 s | 137.04 s (7.94% lower) |
| `OpSelectionMerge` | 24,387 | 15,792 |
| `OpLabel` | 58,524 | 38,019 |
| `OpLoad` / `OpStore` | 40,142 / 37,330 | 45,422 / 34,015 |
| Function variables / `NoContraction` | 12,513 / 10,033 | 12,513 / 10,033 |

All four raw films are byte identical. The
probe comparison
retains run order, exact shader/source patches and binary hashes through its
build manifests. Driver caches were uncontrolled; two samples of one workload
do not establish a general speedup. The earlier unbounded prototype is retained
separately and is excluded from the final comparison. Recorded node count stays
635,875; device functions and persistent pipeline caching remain separate work.

A separate GPU comparison
kept both shaders resident on the same physical GPU through two Vulkan devices.
The retained modules were reassembled with the same SDK; their hashes and probe
source are in the GPU build manifest.
After 32 warmup SPP each, 12 pairs of 16-SPP batches alternated execution order
and used matching sample indices. Mean GPU batch time was 491.83 ms for baseline
and 493.64 ms for selection (0.37% higher), excluding compilation. All measured
batches are included. Both 224-SPP raw films are byte identical, with zero
numerical failures and no reported validation errors. This experiment shows a
small sampling-cost increase on this workload, not a GPU throughput improvement.

An offline `spirv-opt --ssa-rewrite --eliminate-dead-code-aggressive` experiment
also reached the driver and produced the same 8 SPP film. It reduced total
`OpVariable` instructions from 12,557 to 131, but took 23.39 s to optimize and
148.01 s to create the native pipeline. This sequence was not adopted; see the
optimizer run and
driver result.

Runes passed 68/68 checks, including the new selection, guarded-effect, cost-limit
and floating-vector bit tests; the tested tree was verified when committed.
Sowilo then rebuilt the affected codegen/library and renderer on the two clean
commits above and passed all six complete Vulkan CLI suites:

| Complete suite | Result | Wall time |
| --- | --- | --- |
| Material | 8/8 renders | 374.08 s |
| Coefficient: spatial extinction and dual HG | 26/26 renders | 1256.71 s |
| Four Rayleigh modes | 12/12 renders | 299.25 s combined |

All original sample counts, preview/AOV comparisons, sharing assertions and
deadlines were retained. Material URM took 150.22 / 129.78 s against 180 s;
dual-HG URM took 165.88 / 171.83 / 177.98 s against 210 s. Minimum observed
margins were 29.78 s and 32.02 s respectively. These CLI times are deadline
acceptance evidence, not a paired performance experiment.

The CLI audit verified all
849 frozen tracked files, 10 runtime files and 46 render-version records.
Renderer SHA256:
`83ab9fd0c2f6cd4019df7e678b8dd7758452b2d1b0d8511c9d3d13d236f32279`.
Vulkan and synchronization validation were enabled; the validation DLL was
observed loaded and no native validation errors were reported. All
150 retained EXRs,
including beauty and AOVs, match the preceding clean baseline byte for byte.
Guiding and the historical 194 native commands were not rerun at this checkpoint.

## Earlier clean CLI integration on 2026-10-03

The complete material, coefficient and four Rayleigh CLI suites now pass on
clean Sowilo `2101ad12fab0896acdf26765a4c3308af88ea5da` with clean Runes
`172c4f68e3227a461a451357b26186ae4ff63ea1`. A 207-action clean Release rebuild
produced the renderer and both CLI helper executables before this run.

| Complete Vulkan CLI suite | Result | Suite wall time |
| --- | --- | --- |
| Material | 8/8 renders passed | 419.20 s |
| Coefficient: spatial extinction and dual HG | 26/26 renders passed | 1471.28 s |
| Rayleigh: collision/RRT, functional/RRT, MIS/RRT and functional/URM | 4/4 suites, 12/12 renders passed | 346.40 s combined |

All six suites ran serially with their registered sample counts, assertions,
preview comparisons and original deadlines. Only artifact output directories
changed. Material retained its 180 s per-render limit, coefficient retained
210 s, and Rayleigh retained 180 s. Statistics/AOV replay, requested preview
comparisons and material/coefficient asset-sharing checks all passed.

The [command plan](../out/head-cli-validation-20261003/validation-plan.json),
[build/runtime manifest](../out/head-cli-validation-20261003/runtime-before.json)
and [completed audit](../out/head-cli-validation-20261003/audit.json) bind these
results to the actual executable and inputs. All 849 frozen tracked files and
10 runtime files matched before and after execution; all 46 render metadata
records identify the two clean commits above. Renderer SHA256:
`8076b64cfe595f444011f55a4604772e59b8daa40bb05f8c1ba983f58d964a10`.
Vulkan validation and synchronization validation were enabled, the Khronos
validation DLL was observed loaded in the renderer, and captured logs contain
no reported native validation errors.

The material deadline failure is closed for this identified source, binary and
run. Its two URM processes took 172.30 s and 141.08 s; the slowest coefficient
process took 203.22 s. The minimum observed margins are therefore only 7.70 s
and 6.78 s. Kernel compilation still dominates these processes. This is one
successful deadline-acceptance run, not proof of stable timing margins or a
general compile/render speedup; driver-internal caches were not controlled.

The historical results below retain their original source and binary scope.
This checkpoint does not rerun guiding, the 194 native commands, or the Runes
suite, and does not rebind their earlier passes to this new executable. Their
previously recorded results and the earlier material timeout remain historical
evidence; they do not override the six complete CLI passes above.

## Earlier b6300fd integration on 2026-10-03

At this checkpoint, production integration used clean Runes
`b6300fdef001a255b48812ee22b360836df1fa6e`, including branchless
adjacent-float helpers. Before commit review, all 293 frozen Sowilo source/test
files still matched the hashes used for that integration. The
[integration report](../out/rounding-production-2026-10-03/review.txt) and
[audit](../out/rounding-production-2026-10-03/audit.json) identify the actual
binaries, commands, source boundaries and unchanged deadlines.

- Runes rebuilt and passed 19/19 checks: 17 Vulkan and two IR/codegen checks.
  Sowilo's 197-action rebuild and 25/25 focused Vulkan contracts passed. These
  bounded checks are not a fresh execution of the full project suite.
- Six of seven complete CLI suites passed: coefficient completed 26/26 renders
  within its original 210 s per-process limit, guiding completed 18/18, and the
  four Rayleigh modes completed 12/12 including preview comparisons. The earlier
  coefficient and guiding gaps are closed for this identified source and binary.
- Material CLI still failed: its sixth render, `material-urm`, exceeded the
  original 180 s limit during `compile_kernel`, after recording completed and
  before sampling began. Its five preceding renders completed. This remains an
  open acceptance item; no tolerance or timeout was relaxed.
- Correctness runs enabled Vulkan validation and synchronization validation;
  completed logs contain no reported layer/synchronization errors. No native
  Metal/Interpreter or Debug execution is claimed.
- A fixed 32x32, 256 SPP, depth-4 Functional/URM render produced an EXR byte
  identical to the frozen pre-helper result. Native pipeline creation took
  148.396 s. This single integration check is not a new paired performance
  experiment or proof of a general rendering speedup.

The earlier paired helper experiment observed native creation changes of
213.5 to 153.1 s and 235.6 to 150.3 s. Its memory-pressure and driver-cache
limitations remain; see the [corrected experiment](../out/layered-probe-corrected-2026-10-03/review.txt).
Shader size and the material compilation deadline remained open at that checkpoint.

## Commit review on 2026-10-03

Review found and fixed a build compatibility regression: CMake executable
aliases could be used by CTest but not by `cmake --build --target`. The five
historical compact test targets now share object libraries with their runtime
test counterparts and retain real build targets and executable names.

The exact staged migration was materialized in a separate checkout with its
committed submodules. Its full Release build and all five compact build-target
checks passed. Seven focused Vulkan checks passed in 74.48 s: sampling, phase,
guided phase, cursor ownership, query roles, compact extinction, and compact
functional homogeneous source. See the [native results](../out/sowilo-review-commits-2026-10-03/01-native.xml).
The scene checkpoint passed its isolated app/scene build, complete scene tests,
and Rayleigh example validation. The diagnostics checkpoint passed an isolated
app build and an 8x8, 1 SPP, depth-1 Vulkan Rayleigh smoke render with numerical
and validation-layer checks. Its actual metadata schema also passed; this
small smoke render is not a performance measurement or full CLI acceptance.

Production include checks found no dependencies on the moved test reference
headers. Existing native/CLI evidence retains its original source applicability;
no large performance experiment was repeated merely to organize commits. The
material URM timeout remains explicitly unresolved.

## Resumed validation on 2026-10-03

After the user's explicit request to continue, the source boundary was checked again: the original 169-path implementation scope and frozen renderer remain unchanged except for the documented diagnostics/document updates. The [resumed boundary snapshot](../out/architecture-2026-10-02/commit-review-refresh-889f852-2026-10-03/snapshot-resume-1410/boundary.json) is a source-scope check, not numerical acceptance.

The [guiding CLI batch](../out/architecture-2026-10-02/post-cost-cli-889/attempt-guiding-1/manifest.json) **passed in 261.85 s**, completing all 18 registered renders under the original limits with captured inputs unchanged. Its local Python dependencies also matched before/after. This includes functional/URM lighting-cache output, counting/AOV and preview comparisons. The [updated outcome audit](../out/architecture-2026-10-02/post-cost-cli-889/combined-after-guiding.json), SHA256 `5B0DAEB6942DD0BDAB35B9BC27550F7EE8C2BEDF9C5F7AF4F033DEEC990842C7`, reports **9/11 CLI passed, two unresolved timeout failures, zero pending**, with no evidence-format issues. The coefficient interruption remains separately recorded and is not relabeled as a newly completed numerical test.

The constant-scene follow-up completed **eight processes: two excluded prior runs and three measured pairs** with the frozen binaries, unchanged scene, 256 SPP, depth 4 and original seeds. Its [review](../out/architecture-2026-10-02/constant-auto-followup/run-20261003-1/review.json), SHA256 `139DFDDFE44482CFC4269D3628155DE8ED3DE49E9CCAB3934E79E9AC22C52107`, checked inputs, records, full submission coverage and output hashes. All three paired EXRs match, and every output matches its original same-version/seed EXR. GPU candidate/baseline ratios are **0.7011 / 0.8776 / 0.8567**; compilation ratios are **0.9393 / 0.8816 / 0.9679**. The earlier adverse constant observation did not reproduce. All three automatic batch vectors differ, and the two runs have substantially different absolute timings; these data do not isolate batch causality, hardware clocks or a general speedup. The original final30 results and limitations remain intact.

The remaining decision concerns the two CLI compile deadlines. Their existing 180/210 s limits have not been changed in this checkpoint, and no 300 s correctness run is claimed. Numerical tolerances, sample counts and all output comparisons are unchanged.

## Historical status at the user's stop request

Work stopped on 2026-10-03 at the user's request to conserve tokens. The in-flight coefficient URM renderer was explicitly terminated; its resulting nonzero process exit is a **user interruption**, not a new numerical failure or timeout. No renderer or CTest remains running. This historical section supersedes only older checkpoints; the latest integration status above takes precedence.

- All four Rayleigh CLI modes passed in **430.85 s**, with before/after inputs and local Python dependencies unchanged. Material CLI was retried in the final diagnostic binary and again exceeded the unchanged **180 s** URM process budget; its five preceding renders completed. The [completed-outcome audit](../out/architecture-2026-10-02/post-cost-cli-889/combined-at-user-stop.json) retains **8 CLI passes, 2 unresolved historical/current timeout failures and 1 pending guiding check**, with no evidence-format issues. It excludes the explicitly interrupted coefficient retry from pass/fail certification.
- The coefficient retry completed its nine collision, functional-RRT and direct-MIS renders and their counting/AOV/preview variants before the user stopped its functional-URM compile. Captured inputs and Python dependencies remained unchanged. See the [stop record](../out/architecture-2026-10-02/user-requested-stop-20261003.json) and [interrupted batch](../out/architecture-2026-10-02/post-cost-cli-889/attempt-coefficient-1/manifest.json). Its earlier 210 s timeout remains unresolved; guiding CLI was not started.
- The final **30-render paired experiment** and independent **15/15 byte-identical EXR** review completed. The constant-scene adverse performance observation remains open. The planned eight-process repeatability follow-up was prepared but **never executed**; no fixed-batch or additional performance result is claimed.
- Runes commits `e012c754`, `d2a0c3db` and `889f852a` remain committed locally. Sowilo implementation and updated submodule pointer remain uncommitted; nothing was pushed. Native numerical acceptance remains the explicitly identified **159 retained + 35 fresh = 194** results, with **15 retained host passes**, rather than new executions of all checks on the final diagnostic binary.

This is a validation checkpoint for the four-stage **Sowilo and Runes architecture cleanup**, updated on 2026-10-03. It covers value/storage semantics, IR preparation, runtime query ownership, and typed phase closures. It does not claim new aggregate, guiding, or independent-extinction features, completed overall acceptance, or a general performance improvement. The final 30-render cost experiment has completed; the unchanged CLI gates remain open. Results below apply to the identified source and executed binaries; earlier volume reports do not certify this implementation.

## Fixed baseline and scope

| Item | Identity / boundary |
| --- | --- |
| Sowilo baseline | `4dbf2b678e780baadf54b7eaa39f908c99b24a9c` |
| Baseline Runes submodule | `ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1` |
| Implemented Runes | Initial architecture commit `e012c754f14be8d979472ebae4078e7c867c3a65`; bounded immutable-local SPIR-V lowering in `d2a0c3db82f34d9f06e4117ee6aa210f60404de7` passed its standalone build and 19 checks. Separate optional backend-stage diagnostics are committed as `889f852a1617528f371d58fe6fc20f2c303abd76`; its focused Vulkan check, complete 212-action renderer rebuild, actual app metadata gate and final cost audit passed. |
| Initial Runes candidate / committed patch | Both SHA256 `C0F46F9784F6E4C9D4761AA40BF89D074706D70769BF67B80796B2D7B062EDC7`; this identifies the initial `e012c754` change, not the later `d2a0c3db` patch |
| Sowilo implementation | Core migration `a017b9255e7a4fea3175788eb2f3827d8cdd08ea`, scene integration `e78c668d345fbfc4dd67ae429d3ecdcddefd985b`, diagnostics `ca8f215b9231a7ad2a143a9316ab7005f762184a`; later tool/document commits do not alter the renderer kernel. |
| Execution scope | Release Vulkan and host checks listed below. No Metal or Interpreter execution is claimed. Debug acceptance for this implementation is not recorded here. |

The contract preserves strict floating-point ordering, RNG streams, effect ordering, source/continuation separation, full overlapping-medium PDFs, and same-version replay. Builds and native tests are coordinated to avoid concurrent shader compiler workloads; validation-layer and synchronization-validation results are recorded by the corresponding runs.

## Design references and project choices

Runes separates host staging, recorded kernels and callables, resources, and backend compilation. It retains a function graph and exposes these preparation boundaries. Immutable `Value<T>` aliases and explicit `Var<T>::load/store` keep ordinary C++ copies from silently mutating device storage.

[TileLang, sections 3–5](https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf) motivates compiler-visible memory/effects and observable lowering. Its tile layout, tensor-core, and pipeline inference are not implemented or assumed to improve irregular volume traversal. This delivery does not introduce a general SSA optimizer/Phi construction, native device-function lowering, or private-array reuse. Bounded direct result binding is a SPIR-V lowering choice. See [Runes design decisions](../src/runes/docs/design-dsl.md) for the distinction between paper results and project choices.

## Implementation matrix

| Stage | Implemented boundary | Evidence and remaining acceptance |
| --- | --- | --- |
| **1. Values and storage** | `Value<T>` is an immutable snapshot handle; copy/move construction records no IR and assignment is deleted. `Var<T>` is move-only explicit storage; reads, loads, atomics, and trace results are anchored at their recorded position. Raw public constructors cannot turn a Value into an aliasing Var. Resource APIs, Callables, and Sowilo consumers use these semantics. | Dedicated DSL Vulkan tests and migrated core/material/sampling tests passed. Native acceptance combines 159 source-audited retained passes with 35 actual post-fix passes. Three application CLI and 15 host passes are retained. The later b6300fd integration adds 25 focused native passes and six complete volume CLI passes; material URM still times out. Successful compilation alone is not consumer-semantic evidence. |
| **2. IR preparation** | Recorded validation → inline expansion → expanded validation → optional conservative optimization → final validation → backend lowering. Retained graph, `optimize_ir`, versioned/options-aware caches, metrics, timings, and explicit `call_at` locations are available. Existing one-million node/statement and depth limits remain enforced with expansion diagnostics. | Final standalone Runes acceptance passed 17 Vulkan and two raw IR/codegen checks, including off/on word/effect parity and cache isolation. Bounded SPIR-V binding reduces the focused fixture's Function variables `65→8`. Only exact integer/Boolean folds, proven constant branches, dead pure work, and proof-based copy propagation are in scope. No FP reassociation, reachable effect reordering, or allocation reuse. The final 30-render cost audit passed; its adverse and noisy observations are reported below. |
| **3. Runtime query ownership** | Renderer shader paths use runtime tables. Immutable geometry/query descriptors are separated from owned mutable `RuntimeRayQueryState` and cursor state. Rvalue query borrowing is rejected. Extinction-only roles exclude material attributes and emission work. A prepared scattering event shares physical coefficients and phase state between NEE and continuation at the same point. | CPU-plan/test-only reference isolation is implemented, statically reviewed, and built. Final-lowering phase, guided-phase, cursor-ownership, URM reference and upload/query/tracker checks have recorded evidence. The new zero-extinction capability keeps opaque prepared URM input conservative and passes five focused proof/parity checks. All 194 unique native commands are accepted under the retained/fresh policy below, including production replay; final cost evidence is complete, while the material URM CLI deadline remains open. |
| **4. Typed phases** | HG, dual HG, and Rayleigh use typed closures and a common evaluate/sample/PDF contract. Cached and overflow mixtures retain full RGB physical weights and complete proposal PDFs. Optional first moment supports guiding; Rayleigh contributes zero mean. Ordinary phase evaluation does not require the guiding moment path. | Independent phase and guided-phase native tests passed, including analytic/FP64 normalization, moments, mixtures, and overflow references. Production Rayleigh replay and CLI modes are separately tracked below; mock invocations are not native evidence. |

Relevant implementation entry points are [Value](../src/runes/include/runes/dsl/value.hpp), [Var](../src/runes/include/runes/dsl/var.hpp), [IR pipeline](../src/runes/include/runes/ir/pipeline.hpp), [runtime query](../src/volume/runtime_medium_query.hpp), [runtime traversal](../src/volume/runtime_traversal.hpp), [prepared phase/event](../src/volume/prepared_scattering_event.hpp), and [typed closures](../src/volume/phase_closure.hpp).

## Actually executed checks

All logs in this table are under `out/architecture-2026-10-02/`. Durations identify the executed checks; they are not paired performance measurements.

| Check | Actual result | Evidence |
| --- | --- | --- |
| Runes IR contracts + Vulkan on/off parity | **2/2 passed**, 0.70 s. Example nodes `39→39` off / `39→33` on; locals `6→6` / `6→4`; copy candidates `0` / `3`; private bytes remained `4`. | `ir-validation/ctest-final-diagnostics.log` |
| Runes Value, math, bit, control flow, Callable, resource arguments, IR contracts | **7/7 Vulkan passed**, 3.86 s | `ir-validation/dsl-value-final-vulkan-tests.log` |
| Explicit Callable caller location | **1/1 Vulkan passed**, 0.87 s | `ir-validation/callable-source-location-vulkan.log` |
| Private raw-Var alias hardening | **2/2 Vulkan passed**, 1.11 s; Value and Callable | `ir-validation/dsl-value-alias-hardening-vulkan.log` |
| Sowilo AOV, MegaPath, alpha visibility | **3/3 Vulkan passed**, 77.84 s | `core-replay-vulkan.log` |
| Migrated display, Film response, camera, RNG/sampling, materials/lights/geometry, and four query contracts | **21/21 Vulkan passed**, 70.71 s | `migration-native.log` |
| Typed phase | **Passed**, 12.94 s | `phase-vulkan-1.log` |
| Guided phase and optional moment | **Passed**, 32.69 s | `guided-phase-vulkan-1.log` |
| Physical optical-depth range | **Passed**, 265.86 s; process exited naturally | `native-remaining-1.log` and `native-concurrency-note.txt` |
| Production Rayleigh replay, four modes | **4/4 passed**, 914.42 s; original timeout policy unchanged | `rayleigh-replay-native.log` and `rayleigh-replay-LastTest.log` |
| Host application/scene/Film/EXR/benchmark contracts | **15/15 passed**, 7.54 s | `host.log` |

### Final-lowering checkpoint

The final standalone Runes build passed with the clean Runes checkout at commit `d2a0c3db`. `ir-validation/final-vulkan-2.log`, SHA256 `C60CC30E1CCE511F4DB7A8C5770C92DD5CBEC556B0D78B0D08356FFF0EC5FE5E`, records **19/19 passed in 12.85 s: 17 Vulkan checks and two raw IR/codegen checks**. The immutable-local fixture reports 57 lowered locals, Function variables **65→8**, and identical output/memory words with the option off/on. Callable tests include the new bounded depth-limit caller/chain diagnostic assertions. These structural counts are not a renderer speed measurement.

Sowilo's complete 214-action rebuild initially exposed two missing reference-density includes; the follow-up build completed successfully. The subsequent structural `requires` OR-guard change completed another 13-action build. The failed attempt is retained in `build-final-architecture.log`, with successful follow-ups in `build-final-architecture-2.log` and `build-final-guards.log`. Final host checks passed **15/15 in 6.88 s** (`host-final.log`).

`native-final-all-manifest.json` defines 189 exact unique Vulkan commands from 234 registered names and 45 aliases. Following the backend-default change, earlier native passes are not reused as final results. The initial final-lowering subsets recorded **7/189 passed**:

| Final native subset | Actual evidence |
| --- | --- |
| Display | `native-final-all.xml`: passed, 0.90 s |
| Three URM fold contracts | `urm-fold-query-role-fix/vulkan.xml`: **3/3 passed**, 123.87 s |
| Phase, guided phase, cursor ownership | `native-final-priority.xml`: **3/3 passed**, 49.47 s |

The first final batch included a biased-URM IR-shape failure: its frozen reference query omitted the `Extinction` role and recorded 110 extra nodes. The reference was corrected; baseline and candidate then both recorded **151579 nodes** and passed their existing assertions. Production code did not change. The original failed attempt remains in `native-final-all.xml`.

The remaining batch then naturally executed 157 of its 182 selected commands: **156 passed and one timed out**, with 25 not started. The completed [log](../out/architecture-2026-10-02/native-final-remaining-2.log) and [XML](../out/architecture-2026-10-02/native-final-remaining-2.xml) retain the failed result. Combined with the initial seven passes, this **pre-proof checkpoint** was **163 passed / one failed / 25 pending out of 189**, not complete acceptance. The [strict result audit](../out/architecture-2026-10-02/final-test-audit-after-native-timeout.json), SHA256 `A0CFB2A9451AB40E098FA9D18A406FAB093EC989080B5CA139C3554F5A729397`, records those counts with `evidence_complete=false`, `all_passed=false`, and no evidence-format issues. The subsequent source-scoped checkpoint below supersedes its acceptance status without discarding its failure history. Missing results are pending, never passes.

| Completed remaining-batch check | Result / timing boundary |
| --- | --- |
| `sowilo.volume_material.vulkan` | **Passed**, 1514.95 s; all slab, phase, thermal, independent-source/URM and scaled-support assertions completed |
| `sowilo.volume_transport_compact_residual_tracking.vulkan` | **Passed**, 232.23 s |
| `sowilo.volume_transport_compact_physical_optical_depth_range.vulkan` | **Passed**, 212.00 s |
| `sowilo.volume_function_functional_parameters.vulkan` | Complete four-configuration entry **passed**, 565.77 s |
| `sowilo.volume_function_homogeneous-extension.vulkan` | Complete entry **timed out**, 600.28 s against its unchanged 600 s limit |

The timed-out homogeneous-extension log last reports source-only scene `configuration=2`, URM with RRT guide, `piece=0`, compiling 434922 IR nodes. That log's configuration number is the scene index, not the bounded selector index. No numerical assertion failure was reported before termination; this does not make that incomplete attempt a pass or establish the timeout's cause. The later complete retry below passed under the same budget. The [material investigation](../out/architecture-2026-10-02/material-native-diagnosis/diagnosis.md) records 14 kernel compilations and 20 dispatches, including potential initial/dispatch workgroup specialization. Available timings and memory observations do not isolate a leak or the remaining wall-time bottleneck.

Three application CLI checks subsequently **passed 3/3 in 77.10 s**: render 35.08 s, contract 35.10 s, cancel 6.90 s. Their [log](../out/architecture-2026-10-02/cli-final-app.log) and [XML](../out/architecture-2026-10-02/cli-final-app.xml) are later evidence than the strict audit above, whose CLI section still records the earlier all-pending snapshot. The eight volume CLI commands were unexecuted at that earlier checkpoint; subsequent results are recorded below. Previous persistent outputs remain archived as recorded in `cli-final-archive-executed.json`.

The [configuration-coverage audit](../out/architecture-2026-10-02/function-configuration-coverage-audit/coverage.json) confirms that the four bounded functional-parameter configurations and twelve bounded homogeneous-extension configurations use the same runtime implementation and numerical assertions as their two complete entries. Within each configuration, all six parameter variants or both dependent pieces remain together; no cross-configuration numerical comparison is specified. These registrations now repeat assertion coverage, unlike the baseline's distinct legacy/runtime implementations. **One complete 600 s process and four or twelve separately bounded 600 s processes are not equivalent timing contracts**: bounded passes cannot relabel the complete-entry timeout as a pass. Only the stale CMake explanatory comment was corrected; registrations, selectors and budgets remain unchanged.

The [source snapshot](../out/architecture-2026-10-02/final-source-snapshot-current.json), SHA256 `6B0095D0D7F92C27EE4F12AF7207BAD13BDA39207440BA04E42E3662550E4686`, captures the existing 1230-path source scope after the reference fixes. The [native binary inventory](../out/architecture-2026-10-02/final-native-binary-inventory-current.json), SHA256 `2C4BB84A227E05E2F2886565E31734F0BD18B589AE6EC3B0F94B20D4C5AD9ADB`, resolves 41 executable paths and seven adjacent DLLs from the 189 exact commands. Both were collected during the active batch: capture-time hashes and mtimes are not per-execution historical binary captures, and documentation entries are mutable snapshots. The separate [pre-proof final-d2 binary bundle](../out/architecture-2026-10-02/binaries-final-d2/inventory.json) preserves the renderer, fixture and seven runtime DLLs by verified copy. It predates the zero-extinction correction and must not be used as the final post-proof candidate.

### Zero-extinction recording checkpoint

The independently reviewed [four-file correction](../out/architecture-2026-10-02/zero-extinction-recording/manifest.json) derives a recording capability from all validated heterogeneous-region control cells. Only exact zero RGB extinction upper bounds permit removal of the unreachable functional fallback and the no-prepared-input URM stochastic body. Positive subnormals, unknown region flags and manually constructed capabilities remain conservative. Public opaque prepared optical depth always retains the original URM path, even when the current tables certify zero heterogeneous extinction. Analytic accumulation, source work and geometry/failure checks remain in place.

The original complete homogeneous-extension selector subsequently **passed in 529.225 s under its unchanged 600 s budget**; see [retry log](../out/architecture-2026-10-02/zero-extinction-recording/extension.log) and [XML](../out/architecture-2026-10-02/zero-extinction-recording/extension.xml). Source-only scene `configuration=2`, URM with RRT guide, recorded **434922→134555 nodes** for the previously reported piece. This is a structural comparison, not a GPU speed claim. The old 600.28 s timeout remains preserved above.

The [81-action rebuild attempt](../out/architecture-2026-10-02/zero-extinction-recording/build-all.log) exposed one new-test host upload overload ambiguity: a static-extent span could convert to both mutable and const dynamic spans. A one-line explicit const-span fix preserved the uploaded data and test contract. The [three-action follow-up](../out/architecture-2026-10-02/zero-extinction-recording/build-all-2.log) passed. No sample count, numerical tolerance or existing timeout was changed.

The five new Vulkan capability selectors **passed 5/5 in 162.09 s**: host proof, functional RRT, functional URM, direct URM and opaque prepared URM. They compare the conservative and derived capabilities with the same buffers, checking result/error/statistics/RNG bits, source contribution, scratch sentinels and preserved or newly required URM capacity. The [batch manifest](../out/architecture-2026-10-02/postfix-capability-tests/manifest.json) records `ctest_exit_code=0` and `inputs_unchanged=true`, with matching before/after captured source and binary inventories; [log](../out/architecture-2026-10-02/postfix-capability-tests/ctest.log) and [XML](../out/architecture-2026-10-02/postfix-capability-tests/ctest.xml) retain the actual executions. That source inventory covers the four production patch files, CMake and test sources; it is not a new full-tree snapshot.

The [retest-scope audit](../out/architecture-2026-10-02/zero-extinction-recording/retest-scope.json), SHA256 `750E2A94AE2ABB3DF363686BFACC143DCB558BCEFC8504AA64C5B8221C0AFF89`, expands acceptance to **194 exact unique native commands / 239 registered names / 45 aliases**:

| Evidence class | Count and checkpoint state |
| --- | --- |
| Source-audited retained pre-proof passes | **159**; retained under the recorded unchanged-path proof, not re-executed post-fix |
| Required fresh post-fix commands | **35**: four affected previous passes, the previous timeout, 25 previously pending commands and five new selectors |
| Fresh post-fix passes recorded here | **35**: complete homogeneous-extension retry, five capability checks, [25 previously pending checks](../out/architecture-2026-10-02/postfix-native-pending/ctest.xml) in **2419.35 s**, and [four affected revalidations](../out/architecture-2026-10-02/postfix-affected-retests/ctest.xml) in **602.08 s** |
| Fresh post-fix commands still pending | **0** |
| Separate retained / CLI coverage | Three application CLI and 15 host passes retained; volume CLI has one fresh pass, two failures and five pending checks |

Native acceptance is therefore **194/194**, comprising **159 retained results and 35 actual post-fix executions**, not 194 re-executions of the current implementation. CLI acceptance remains open; the later final paired-cost result is recorded below.

The immutable [native-complete audit](../out/architecture-2026-10-02/postfix-test-audit-native-complete.json), SHA256 `622F780A2E4768A9F53F407F09C3CFBC3F4C6CA5A6AEC3DD6EA3FD9891099A61`, records all 194 accepted native commands with zero current native failures or pending commands. Its overall `evidence_complete=false` and `all_passed=false` reflect the then-pending volume CLI coverage, not a native failure; it reports no evidence-format issues. The [earlier six-pass post-fix checkpoint](../out/architecture-2026-10-02/postfix-test-audit-after-capability5.json) and previous failed attempts remain preserved.

The subsequent [volume CLI batch](../out/architecture-2026-10-02/postfix-volume-cli/manifest.json) completed **1/2 passed** in **578.05 s**, with `inputs_unchanged=true` and `ctest_exit_code=8`. Smoke passed; the material CLI failed when `material-urm` exceeded its original **180 s process budget**, with its last progress at `compile_kernel`. Its [log](../out/architecture-2026-10-02/postfix-volume-cli/ctest.log) and [XML](../out/architecture-2026-10-02/postfix-volume-cli/ctest.xml) preserve that timeout. The following [six-command selection](../out/architecture-2026-10-02/postfix-volume-cli-remaining/manifest.json) stopped after coefficient CLI's `spatial-extinction-functional-urm` exceeded its original **210 s process budget**; the other five commands did not run. The latest [CLI audit](../out/architecture-2026-10-02/postfix-test-audit-cli-two-timeouts.json), SHA256 `9CE29E8A901B3E6E482867462EA75F04546C60A453D892E8CDD2B5CAD3F43307`, records **4/11 passed** (three retained application checks plus smoke), **two failed / five pending**, with no evidence-format issues. No budget or numerical threshold was relaxed.

The copied [post-proof candidate bundle](../out/architecture-2026-10-02/binaries-postfix/inventory.json) identifies renderer SHA256 `1931a890eb49cc4210c5735e7590c2ba8c12d832f5b7525d8fe0a4a4729be2f5`, with clean Runes `d2a0c3db82f34d9f06e4117ee6aa210f60404de7`. This verified copy is the pre-diagnostic candidate, not a performance result or the final diagnostic-stage bundle.

### Current diagnostic-stage checkpoint

Runes commit [`889f852a1617528f371d58fe6fc20f2c303abd76`](../out/architecture-2026-10-02/native-compile-stages-draft/runes-commit.json) changes five Runes files to expose optional SPIR-V generation/validation time, synchronous native pipeline creation time and specialization-cache status. Shader IR, cache identities, options and numerical paths are unchanged. `runes.ir_pipeline.vulkan` **passed in 2.39 s** under its original 60 s budget ([log](../out/architecture-2026-10-02/native-compile-stages-draft/native.log), [XML](../out/architecture-2026-10-02/native-compile-stages-draft/native.xml), [before](../out/architecture-2026-10-02/native-compile-stages-draft/native-before.json)/[after](../out/architecture-2026-10-02/native-compile-stages-draft/native-after.json) captures); all **12 CPU schema checks passed**. The [applicability review](../out/architecture-2026-10-02/native-compile-stages-applicability.json), SHA256 `C1D534226AC21FB99BFAF9E79798D571C0CDDE9974E8BD82EC15269FFC9D834F`, retains the 194 native results under the existing 159/35 policy without representing them as executions of the rebuilt diagnostic binary. The complete [212-action renderer rebuild](../out/architecture-2026-10-02/native-compile-stages-draft/build-sowilo.log) passed. The [actual app-stage integration audit](../out/architecture-2026-10-02/commit-review-refresh-889f852-2026-10-03/first-candidate-stage-integration.json), SHA256 `973F6E2078845B3D7B9E026F80499736565777A72EE1AFF60598404999E66F54`, accepted the required metadata from the first completed candidate render against its frozen binary/header/producer hashes. The final audit below checks those fields across all 15 candidate renders.

An exact-budget material-URM diagnostic also timed out for both [baseline](../out/architecture-2026-10-02/material-cli-timeout-diagnostic/runs/exact-p180-1-baseline/result.json) and [candidate](../out/architecture-2026-10-02/material-cli-timeout-diagnostic/runs/exact-p180-1-candidate/result.json): observed termination wall times were **180.437 s** and **180.890 s** against the same 180 s limit. Both records report `inputs_unchanged=true` and `issues=[]`. Neither render completed, so these censored observations yield no completion-time ratio and do not prove an introduced regression or satisfy either CLI gate.

The game later restarted at **02:58:26 local time** (PID 30628); that later observation is not assigned as a cause of the earlier failures. The user subsequently confirmed closing it again, and a process check found it absent. The authorized final 30-render cost experiment completed after the full build and diagnostic bundle freeze. The four Rayleigh CLI checks are now executing serially in [the new attempt directory](../out/architecture-2026-10-02/post-cost-cli-889/attempt-rayleigh4-1/manifest.json); an active attempt is not a pass. At this document checkpoint, CLI acceptance remains **four passed / two failed / five pending**.

The preceding historical table and manifests below must not be added again to the retained or fresh checkpoint counts.

The concurrent `residual_tracking` process was deliberately interrupted after host memory became constrained and must be rerun. The physical-depth process was not terminated and its assertions remain valid. Neither timing from that concurrent batch is performance evidence.

At the first native-selection snapshot, **27 unique Sowilo Vulkan commands** had passed. That exact snapshot is preserved as `native-unique-manifest.before-rayleigh-complete.json`, SHA256 `BACE8454FF0F15CA0425BC4FC658167415D821EFF441C3E8E1DEA29153740632`. It records 234 non-CLI registered names, 189 exact unique command tuples, and 45 aliases, with 158 remaining and four reserved Rayleigh replay commands. Deduplication preserves command arguments and assertions; it does not substitute one distinct selector for another.

The completed Rayleigh replay batch subsequently recorded:

| Production replay | Checkpoint result |
| --- | --- |
| `sowilo.volume_rayleigh_replay_collision-rrt.vulkan` | **Passed**, 70.01 s |
| `sowilo.volume_rayleigh_replay_functional-rrt.vulkan` | **Passed**, 166.61 s |
| `sowilo.volume_rayleigh_replay_mis-rrt.vulkan` | **Passed**, 119.29 s |
| `sowilo.volume_rayleigh_replay_functional-urm.vulkan` | **Passed**, 558.49 s |

The updated `native-unique-manifest.json`, SHA256 `4F40C80AB1EF89581DDB137FF732CF75797B96F902BD4C44D4AAB2982E48FCE9`, therefore records **31 passed / 158 pending / 0 reserved**. The remaining selection, command arguments, aliases, and budgets are unchanged. Full stage output is preserved in `rayleigh-replay-LastTest.log`, SHA256 `CB367542A68E578601751FE886A241F3FA6FD408404B7D6F551F1EDEF5A9475F`. Final acceptance must still bind all completed results to the final source/binary snapshot.

## Overflow cost regression and correction history

The 31 recorded native passes and `paired-costs-1` use the **previous event-local traversal-state implementation**: every overflow physical revisit constructs its own `RuntimeRayQueryState`. They remain genuine historical results. They do not certify the subsequent event-owned-state source correction.

The three completed overflow pairs in `paired-costs-1/summary.json` show the following candidate-over-baseline changes:

| Seed pair | Sampling/submission GPU time | Kernel compile CPU time |
| --- | --- | --- |
| 0 | **+13.30%** | **+10.90%** |
| 1 | **+12.72%** | **+18.93%** |
| 2 | **+11.59%** | **+8.46%** |
| Ratio of the two binary medians | **+12.52%** | **+10.90%** |

This is a measured fixed-SPP end-to-end cost regression, not a correctness failure or a kernel-only attribution. All three pairs have different automatic batch sample-count vectors. The first run later completed all 30 render records and five cases. These overflow measurements remain the identified regression; they are not evidence for the subsequent source correction.

The focused correction is retained in `overflow-owned-state.patch`, SHA256 `C2059922F884E1737D7A8B14C47613562678CACC8070D55DE5D302B2D11C44BC`. Each prepared event now owns one state borrowing its own immutable query; copying/moving the event is rejected. Repeated visits at its fixed point can reuse active-set state while the overflow route still visits the complete mixture and preserves numerical failure and physical-query statistics. Empty/pure-absorption proposals now report an invalid normalized first moment.

The correction completed a **35-step Release build** (`build-event-state.log`, SHA256 `5CC0C114E5889B66A45DEC9E7FD487A94CA985A2B6F50B4E112D6711C0C279A6`) and **3/3 focused Vulkan checks in 60.30 s** (`native-postfix-priority.log`, SHA256 `C66EF21E2B29E12040F53F4E5DE203B166F94843749A031C0B1568D3276A9550`): phase 10.06 s, guided phase 22.95 s, and cursor ownership 27.22 s. This includes the new cached/69-region ownership and empty/pure-absorption checks. `paired-costs-2` subsequently completed all 30 renders and its metric/evidence audit passed with zero issues. That run used the owned-state binary with Runes `e012c754`; it does not measure the final `d2a0c3db` lowering. These checks do not alone establish a general speedup or isolate the entire first-run regression.

Of the 31 historical native passes, the minimum directly affected rerun set is seven exact commands:

| Exact Vulkan test | Reason to rerun after rebuilding |
| --- | --- |
| `sowilo.volume_runtime_cursor-ownership.vulkan` | Newly added independent cached/69-region event ownership, fixed-draw repeatability, sticky failure, and query-statistics checks |
| `sowilo.volume_phase.vulkan` | Cached/overflow physical closure evaluation and sampling now consume owned mutable event state |
| `sowilo.volume_guided_phase.vulkan` | Same state change plus new empty/pure-absorption moment and guiding bypass checks |
| `sowilo.volume_rayleigh_replay_collision-rrt.vulkan` | Production event use and same-version batch/AOV/statistics replay |
| `sowilo.volume_rayleigh_replay_functional-rrt.vulkan` | Production functional event use and replay |
| `sowilo.volume_rayleigh_replay_mis-rrt.vulkan` | Direct-MIS and continuation event use and replay |
| `sowilo.volume_rayleigh_replay_functional-urm.vulkan` | Actual URM growth/replay with the revised event |

The three priority checks above have now passed. `native-postfix-manifest.json` plans the prior 158 pending commands plus the four Rayleigh replay revalidations: **162 remaining exact native commands**, with no duplicate additions. It is a generated selection; the separate priority log supplies the actual three-pass result. Runes, the standalone extinction/query-cursor implementation, host contracts, and the surface-only core/migration fixtures were not changed by the event correction; their existing assertions are not invalidated merely because event state changed. The historical manifest is left intact.

## Outstanding acceptance

| Gate | Required coverage / current status |
| --- | --- |
| Unique native volume/application contracts | **194/194 accepted**, covering **239 names / 45 aliases**: **159 source-audited retained pre-proof passes** plus **35 actual post-fix passes**. The complete homogeneous-extension retry passed under the original 600 s limit; its old timeout is retained as history. The earlier 162-command event-postfix selection remains historical. |
| Event-owned-state correction | Final-lowering phase/guided-phase/cursor and production replay checks passed. The final 30-render cost audit passed with the observations below; CLI remains open. The historical `paired-costs-2` result applies only to the earlier `e012c754` owned-state binary. |
| Legacy production dependency isolation | CPU region/emission planning uses `VolumeRegionPlan`; legacy descriptors, field/phase DSL and uploader are in a test-only target. Static review found the arena and emission formulas unchanged apart from type/include boundaries, and the adapter copies all planner inputs. The complete build and recorded final native upload/parity checks passed; complete production acceptance still depends on the open gates above. |
| Additional SPIR-V lowering and diagnostics | `d2a0c3db` passed its standalone build and 19 checks. Diagnostic-only `889f852a` passed the focused IR-pipeline Vulkan check, 12 CPU schema cases, the 212-action renderer rebuild, actual app metadata gate and final 30-render audit. The applicability review retains native numerical coverage; CLI remains incomplete. |
| Existing volume CLI | Smoke passed. Material and coefficient CLI failed at their unchanged 180 s and 210 s URM process budgets. Guiding CLI remains unexecuted. Original cross-render comparisons and process/group budgets are unchanged. |
| Rayleigh CLI | `sowilo.volume_rayleigh_cli_collision-rrt.vulkan`, `sowilo.volume_rayleigh_cli_functional-rrt.vulkan`, `sowilo.volume_rayleigh_cli_mis-rrt.vulkan`, `sowilo.volume_rayleigh_cli_functional-urm.vulkan` are in an active serial batch; no completed result is counted here. Each mode retains headless/counting/preview comparisons and its original budget. |
| Application CLI compatibility | `sowilo.cli.render.vulkan`, `sowilo.cli.contract.vulkan`, `sowilo.cli.cancel.vulkan` **passed 3/3**, 77.10 s, including completed-batch cancellation behavior; retained pre-proof results, not fresh post-fix executions. |
| Paired renderer cost | The final `889f852a` bundle completed all 30 renders and passed the strict final audit. All 15 paired EXRs are byte-identical and uploads/settings agree. Constant GPU cost has an unstable adverse observation; no general speedup or regression-free conclusion is made. Historical `paired-costs-1/2` retain their earlier identities and findings. |

CPU preparation in `rayleigh-cpu-validation/harness-checks.json` validated syntax, mocked invocation matrices, metadata corruption rejection, and binary/DLL provenance guards. `benchmark-input-audit/audit.json` validated both binaries' five scenes/assets. Both explicitly state `gpu_executed=false`; neither proves rendering, replay, or speed.

## Fixed paired cost experiment

[benchmark_architecture.py](../tools/benchmark_architecture.py) defines **five scenes × three seeds × two binaries = 30 renderer invocations**, plus fixture preparation. The scenes are constant, spatial fields, eight-region overlap, 69-region overflow, and functional/URM. Each uses `32×32`, 256 SPP, depth 4, and seeds `310019`, `310027`, `310043`. The first four use collision + RRT + phase; the fifth uses functional + URM. Angular lighting cache remains disabled. Baseline/candidate order alternates between seed pairs.

The executed `paired-costs-1/summary.json` reports baseline Sowilo `4dbf2b6` clean / Runes `ef1909d`, and candidate Sowilo `4dbf2b6` dirty / Runes `e012c754`. The baseline embedded revision was refreshed without changing its renderer code; the older executable version is not used as final provenance. Executables, adjacent runtime DLL inventories, benchmark script, fixture, scenes, and assets are hash-locked. The tool uses a fresh output directory, refuses existing output, and does not provide resume. Each renderer process retains a 300 s timeout. Its finite invocation count does not establish an additional overall wall-time deadline.

`paired-costs-2/summary.json` is complete with the same five-case/30-render design. Its `compact-results.json`, SHA256 `ECD64975D29EA94421F003911F792E36906268C6665B84244C064D1F5F8FE228`, reports 30 observed runs and zero audit issues, including all required fixed compiler/storage metrics. Its candidate version remains Runes `e012c754`. Do not relabel those measurements as `d2a0c3db` or `889f852a` results or infer final lowering costs from them. The [strict final-cost audit rejection](../out/architecture-2026-10-02/audit-costs-strict-reject-old.log) rejects that historical run's missing final `spirv_local_storage` evidence; history mode does not convert it into final acceptance. The preserved `binaries-final-d2` bundle predates the zero-extinction correction, and `binaries-postfix` predates backend-stage diagnostics.

### Completed final cost result

The [final summary](../out/architecture-2026-10-02/paired-costs-final-stages/summary.json), SHA256 `49FDD58A3FC90B7E4F050C06D1CCF5EB3C710EC0F349469E97410AA6892C4967`, contains **30/30 completed renders**. The [strict final audit](../out/architecture-2026-10-02/paired-costs-final-stages/compact-results-stages-final.json), SHA256 `60045EFF3B053466E8152D9212BB0F50BCE2D043296B3BC8818356A1F5996D32`, returned exit zero with `status=complete`, 30 observed runs and no issues. Its [CSV](../out/architecture-2026-10-02/paired-costs-final-stages/compact-results-stages-final.csv) retains every paired ratio and candidate backend stage. The baseline is Sowilo `4dbf2b6` clean / Runes `ef1909d`; the candidate is Sowilo `4dbf2b6` dirty / clean Runes `889f852a`, using the [frozen stage-timing bundle](../out/architecture-2026-10-02/binaries-stage-timings/inventory.json), SHA256 `BE37768DB39140F6DE28461CF3ACC7CF072AF2392DEADCCC9EBA84EFE46D5897`. Candidate renderer SHA256 is `995FC7C705BCD5FD20D27B710B1043978CD2DE398780959C052585A4D3CD728D`; producer SHA256 is `F76B3AD08D3015243C7A47A4A0DD45D38B5AFDF136BC3489801F52E4D3ADA311`.

All ratios below are candidate/baseline, in seed order `310019 / 310027 / 310043`. Median times are computed separately for each binary; their ratio is distinct from the median of the three paired ratios.

| Scene | GPU medians B→C (ms) | GPU ratios, all three pairs | GPU ratio of medians | Compile medians B→C (s) | Compile ratios, all three pairs | Compile ratio of medians |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 152.56→197.24 | 1.2972 / 1.2975 / 0.7455 | 1.2929 | 12.948→11.355 | 0.8769 / 1.0738 / 0.8404 | 0.8769 |
| Spatial fields | 475.61→417.06 | 0.8205 / 0.8769 / 1.2180 | 0.8769 | 17.916→15.397 | 0.8507 / 0.8830 / 0.9233 | 0.8594 |
| Eight-region overlap | 1873.15→1900.79 | 1.0409 / 0.9463 / 0.9987 | 1.0148 | 11.070→10.070 | 0.9247 / 0.8817 / 0.9002 | 0.9097 |
| 69-region overflow | 10618.14→10620.05 | 1.0042 / 0.9874 / 1.0002 | 1.0002 | 28.196→25.440 | 0.8939 / 0.8985 / 0.9939 | 0.9022 |
| Functional/URM | 8627.97→8460.99 | 0.9737 / 0.9725 / 0.9836 | 0.9806 | 240.614→223.972 | 0.9406 / 0.9151 / 0.9365 | 0.9308 |

The constant result is an **unstable adverse observation**, not a regression-free result: two pairs increase GPU time by about 29.7%, while the third decreases it by 25.5%. Spatial also changes direction. Fourteen of fifteen pairs have different automatic sample-count vectors, and no clock/occupancy evidence isolates the cause. The old roughly 12.5% overflow GPU regression does not reproduce in this run; the three current changes range from −1.26% to +0.42%. Functional/URM's three GPU ratios are below one, but these three pairs do not establish a general speedup or component attribution. The smaller compile times in this fixed experiment do not resolve the unchanged 180/210 s CLI gates.

The [independent evidence review](../out/architecture-2026-10-02/independent-final-cost-review/review.json), SHA256 `97C1DC5C073E29BC2BA1CDBAC4D2DA4AF6CC75312F5B5EA4FDD9EF1369C95717`, verified **15/15 byte-identical paired EXRs**, equal upload dictionaries, effective modes and render settings, matching locked inputs/record hashes, full 256 SPP, zero numerical failures and no cancellation. This is equality of these serialized outputs, not an independent image-error estimate or coverage of every rendering mode.

| Scene | Candidate SPIR-V generation/validation median (s) | Candidate synchronous native-pipeline median (s) | Optimized IR nodes / locals | Emitted Function variables | Private arrays / declared bytes | Volume upload bytes B=C |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 1.503 | 9.641 | 106270 / 48911 | 6630 | 24 / 1064 | 708 |
| Spatial fields | 1.385 | 13.891 | 119595 / 54990 | 7001 | 36 / 1304 | 5125248 |
| Eight-region overlap | 1.284 | 8.616 | 106270 / 48911 | 6630 | 24 / 2688 | 4964 |
| 69-region overflow | 2.528 | 22.591 | 196932 / 90329 | 9261 | 24 / 15680 | 42052 |
| Functional/URM | 9.396 | 213.888 | 528838 / 240992 | 19438 | 92 / 5216 | 5125248 |

Each candidate stage median above has **three reported cold requests**, with shader and specialization cache misses; missing historical baseline stages remain null. SPIR-V time covers validation, generation and assembly. Native-pipeline time covers the synchronous `vkCreateComputePipelines` API call, including its driver work, and is **not driver-internal compiler-only time**. Functional/URM's three native calls take 205.76–215.86 s, or 95.58–95.74% of the inclusive backend interval; SPIR-V takes 9.39–9.74 s. Nested intervals must not be summed as independent wall time. Declared arrays and emitted Function variables are structural counts, not measured registers, spills, occupancy or live GPU memory. Equivalent baseline diagnostics are unavailable, so no single Value/Var, query-cache, phase or lowering contribution is isolated.

Record the following without replacing unavailable baseline fields with zeros:

| Quantity | Meaning / interpretation |
| --- | --- |
| GPU submission time and paired ratios | Fixed-work sampling/submission cost, including dispatch/transfer overhead in the profiled scope; three paired values and medians are descriptive, not a general renderer speedup. |
| Compile/preparation CPU time | Separate recording/IR stages where exposed, including `finalization_expanded_validation_cpu_ms` and `compile_input_validation_cpu_ms`; backend lowering/compile time is inclusive of driver compilation and specialization. Cache state must be identified. |
| Upload bytes/resources | Actual reported uploads, shared assets and runtime buffers. Byte equality alone is not a fetch-cost measurement. |
| Recorded nodes, locals, private/shared allocations and bytes | Declared IR storage and structural complexity. These are not measured registers, spills, device occupancy, or live device memory. |
| Numerical and replay contract | Validation failures/cancellation must remain zero; effective modes, SPP, submissions, scene/asset identity, and unclamped Film metadata must match the workload. Native replay tests establish output contracts separately. |

Candidate compiler/storage diagnostics are required by the benchmark format. Per-submission sample-count vectors are saved for both binaries; equal total SPP does not imply identical automatic batch schedules. Compare those vectors before attributing GPU submission ratios solely to kernel work.

The benchmark writes EXRs and saves metadata hashes but does not decode images or independently recompute image error. The separate final evidence review verifies byte equality for the 15 paired EXRs. This experiment measures the combined architecture change; it cannot attribute a ratio uniquely to snapshot semantics, IR optimization, query caching, or typed phases. An unavailable baseline field stays unavailable.

## Diagnostic limits and completion criteria

`preparation_diagnostics()` reports recording, validation, expansion, optimization, node/local/allocation counts, and explicit Callable contributions. `CompileOptions::diagnostics` adds cache/backend information. Ordinary C++ helpers still assemble inline IR and are not automatically identified as reusable device functions. `call_at` provides explicit caller locations; ordinary operator-call locations can point into the library.

The optimizer preserves allocation identities and strict FP/effect order. Smaller node counts do not prove less GPU memory or faster execution. The small on/off fixture's backend timings are not a rendering performance experiment. Returned compiler errors can carry generated source; an access violation does not guarantee a recoverable diagnostic return.

The bounded contract review distinguishes missing coverage from demonstrated implementation errors:

| Contract | Code / evidence boundary | Unclosed item |
| --- | --- | --- |
| Shadow query isolation | All transmittance trackers construct `QueryRole::Extinction` cursors; `runtime_traversal.hpp` uses host conditions for scattering/emission preparation and rejects transport-only queries. The role fixture includes spatial albedo and independent emission. | Final native estimator/control and production replay checks passed. No additional attribute/source read was identified; remaining CLI acceptance is separate. |
| Query reset and cache certificates | `runtime_medium_query.hpp` invalidates acceleration state without clearing sticky failure. Existing query-cache fixtures compare cold/warm raw bits across reverse queries, short/long limits, boundaries, source-only frames, and different grid layouts. | Recorded cache, geometry/scaling/control checks passed; no new reset/certificate defect was identified. The separate complete functional-entry retry now passes under the original budget; remaining post-fix acceptance is tracked above. |
| Prepared events and full mixtures | Postfix priority tests exercise independent event owners, repeated fixed draws, NaN/None failure propagation, complete 69-region closures, and guided normalization/moments. | Four production Rayleigh replay revalidations and native volume contracts passed. Final paired cost evidence is complete; complete CLI remains open. |
| Guiding bypass and proposal moment | The native suite checks flat/no-extra-IR identity, failed points, full RGB/PDF/moments, overflow, and the new empty/pure-absorption invalid moment. | Native production replay and the later complete 18-render volume-guiding CLI passed. |
| IR limits and source diagnostics | Success-path counters, explicit caller locations, optimization/cache parity and the bounded depth-limit caller/chain assertions passed in the final Runes suite. Limits remain in `recorded_function.cpp`. | The small fixture validates depth-limit failure diagnostics; it is not a million-node renderer benchmark or proof that every failure can return generated source. |
| Runtime-only production dependency | Renderer selection and CPU planning are runtime-only. A pure CPU plan replaces descriptor inputs; legacy GPU DSL/uploader sources are admitted only by the reference test target. | Source/include and formula mapping review found no change to upload mathematics; the full build and final native upload/parity checks passed. Full production acceptance remains open. |

The four stage interfaces exist. The latest integration status at the beginning
of this document governs current acceptance: coefficient, guiding and all four
Rayleigh CLI suites passed, while material URM still exceeded its original
180 s compilation deadline. Prior native and cost results retain their stated
source applicability and measurement limits. Overall acceptance remains open;
no general SSA optimizer/Phi construction, native device-function delivery or
general performance improvement is implied.
