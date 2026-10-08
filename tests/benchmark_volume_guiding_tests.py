"""CPU contracts for the held-out equal-GPU-time volume guiding benchmark.

These tests mock renderer launches. They do not compile or execute a GPU backend.
"""
import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_volume_guiding as benchmark
import benchmark_volume_direct as old_suite


class GuidingBenchmarkTests(unittest.TestCase):
    def arguments(self, *extra):
        return ["--renderer", "renderer", "--reader", "reader", "--output",
                str(benchmark.ROOT / "out/guiding-contract"), *extra]

    def metadata(self, variant="collision-phase", spp=32, seed=310019, angular_enabled=None):
        direct, direction = benchmark.VARIANTS[variant]
        cache = direction == "lighting-cache"
        effective = "collision" if direct == "auto" else direct
        # Held-out constant legacy coefficients legitimately need no field program.
        counts = {"volume_regions": 1, "volume_asset_bytes": 0, "volume_field_program_bytes": 0,
                  "volume_cell_bytes": 160, "volume_emitter_bytes": 0, "volume_table_bytes": 1024,
                  "volume_aggregate_bytes": 112, "volume_emitter_aggregate_bytes": 64,
                  "volume_gpu_bytes": 1200 + (benchmark.CACHE_BYTES if cache else 0),
                  "volume_resource_count": 7 + int(cache)}
        if cache:
            counts.update(volume_direction_guide_enabled=1, volume_direction_guide_bytes=benchmark.CACHE_BYTES)
        return {
            "backend": "vulkan", "numerics": {"failed_pixels": 0},
            "volume_direct_sampling": direct, "volume_direction_guide": direction,
            "volume_direct_sampling_requested": direct, "volume_direct_sampling_effective": effective,
            "volume_direct_sampling_reason": "auto-no-validated-policy" if direct == "auto" else "explicit-" + direct,
            **({"volume_direct_sampling_optical_depth_bound": None} if direct == "auto" else {}),
            "volume_direction_guide_enabled": cache,
            "volume_direction_guide_angular_enabled": cache if angular_enabled is None else angular_enabled,
            "volume_sampling": "collision", "transmittance": "rrt", "sampler": "independent",
            "light_sampler": "power", "film": "exr", "spp": spp, "seed": seed,
            "requested_spp": spp, "submitted_spp": spp,
            "width": 32, "height": 32, "depth": 4, "cancelled": False,
            "scene_film": {"max_component": None},
            "volume_statistics": {"coefficient_queries": 32768, "guide_queries": 8192},
            "timing": {"submissions": [{"gpu_ms": 200., "cpu_ms": 3., "first_sample": 0,
                                         "sample_count": 1, "completed_spp": 1},
                                        {"gpu_ms": 300., "cpu_ms": 4., "first_sample": 1,
                                         "sample_count": spp - 1, "completed_spp": spp}],
                       "kernel_compile_cpu_ms": 1000.,
                       "startup": {"counts": counts,
                                   "cpu_operation_ms": {"volume_guide": 19.},
                                   "gpu_submission_ms": {"volume_guide_upload": 2.}},
                       "scene_load_cpu_ms": 7., "preparation_phases_cpu_ms": {"compile": 1000.},
                       "stages_cpu_ms": {"prepare_renderer": 1030.}, "total_through_image_output_cpu_ms": 1600.},
        }

    def test_import_does_not_launch_programs(self):
        spec = importlib.util.spec_from_file_location("guiding_import_contract", benchmark.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Unexpected external launch")):
            spec.loader.exec_module(module)
        self.assertEqual(tuple(module.VARIANTS), tuple(benchmark.VARIANTS))

    def test_fixed_defaults_and_variants(self):
        args = benchmark.parse_arguments(self.arguments())
        self.assertEqual((args.backend, args.size, args.depth, args.target_gpu_ms), ("vulkan", 32, 4, 500))
        self.assertEqual((args.pilot_spp, args.reference_spp), (32, 65536))
        self.assertEqual((args.render_timeout_seconds, args.max_calibrated_spp, args.total_deadline_seconds),
                         (600., 131072, 21600.))
        self.assertEqual(len(args.seeds), 7)
        self.assertEqual(len(args.reference_seeds), 4)
        self.assertEqual(args.tail_seeds, [])
        self.assertEqual(args.time_tolerance, .15)
        self.assertEqual(args.variants, list(benchmark.VARIANTS))
        self.assertEqual(set(benchmark.VARIANTS.values()), {
            ("collision", "phase"), ("distance-equiangular-mis", "phase"), ("auto", "phase"),
            ("auto", "lighting-cache"), ("collision", "lighting-cache")})
        self.assertEqual(benchmark.VARIANTS[benchmark.BASELINE], ("collision", "phase"))
        roles = [*args.seeds, *args.reference_seeds, *args.tail_seeds, *benchmark.PILOT_SEEDS,
                 benchmark.VERIFICATION_SEED]
        self.assertEqual(len(roles), len(set(roles)))

    def test_rejects_seed_reuse_loose_timing_and_unbounded_probes(self):
        bad_arguments = (
            ("--seeds", "1", "1"),
            ("--seeds", "870013", "1"),
            ("--tail-seeds", "731923489"),
            ("--seeds", str(benchmark.VERIFICATION_SEED), "2"),
            ("--reference-seeds", "1"),
            ("--seeds", "-1", "2"),
            ("--target-gpu-ms", "nan"),
            ("--time-tolerance", ".2"),
            ("--backend", "metal"),
            ("--reference-spp", str(2**32)),
            ("--max-calibrated-spp", "0"),
            ("--max-calibrated-spp", str(2**32)),
            ("--max-calibrated-spp", "31"),
            ("--render-timeout-seconds", "0"),
            ("--render-timeout-seconds", "nan"),
            ("--render-timeout-seconds", "inf"),
            ("--total-deadline-seconds", "-1"),
            ("--total-deadline-seconds", "nan"),
            ("--total-deadline-seconds", "inf"),
            ("--tail-seeds", *map(str, range(100, 133))),
            ("--cases", "large-area", "large-area"),
        )
        for extra in bad_arguments:
            with self.subTest(extra=extra), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                benchmark.parse_arguments(self.arguments(*extra))

    def test_command_preserves_transport_and_raw_output_contract(self):
        args = benchmark.parse_arguments(self.arguments())
        for variant, (direct, direction) in benchmark.VARIANTS.items():
            command = benchmark.render_command(args, {"cases": {"case": "scene.json"}}, "case", variant,
                                               64, 123, Path("run"))
            value = lambda key: command[command.index(key) + 1]
            self.assertEqual(value("--volume-direct-sampling"), direct)
            self.assertEqual(value("--volume-direction-guide"), direction)
            self.assertEqual(value("--volume-sampling"), "collision")
            self.assertEqual(value("--transmittance"), "rrt")
            self.assertEqual(value("--film"), "exr")
            self.assertEqual(value("--sampler"), "independent")
            self.assertIn("--volume-statistics", command)
            self.assertNotIn("--preview", command)
            self.assertNotIn("--exposure", command)

    def test_heldout_geometry_and_lighting_are_independent_of_prior_suite(self):
        new = benchmark.scene_suite(32, "density", "bright", "flat")
        previous = old_suite.scene_suite(32, "density", "flat")
        self.assertEqual(set(new), set(benchmark.CASES))
        for scene in new.values():
            self.assertNotIn("max_component", scene["film"])
            self.assertEqual(scene["film"]["filter"], {"type": "box", "radius": .5})
            self.assertTrue(all(scene != old for old in previous.values()))
        self.assertNotEqual(new["offset-point"]["lights"], previous["homogeneous-point"]["lights"])
        self.assertNotEqual(new["offset-spot"]["lights"], previous["homogeneous-spot"]["lights"])
        hetero = new["heterogeneous-colored-lights"]
        self.assertEqual(hetero["media"][0]["type"], "grid")
        self.assertEqual(len(hetero["lights"]), 3)
        self.assertGreater(new["dense-control"]["media"][0]["sigma_s"][0], 3)
        area = new["large-area"]["geometry"][0]
        self.assertGreater(area["p1"][0] - area["p0"][0], 3)
        bright, flat = new["anisotropic-bright-environment"], new["flat-environment-control"]
        self.assertEqual(bright["media"], flat["media"])
        self.assertEqual(bright["camera"], flat["camera"])
        self.assertGreater(bright["media"][0]["g"], .8)
        self.assertEqual(bright["lights"], [])
        self.assertNotEqual(bright["environment"]["filename"], flat["environment"]["filename"])

    def test_generated_environments_keep_finite_hdr_patch_and_flat_control(self):
        with tempfile.TemporaryDirectory() as directory:
            bright, flat = Path(directory) / "bright.pfm", Path(directory) / "flat.pfm"
            benchmark.write_environments(bright, flat)
            header, payload = bright.read_bytes().split(b"-1.0\n", 1)
            self.assertEqual(header, b"PF\n64 32\n")
            values = np.frombuffer(payload, dtype="<f4").reshape(32, 64, 3)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue((values > 0).all())
            self.assertGreater(values.max(), 100.)
            self.assertLess(np.median(values), .04)
            self.assertEqual(flat.read_bytes()[:12], b"PF\n1 1\n-1.0\n")
            np.testing.assert_allclose(struct.unpack("<3f", flat.read_bytes()[12:]), [.37, .49, .28])

    def test_internal_points_are_stress_and_new_point_is_strictly_outside_support(self):
        scenes = benchmark.scene_suite(32, "density", "bright", "flat")
        self.assertEqual(benchmark.STRESS_CASES, {"offset-point", "heterogeneous-colored-lights"})
        for case in benchmark.STRESS_CASES:
            self.assertEqual(benchmark.case_role(case), "internal-point-stress")
        exterior = scenes["exterior-point"]
        region, light = exterior["volumes"][0], exterior["lights"][0]
        self.assertAlmostEqual(light["position"][0] - region["max"][0], .42)
        self.assertTrue(all(region["min"][i] < region["max"][i] for i in range(3)))
        self.assertEqual(benchmark.case_role("exterior-point"), "efficiency-measurement")
        self.assertEqual(exterior["media"], scenes["offset-point"]["media"])
        self.assertEqual(exterior["volumes"], scenes["offset-point"]["volumes"])
        self.assertEqual(exterior["camera"], scenes["offset-point"]["camera"])
        self.assertNotEqual(exterior["lights"], scenes["offset-point"]["lights"])

    def test_timing_only_calibration_does_not_consume_measurement_or_error(self):
        args = benchmark.parse_arguments(self.arguments())
        calls = []

        def run(case, variant, spp, seed, label):
            calls.append((case, variant, spp, seed, label))
            # No image, MSE or statistics exist in this record: calibration may
            # only use cost and the fixed target.
            return {"gpu_ms": spp * 2., "record": label}

        result = benchmark.calibrate(args, run, "offset-point", "auto-lighting-cache")
        self.assertEqual(result["spp"], 250)
        self.assertEqual([call[2] for call in calls], [32, 250])
        self.assertEqual([call[3] for call in calls], list(benchmark.PILOT_SEEDS[:2]))
        self.assertTrue(set(call[3] for call in calls).isdisjoint(args.seeds + args.reference_seeds))
        self.assertEqual(len(result["pilot_records"]), 2)
        self.assertTrue(result["timing_verified"])

    def test_last_forecast_requires_an_independent_actual_timing_verification(self):
        args = benchmark.parse_arguments(self.arguments())
        calls = []
        timings = iter((64., 300., 300., 500.))
        def run(case, variant, spp, seed, label):
            calls.append((spp, seed, label))
            return {"gpu_ms": next(timings), "record": label}
        result = benchmark.calibrate(args, run, "exterior-point", "auto-phase")
        self.assertEqual([call[0] for call in calls], [32, 250, 417, 695])
        self.assertEqual([call[1] for call in calls], [*benchmark.PILOT_SEEDS, benchmark.VERIFICATION_SEED])
        self.assertTrue(set(call[1] for call in calls).isdisjoint(args.seeds + args.reference_seeds))
        self.assertEqual((result["status"], result["spp"], result["timing_verified"]), ("complete", 695, True))
        self.assertEqual(result["verification_record"], calls[-1][2])
        self.assertEqual(len(result["pilot_records"]), 4)

    def test_failed_final_timing_verification_cannot_complete_calibration(self):
        args = benchmark.parse_arguments(self.arguments())
        calls, updates = [], []
        def run(case, variant, spp, seed, label):
            calls.append((spp, seed))
            return {"gpu_ms": 300., "record": label}
        with self.assertRaisesRegex(RuntimeError, "remains outside the timing tolerance"):
            benchmark.calibrate(args, run, "exterior-point", "auto-phase",
                                on_update=lambda state: updates.append(copy.deepcopy(state)))
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[-1][1], benchmark.VERIFICATION_SEED)
        self.assertEqual(updates[-1]["status"], "uncalibrated")
        self.assertFalse(updates[-1]["timing_verified"])
        self.assertEqual(len(updates[-1]["pilot_records"]), 4)

    def test_calibration_rejects_over_budget_without_clamping_or_launching_a_huge_pilot(self):
        args = benchmark.parse_arguments(self.arguments())
        calls, updates = [], []

        def run(case, variant, spp, seed, label):
            calls.append((spp, seed))
            return {"gpu_ms": .001, "record": "successful-pilot"}

        with self.assertRaisesRegex(RuntimeError, "exceeding --max-calibrated-spp 131072"):
            benchmark.calibrate(args, run, "offset-point", "auto-phase",
                                on_update=lambda state: updates.append(copy.deepcopy(state)))
        self.assertEqual(calls, [(32, benchmark.PILOT_SEEDS[0])])
        self.assertEqual(updates[-1]["status"], "rejected-over-budget")
        self.assertEqual(updates[-1]["pilot_records"], ["successful-pilot"])
        self.assertGreater(updates[-1]["estimated_spp"], args.max_calibrated_spp)
        self.assertNotEqual(updates[-1]["spp"], args.max_calibrated_spp)

        # A pilot already inside the strict time tolerance at the configured
        # cap needs no larger second pilot, even if its point estimate is higher.
        capped = benchmark.parse_arguments(self.arguments("--max-calibrated-spp", "32"))
        result = benchmark.calibrate(capped, lambda *unused: {"gpu_ms": 435., "record": "within-budget"},
                                     "offset-point", "auto-phase")
        self.assertEqual((result["status"], result["spp"]), ("complete", 32))
        # Reference coverage is independently requested, not silently clipped
        # when the calibrated candidate budget is lower than the reference.
        self.assertEqual(capped.reference_spp, 65536)

    def test_every_external_process_timeout_is_capped_by_the_remaining_total_budget(self):
        args = benchmark.parse_arguments(self.arguments())
        args._benchmark_deadline = 100.
        with patch.object(benchmark.time, "monotonic", return_value=95.):
            self.assertEqual(benchmark.process_timeout(args), 5.)
            with patch.object(benchmark, "capture", return_value={}) as capture:
                benchmark.budgeted_capture(args, ["renderer", "--device-info"])
                self.assertEqual(capture.call_args.kwargs["timeout"], 5.)
            with patch.object(benchmark, "read_exr", return_value=np.zeros((1, 1, 3))) as reader:
                benchmark.read_benchmark_image(args, Path("image.exr"))
                self.assertEqual(reader.call_args.kwargs["timeout"], 5.)
        with patch.object(benchmark.time, "monotonic", return_value=100.), \
                patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Expired budget launched a process")), \
                self.assertRaises(benchmark.BenchmarkDeadlineExceeded):
            benchmark.budgeted_capture(args, ["renderer"])

    def test_provenance_records_compiler_version_for_string_and_filepath_cmake_entries(self):
        for cache_type in ("STRING", "FILEPATH"):
            with self.subTest(cache_type=cache_type), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                build, output = root / "build", root / "out"
                build.mkdir()
                output.mkdir()
                args = SimpleNamespace(renderer=build / "renderer", reader=build / "reader",
                                       output=output, backend="vulkan", fixture=None)
                args.renderer.write_bytes(b"renderer binary")
                args.reader.write_bytes(b"reader binary")
                # Spaces are preserved because capture receives argv directly.
                compiler = str(root / "tool chain/clang++.exe")
                cache = build / "CMakeCache.txt"
                cache.write_text("CMAKE_CXX_FLAGS:STRING=-O3\n" +
                                 f"CMAKE_CXX_COMPILER:{cache_type}={compiler}\n", encoding="utf-8")
                calls = []
                def capture(command, cwd=None):
                    command = list(map(str, command))
                    calls.append(command)
                    return {"command": command, "returncode": 0,
                            "stdout": "mock Clang version 22\n", "stderr": ""}
                with patch.object(old_suite, "source_provenance", return_value={}), \
                        patch.object(old_suite.platform, "platform", return_value="test-platform"), \
                        patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Provenance mock launched a program")):
                    record = old_suite.provenance(args, {"fixed_config": True},
                                                  capture_operation=capture, gpu_operation=lambda: {})
                self.assertIn([compiler, "--version"], calls)
                self.assertEqual(record["compiler_version"]["command"], [compiler, "--version"])
                self.assertEqual(record["compiler_version"]["stdout"], "mock Clang version 22\n")
                self.assertEqual(record["cmake_cache_sha256"], benchmark.sha(cache))
                self.assertEqual((output / "CMakeCache.txt").read_bytes(), cache.read_bytes())
                saved = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["compiler_version"], record["compiler_version"])

    def test_reference_average_is_fp64_and_noise_is_not_subtracted(self):
        images = [np.full((2, 2, 3), value, dtype=np.float32) for value in (1., 3., 5., 7.)]
        reference, noise = benchmark.reference_statistics(images)
        self.assertEqual(reference.dtype, np.float64)
        np.testing.assert_array_equal(reference, np.full((2, 2, 3), 4.))
        self.assertAlmostEqual(noise, 5. / 3.)
        measurement = benchmark.measure_error(np.zeros_like(reference), reference, 500)
        self.assertEqual(measurement["mse"], 16.)
        self.assertEqual(measurement["gpu_error_product"], 8000.)
        # A FP32 sum would drop these unit contributions after the first term.
        wide = [np.full((1, 1, 3), value, dtype=np.float32) for value in (2**26, 1., 1., 1.)]
        average, _ = benchmark.reference_statistics(wide)
        self.assertEqual(average[0, 0, 0], (2**26 + 3) / 4.)

    def test_error_statistics_preserve_signed_raw_rgb(self):
        image = np.array([[[-2., 100., .5]]], dtype=np.float32)
        reference = np.zeros((1, 1, 3), dtype=np.float64)
        values = benchmark.measure_error(image, reference, 500)
        self.assertEqual(values["mean_rgb"], [-2., 100., .5])
        self.assertEqual(values["signed_mean_rgb"], [-2., 100., .5])
        self.assertAlmostEqual(values["mse"], (4 + 10000 + .25) / 3)
        self.assertEqual(values["negative_rgb_component_count"], 1)
        for bad in (np.zeros((2, 1, 3)), np.full((1, 1, 3), np.nan)):
            with self.assertRaises(RuntimeError):
                benchmark.measure_error(bad, reference, 500)

    def test_time_gate_requires_target_ratio_and_every_pair(self):
        rows = lambda times: [{"seed": 10 + i, "gpu_ms": value} for i, value in enumerate(times)]
        baseline = rows([500., 500.])
        self.assertTrue(benchmark.compare_times(baseline, rows([575., 575.]), 500, .15)["time_matched"])
        self.assertFalse(benchmark.compare_times(baseline, rows([576., 576.]), 500, .15)["time_matched"])
        # Means match, but the individual seed budgets do not.
        result = benchmark.compare_times(baseline, rows([400., 600.]), 500, .15)
        self.assertTrue(result["mean_time_matched"])
        self.assertFalse(result["time_matched"])
        # Each mean is within target tolerance, while their ratio is not.
        self.assertFalse(benchmark.compare_times(rows([430., 430.]), rows([570., 570.]), 500, .15)["time_matched"])
        with self.assertRaises(ValueError):
            benchmark.compare_times(baseline, list(reversed(baseline)), 500, .15)

    def test_metadata_requires_native_integrity_requested_modes_and_unclamped_film(self):
        args = benchmark.parse_arguments(self.arguments())
        metadata = self.metadata()
        self.assertEqual(benchmark.validate_metadata(metadata, "", args, "collision-phase", 32, 310019), (500., 7.))
        invalid = []
        for key, value in (("backend", "metal"), ("volume_direction_guide", "lighting-cache"),
                           ("volume_direct_sampling", "auto"), ("spp", 31), ("seed", 123), ("cancelled", True)):
            changed = copy.deepcopy(metadata)
            changed[key] = value
            invalid.append((changed, ""))
        for log in ("Vulkan validation error: descriptor", "SYNC-HAZARD", "VK_ERROR_DEVICE_LOST", "GPU fault"):
            invalid.append((metadata, log))
        for field, value in (("numerics", {"failed_pixels": 1}), ("scene_film", {"max_component": 20})):
            changed = copy.deepcopy(metadata)
            changed[field] = value
            invalid.append((changed, ""))
        for timestamp in (None, float("nan"), -1.):
            changed = copy.deepcopy(metadata)
            changed["timing"]["submissions"][0]["gpu_ms"] = timestamp
            invalid.append((changed, ""))
        for changed, log in invalid:
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                benchmark.validate_metadata(changed, log, args, "collision-phase", 32, 310019)

    def test_prepared_modes_and_actual_cache_allocations_are_required(self):
        args = benchmark.parse_arguments(self.arguments())
        for variant in benchmark.VARIANTS:
            metadata = self.metadata(variant)
            self.assertEqual(benchmark.validate_metadata(metadata, "", args, variant, 32, 310019), (500., 7.))
            for key in ("volume_direct_sampling_requested", "volume_direct_sampling_effective",
                        "volume_direct_sampling_reason", "volume_direction_guide_enabled",
                        "volume_direction_guide_angular_enabled"):
                changed = copy.deepcopy(metadata)
                del changed[key]
                with self.subTest(variant=variant, missing=key), self.assertRaises(RuntimeError):
                    benchmark.validate_metadata(changed, "", args, variant, 32, 310019)
        invalid = []
        automatic = self.metadata("auto-lighting-cache")
        self.assertEqual((automatic["volume_direct_sampling_effective"],
                          automatic["volume_direct_sampling_reason"],
                          automatic["volume_direct_sampling_optical_depth_bound"]),
                         ("collision", "auto-no-validated-policy", None))
        # Retain validation of historical prepared MIS records. New Auto has
        # no validated selection policy and therefore remains collision.
        historical = copy.deepcopy(automatic)
        historical.update(volume_direct_sampling_effective="distance-equiangular-mis",
                          volume_direct_sampling_reason="auto-small-bounded-point-spot",
                          volume_direct_sampling_optical_depth_bound=2.5)
        self.assertEqual(benchmark.validate_metadata(historical, "", args, "auto-lighting-cache", 32, 310019), (500., 7.))
        for key, value in (("volume_direct_sampling_requested", "collision"),
                           ("volume_direct_sampling_effective", None), ("volume_direct_sampling_effective", "auto"),
                           ("volume_direct_sampling_effective", "collision"),
                           ("volume_direct_sampling_reason", "explicit-distance-equiangular-mis"),
                           ("volume_direct_sampling_optical_depth_bound", None),
                           ("volume_direct_sampling_optical_depth_bound", 4.01),
                           ("volume_direction_guide_enabled", False)):
            changed = copy.deepcopy(historical)
            changed[key] = value
            invalid.append(changed)
        changed = self.metadata()
        changed["volume_direct_sampling_effective"] = "distance-equiangular-mis"
        invalid.append(changed)
        for key, value in (("volume_direction_guide_bytes", 0), ("volume_direction_guide_enabled", 0),
                           ("volume_resource_count", 7), ("volume_gpu_bytes", benchmark.CACHE_BYTES),
                           ("volume_aggregate_bytes", 0), ("volume_emitter_aggregate_bytes", -1),
                           ("volume_table_bytes", 1), ("volume_cell_bytes", True)):
            changed = copy.deepcopy(automatic)
            changed["timing"]["startup"]["counts"][key] = value
            invalid.append(changed)
        for key in ("volume_table_bytes", "volume_direction_guide_bytes", "volume_field_program_bytes"):
            changed = copy.deepcopy(automatic)
            del changed["timing"]["startup"]["counts"][key]
            invalid.append(changed)
        for changed in invalid:
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                benchmark.validate_metadata(changed, "", args, "auto-lighting-cache", 32, 310019)
        fallback = copy.deepcopy(automatic)
        fallback.update(volume_direct_sampling_effective="collision",
                        volume_direct_sampling_reason="auto-optical-depth-bound-exceeds-4",
                        volume_direct_sampling_optical_depth_bound=5.)
        self.assertEqual(benchmark.validate_metadata(fallback, "", args, "auto-lighting-cache", 32, 310019), (500., 7.))
        fallback.update(volume_direct_sampling_reason="auto-unbounded-extinction-support",
                        volume_direct_sampling_optical_depth_bound=None)
        self.assertEqual(benchmark.validate_metadata(fallback, "", args, "auto-lighting-cache", 32, 310019), (500., 7.))

    def test_new_cache_representation_and_scene_angular_enablement_are_not_inferred_from_request(self):
        self.assertEqual(benchmark.CACHE_BYTES, 8256)
        args = benchmark.parse_arguments(self.arguments())
        for case in benchmark.CASES:
            for variant in benchmark.VARIANTS:
                cache = benchmark.VARIANTS[variant][1] == "lighting-cache"
                angular = cache and case in benchmark.ANGULAR_CASES
                metadata = self.metadata(variant, angular_enabled=angular)
                contract = benchmark.sampling_contract(metadata, variant, case)
                self.assertIs(contract["volume_direction_guide_angular_enabled"], angular)
                self.assertEqual(benchmark.validate_metadata(metadata, "", args, variant, 32, 310019, case), (500., 7.))
                metadata["volume_direction_guide_angular_enabled"] = not angular
                with self.assertRaisesRegex(RuntimeError, "angular|Angular"):
                    benchmark.validate_metadata(metadata, "", args, variant, 32, 310019, case)
        legacy = self.metadata("collision-lighting-cache", angular_enabled=False)
        legacy["timing"]["startup"]["counts"]["volume_direction_guide_bytes"] = (4 + 8**3 * 128) * 16
        legacy["timing"]["startup"]["counts"]["volume_gpu_bytes"] = 1200 + (4 + 8**3 * 128) * 16
        with self.assertRaisesRegex(RuntimeError, "affine-row allocation"):
            benchmark.validate_metadata(legacy, "", args, "collision-lighting-cache", 32, 310019, "exterior-point")
        for bad in (None, 0, 1, "false"):
            changed = self.metadata()
            changed["volume_direction_guide_angular_enabled"] = bad
            with self.assertRaisesRegex(RuntimeError, "angular"):
                benchmark.sampling_contract(changed, "collision-phase")

    def test_submission_intervals_cover_the_published_film(self):
        args = benchmark.parse_arguments(self.arguments())
        invalid = []
        for key in ("submitted_spp", "requested_spp"):
            changed = self.metadata()
            changed[key] = 31
            invalid.append(changed)
        for key, value in (("first_sample", 2), ("sample_count", 0), ("completed_spp", 31),
                           ("sample_count", 30)):
            changed = self.metadata()
            changed["timing"]["submissions"][1][key] = value
            invalid.append(changed)
        changed = self.metadata()
        changed["timing"]["submissions"] = []
        invalid.append(changed)
        for changed in invalid:
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                benchmark.validate_metadata(changed, "", args, "collision-phase", 32, 310019)

    def test_fixed_scene_cannot_change_prepared_strategy_between_seeds(self):
        row = {"mse": 1., "gpu_ms": 500., "queries_per_pixel": 1., "gpu_error_product": 500.,
               "wall_seconds": 2., "spp": 32, "seed": 1, "mean_rgb": [1., 1., 1.],
               "signed_mean_rgb": [0., 0., 0.], "record": "first",
               "volume_statistics": {}, "volume_statistics_per_pixel": {},
               "volume_statistics_per_camera_sample": {},
               "sampling_contract": benchmark.sampling_contract(self.metadata("auto-phase"), "auto-phase")}
        second = copy.deepcopy(row)
        second.update(seed=2, record="second")
        unchanged = benchmark.aggregate_measurements([row, second])
        self.assertEqual(unchanged["sampling_contract"], row["sampling_contract"])
        second["sampling_contract"].update(volume_direct_sampling_effective="collision",
                                            volume_direct_sampling_reason="auto-unsupported-light-kind")
        with self.assertRaises(RuntimeError):
            benchmark.aggregate_measurements([row, second])

    def test_hash_validation_rejects_missing_or_mutated_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            path.write_bytes(b"original")
            files = {str(path): benchmark.sha(path)}
            benchmark.verify_hashes(files, "Input")
            path.write_bytes(b"mutated")
            with self.assertRaises(RuntimeError):
                benchmark.verify_hashes(files, "Input")
            with self.assertRaises(RuntimeError):
                benchmark.verify_hashes({str(path.parent / "missing"): "hash"}, "Input")

    def test_prepare_only_generates_inputs_without_renderer_or_gpu_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/prepared"
            with patch.object(benchmark, "ROOT", root), patch.object(benchmark.subprocess, "run",
                    side_effect=AssertionError("prepare-only launched an external program")), patch("sys.stdout", new=io.StringIO()):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", "offset-point", "flat-environment-control", "--prepare-only"])
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            inputs = json.loads((output / "inputs.json").read_text(encoding="utf-8"))
            self.assertEqual(config["reference_variant"], "collision-phase")
            self.assertEqual(inputs["suite_role"], "predeclared-efficiency-and-stress")
            self.assertEqual(inputs["case_roles"], config["case_roles"])
            self.assertEqual(set(inputs["cases"]), {"offset-point", "flat-environment-control"})
            self.assertFalse((output / "provenance.json").exists())
            self.assertEqual((config["render_timeout_seconds"], config["max_calibrated_spp"],
                              config["total_deadline_seconds"]), (600., 131072, 21600.))

    def test_render_records_startup_separately_and_resumption_rechecks_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(renderer=root / "renderer", output=root, backend="vulkan", size=32, depth=4)
            args.renderer.write_bytes(b"renderer binary")
            scene = root / "scene.json"
            scene.write_text("{}", encoding="utf-8")
            inputs = {"cases": {"case": str(scene)}, "file_sha256": {str(scene): benchmark.sha(scene)}}
            provenance = {"binary_sha256": {str(args.renderer): benchmark.sha(args.renderer)}}
            metadata = self.metadata()

            def launch(command, **kwargs):
                self.assertNotIn("RUNES_VULKAN_VALIDATION", kwargs["env"])
                self.assertEqual(kwargs["timeout"], 600.)
                folder = Path(command[command.index("--path") + 1])
                (folder / "image.json").write_text(json.dumps(metadata), encoding="utf-8")
                (folder / "image.exr").write_bytes(b"raw linear EXR fixture")
                return SimpleNamespace(returncode=0)

            with patch.object(benchmark, "gpu_snapshot", return_value={}), patch.object(benchmark.subprocess, "run", side_effect=launch):
                row = benchmark.render(args, provenance, inputs, "case", "collision-phase", 32, 310019, "measurement")
            self.assertEqual(row["gpu_ms"], 500.)
            self.assertEqual(row["startup_cost"]["operations"]["cpu_operation_ms"]["volume_guide"], 19.)
            self.assertEqual(row["startup_cost"]["preparation_phases_cpu_ms"]["compile"], 1000.)
            self.assertEqual(row["startup_cost"]["renderer_prepare_cpu_ms"], 1030.)
            self.assertEqual(row["startup_cost"]["kernel_compile_cpu_ms"], 1000.)
            self.assertEqual(row["volume_statistics_per_camera_sample"]["coefficient_queries"], 1.)
            self.assertEqual(row["sampling_contract"]["volume_direct_sampling_effective"], "collision")
            self.assertEqual(row["sampling_contract"]["volume_resource_count"], 7)
            self.assertEqual(row["execution_limits"]["max_calibrated_spp"], 131072)
            with patch.object(benchmark.subprocess, "run", side_effect=AssertionError("resume rerendered")):
                resumed = benchmark.render(args, provenance, inputs, "case", "collision-phase", 32, 310019, "measurement")
            self.assertEqual(resumed, row)
            (root / "measurement/image.exr").write_bytes(b"modified")
            with self.assertRaises(RuntimeError):
                benchmark.render(args, provenance, inputs, "case", "collision-phase", 32, 310019, "measurement")

    def test_full_experiment_keeps_all_variants_independent_references_and_pilot_evidence(self):
        for case in ("offset-point", "exterior-point"):
            with self.subTest(case=case):
                self.full_experiment_contract(case)

    def test_variant_selection_rejects_duplicates_or_missing_baseline(self):
        for names in ((benchmark.BASELINE, benchmark.BASELINE), ("collision-lighting-cache",)):
            with self.subTest(names=names), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                benchmark.parse_arguments(self.arguments("--variants", *names))

    def test_selected_variants_pin_config_and_render_only_requested_modes(self):
        self.full_experiment_contract("flat-environment-control",
                                      (benchmark.BASELINE, "collision-lighting-cache"))

    def full_experiment_contract(self, case, selected=None):
        variants = tuple(benchmark.VARIANTS) if selected is None else selected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/full-contract"
            costs = dict(zip(benchmark.VARIANTS, (2., 4., 1., 2.5, 5.)))
            calls = []

            def render(args, provenance, inputs, case, variant, spp, seed, label):
                calls.append((variant, spp, seed, label))
                folder = args.output / label
                folder.mkdir()
                counters = {"coefficient_queries": args.size**2 * spp, "guide_queries": 17}
                row = {"case": case, "variant": variant, "spp": spp, "seed": seed,
                       "sampling_contract": benchmark.sampling_contract(self.metadata(
                           variant, spp, seed, angular_enabled=benchmark.VARIANTS[variant][1] == "lighting-cache"
                           and case in benchmark.ANGULAR_CASES), variant, case),
                       "gpu_ms": spp * costs[variant], "cpu_ms": 3., "wall_seconds": .6,
                       "queries_per_pixel": spp, "record": str(folder / "record.json"),
                       "volume_statistics": counters,
                       "volume_statistics_per_pixel": {key: value / args.size**2 for key, value in counters.items()},
                       "volume_statistics_per_camera_sample": {key: value / (args.size**2 * spp) for key, value in counters.items()},
                       "startup_cost": {"operations": {"cpu_operation_ms": {"load": 7.},
                                             "gpu_submission_ms": {"upload": 2.}},
                                        "renderer_prepare_cpu_ms": 1030., "kernel_compile_cpu_ms": 1000.}}
                benchmark.write_json(Path(row["record"]), row)
                return row

            def read(path, reader, timeout=None):
                self.assertGreater(timeout, 0)
                self.assertLessEqual(timeout, 600.)
                label = path.parent.name
                if label.startswith("reference-"):
                    seed = int(label.rsplit("-", 1)[1])
                    value = (1., 3., 5., 7.)[benchmark.REFERENCE_SEEDS.index(seed)]
                else:
                    value = -2.
                return np.full((32, 32, 3), value, dtype=np.float32)

            with patch.object(benchmark, "ROOT", root), patch.object(benchmark, "provenance", return_value={}), \
                    patch.object(benchmark, "render", side_effect=render), patch.object(benchmark, "read_exr", side_effect=read), \
                    patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Unexpected external launch")):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", case, *([] if selected is None else ["--variants", *variants])])
            references = [call for call in calls if call[3].startswith("reference-")]
            self.assertEqual(len(references), 4)
            self.assertTrue(all(variant == benchmark.BASELINE and spp == 65536 for variant, spp, _, _ in references))
            self.assertEqual([call[2] for call in references], list(benchmark.REFERENCE_SEEDS))
            measurements = [call for call in calls if call[3].startswith("measure-")]
            self.assertEqual(len(measurements), len(variants) * len(benchmark.MEASUREMENT_SEEDS))
            self.assertEqual(set(call[0] for call in calls), set(variants))
            self.assertEqual(set(call[0] for call in measurements), set(variants))
            for variant in variants:
                self.assertEqual([call[2] for call in measurements if call[0] == variant], list(benchmark.MEASUREMENT_SEEDS))
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["config"]["variant_names"], list(variants))
            self.assertEqual(set(summary["config"]["variants"]), set(variants))
            self.assertEqual(summary["status"], "complete")
            self.assertTrue(summary["equal_time_comparisons_valid"])
            stress = case in benchmark.STRESS_CASES
            self.assertEqual(summary["efficiency_comparisons_valid"], not stress)
            self.assertEqual(summary["stress_case_names"], [case] if stress else [])
            self.assertEqual(summary["efficiency_case_names"], [] if stress else [case])
            data = summary["cases"][case]
            self.assertEqual(data["case_role"], benchmark.case_role(case))
            self.assertEqual(data["reference_kind"], "monte-carlo-image-average-not-analytic-pixel-truth")
            self.assertAlmostEqual(data["reference_noise_mse"], 5. / 3.)
            self.assertEqual(data["reference_mean_rgb"], [4., 4., 4.])
            saved_reference = np.load(data["reference_mean_path"], allow_pickle=False)
            self.assertEqual(saved_reference.dtype, np.float64)
            for values in data["measured"].values():
                self.assertEqual(values["mse"], 36.)
                self.assertEqual(values["gpu_ms"], 500.)
                self.assertEqual(values["mean_rgb"], [-2., -2., -2.])
                self.assertEqual(values["mse_standard_error"], None if stress else 0.)
            for variant, comparison in data["comparisons"].items():
                self.assertEqual(comparison["efficiency_comparison_allowed"], not stress)
                self.assertEqual(comparison["mse_ratio"], None if stress else 1.)
                self.assertEqual(comparison["gpu_error_product_ratio"], None if stress else 1.)
                if stress:
                    self.assertIsNone(data["reference_noise_fraction_of_mse"][variant])
                    self.assertIn("infinite second moment", comparison["conclusion_scope"])
            for variant in variants:
                if benchmark.VARIANTS[variant][1] == "lighting-cache":
                    self.assertEqual(data["measured"][variant]["sampling_contract"]["volume_direction_guide_bytes"],
                                     benchmark.CACHE_BYTES)
            records = json.loads((output / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(row["role"] == "pilot" for row in records), len(variants) * 2)
            self.assertEqual(sum(row["role"] == "reference" for row in records), 4)
            self.assertEqual(sum(row["role"] == "measurement" for row in records),
                             len(variants) * len(benchmark.MEASUREMENT_SEEDS))
            report = (output / "summary.md").read_text(encoding="utf-8")
            self.assertIn("No universal winner", report)
            self.assertIn("without subtracting it from MSE", report)
            self.assertIn("Effective direct / reason", report)
            if any(benchmark.VARIANTS[variant][0] == "auto" for variant in variants):
                self.assertIn("collision / auto-no-validated-policy", report)
            self.assertIn("not analytic pixel ground truth", report)
            if stress:
                self.assertIn("stress / timing only", report)
                self.assertIn("infinite second moment", report)
            self.assertIn(str(benchmark.CACHE_BYTES), report)
            if stress:
                historical = copy.deepcopy(summary)
                for values in historical["cases"][case]["measured"].values():
                    values["mse_standard_error"] = 12345.
                for comparison in historical["cases"][case]["comparisons"].values():
                    comparison["mse_ratio"] = 12345.
                retained = copy.deepcopy(historical)
                report_args = benchmark.parse_arguments(self.arguments())
                report_args.output = root / "out/historical-report"
                report_args.output.mkdir()
                benchmark.report(report_args, historical, records)
                historical_report = (report_args.output / "summary.md").read_text(encoding="utf-8")
                self.assertNotIn("12345", historical_report)
                self.assertEqual(historical, retained)

    def test_renderer_timeout_retains_partial_evidence_and_retries_with_a_fresh_invocation_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(renderer=root / "renderer", output=root, backend="vulkan", size=32, depth=4,
                                   render_timeout_seconds=600., max_calibrated_spp=131072,
                                   total_deadline_seconds=21600., _benchmark_deadline=100.)
            args.renderer.write_bytes(b"renderer binary")
            scene = root / "scene.json"
            scene.write_text("{}", encoding="utf-8")
            inputs = {"cases": {"case": str(scene)}, "file_sha256": {str(scene): benchmark.sha(scene)}}
            provenance = {"binary_sha256": {str(args.renderer): benchmark.sha(args.renderer)}}

            def timeout(command, **kwargs):
                self.assertEqual(kwargs["timeout"], 5.)
                kwargs["stdout"].write("partial native output before timeout\n")
                raise benchmark.subprocess.TimeoutExpired(command, kwargs["timeout"])

            with patch.object(benchmark.time, "monotonic", return_value=95.), \
                    patch.object(benchmark, "gpu_snapshot", return_value={}), \
                    patch.object(benchmark.subprocess, "run", side_effect=timeout), \
                    self.assertRaises(benchmark.subprocess.TimeoutExpired):
                benchmark.render(args, provenance, inputs, "case", "collision-phase", 32, 310019, "measurement")
            folder = root / "measurement"
            request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
            error = json.loads((folder / "error.json").read_text(encoding="utf-8"))
            self.assertEqual(request["effective_process_timeout_seconds"], 5.)
            self.assertEqual((error["error_type"], error["timeout_seconds"]), ("TimeoutExpired", 5.))
            self.assertIn("partial native output", (folder / "console.log").read_text(encoding="utf-8"))
            self.assertFalse((folder / "record.json").exists())
            retained = Path(error["retained_attempt_directory"])
            self.assertEqual(json.loads((retained / "request.json").read_text(encoding="utf-8"))[
                                 "effective_process_timeout_seconds"], 5.)

            args._benchmark_deadline = 115.
            def finish(command, **kwargs):
                self.assertEqual(kwargs["timeout"], 15.)
                (folder / "image.json").write_text(json.dumps(self.metadata()), encoding="utf-8")
                (folder / "image.exr").write_bytes(b"raw linear EXR fixture")
                return SimpleNamespace(returncode=0)
            with patch.object(benchmark.time, "monotonic", return_value=100.), \
                    patch.object(benchmark, "gpu_snapshot", return_value={}), \
                    patch.object(benchmark.subprocess, "run", side_effect=finish):
                row = benchmark.render(args, provenance, inputs, "case", "collision-phase", 32, 310019, "measurement")
            self.assertEqual(row["effective_process_timeout_seconds"], 15.)
            self.assertEqual(row["execution_limits"]["render_timeout_seconds"], 600.)
            self.assertIn("partial native output", (retained / "console.log").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((retained / "error.json").read_text(encoding="utf-8"))["timeout_seconds"], 5.)

    def test_main_timeout_keeps_incomplete_summary_and_successful_pilot_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/timeout-contract"
            calls = []
            def render(args, provenance, inputs, case, variant, spp, seed, label):
                calls.append(label)
                if len(calls) == 2:
                    raise benchmark.subprocess.TimeoutExpired(["renderer"], 600.)
                folder = args.output / label
                folder.mkdir()
                row = {"gpu_ms": 64., "record": str(folder / "record.json")}
                benchmark.write_json(Path(row["record"]), row)
                return row
            with patch.object(benchmark, "ROOT", root), patch.object(benchmark, "provenance", return_value={}), \
                    patch.object(benchmark, "render", side_effect=render), \
                    patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Unexpected external launch")), \
                    self.assertRaises(benchmark.subprocess.TimeoutExpired):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", "offset-point"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "incomplete")
            self.assertFalse(summary["equal_time_comparisons_valid"])
            self.assertEqual(summary["failure"]["error_type"], "TimeoutExpired")
            calibration = json.loads((output / "calibration.json").read_text(encoding="utf-8"))
            pilots = calibration["offset-point"][benchmark.BASELINE]["pilot_records"]
            self.assertEqual(len(pilots), 1)
            self.assertTrue(Path(pilots[0]).is_file())
            records = json.loads((output / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["role"], "pilot")
            self.assertIn("Incomplete execution", (output / "summary.md").read_text(encoding="utf-8"))

    def test_main_over_budget_calibration_retains_evidence_without_reducing_the_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/spp-budget-contract"
            calls = []
            def render(args, provenance, inputs, case, variant, spp, seed, label):
                calls.append(label)
                folder = args.output / label
                folder.mkdir()
                row = {"gpu_ms": .001, "record": str(folder / "record.json")}
                benchmark.write_json(Path(row["record"]), row)
                return row
            with patch.object(benchmark, "ROOT", root), patch.object(benchmark, "provenance", return_value={}), \
                    patch.object(benchmark, "render", side_effect=render), \
                    patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Unexpected external launch")), \
                    self.assertRaisesRegex(RuntimeError, "exceeding --max-calibrated-spp"):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", "offset-point"])
            self.assertEqual(len(calls), 1)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "incomplete")
            self.assertFalse(summary["equal_time_comparisons_valid"])
            self.assertEqual((len(summary["config"]["seeds"]), len(summary["config"]["reference_seeds"]),
                              summary["config"]["reference_spp"]), (7, 4, 65536))
            calibration = json.loads((output / "calibration.json").read_text(encoding="utf-8"))[
                "offset-point"][benchmark.BASELINE]
            self.assertEqual(calibration["status"], "rejected-over-budget")
            self.assertGreater(calibration["estimated_spp"], 131072)
            records = json.loads((output / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["role"], "pilot")

    def test_main_unverified_forecast_retains_four_pilots_but_starts_no_reference_or_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/unverified-contract"
            calls = []
            def render(args, provenance, inputs, case, variant, spp, seed, label):
                calls.append(label)
                folder = args.output / label
                folder.mkdir()
                row = {"gpu_ms": 300., "record": str(folder / "record.json")}
                benchmark.write_json(Path(row["record"]), row)
                return row
            with patch.object(benchmark, "ROOT", root), patch.object(benchmark, "provenance", return_value={}), \
                    patch.object(benchmark, "render", side_effect=render), \
                    patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Unexpected external launch")), \
                    self.assertRaisesRegex(RuntimeError, "remains outside the timing tolerance"):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", "exterior-point"])
            self.assertEqual(len(calls), 4)
            self.assertTrue(all(label.startswith("pilot-") for label in calls))
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "incomplete")
            self.assertFalse(summary["equal_time_comparisons_valid"])
            self.assertFalse(summary["efficiency_comparisons_valid"])
            self.assertEqual(summary["cases"]["exterior-point"]["measured"], {})
            calibration = json.loads((output / "calibration.json").read_text(encoding="utf-8"))[
                "exterior-point"][benchmark.BASELINE]
            self.assertEqual(calibration["status"], "uncalibrated")
            self.assertFalse(calibration["timing_verified"])
            records = json.loads((output / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 4)
            self.assertTrue(all(row["role"] == "pilot" for row in records))

    def test_total_deadline_stops_before_provenance_and_preserves_incomplete_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py"):
                (root / "tools" / name).write_text("contract fixture", encoding="utf-8")
            output = root / "out/deadline-contract"
            with patch.object(benchmark, "ROOT", root), \
                    patch.object(benchmark.time, "monotonic", side_effect=[0., 1.01, 1.02]), \
                    patch.object(benchmark, "provenance", side_effect=AssertionError("Expired budget reached provenance")), \
                    patch.object(benchmark.subprocess, "run", side_effect=AssertionError("Expired budget launched a process")), \
                    self.assertRaises(benchmark.BenchmarkDeadlineExceeded):
                benchmark.main(["--renderer", "renderer", "--reader", "reader", "--output", str(output),
                                "--cases", "offset-point", "--total-deadline-seconds", "1"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "incomplete")
            self.assertFalse(summary["equal_time_comparisons_valid"])
            self.assertEqual(summary["failure"]["error_type"], "BenchmarkDeadlineExceeded")


if __name__ == "__main__":
    unittest.main()
