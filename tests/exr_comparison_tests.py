"""CPU-only checks for fixed-criteria evaluation; no renderer images are used."""
import copy
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import compare_exr


def fixture(candidate=None):
    reference = np.ones((8, 8, 3), dtype=np.float64)
    if candidate is None:
        candidate = reference.copy()
    hashes = [f"{i:064x}" for i in range(3)]
    def ensemble(image):
        return {"count": 3, "images": [{"sha256": digest, **compare_exr.image_statistics(image)}
                                        for digest in hashes]}
    result = {"size": [8, 8], "grid": 2, "reference": ensemble(reference),
              "candidate": ensemble(candidate),
              "ensemble_difference": compare_exr.compare(reference, candidate, 2)}
    limits = {"linear_rgb_rmse": .2, "linear_rgb_nrmse": 1., "linear_rgb_max_normalized_abs": 1.,
              "abs_mean_rgb": [.1, .1, .1], "abs_mean_luminance": .1}
    criteria = {
        "id": "synthetic-test-only", "settings": {},
        "requirements": {"size": [8, 8], "grid": 2, "reference_count": 3, "candidate_count": 3,
                         "distinct_image_hashes_per_ensemble": True, "nonnegative_candidate_rgb": True,
                         "settings_verification": "synthetic inputs"},
        "reference": {"images": [{"sha256": digest} for digest in hashes]},
        "global": {"limits": copy.deepcopy(limits)},
        "tiles": [{"bounds_xyxy": tile["bounds_xyxy"], "limits": copy.deepcopy(limits)}
                  for tile in result["ensemble_difference"]["tiles"]],
    }
    return result, criteria


class FixedCriteriaTests(unittest.TestCase):
    def test_identity(self):
        result, criteria = fixture()
        evaluated = compare_exr.evaluate_criteria(result, criteria)
        self.assertTrue(evaluated["passed"])
        self.assertEqual(evaluated["checks_total"], 38)

    def test_legacy_schema_version_does_not_gate_matching_criteria(self):
        result, criteria = fixture()
        criteria["schema_version"] = 1
        self.assertTrue(compare_exr.evaluate_criteria(result, criteria)["passed"])

    def test_missing_contract_fields_and_invalid_identifier_are_rejected(self):
        for field in ("requirements", "reference", "global", "tiles", "settings"):
            result, criteria = fixture()
            del criteria[field]
            with self.assertRaises(ValueError):
                compare_exr.evaluate_criteria(result, criteria)
        result, criteria = fixture()
        criteria["id"] = 1
        with self.assertRaises(ValueError):
            compare_exr.evaluate_criteria(result, criteria)

    def test_known_energy_error(self):
        result, criteria = fixture(np.full((8, 8, 3), 1.3))
        self.assertAlmostEqual(result["ensemble_difference"]["linear_rgb_rmse"], .3)
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertTrue(any(f["scope"] == "global" and f["metric"] == "abs_mean_luminance" for f in failed))

    def test_color_error_without_luminance_error(self):
        candidate = np.ones((8, 8, 3)) + .5 * np.array([.7152, -.2126, 0.])
        result, criteria = fixture(candidate)
        self.assertAlmostEqual(result["ensemble_difference"]["signed_mean_luminance_candidate_minus_reference"], 0.)
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertTrue(any(f["scope"] == "global" and f["metric"] == "abs_mean_r" for f in failed))

    def test_local_error_cannot_hide_in_global_mean(self):
        candidate = np.ones((8, 8, 3))
        candidate[:4, :4] += .3
        result, criteria = fixture(candidate)
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertFalse(any(f["scope"] == "global" for f in failed))
        self.assertTrue(any(f["scope"] == "tile[0]" for f in failed))

    def test_boundary_is_inclusive_and_excess_fails(self):
        result, criteria = fixture(np.full((8, 8, 3), 1.05))
        observed = result["ensemble_difference"]["linear_rgb_rmse"]
        criteria["global"]["limits"]["linear_rgb_rmse"] = observed
        self.assertTrue(compare_exr.evaluate_criteria(result, criteria)["passed"])
        criteria["global"]["limits"]["linear_rgb_rmse"] = float(np.nextafter(observed, 0.))
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertEqual([(f["scope"], f["metric"]) for f in failed], [("global", "linear_rgb_rmse")])

    def test_invalid_provenance_and_layout_are_rejected(self):
        changes = [
            lambda c: c["reference"]["images"][0].update(sha256="wrong"),
            lambda c: c["requirements"].update(candidate_count=2),
            lambda c: c["requirements"].update(grid=4),
            lambda c: c["tiles"][0].update(bounds_xyxy=[1, 0, 4, 4]),
        ]
        for change in changes:
            result, criteria = fixture()
            change(criteria)
            with self.assertRaises(ValueError):
                compare_exr.evaluate_criteria(result, criteria)

    def test_duplicate_images_are_rejected(self):
        result, criteria = fixture()
        result["candidate"]["images"][1]["sha256"] = result["candidate"]["images"][0]["sha256"]
        with self.assertRaises(ValueError):
            compare_exr.evaluate_criteria(result, criteria)

    def test_invalid_limits_are_rejected(self):
        for limit in [float("nan"), float("inf"), -1., True, "0.2"]:
            result, criteria = fixture()
            criteria["global"]["limits"]["linear_rgb_rmse"] = limit
            with self.assertRaises(ValueError):
                compare_exr.evaluate_criteria(result, criteria)

    def test_negative_rgb_is_reported(self):
        result, criteria = fixture(np.full((8, 8, 3), -1.))
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertTrue(any(f["metric"] == "negative_rgb_count" for f in failed))

    def test_nrmse_and_normalized_peak_are_required_and_inclusive(self):
        for metric in ("linear_rgb_nrmse", "linear_rgb_max_normalized_abs"):
            missing, broken = fixture()
            del broken["global"]["limits"][metric]
            with self.assertRaises(ValueError):
                compare_exr.evaluate_criteria(missing, broken)
        reference = np.ones((8, 8, 3))
        candidate = np.full((8, 8, 3), 1.0001)
        result, criteria = fixture(candidate)
        observed_nrmse = result["ensemble_difference"]["linear_rgb_nrmse"]
        self.assertAlmostEqual(observed_nrmse, 0.0001)
        criteria["global"]["limits"]["linear_rgb_nrmse"] = observed_nrmse
        self.assertTrue(compare_exr.evaluate_criteria(result, criteria)["passed"])
        criteria["global"]["limits"]["linear_rgb_nrmse"] = float(np.nextafter(observed_nrmse, 0.))
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertIn(("global", "linear_rgb_nrmse"), [(item["scope"], item["metric"]) for item in failed])

        bright = np.full((8, 8, 3), 4.)
        shifted = bright + 0.04
        compared = compare_exr.compare(bright, shifted, 2)
        observed_peak = compared["linear_rgb_max_normalized_abs"]
        self.assertAlmostEqual(observed_peak, 0.01)
        result, criteria = fixture()
        result["ensemble_difference"] = compared
        criteria["global"]["limits"]["linear_rgb_max_normalized_abs"] = observed_peak
        criteria["global"]["limits"]["linear_rgb_rmse"] = 1.
        criteria["global"]["limits"]["linear_rgb_nrmse"] = 1.
        criteria["global"]["limits"]["abs_mean_luminance"] = 1.
        criteria["global"]["limits"]["abs_mean_rgb"] = [1., 1., 1.]
        self.assertTrue(compare_exr.evaluate_criteria(result, criteria)["passed"])
        criteria["global"]["limits"]["linear_rgb_max_normalized_abs"] = float(np.nextafter(observed_peak, 0.))
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertEqual([(item["scope"], item["metric"]) for item in failed],
                         [("global", "linear_rgb_max_normalized_abs")])

    def test_zero_reference_requires_an_exact_candidate(self):
        zeros = np.zeros((8, 8, 3))
        exact = compare_exr.compare(zeros, zeros, 2)
        self.assertEqual(exact["linear_rgb_nrmse"], 0.0)
        self.assertEqual(exact["linear_rgb_nrmse_ref_rms"], None)
        self.assertEqual(exact["linear_rgb_max_normalized_abs"], 0.0)
        result, criteria = fixture()
        result["ensemble_difference"] = exact
        criteria["global"]["limits"]["linear_rgb_nrmse"] = 0.0
        self.assertTrue(compare_exr.evaluate_criteria(result, criteria)["passed"])

        leaked = zeros.copy()
        leaked[0, 0, 0] = 1e-8
        mismatch = compare_exr.compare(zeros, leaked, 2)
        self.assertIsNone(mismatch["linear_rgb_nrmse"])
        result["ensemble_difference"] = mismatch
        criteria["global"]["limits"]["linear_rgb_nrmse"] = 1e9
        criteria["global"]["limits"]["linear_rgb_rmse"] = 1e9
        criteria["global"]["limits"]["linear_rgb_max_normalized_abs"] = 1e9
        failed = compare_exr.evaluate_criteria(result, criteria)["failed_checks"]
        self.assertEqual([(item["scope"], item["metric"]) for item in failed if item["scope"] == "global"],
                         [("global", "linear_rgb_nrmse")])
        self.assertIsNone(failed[0]["observed"])

    def test_shape_and_nonfinite_inputs_are_rejected(self):
        image = np.ones((8, 8, 3))
        with self.assertRaises(ValueError):
            compare_exr.compare(image, np.ones((4, 8, 3)), 2)
        with self.assertRaises(ValueError):
            compare_exr.compare(image, np.ones((8, 8, 4)), 2)
        illegal = image.copy()
        illegal[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            compare_exr.compare(image, illegal, 2)

    def test_main_exit_codes_follow_frozen_nrmse(self):
        reference = np.ones((4, 4, 3))
        candidate = np.full((4, 4, 3), 1.2)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            reference_path = root / "reference.exr"
            candidate_path = root / "candidate.exr"
            criteria_path = root / "criteria.json"
            output_path = root / "report.json"
            reference_path.write_bytes(b"reference-bytes")
            candidate_path.write_bytes(b"candidate-bytes")
            digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
            limits = {"linear_rgb_rmse": 1., "linear_rgb_nrmse": 1e-4,
                      "linear_rgb_max_normalized_abs": 1., "abs_mean_rgb": [1., 1., 1.],
                      "abs_mean_luminance": 1.}
            criteria_path.write_text(json.dumps({
                "id": "exit-code-test", "settings": {},
                "requirements": {"size": [4, 4], "grid": 1, "reference_count": 1, "candidate_count": 1,
                                 "distinct_image_hashes_per_ensemble": True, "nonnegative_candidate_rgb": True,
                                 "settings_verification": "synthetic"},
                "reference": {"images": [{"sha256": digest}]},
                "global": {"limits": limits},
                "tiles": [{"bounds_xyxy": [0, 0, 4, 4], "limits": limits}],
            }), encoding="utf-8")

            def read_named(path, reader, timeout=None):
                del reader, timeout
                return reference if pathlib.Path(path).name.startswith("reference") else candidate

            argv = ["compare_exr.py", "--reader", str(root / "reader"),
                    "--reference", str(reference_path), "--candidate", str(candidate_path),
                    "--grid", "1", "--criteria", str(criteria_path), "--output", str(output_path)]
            with mock.patch.object(compare_exr, "read_exr", read_named), mock.patch.object(sys, "argv", argv):
                self.assertEqual(compare_exr.main(), 1)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertFalse(report["criteria"]["evaluation"]["passed"])
            self.assertTrue(any(item["metric"] == "linear_rgb_nrmse" and not item["passed"]
                                for item in report["criteria"]["evaluation"]["failed_checks"]))

            criteria = json.loads(criteria_path.read_text(encoding="utf-8"))
            criteria["global"]["limits"]["linear_rgb_nrmse"] = 1.
            criteria["tiles"][0]["limits"]["linear_rgb_nrmse"] = 1.
            criteria_path.write_text(json.dumps(criteria), encoding="utf-8")
            with mock.patch.object(compare_exr, "read_exr", read_named), mock.patch.object(sys, "argv", argv):
                self.assertEqual(compare_exr.main(), 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(report["criteria"]["evaluation"]["passed"])

            criteria_path.write_text("{", encoding="utf-8")
            with mock.patch.object(compare_exr, "read_exr", read_named), mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as failure:
                    compare_exr.main()
            self.assertEqual(failure.exception.code, 2)

    def test_evaluation_never_modifies_limits(self):
        result, criteria = fixture(np.full((8, 8, 3), 100.))
        frozen = copy.deepcopy(criteria)
        self.assertFalse(compare_exr.evaluate_criteria(result, criteria)["passed"])
        self.assertEqual(criteria, frozen)


if __name__ == "__main__":
    unittest.main()
