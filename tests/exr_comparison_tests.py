"""CPU-only checks for fixed-criteria evaluation; no renderer images are used."""
import copy
import pathlib
import sys
import unittest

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
    limits = {"linear_rgb_rmse": .2, "abs_mean_rgb": [.1, .1, .1], "abs_mean_luminance": .1}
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
        self.assertEqual(evaluated["checks_total"], 28)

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

    def test_evaluation_never_modifies_limits(self):
        result, criteria = fixture(np.full((8, 8, 3), 100.))
        frozen = copy.deepcopy(criteria)
        self.assertFalse(compare_exr.evaluate_criteria(result, criteria)["passed"])
        self.assertEqual(criteria, frozen)


if __name__ == "__main__":
    unittest.main()
