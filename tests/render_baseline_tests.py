"""Keep failed captures and incompatible images from becoming accepted baselines."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("render_baseline", Path(__file__).parents[1] / "tools/render_baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.reference = {"format": "sowilo.baseline", "passed": True,
                          "settings": {"spp": 4}, "backend": "metal",
                          "cases": {"test": {"inputs": {"scene": "source"}, "images": {"beauty": "image"},
                                             "wall_ms": 123, "metadata": {"timing": 456}}}}

    def test_timing_and_provenance_do_not_change_image_comparison(self):
        candidate = copy.deepcopy(self.reference)
        candidate["source"] = {"commit": "new revision"}
        candidate["cases"]["test"]["wall_ms"] = 789
        candidate["cases"]["test"]["metadata"]["timing"] = 789
        baseline.compare(self.reference, candidate)

    def test_legacy_format_version_does_not_gate_compatible_captures(self):
        legacy = copy.deepcopy(self.reference)
        legacy["format_version"] = 1
        baseline.compare(legacy, self.reference)
        baseline.compare(self.reference, legacy)

    def test_wrong_format_is_rejected_even_when_both_labels_match(self):
        wrong = copy.deepcopy(self.reference)
        wrong["format"] = "other.capture"
        with self.assertRaises(ValueError):
            baseline.compare(wrong, wrong)
        with self.assertRaises(ValueError):
            baseline.compare(wrong, self.reference)

    def test_image_input_and_coverage_changes_fail(self):
        for field in ("inputs", "images"):
            candidate = copy.deepcopy(self.reference)
            candidate["cases"]["test"][field] = {"changed": "different"}
            with self.assertRaises(ValueError):
                baseline.compare(self.reference, candidate)
        candidate = copy.deepcopy(self.reference)
        candidate["cases"] = {}
        with self.assertRaises(ValueError):
            baseline.compare(self.reference, candidate)

    def test_failed_captures_and_changed_settings_fail(self):
        for field, value in (("passed", False), ("backend", "vulkan"), ("settings", {"spp": 1})):
            candidate = copy.deepcopy(self.reference)
            candidate[field] = value
            with self.assertRaises(ValueError):
                baseline.compare(self.reference, candidate)
            with self.assertRaises(ValueError):
                baseline.compare(candidate, self.reference)

    def test_capture_never_overwrites_previous_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            evidence = Path(folder) / "manifest.json"
            evidence.write_text("previous failed run")
            with self.assertRaises(FileExistsError):
                baseline.capture(Path("missing-binary"), Path(folder), "metal", False)
            self.assertEqual(evidence.read_text(), "previous failed run")


if __name__ == "__main__":
    unittest.main()
