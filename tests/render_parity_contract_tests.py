"""Keep timing-dependent upload waits distinct from exact rendering contracts."""
import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from check_render_parity import compare_manifests, compare_startup_counts


class RenderParityContracts(unittest.TestCase):
    def setUp(self):
        self.reference = {"format": "sowilo.render-parity", "passed": True, "backend": "cpu", "cases": {
            "texture": {"arguments": [], "inputs": {"scene": "abc"}, "device": "cpu", "images": {"beauty": "123"},
                        "recording_contract": {"recorded": {"nodes": 10, "parameters": 2}},
                        "startup_counts": {"texture_upload_bytes": 144, "texture_upload_commands": 5,
                                           "texture_preparation_budget_bytes": 268435456, "texture_upload_waits": 1},
                        "numerics": {"enabled": True, "failed_pixels": 0}}}}
        self.candidate = copy.deepcopy(self.reference)

    def test_completion_timing_can_change(self):
        counts = self.candidate["cases"]["texture"]["startup_counts"]
        del counts["texture_upload_waits"]
        self.reference["cases"]["texture"]["startup_counts"]["texture_upload_budget_waits"] = 1
        compare_manifests(self.reference, self.candidate)

    def test_uploaded_work_and_budget_remain_exact(self):
        for key in ("texture_upload_bytes", "texture_upload_commands", "texture_preparation_budget_bytes"):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.candidate)
                bad["cases"]["texture"]["startup_counts"][key] += 1
                with self.assertRaisesRegex(ValueError, "startup_counts"):
                    compare_manifests(self.reference, bad)

    def test_recorded_resources_remain_exact(self):
        self.candidate["cases"]["texture"]["recording_contract"]["recorded"]["parameters"] += 1
        with self.assertRaisesRegex(ValueError, "recording_contract"):
            compare_manifests(self.reference, self.candidate)

    def test_image_and_failure_changes_rejected(self):
        for key in ("images", "numerics"):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.candidate)
                bad["cases"]["texture"][key] = {"changed": 1}
                with self.assertRaisesRegex(ValueError, key):
                    compare_manifests(self.reference, bad)

    def test_documented_resource_transition_is_exact_and_narrow(self):
        previous = {"volume_buffers": 3, "volume_bytes": 128, "rng_dimensions": 8}
        current = {"volume_buffers": 10, "volume_bytes": 240, "rng_dimensions": 8}
        changes = {
            "volume_buffers": {"reference": 3, "candidate": 10, "reason": "Seven typed immutable columns"},
            "volume_bytes": {"reference": 128, "candidate": 240, "reason": "Seven 16-byte singleton rows"}}
        compare_startup_counts(previous, current, changes)
        with self.assertRaises(ValueError):
            compare_startup_counts(previous, dict(current, rng_dimensions=9), changes)
        with self.assertRaises(ValueError):
            compare_startup_counts(previous, dict(current, volume_buffers=11), changes)
        with self.assertRaises(ValueError):
            compare_startup_counts(previous, current)
        invalid = copy.deepcopy(changes)
        invalid["volume_buffers"]["reason"] = ""
        with self.assertRaises(ValueError):
            compare_startup_counts(previous, current, invalid)
        with self.assertRaises(ValueError):
            compare_startup_counts(previous, current, dict(changes, missing={
                "reference": None, "candidate": None, "reason": "Not an actual resource"}))

if __name__ == "__main__":
    unittest.main()
