"""Independent contracts for lossless degenerate-OBJ repair."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPAIR_SPEC = importlib.util.spec_from_file_location("repair_obj", ROOT / "tools/repair_obj.py")
repair_obj = importlib.util.module_from_spec(REPAIR_SPEC)
REPAIR_SPEC.loader.exec_module(repair_obj)


class ObjRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sowilo-obj-repair-tests-")
        self.directory = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.source = self.directory / "source.obj"
        self.output = self.directory / "derived.obj"

    def copied(self, data):
        self.source.write_bytes(data)
        report = repair_obj.repair(self.source, self.output)
        self.assertEqual(self.source.read_bytes(), data)
        self.assertEqual(report["source_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(report["output_sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest())
        return report

    def rejected(self, data, message):
        self.source.write_bytes(data)
        with self.assertRaisesRegex(repair_obj.RepairError, message):
            repair_obj.repair(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), data)

    def test_coincident_positions_remove_only_face_lines(self):
        prefix = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 0\n"
        report = self.copied(prefix + b"f 1 2 3\nf 1 4 3\n")
        self.assertEqual(self.output.read_bytes(), prefix + b"f 1 2 3\n")
        self.assertEqual((report["source_faces"], report["output_faces"], report["removed_faces"]), (2, 1, 1))
        self.assertEqual(report["removed_face_lines"], [6])

    def test_collinear_face_removed(self):
        prefix = b"v 0 0 0\nv 1 1 1\nv 2 2 2\nv 0 1 0\n"
        report = self.copied(prefix + b"f 1 2 4\nf 1 2 3\n")
        self.assertEqual(report["removed_faces"], 1)

    def test_fp32_rounding_collapse_is_degenerate(self):
        prefix = b"v 16777216 0 0\nv 16777217 0 0\nv 16777216 1 0\nv 16777218 0 0\n"
        report = self.copied(prefix + b"f 1 4 3\nf 1 2 3\n")
        self.assertEqual(report["removed_face_lines"], [6])

    def test_tiny_nonzero_area_is_preserved(self):
        data = b"v 0 0 0\nv 1e-30 0 0\nv 1e-30 1e-30 0\nf 1 2 3\n"
        report = self.copied(data)
        self.assertEqual(report["removed_faces"], 0)
        self.assertEqual(self.output.read_bytes(), data)

    def test_large_coordinate_cancellation_does_not_remove_faces(self):
        data = b"v 1e30 1e30 0\nv 0 0 0\nv 1 2 0\nf 1 2 3\n"
        report = self.copied(data)
        self.assertEqual(report["removed_faces"], 0)
        self.assertEqual(self.output.read_bytes(), data)

    def test_preserves_attributes_negative_indices_bom_and_crlf(self):
        prefix = (b"\xef\xbb\xbf# original comment\r\nv 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\n"
                  b"vt 0 0\r\nvt 1 0\r\nvt 0 1\r\nvn 0 0 2\r\ns off\r\n")
        face = b"f -3/-3/-1 -2/-2/-1 -1/-1/-1 # visible\r\n"
        data = prefix + face + b"f 1/1/1 1/2/1 3/3/1\r\n"
        report = self.copied(data)
        self.assertEqual(report["removed_faces"], 1)
        self.assertEqual(self.output.read_bytes(), prefix + face)

    def test_quad_is_rejected_without_output(self):
        self.rejected(b"v 0 0 0\nf 1 1 1 1\n", "only triangular")

    def test_invalid_index_is_rejected_without_output(self):
        self.rejected(b"v 0 0 0\nf 1 2 3\n", "out of bounds")

    def test_unsupported_data_is_rejected_without_output(self):
        for data, message in [(b"usemtl ignored\n", "unsupported OBJ statement"),
                              (b"v nan 0 0\n", "finite FP32"),
                              (b"v 1e100 0 0\n", "finite FP32")]:
            with self.subTest(data=data):
                self.rejected(data, message)

    def test_same_path_is_never_overwritten(self):
        self.source.write_bytes(b"original")
        with self.assertRaisesRegex(repair_obj.RepairError, "must be distinct"):
            repair_obj.repair(self.source, self.source)
        self.assertEqual(self.source.read_bytes(), b"original")

    def test_existing_destination_is_never_overwritten(self):
        self.source.write_bytes(b"original")
        self.output.write_bytes(b"existing")
        with self.assertRaisesRegex(repair_obj.RepairError, "already exists"):
            repair_obj.repair(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")

    def test_all_degenerate_input_is_rejected_without_output(self):
        self.rejected(b"v 0 0 0\nf 1 1 1\n", "no triangles")

    def test_checked_in_derivative_hash_and_face_count(self):
        data = (ROOT / "scenes/shaderball/geometry/shape_4_Mesh000.obj").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "939a3258dc0bdfe38d8d71289ae289bddd03648c8809848a9a5adb0bbcc30080")
        unchanged, report = repair_obj.repaired_bytes(data, "derived fixture")
        self.assertEqual(unchanged, data)
        self.assertEqual(report["source_faces"], 13184)
        self.assertEqual(report["removed_faces"], 0)


if __name__ == "__main__":
    unittest.main()
