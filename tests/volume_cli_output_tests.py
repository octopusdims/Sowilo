"""Exercise CLI evidence ownership without compiling or launching shaders."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import volume_guiding_cli_tests as guiding
import volume_rayleigh_cli_tests as rayleigh


class OutputTests(unittest.TestCase):
    def test_repeated_runs_retain_distinct_evidence(self):
        for module in (guiding, rayleigh):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "evidence"
                directories = []

                def verify(options, directory):
                    self.assertEqual(options.backend, "vulkan")
                    self.assertTrue(directory.is_dir())
                    self.assertEqual(directory.parent, root.resolve())
                    directories.append(directory)
                    (directory / "result.json").write_text("retained")

                with patch.object(module, "verify", side_effect=verify), contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(2):
                        module.main(["unused.exe", "vulkan", "--output-root", str(root)])
                self.assertEqual(len(set(directories)), 2)
                for directory in directories:
                    self.assertEqual((directory / "result.json").read_text(), "retained")

    def test_failure_retains_evidence(self):
        for module in (guiding, rayleigh):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as temporary:
                def fail(options, directory):
                    (directory / "failure.txt").write_text("diagnostic")
                    raise RuntimeError("test failure")

                with patch.object(module, "verify", side_effect=fail), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "test failure"):
                        module.main(["unused.exe", "metal", "--output-root", temporary])
                evidence = list(Path(temporary).glob("run-*/failure.txt"))
                self.assertEqual(len(evidence), 1)
                self.assertEqual(evidence[0].read_text(), "diagnostic")

    def test_explicit_directory_still_rejects_stale_artifacts(self):
        for module, prefix in ((guiding, "guiding"), (rayleigh, "rayleigh")):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as temporary:
                artifact = Path(temporary) / (prefix + "-previous.json")
                artifact.write_text("existing evidence")
                with self.assertRaisesRegex(AssertionError, "fresh"):
                    module.main(["unused.exe", "vulkan", "--output-directory", temporary])
                self.assertEqual(artifact.read_text(), "existing evidence")

    def test_output_options_are_mutually_exclusive(self):
        for module in (guiding, rayleigh):
            with self.subTest(module=module.__name__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    module.main(["unused.exe", "vulkan", "--output-root", "root",
                                 "--output-directory", "directory"])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
