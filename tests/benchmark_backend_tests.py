"""Keep benchmark backend selection and validation evidence consistent."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import benchmark_transmittance as base
import benchmark_scattering as scattering


class BackendTests(unittest.TestCase):
    def setUp(self):
        globals_patch = patch.multiple(base, BACKEND='vulkan', EXE=None)
        globals_patch.start()
        self.addCleanup(globals_patch.stop)

    def test_cli_keeps_vulkan_default_and_accepts_metal(self):
        parser = argparse.ArgumentParser()
        base.add_backend_argument(parser)
        self.assertEqual(parser.parse_args([]).backend, 'vulkan')
        self.assertEqual(parser.parse_args(['--backend', 'metal']).backend, 'metal')

    def test_measurements_clear_inherited_validation(self):
        keys = [key for names in base.VALIDATION_ENV.values() for key in names]
        with patch.dict(os.environ, dict.fromkeys(keys, '1')):
            for backend in ('metal', 'vulkan'):
                env = base.run_environment(backend)
                self.assertTrue(all(key not in env for key in keys))
                self.assertEqual(env['SOWILO_NO_PROGRESS'], '1')

    def test_validation_uses_only_selected_backend_and_metal_aborts(self):
        metal = base.run_environment('metal', True)
        vulkan = base.run_environment('vulkan', True)
        for backend, keys in base.VALIDATION_ENV.items():
            for key in keys:
                self.assertEqual(metal.get(key), '1' if backend == 'metal' else None)
                self.assertEqual(vulkan.get(key), '1' if backend == 'vulkan' else None)

    def test_results_reject_wrong_backend_and_native_errors(self):
        base.check_native_result({'backend': 'metal'}, '', 'metal')
        for metadata, log in (
            ({'backend': 'vulkan'}, ''),
            ({'backend': 'metal'}, 'Shader Validation Error: invalid access'),
            ({'backend': 'metal'}, "validateCompute: failed assertion 'buffer'"),
            ({'backend': 'metal'}, 'Vulkan validation error: wrong device'),
        ):
            with self.subTest(metadata=metadata, log=log), self.assertRaises(RuntimeError):
                base.check_native_result(metadata, log, 'metal')

    def test_render_requires_successful_numerical_evidence(self):
        base.check_render_result({'backend': 'metal', 'numerics': {'failed_pixels': 0}}, '', 'metal')
        with self.assertRaises(RuntimeError):
            base.check_render_result({'backend': 'metal', 'numerics': {'failed_pixels': 1}}, '', 'metal')
        for metadata in ({'backend': 'metal'}, {'backend': 'metal', 'numerics': {}}):
            with self.subTest(metadata=metadata), self.assertRaises(KeyError):
                base.check_render_result(metadata, '', 'metal')

    def test_existing_output_cannot_mix_backends(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(base, 'sha', return_value='binary'):
            root = Path(directory)
            path = root / 'provenance.json'
            path.write_text(json.dumps({'binary_sha256': 'binary'}))
            base.BACKEND = 'vulkan'
            base.check_provenance(root)
            base.BACKEND = 'metal'
            with self.assertRaises(RuntimeError):
                base.check_provenance(root)
            path.write_text(json.dumps({'binary_sha256': 'binary', 'backend': 'metal'}))
            base.check_provenance(root)

    def test_scattering_launches_metal_and_records_native_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base.EXE = Path('renderer')
            base.BACKEND = 'metal'
            metadata = {'backend': 'metal', 'numerics': {'failed_pixels': 0},
                        'volume_statistics': {'coefficient_queries': 768},
                        'timing': {'submissions': [{'gpu_ms': 2}]}}

            def run(command, **kwargs):
                self.assertEqual(command[command.index('--backend') + 1], 'metal')
                self.assertEqual(kwargs['env']['MTL_SHADER_VALIDATION_ABORT_ON_FAULT'], '1')
                (root / 'check' / 'image.json').write_text(json.dumps(metadata))

            with patch.object(base, 'sha', return_value='hash'), patch.object(scattering.subprocess, 'run', side_effect=run):
                result = scattering.render(root, 'teapot-cloud', 'rrt', 1, 11, 'check', validation=True, small=True)
            self.assertEqual(result['metadata']['backend'], 'metal')
            self.assertTrue(result['validation'])


if __name__ == '__main__':
    unittest.main()
