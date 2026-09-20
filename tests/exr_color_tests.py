"""EXR metadata/HDR integration checks. Pass the built sowilo_exr_read path."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import exr_color
from compare_exr import read_exr

READER = Path(sys.argv.pop(1)).resolve()
AP0 = (.7347, .2653, 0., 1., .0001, -.077, .32168, .33767)


def write_exr(path, rgb, chromaticities=None):
    # Independent, uncompressed single-scanline OpenEXR fixture. Named B/G/R
    # planes deliberately differ to expose channel-order and HDR truncation bugs.
    def attribute(name, kind, payload):
        return name.encode()+b'\0'+kind.encode()+b'\0'+struct.pack('<I', len(payload))+payload
    channels = b''.join(c.encode()+b'\0'+struct.pack('<iB3xii', 2, 0, 1, 1) for c in 'BGR')+b'\0'
    box = struct.pack('<4i', 0, 0, 0, 0)
    header = struct.pack('<II', 20000630, 2)
    for name, kind, data in [
        ('channels', 'chlist', channels), ('compression', 'compression', b'\0'),
        ('dataWindow', 'box2i', box), ('displayWindow', 'box2i', box),
        ('lineOrder', 'lineOrder', b'\0'), ('pixelAspectRatio', 'float', struct.pack('<f', 1)),
        ('screenWindowCenter', 'v2f', struct.pack('<2f', 0, 0)),
        ('screenWindowWidth', 'float', struct.pack('<f', 1))]:
        header += attribute(name, kind, data)
    if chromaticities is not None:
        header += attribute('chromaticities', 'chromaticities', struct.pack('<8f', *chromaticities))
    header += b'\0'
    path.write_bytes(header+struct.pack('<Q',len(header)+8)+struct.pack('<ii3f',0,12,*rgb[::-1]))


class ExrColorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_raw_reader_stays_raw_and_color_conversion_preserves_hdr(self):
        path = self.root/'ap0.exr'
        write_exr(path, [4, 3, 2], AP0)
        raw = read_exr(path, READER)
        np.testing.assert_array_equal(raw, [[[4,3,2]]])
        # AP0 -> XYZ (ACES2065-1), followed by the standard XYZ -> sRGB matrix.
        # https://docs.acescentral.com/encodings/aces2065-1/
        expected = [[[6.09150664, 2.79913129, 1.64776617]]]
        actual = exr_color.read_linear_srgb(path, READER)
        np.testing.assert_allclose(actual, expected, rtol=2e-6)
        self.assertGreater(actual.max(), 1)
        subprocess.run([str(READER), str(path), str(self.root/'rgba'), str(self.root/'meta')], check=True)
        data = json.loads((self.root/'meta').read_text())
        np.testing.assert_allclose(data['chromaticities'], AP0, atol=4e-8)

    def test_default_and_explicit_srgb_do_not_alter_linear_samples(self):
        for chromaticities in (None, exr_color.SRGB_CHROMATICITIES):
            path = self.root/'srgb.exr'
            write_exr(path, [.02, 2, 20000], chromaticities)
            np.testing.assert_array_equal(exr_color.read_linear_srgb(path, READER), read_exr(path, READER))

    def test_cli_exports_hdr_linear_srgb_pfm(self):
        path, output = self.root/'hdr.exr', self.root/'hdr.pfm'
        write_exr(path, [4,3,2], AP0)
        subprocess.run([sys.executable, str(Path(exr_color.__file__)), str(path), str(output),
                        '--reader', str(READER)], check=True)
        with output.open('rb') as stream:
            self.assertEqual(stream.readline(), b'PF\n')
            self.assertEqual(stream.readline(), b'1 1\n')
            self.assertEqual(stream.readline(), b'-1.0\n')
            pixels = np.fromfile(stream, dtype='<f4')
        np.testing.assert_allclose(pixels, [6.09150664,2.79913129,1.64776617], rtol=2e-6)

    def test_ap0_white_keeps_d60_colorimetry_without_white_balancing(self):
        actual = exr_color.to_linear_srgb(np.ones((1,1,3)), AP0)
        np.testing.assert_allclose(actual, [[[1.04710302,.99454314,.91531830]]], atol=1e-8)

    def test_out_of_gamut_is_retained_by_decoder_and_rejected_for_radiance(self):
        path, output = self.root/'red.exr', self.root/'red.pfm'
        write_exr(path, [1,0,0], AP0)
        image = exr_color.read_linear_srgb(path, READER)
        self.assertLess(image.min(), 0)
        result = subprocess.run([sys.executable, str(Path(exr_color.__file__)), str(path), str(output),
                                 '--reader', str(READER)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('gamut mapping', result.stderr)
        self.assertFalse(output.exists())

    def test_invalid_colorimetry_is_rejected(self):
        for value in ([1,2], [float('nan')]*8, [0]*8, [.3,.3]*4):
            with self.subTest(chromaticities=value), self.assertRaises(ValueError):
                exr_color.to_linear_srgb(np.ones((1,1,3)), value)
        path = self.root/'bad.exr'
        write_exr(path, [1,1,1], [float('nan')]*8)
        with self.assertRaises(subprocess.CalledProcessError):
            exr_color.read_linear_srgb(path, READER)

    def test_degenerate_primary_gamuts_are_rejected(self):
        for primaries in ((.64,.33,.64,.33,.15,.06), (.2,.2,.3,.3,.4,.4)):
            with self.subTest(primaries=primaries), self.assertRaises(ValueError):
                exr_color.to_linear_srgb(np.ones((1,1,3)), (*primaries,.3127,.3290))

    def test_reader_does_not_overwrite_its_source_with_metadata(self):
        source = self.root/'source.exr'
        write_exr(source, [4,3,2], AP0)
        original = source.read_bytes()
        result = subprocess.run([str(READER), str(source), str(self.root/'rgba'), str(source)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(source.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
