"""Exercise the production checker with small compilable include/link graphs."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

CHECKER = pathlib.Path(__file__).resolve().parents[1] / "tools/check_layers.py"


class LayerContracts(unittest.TestCase):
    def run_graph(self, files, links=()):
        with tempfile.TemporaryDirectory(prefix="sowilo-layer-") as directory:
            root = pathlib.Path(directory)
            for name, content in {"tests/cpu_consumer/main.cpp": "int main() {}\n", **files}.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            manifest = root / "targets.txt"
            manifest.write_text("\n".join(
                f"{name}|{root / location}|{scope}|{dependencies}"
                for name, location, scope, dependencies in links), encoding="utf-8")
            return subprocess.run([sys.executable, str(CHECKER), "--root", str(root), "--targets", str(manifest)],
                                  capture_output=True, text=True)

    def rejected(self, files, message, links=()):
        result = self.run_graph(files, links)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(message, result.stdout)

    def test_valid_relative_lower_include(self):
        result = self.run_graph({"src/core/math.hpp": "", "src/assets/mesh.hpp": '#include "../core/math.hpp"'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_upper_include(self):
        self.rejected({"src/core/bad.hpp": '#include "surface/model.hpp"', "src/surface/model.hpp": ""},
                      "include boundary: core/bad.hpp -> surface/model.hpp")

    def test_relative_bypass(self):
        self.rejected({"src/texture/bad.hpp": '#include "../surface/model.hpp"', "src/surface/model.hpp": ""},
                      "include boundary: texture/bad.hpp -> surface/model.hpp")

    def test_no_surface_builder_exception(self):
        self.rejected({"src/surface/build.cpp": '#include "scene/scene.hpp"', "src/scene/scene.hpp": ""},
                      "include boundary: surface/build.cpp -> scene/scene.hpp")

    def test_no_light_scene_builder_dependency(self):
        self.rejected({"src/light/build.cpp": '#include "scene/scene.hpp"', "src/scene/scene.hpp": ""},
                      "light depends on scene construction")

    def test_query_transitive_build_dependency(self):
        self.rejected({"src/scene/query/read.hpp": '#include "../helper.hpp"',
                       "src/scene/helper.hpp": '#include "scene.hpp"', "src/scene/scene.hpp": ""},
                      "query/build transitive boundary: scene/query/read.hpp -> scene/scene.hpp")

    def test_external_transitive_link_leak(self):
        self.rejected({}, "CPU target transitive dependency: sowilo_core -> bridge -> Runes::Runtime", [
            ("sowilo_core", "src", "INTERFACE_LINK_LIBRARIES", "bridge"),
            ("bridge", "vendor", "INTERFACE_LINK_LIBRARIES", "$<LINK_ONLY:Runes::Runtime>")])

    def test_split_runes_components_cannot_leak_into_cpu_descriptions(self):
        for component in ("IR", "CodegenMSL", "CodegenSPIRV", "CodegenMSLGraphics"):
            for target in (f"Runes::{component}", f"runes_{component.lower()}"):
                with self.subTest(target=target):
                    self.rejected({}, "CPU target transitive dependency", [
                        ("sowilo_core", "src", "INTERFACE_LINK_LIBRARIES", "bridge"),
                        ("bridge", "vendor", "INTERFACE_LINK_LIBRARIES", f"$<LINK_ONLY:{target}>")])

    def test_execution_headers_cannot_leak_into_cpu_descriptions(self):
        for header in ("ir/ir.hpp", "codegen/spirv.hpp", "backends/cpu.hpp", "runtime/diagnostics.hpp"):
            with self.subTest(header=header):
                self.rejected({"tests/cpu_consumer/main.cpp": f'#include <runes/{header}>\n'},
                              "CPU description requires runtime/loader")

    def test_sampler_domains_are_independent(self):
        self.rejected({"src/sampler/sequence/sampler.hpp": '#include "sampler/light/settings.hpp"',
                       "src/sampler/light/settings.hpp": ""}, "sampler domain boundary")

    def test_sampler_light_cannot_import_complete_lights(self):
        self.rejected({"src/sampler/light/sampler.hpp": '#include "light/light_set.hpp"',
                       "src/light/light_set.hpp": ""}, "sampler domain boundary")

    def test_sampler_filter_cannot_import_execution(self):
        self.rejected({"src/sampler/filter/distribution.hpp": '#include "film/device_film.hpp"',
                       "src/film/device_film.hpp": ""}, "sampler domain boundary")

    def test_light_selection_target_cannot_reacquire_builder(self):
        self.rejected({}, "sampler target transitive dependency", [
            ("sowilo_light_sampler", "src/sampler", "LINK_LIBRARIES", "bridge"),
            ("bridge", "vendor", "INTERFACE_LINK_LIBRARIES", "sowilo_lights")])

    def test_images_cannot_reacquire_codec(self):
        self.rejected({}, "CPU target transitive dependency", [
            ("sowilo_images", "src/texture", "LINK_LIBRARIES", "sowilo_image_io")])

    def test_consumer_transitive_scene_dependency(self):
        self.rejected({"tests/field_medium_consumer_tests.cpp": '#include "medium/helper.hpp"',
                       "src/medium/helper.hpp": '#include "scene/scene.hpp"', "src/scene/scene.hpp": ""},
                      "independent consumer boundary: field_medium -> scene/scene.hpp")

    def test_target_cycle(self):
        self.rejected({}, "target cycle:", [
            ("sowilo_field_a", "src/field", "LINK_LIBRARIES", "sowilo_field_b"),
            ("sowilo_field_b", "src/field", "INTERFACE_LINK_LIBRARIES", "sowilo_field_a")])


if __name__ == "__main__":
    unittest.main()
