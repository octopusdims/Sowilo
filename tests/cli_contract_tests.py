"""CLI path, failure, logging and timing contracts using tiny native renders."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe, scene = (Path(p).resolve() for p in sys.argv[1:3])
backend = sys.argv[3]
built_backends = set(sys.argv[4].split(","))
assert backend in built_backends
with tempfile.TemporaryDirectory(prefix="sowilo-contract-") as temporary:
    root = Path(temporary)
    counter = 0

    def invoke(options, code=0, render=True, quiet=False):
        global counter
        counter += 1
        args = [str(exe)]
        if render:
            args += [str(scene), "--backend", backend, "--size", "2", "2", "--spp", "1", "--depth", "0",
                     "--log", str(root / f"run-{counter}.log")]
        args += list(map(str, options))
        environment = os.environ.copy()
        if quiet:
            environment["SOWILO_NO_PROGRESS"] = "1"
        else:
            environment.pop("SOWILO_NO_PROGRESS", None)
        result = subprocess.run(args, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                env=environment, timeout=120)
        assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
        assert "Vulkan validation error:" not in result.stderr and "SYNC-HAZARD" not in result.stderr
        return result

    # Explicit selection is independent of the automatic backend of this build.
    explicit_info = invoke(["--device-info", "--backend", backend], render=False)
    assert f"Backend: {backend}\n" in explicit_info.stdout
    device_info = invoke(["--device-info"], render=False)
    automatic_backend = device_info.stdout.splitlines()[0].removeprefix("Backend: ")
    assert automatic_backend in built_backends
    assert invoke(["--device-info", "--backend", "auto"], render=False).stdout == device_info.stdout
    # Probe in the documented preference order. Built devices may be unavailable
    # or lack ray tracing; auto rendering uses the first usable one.
    for preferred in ("metal", "vulkan", "cpu"):
        if preferred not in built_backends:
            continue
        probe = subprocess.run([str(exe), "--device-info", "--backend", preferred], cwd=root,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        if probe.returncode == 0 and "Ray tracing: available\n" in probe.stdout:
            assert automatic_backend == preferred, (device_info.stdout, probe.stdout)
            break
    else:
        raise AssertionError("automatic device selection succeeded without a usable backend")
    for unavailable_backend in sorted({"metal", "vulkan", "cpu"} - built_backends):
        unavailable = invoke(["--device-info", "--backend", unavailable_backend], 1, render=False)
        assert "requested backend was not built: " + unavailable_backend in unavailable.stderr
    for name, selection in (("auto-default", []), ("auto-explicit", ["--backend", "auto"])):
        invoke([scene, *selection, "--size", "2", "2", "--spp", "1", "--depth", "0",
                "--path", root / name, "--log", root / f"{name}.log"], render=False)
        metadata = json.loads((root / name / f"{name}.json").read_text(encoding="utf-8"))
        assert metadata["backend"] == automatic_backend
        assert f'"backend":"{automatic_backend}"' in (root / f"{name}.log").read_text(encoding="utf-8")

    cases = [([], f"out/{scene.stem}/{scene.stem}.ppm"), (["--out", "test"], "out/test/test.ppm"),
             (["--path", "results/demo"], "results/demo/demo.ppm"),
             (["--path", "results/demo/"], "results/demo/demo.ppm"),
             (["--path", "results/demo", "--out", "test"], "results/demo/test.ppm"),
             (["--path", "."], f"{scene.stem}.ppm"),
             (["--path", "results/old/../normalized"], "results/normalized/normalized.ppm"),
             (["--path", root / "绝对目录"], "绝对目录/绝对目录.ppm")]
    for args, target in cases:
        result = invoke(args)
        assert (root / target).read_bytes().startswith(b"P6\n2 2\n255\n")
        record = json.loads((root / target).with_suffix(".json").read_text(encoding="utf-8"))
        assert record["tone_mapping"] == "standard" and record["exposure_ev"] == 0 and record["color_mode"] == "rgb"
        assert "stages_cpu_ms" in record["timing"] and "Stage timings" not in result.stdout
        assert "Render time:" in result.stdout and "ETA" in result.stderr
        assert "\x1b" not in result.stderr and "\r" not in result.stderr
    result = invoke(["--path", "timed", "--time"], quiet=True)
    assert "Stage timings" in result.stdout and "ETA" not in result.stderr
    normal = json.loads((root / "timed/timed.json").read_text())
    assert ("validate_result" in normal["timing"]["stages_cpu_ms"]) == normal["numerics"]["enabled"]
    assert normal["numerics"]["failed_pixels"] == 0 and "Sowilo warning:" not in result.stderr
    for option, value in (("--volume-direct-sampling", "distance-equiangular-mis"),
                          ("--volume-sampling", "functional"), ("--transmittance", "urm"),
                          ("--volume-direction-guide", "lighting-cache"),
                          ("--volume-control", "trilinear-continuous")):
        rejected = invoke([option, value], 2)
        assert option in rejected.stderr
    rejected = invoke(["--mnee-trial-batch", "0"], 2)
    assert "--mnee-trial-batch" in rejected.stderr
    assert not invoke(["--no-mnee"], 0).returncode
    # A constant visible emitter isolates display changes from transport noise.
    # View settings affect both LDR formats, but preserve linear beauty and AOVs.
    display_scene = json.loads(scene.read_text(encoding="utf-8"))
    display_scene["area_emitters"][0].update(radiance=[.18, .5, 2.0], double_sided=True)
    for instance in display_scene["instances"]:
        instance["area_emitter"] = display_scene["area_emitters"][0]["id"]
    display_path = root / "display-scene.json"
    display_path.write_text(json.dumps(display_scene), encoding="utf-8")
    for film in ("ppm", "png", "pfm", "exr"):
        images, aovs = [], []
        for view in ("standard", "reinhard"):
            name = f"display-{film}-{view}"
            exposure = 1 if film in ("pfm", "exr") and view == "reinhard" else 0
            invoke([display_path, "--backend", backend, "--size", "2", "2", "--spp", "1", "--depth", "0",
                    "--film", film, "--aov", "ng", "--tone", view, "--exposure", exposure,
                    "--path", root / name, "--log", root / f"{name}.log"], render=False, quiet=True)
            metadata = json.loads((root / name / f"{name}.json").read_text(encoding="utf-8"))
            assert metadata["tone_mapping"] == view and metadata["exposure_ev"] == exposure
            assert f'"tone_mapping":"{view}"' in (root / f"{name}.log").read_text(encoding="utf-8")
            images.append((root / name / f"{name}.{film}").read_bytes())
            aovs.append((root / name / f"{name}_ng.{film}").read_bytes())
        assert aovs[0] == aovs[1], f"display settings changed {film} AOV"
        if film in ("pfm", "exr"):
            assert images[0] == images[1], f"display settings changed linear {film} beauty"
        else:
            assert images[0] != images[1], f"view selection did not change {film} beauty"
        if film == "ppm":
            standard, reinhard = (image.split(b"\n", 3)[3] for image in images)
            assert all(a >= b for a, b in zip(standard, reinhard))
            assert any(a > b for a, b in zip(standard, reinhard)), "Standard should avoid Reinhard darkening"
    # Checks-enabled builds reject overflowing sensor response before export.
    overflow_scene = json.loads(scene.read_text(encoding="utf-8"))
    overflow_scene["film"] = {"iso": 1e20}
    overflow_scene["area_emitters"][0].update(radiance=[1e30] * 3, double_sided=True)
    for instance in overflow_scene["instances"]:
        instance["area_emitter"] = overflow_scene["area_emitters"][0]["id"]
    overflow_path = root / "overflow.json"
    overflow_path.write_text(json.dumps(overflow_scene), encoding="utf-8")
    overflow_args = [overflow_path, "--backend", backend, "--size", "2", "2", "--spp", "3", "--depth", "0"]
    checks_enabled = normal["numerics"]["enabled"]
    result = invoke([*overflow_args, "--path", root / "overflow", "--log", root / "overflow.log"],
                    code=1 if checks_enabled else 0, render=False, quiet=True)
    if checks_enabled:
        assert "non-finite path arithmetic at pixel" in result.stderr
        assert not (root / "overflow/overflow.ppm").exists()
    else:
        record = json.loads((root / "overflow/overflow.json").read_text())
        assert not record["numerics"]["enabled"]
        assert (root / "overflow/overflow.ppm").is_file()
    # A native film supplies the raster default; --size remains an explicit override.
    film_scene = json.loads(scene.read_text(encoding="utf-8"))
    film_scene["film"] = {"resolution": [3, 5], "iso": 150, "white_balance": 9000, "max_component": 20,
                          "filter": {"type": "gaussian", "radius": 1.5, "alpha": 2, "b": .25, "c": .5}}
    film_scene["camera"].update(type="orthographic", scale=2, shutter_open=.25, shutter_close=.75, velocity=[.125, 0, 0])
    film_path = root / "film-scene.json"
    film_path.write_text(json.dumps(film_scene), encoding="utf-8")
    for name, size, expected in (("scene-size", [], (3, 5)), ("override-size", ["--size", "2", "4"], (2, 4))):
        invoke([film_path, "--backend", backend, "--spp", "1", "--depth", "0", *size,
                "--path", root / name, "--log", root / f"{name}.log"], render=False)
        metadata = json.loads((root / name / f"{name}.json").read_text(encoding="utf-8"))
        assert (metadata["width"], metadata["height"]) == expected
        assert metadata["scene_film"] == film_scene["film"]
        assert metadata["camera"] == {"type": "orthographic", "shutter_open": .25, "shutter_close": .75,
                                      "velocity": [.125, 0, 0]}
        assert (root / name / f"{name}.ppm").read_bytes().startswith(f"P6\n{expected[0]} {expected[1]}\n255\n".encode())
    # Changing only the location must retain the scene's linear output format.
    film_scene["film"]["file"] = "frames/beauty.exr"
    film_path.write_text(json.dumps(film_scene), encoding="utf-8")
    for name, extra, expected in (
            ("scene-file", [], "frames/beauty.exr"),
            ("file-path", ["--path", "relocated"], "relocated/relocated.exr"),
            ("file-name", ["--out", "renamed"], "out/renamed/renamed.exr"),
            ("file-format", ["--film", "png"], "frames/beauty.png")):
        invoke([film_path, "--backend", backend, "--spp", "1", "--depth", "0", "--size", "1", "1",
                *extra, "--log", root / f"{name}.log"], render=False)
        output = root / expected
        metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        assert output.is_file() and metadata["film"] == output.suffix[1:]
        assert (root / metadata["outputs"]["beauty"]).resolve() == output.resolve()
    for option in (["--film", "bad"], ["--tone", "agx"], ["--tone"], ["--tone", "--preview"],
                   ["--aov", "ng,"], ["--sampler", "bad"], ["--light-sampler", "bad"],
                   ["--seed", "18446744073709551616"], ["--out", "a/b"], ["--out", "."], ["--out", ".."],
                   ["--spp"], ["--size", "0", "1"]):
        invoke(option, 2)
    sentinel = root / "shared.log"
    sentinel.write_text("unchanged", encoding="utf-8")
    os.link(sentinel, root / "alias.ppm")
    invoke(["--path", ".", "--out", "alias", "--log", sentinel], 1)
    assert sentinel.read_text() == "unchanged", "path alias was overwritten before validation"
    if os.name == "nt":
        invoke(["--path", "case", "--out", "image", "--log", "CASE/IMAGE.PPM"], 1)
    invoke(["--path", "new-output", "--log", "new-output"], 1)
    invoke(["--path", "new-output", "--out", "image", "--log", "new-output/image.ppm/run.log"], 1)
    log_directory = root / "log-directory"
    log_directory.mkdir()
    invoke(["--log", log_directory], 1)
    bad = root / "bad.json"
    bad.write_text("not JSON")
    original = bad.read_bytes()
    bad_alias = root / "bad-alias.log"
    os.link(bad, bad_alias)
    for log_path in (bad, bad_alias):
        invoke([bad, "--log", log_path], 1, render=False)
        assert bad.read_bytes() == original, "load-failure logging overwrote the input scene"
    protected_log = root / "protected.ppm"
    protected_log.write_text("preserve output")
    invoke([bad, "--path", root, "--out", "protected", "--log", protected_log], 1, render=False)
    assert protected_log.read_text() == "preserve output", "load-failure logging ignored an output conflict"
    error_log = root / "load-failure.log"
    invoke([bad, "--log", error_log, "--time"], 1, render=False)
    assert "[ERROR]" in error_log.read_text() and "load_scene" in error_log.read_text()
    destination = root / "failure"
    destination.mkdir()
    (destination / "image_ng.ppm").mkdir()
    result = invoke(["--path", destination, "--out", "image", "--aov", "ng"], 1)
    assert "Failed output:" in result.stderr and "image_ng.ppm" in result.stderr
    assert "Written before failure:" in result.stderr and (destination / "image.ppm").exists()
    assert not (destination / "image.json").exists()
    default_log = Path(__file__).resolve().parents[1] / "render.log"
    before = default_log.read_bytes() if default_log.exists() else None
    invoke(["--validate", scene], render=False)
    native_document = json.loads(scene.read_text(encoding="utf-8"))
    native_document["area_emitters"][0]["radiance"] = {"samples": [[440, 1], [540, 0]]}
    native_scene = root / "native-spectrum.json"
    native_scene.write_text(json.dumps(native_document), encoding="utf-8")
    rejected = invoke(["--validate", native_scene], 1, render=False)
    assert "requires spectral color mode" in rejected.stderr
    invoke(["--validate", native_scene, "--color-mode", "spectral"], render=False)
    native_document["integrator"]["color_mode"] = "spectral"
    native_scene.write_text(json.dumps(native_document), encoding="utf-8")
    invoke(["--validate", native_scene], render=False)
    rejected = invoke(["--validate", native_scene, "--color-mode", "rgb"], 1, render=False)
    assert "requires spectral color mode" in rejected.stderr
    after = default_log.read_bytes() if default_log.exists() else None
    assert before == after, "diagnostic command modified the render log"
print("CLI paths, aliases, exit codes, failure targets, logs and timing passed")
