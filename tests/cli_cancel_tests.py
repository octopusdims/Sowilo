"""Cancel actual renders and compare every completed-batch output to a full run."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

if os.name == "nt":
    import ctypes
    if not ctypes.windll.kernel32.GetConsoleWindow():
        # A console control event requires a shared console. Keep the test's
        # dedicated console hidden, including when CTest itself has no console.
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        result = subprocess.run([sys.executable, "-B", *sys.argv], startupinfo=startup,
                                creationflags=subprocess.CREATE_NEW_CONSOLE, capture_output=True, timeout=180)
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        raise SystemExit(result.returncode)

exe, scene = (Path(p).resolve() for p in sys.argv[1:3])
backend = sys.argv[3]
color_mode = sys.argv[4] if len(sys.argv) > 4 else "rgb"
with tempfile.TemporaryDirectory(prefix="sowilo-cancel-") as temporary:
    root = Path(temporary)

    def args(name, spp):
        return [str(exe), str(scene), "--backend", backend, "--size", "32", "32", "--spp", str(spp),
                "--color-mode", color_mode, "--sampler", "sobol", "--seed", "4294967315", "--film", "pfm",
                "--aov", "ng,ns,ns-raw,shadow", "--path", str(root), "--out", name, "--log", str(root / f"{name}.log")]

    for name, marker in (("early", "[stage] prepare_renderer started"), ("cancel", "[INFO] [submission]")):
        process = subprocess.Popen(args(name, 1000000), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 120
            log = root / f"{name}.log"
            while time.monotonic() < deadline:
                if log.exists() and marker in log.read_text(encoding="utf-8"):
                    break
                assert process.poll() is None, process.communicate()
                time.sleep(.005)
            else:
                raise AssertionError("render never reached cancellation checkpoint")
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            stdout, stderr = process.communicate(timeout=120)
            assert b"Vulkan validation error:" not in stderr and b"SYNC-HAZARD" not in stderr
            if name == "early":
                assert process.returncode == 130, (process.returncode, stdout, stderr)
                assert not (root / "early.pfm").exists() and not (root / "early.json").exists()
            else:
                assert process.returncode == 0, (process.returncode, stdout, stderr)
                metadata = json.loads((root / "cancel.json").read_text(encoding="utf-8"))
                assert metadata["cancelled"] and 0 < metadata["spp"] < 1000000
                assert metadata["color_mode"] == color_mode
                assert b"100.0%" not in stderr and stderr.endswith(b"\n")
                assert "format_version" not in metadata and metadata["submitted_spp"] == metadata["spp"]
                records = metadata["timing"]["submissions"]
                assert records[0]["sample_count"] == 1 and records[-1]["completed_spp"] == metadata["spp"]
                reference = subprocess.run(args("reference", metadata["spp"]), capture_output=True, timeout=120)
                assert reference.returncode == 0, reference.stderr
                for suffix in ("", "_ng", "_ns", "_ns-raw", "_shadow"):
                    assert (root / f"cancel{suffix}.pfm").read_bytes() == (root / f"reference{suffix}.pfm").read_bytes(), suffix
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
print("Actual cancellation before sampling and after completed batches passed")
