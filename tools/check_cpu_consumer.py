"""Configure, compile, link and run the package-free CPU consumer."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--build", type=Path, required=True)
parser.add_argument("--generator", required=True)
parser.add_argument("--platform", default="")
parser.add_argument("--config", default="Release")
args = parser.parse_args()
configure = ["cmake", "-S", str(args.root / "tests/cpu_consumer"), "-B", str(args.build),
             "-G", args.generator, f"-DCMAKE_BUILD_TYPE={args.config}"]
if args.platform:
    configure += ["-A", args.platform]
subprocess.run(configure, check=True)
subprocess.run(["cmake", "--build", str(args.build), "--config", args.config, "--parallel", "4"], check=True)
subprocess.run(["ctest", "--test-dir", str(args.build), "-C", args.config, "--output-on-failure"], check=True)
