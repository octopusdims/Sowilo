#!/usr/bin/env python3
"""Run canonical absorption comparisons on Sowilo-scene grids, with provenance.

Uses fixed orthographic rays and exact CPU references, independent pilot seeds,
three measurement seeds, three query budgets, five estimators, and gray/RGB
extinction. Full authored scattering scenes are deliberately a separate study.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time
import zipfile
import benchmark_transmittance as base


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--scene-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', type=int, default=192)
    base.add_backend_argument(parser)
    parser.add_argument('--validate', action='store_true', help='Enable native validation; timing is not a performance measurement.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    exe, scenes, output = args.executable.resolve(), args.scene_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = base.run_environment(args.backend, args.validate)
    record = {'platform': platform.platform(), 'executable': str(exe), 'executable_sha256': sha(exe),
              'backend':args.backend,'validation': args.validate, 'scene_revision': git(scenes, 'rev-parse', 'HEAD'),
              'scene_status': git(scenes, 'status', '--porcelain'), 'sources': {}, 'runs': [],
              'runtime_dll_sha256': {p.name: sha(p) for p in exe.parent.glob('*.dll')},
              'environment': {k: env.get(k) for k in (*base.VALIDATION_ENV['vulkan'], *base.VALIDATION_ENV['metal'], 'VK_LAYER_PATH', 'VK_ICD_FILENAMES')}}
    for name, source in (('Sowilo', root), ('Runes', root / 'src/runes')):
        files = subprocess.check_output(['git', '-C', str(source), 'ls-files', '-z', '--cached',
                                         '--others', '--exclude-standard']).decode().split('\0')
        hashes = {}
        archive_path = output / f'{name}-source.zip'
        with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for relative in sorted(set(files)):
                path = source / relative
                if relative and path.is_file():
                    hashes[relative] = sha(path)
                    archive.write(path, relative)
        record['sources'][name] = {'revision': git(source, 'rev-parse', 'HEAD'),
                                  'status': git(source, 'status', '--porcelain'),
                                  'file_sha256': hashes, 'archive_sha256': sha(archive_path)}
    cache = exe.parent / 'CMakeCache.txt'
    if cache.exists():
        record['build_configuration'] = [line for line in cache.read_text().splitlines()
                                         if re.match(r'(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|SOWILO_|RUNES_)[^=]*=', line)]
    record['device_info'] = 'See per-run device/backend metadata.'
    if args.backend == 'vulkan':
        try:
            record['device_info'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                                            '--format=csv,noheader'], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    def save():
        (output / 'provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    save()
    cases = [('smoke-plume', 'smoke-plume', 'density.vdb', 8, 64),
             ('teapot-cloud', 'teapot-cloud', 'density.nvdb', 8, 64),
             ('bunny-cloud', 'bunny-cloud', 'bunny_cloud.vdb', 8, 64),
             ('teapot-dense', 'teapot-cloud', 'density.nvdb', 64, 256)]
    for name, scene, filename, peak, budget in cases:
        asset = scenes / 'scenes' / scene / 'volumes' / filename
        command = [str(exe), str(asset), str(output / name), str(args.size), str(args.size),
                   str(budget), args.backend, str(peak)]
        asset_hash = sha(asset)
        print(f'{name}: peak optical depth {peak}, starting', flush=True)
        start = time.perf_counter()
        log = output / f'{name}.log'
        with log.open('w') as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if sha(exe) != record['executable_sha256'] or sha(asset) != asset_hash:
            raise RuntimeError('Executable or input changed during measurement.')
        files = {str(p.relative_to(output)): sha(p) for p in (output / name).rglob('*') if p.is_file()}
        result = json.loads((output / name / 'results.json').read_text())
        base.check_native_result(result, log.read_text(), args.backend)
        if len(result['results']) != 90:
            raise RuntimeError('Incomplete experiment matrix.')
        record['runs'].append({'name': name, 'command': command, 'asset_sha256': asset_hash,
                               'wall_seconds': time.perf_counter() - start, 'output_sha256': files})
        save()
        print(f'{name}: 90 comparisons complete', flush=True)


if __name__ == '__main__':
    main()
