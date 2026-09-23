#!/usr/bin/env python3
"""Figure-13-style control comparison with exact trilinear ray references."""
import argparse
import json
from pathlib import Path
import subprocess
import benchmark_transmittance as base

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base.add_backend_argument(parser)
    parser.add_argument('--validate',action='store_true',help='Enable native validation; timings are not performance measurements')
    parser.add_argument('--scene-root',type=Path,required=True)
    parser.add_argument('grid',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--resolutions',type=int,nargs='+',default=[4,8,16,32])
    parser.add_argument('--size',type=int,default=128)
    parser.add_argument('--budget',type=float,default=64)
    parser.add_argument('--peak',type=float,default=8)
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--queries',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True)
    base.BACKEND=args.backend
    base.EXE=args.renderer.resolve();base.SCENES=args.scene_root.resolve()/'scenes';base.provenance(root)
    executable=args.queries.resolve();binary_hash=base.sha(executable)
    manifest={'grid':str(args.grid.resolve()),'grid_sha256':base.sha(args.grid),
        'query_binary_sha256':binary_hash,'backend':args.backend,'validation':args.validate,'runs':[]}
    for resolution in args.resolutions:
        for kind in ('constant','trilinear-continuous','trilinear-discontinuous'):
            dest=root/f'{kind}-{resolution}'
            command=[str(executable),str(args.grid.resolve()),str(dest),str(args.size),str(args.size),
                str(args.budget),args.backend,str(args.peak),kind,str(resolution)]
            assert base.sha(executable)==binary_hash,'Query executable changed'
            print(kind,resolution,flush=True)
            with (root/f'{kind}-{resolution}.log').open('w') as log:
                subprocess.run(command,env=base.run_environment(args.backend,args.validate),stdout=log,stderr=subprocess.STDOUT,check=True)
            record={'kind':kind,'resolution':resolution,'command':command,
                'results':json.loads((dest/'results.json').read_text()),
                'image_sha256':{str(p.relative_to(root)):base.sha(p) for p in dest.rglob('*.exr')}}
            manifest['runs'].append(record)
            base.check_native_result(record['results'], (root/f'{kind}-{resolution}.log').read_text(), args.backend)
            (root/'experiment.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
