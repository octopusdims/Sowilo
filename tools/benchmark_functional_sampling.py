#!/usr/bin/env python3
"""Compare named sampling variants against independent collision references."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import numpy as np
import benchmark_transmittance as base
from benchmark_scattering import CASES
from compare_exr import read_exr

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--variants',type=Path,required=True,help='JSON array: name, mode, args')
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--reader',type=Path,required=True)
    parser.add_argument('--scene-root',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',default=['teapot-cloud','teapot-rgb'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[7,19,43])
    parser.add_argument('--budget-spp',type=int,default=128)
    args=parser.parse_args();root=args.output.resolve();reference_root=args.reference.resolve()
    root.mkdir(parents=True);base.EXE=args.renderer.resolve();base.SCENES=args.scene_root.resolve()/'scenes'
    base.provenance(root);binary_hash=base.sha(base.EXE)
    variants=json.loads(args.variants.read_text());shutil.copyfile(args.variants,root/'variants.json')
    records=[];summary={}
    for case in args.cases:
        shutil.copyfile(reference_root/(case+'.json'),root/(case+'.json'))
        width,height,depth=CASES[case]
        reference=sum(read_exr(reference_root/f'ref-{case}-{name}'/'image.exr',args.reader.resolve())
                      for name in ('collision','collision-check'))*.5
        old_pilot=json.loads((reference_root/f'pilot-{case}-rrt'/'record.json').read_text())
        budget=old_pilot['queries_per_pixel']/old_pilot['spp']*args.budget_spp
        summary[case]={}
        def render(variant,spp,seed,label):
            assert base.sha(base.EXE)==binary_hash,'Renderer changed during experiment'
            folder=root/label;folder.mkdir()
            command=[str(base.EXE),str(root/(case+'.json')),'--backend','vulkan','--size',str(width),str(height),
                '--depth',str(depth),'--spp',str(spp),'--seed',str(seed),'--sampler','independent',
                '--film','exr','--path',str(folder),'--out','image','--log',str(folder/'render.log'),
                '--time','--validate-numerics','--volume-statistics','--volume-sampling','functional',
                '--transmittance',variant['mode'],*variant['args']]
            with (folder/'console.log').open('w') as log:
                subprocess.run(command,env=base.ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
            metadata=json.loads((folder/'image.json').read_text());assert not metadata['numerics']['failed_pixels']
            mse=float(np.mean((read_exr(folder/'image.exr',args.reader.resolve())-reference)**2))
            queries=metadata['volume_statistics']['coefficient_queries']/(width*height)
            milliseconds=sum(x['gpu_ms'] for x in metadata['timing']['submissions'])
            record={'case':case,'variant':variant['name'],'spp':spp,'seed':seed,'command':command,
                'mse':mse,'queries_per_pixel':queries,'gpu_ms':milliseconds,
                'query_error_product':mse*queries,'gpu_error_product':mse*milliseconds,
                'image_sha256':base.sha(folder/'image.exr'),'binary_sha256':binary_hash,'metadata':metadata}
            (folder/'record.json').write_text(json.dumps(record,indent=2));records.append(record)
            print(label,f'spp={spp} mse={mse:.6g} queries/px={queries:.1f} gpu={milliseconds/1000:.3f}s',flush=True)
            return record
        for variant in variants:
            pilot=render(variant,16,982451653,f'pilot-{case}-{variant["name"]}')
            spp=max(1,math.floor(budget*16/pilot['queries_per_pixel']+.5))
            rows=[render(variant,spp,seed,f'measure-{case}-{variant["name"]}-{seed}') for seed in args.seeds]
            summary[case][variant['name']]={key:float(np.mean([row[key] for row in rows])) for key in
                ('mse','queries_per_pixel','gpu_ms','query_error_product','gpu_error_product')}
            summary[case][variant['name']]['mse_range']=[min(r['mse'] for r in rows),max(r['mse'] for r in rows)]
            (root/'summary.json').write_text(json.dumps(summary,indent=2))
    (root/'records.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__': main()
