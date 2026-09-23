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
from benchmark_scattering import render as reference_render
from compare_exr import read_exr

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base.add_backend_argument(parser)
    parser.add_argument('--validate',action='store_true',help='Enable native validation; timings are not performance measurements')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--budget-reference',type=Path,help='Independent source of the original RRT query budget')
    parser.add_argument('--variants',type=Path,required=True,help='JSON array: name, mode, args')
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--reader',type=Path,required=True)
    parser.add_argument('--scene-root',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',default=['teapot-cloud','teapot-rgb'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[7,19,43])
    parser.add_argument('--budget-spp',type=int,default=128)
    parser.add_argument('--reference-spp',type=int,default=0,help='Generate two fresh collision references instead of reusing EXRs')
    args=parser.parse_args();root=args.output.resolve();reference_root=args.reference.resolve()
    base.BACKEND=args.backend
    root.mkdir(parents=True);base.EXE=args.renderer.resolve();base.SCENES=args.scene_root.resolve()/'scenes'
    base.provenance(root);binary_hash=base.sha(base.EXE)
    inputs=json.loads((reference_root/'inputs.json').read_text())
    for case in args.cases:
        source_case={'teapot-rgb':'teapot-cloud','smoke-volume':'smoke-plume'}.get(case,case)
        for path,digest in inputs[source_case]['inputs'].items():
            assert base.sha(path)==digest,'Scene asset changed: '+path
    shutil.copyfile(reference_root/'inputs.json',root/'inputs.json')
    variants=json.loads(args.variants.read_text());shutil.copyfile(args.variants,root/'variants.json')
    records=[];summary={}
    for case in args.cases:
        shutil.copyfile(reference_root/(case+'.json'),root/(case+'.json'))
        width,height,depth=CASES[case]
        ref_root=reference_root
        if args.reference_spp:
            ref_root=root
            for label,seed in [('collision',190739),('collision-check',590839)]:
                assert base.sha(base.EXE)==binary_hash,'Renderer changed during reference rendering'
                reference_render(root,case,'rrt',args.reference_spp,seed,f'ref-{case}-{label}','collision',validation=args.validate)
        reference_images=[];reference_records=[]
        for name in ('collision','collision-check'):
            folder=ref_root/f'ref-{case}-{name}'
            record=json.loads((folder/'record.json').read_text())
            assert record['image_sha256']==base.sha(folder/'image.exr'),'Reference image changed'
            assert record['input_sha256']==base.sha(root/(case+'.json')),'Reference scene differs'
            reference_records.append(record)
            reference_images.append(read_exr(folder/'image.exr',args.reader.resolve()))
        reference=sum(reference_images)*.5
        # Difference/2 estimates the noise in the average of two independent refs.
        reference_noise=float(np.mean(((reference_images[0]-reference_images[1])*.5)**2))
        (root/f'{case}-reference.json').write_text(json.dumps({'records':reference_records,
            'noise_mse_estimate':reference_noise,'noise_rmse_estimate':math.sqrt(reference_noise)},indent=2))
        budget_root=args.budget_reference.resolve() if args.budget_reference else reference_root
        budget_record=budget_root/f'pilot-{case}-rrt'/'record.json'
        old_pilot=json.loads(budget_record.read_text())
        budget=old_pilot['queries_per_pixel']/old_pilot['spp']*args.budget_spp
        (root/f'{case}-budget.json').write_text(json.dumps({'queries_per_pixel':budget,
            'rrt_equivalent_spp':args.budget_spp,'record':str(budget_record),'sha256':base.sha(budget_record)},indent=2))
        summary[case]={}
        def render(variant,spp,seed,label):
            assert base.sha(base.EXE)==binary_hash,'Renderer changed during experiment'
            folder=root/label;folder.mkdir()
            command=[str(base.EXE),str(root/(case+'.json')),'--backend',base.BACKEND,'--size',str(width),str(height),
                '--depth',str(depth),'--spp',str(spp),'--seed',str(seed),'--sampler','independent',
                '--film','exr','--path',str(folder),'--out','image','--log',str(folder/'render.log'),
                '--time','--validate-numerics','--volume-statistics','--volume-sampling','functional',
                '--transmittance',variant['mode'],*variant['args']]
            with (folder/'console.log').open('w') as log:
                subprocess.run(command,env=base.run_environment(args.backend,args.validate),stdout=log,stderr=subprocess.STDOUT,check=True)
            metadata=json.loads((folder/'image.json').read_text())
            base.check_render_result(metadata,(folder/'console.log').read_text(),args.backend)
            mse=float(np.mean((read_exr(folder/'image.exr',args.reader.resolve())-reference)**2))
            queries=metadata['volume_statistics']['coefficient_queries']/(width*height)
            milliseconds=sum(x['gpu_ms'] for x in metadata['timing']['submissions'])
            record={'case':case,'variant':variant['name'],'spp':spp,'seed':seed,'command':command,
                'validation':args.validate,'mse':mse,'queries_per_pixel':queries,'gpu_ms':milliseconds,
                'query_error_product':mse*queries,'gpu_error_product':mse*milliseconds,
                'image_sha256':base.sha(folder/'image.exr'),'binary_sha256':binary_hash,'metadata':metadata}
            (folder/'record.json').write_text(json.dumps(record,indent=2));records.append(record)
            print(label,f'spp={spp} mse={mse:.6g} queries/px={queries:.1f} gpu={milliseconds/1000:.3f}s',flush=True)
            return record
        samples={};measured={v['name']:[] for v in variants}
        for variant in variants:
            pilot=render(variant,16,982451653,f'pilot-{case}-{variant["name"]}')
            samples[variant['name']]=max(1,math.floor(budget*16/pilot['queries_per_pixel']+.5))
        for seed_index,seed in enumerate(args.seeds):
            # Rotate mode order to distribute warm-up and thermal drift.
            for index in range(len(variants)):
                variant=variants[(index+seed_index)%len(variants)];name=variant['name']
                measured[name].append(render(variant,samples[name],seed,f'measure-{case}-{name}-{seed}'))
            for name,rows in measured.items():
                summary[case][name]={key:float(np.mean([row[key] for row in rows])) for key in
                    ('mse','queries_per_pixel','gpu_ms','query_error_product','gpu_error_product')}
                summary[case][name]['mse_range']=[min(r['mse'] for r in rows),max(r['mse'] for r in rows)]
                if len(rows)>1:
                    summary[case][name]['mse_standard_error']=float(np.std([r['mse'] for r in rows],ddof=1)/math.sqrt(len(rows)))
            (root/'summary.json').write_text(json.dumps(summary,indent=2))
            (root/'records.json').write_text(json.dumps(records,indent=2))
    (root/'records.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__': main()
