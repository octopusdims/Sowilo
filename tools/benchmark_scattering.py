#!/usr/bin/env python3
"""Paper §5.2 scattering comparison: shared proposals and measured query cost.

Run phases in order: prepare, validate, pilot, reference, measure, baseline. Every render
retains its command, EXR, metadata, log and hashes. Reference uses the independent
collision sampler, while DT/RT/RRT comparisons all use functional sampling.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import benchmark_transmittance as base

CASES = {'smoke-plume': (128,128,12), 'teapot-cloud': (160,90,32),
         'bunny-cloud': (160,90,32), 'teapot-rgb': (160,90,32), 'smoke-volume': (128,128,12)}
MODES = ('dt','rt','rrt')
SEEDS = (7,19,43)

def render(root,case,mode,spp,seed,label,sampling='functional',validation=False,small=False):
    dest=root/label
    dest.mkdir(parents=True,exist_ok=True)
    width,height,depth=CASES[case]
    if small: width,height=32,24
    command=[str(base.EXE),str(root/(case+'.json')),'--backend','vulkan','--size',str(width),str(height),
        '--depth',str(depth),'--spp',str(spp),'--seed',str(seed),'--sampler','independent','--film','exr',
        '--path',str(dest),'--out','image','--log',str(dest/'render.log'),'--time','--validate-numerics',
        '--transmittance',mode,'--volume-sampling',sampling,'--volume-statistics']
    env=base.ENV.copy()
    if validation: env.update(RUNES_VULKAN_VALIDATION='1',VK_LAYER_VALIDATE_SYNC='1')
    print(label, 'spp='+str(spp),flush=True)
    with (dest/'console.log').open('w') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    metadata=json.loads((dest/'image.json').read_text())
    text=(dest/'console.log').read_text()
    assert not metadata['numerics']['failed_pixels'] and 'Vulkan validation error:' not in text and 'SYNC-HAZARD' not in text
    cost=metadata['volume_statistics']['coefficient_queries']
    gpu_ms=sum(s['gpu_ms'] for s in metadata['timing']['submissions'])
    record={'case':case,'mode':mode,'sampling':sampling,'spp':spp,'seed':seed,'command':command,
        'binary_sha256':base.sha(base.EXE),'input_sha256':base.sha(root/(case+'.json')),
        'image_sha256':base.sha(dest/'image.exr'),'metadata':metadata,'queries':cost,
        'queries_per_pixel':cost/(width*height),'gpu_ms':gpu_ms,'validation':validation}
    (dest/'record.json').write_text(json.dumps(record,indent=2))
    print('  queries/pixel=%.1f, GPU=%.3fs'%(record['queries_per_pixel'],gpu_ms/1000),flush=True)
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','validate','pilot','reference','measure','baseline'])
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--scene-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference-spp',type=int,default=4096)
    parser.add_argument('--functional-check-spp',type=int,default=1024)
    parser.add_argument('--target-spp',type=int,default=128,help='RRT-equivalent query budget, calibrated by pilot')
    args=parser.parse_args(); root=args.output.resolve()
    base.EXE=args.renderer.resolve(); base.SCENES=args.scene_root.resolve()/'scenes'
    if args.phase=='prepare':
        base.CONFIG={k:v for k,v in CASES.items() if k not in ('teapot-rgb','smoke-volume')}
        base.prepare(root); base.provenance(root)
        rgb=json.loads((root/'teapot-cloud.json').read_text())
        # Preserve the green extinction and albedo; R:G:B extinction = 1:4:8.
        for medium in rgb['media']:
            for coefficient in ('sigma_a','sigma_s'):
                medium[coefficient]=[a*b for a,b in zip(medium[coefficient],(.25,1,2))]
        (root/'teapot-rgb.json').write_text(json.dumps(rgb,indent=2))
        volume=json.loads((root/'smoke-plume.json').read_text())
        for key in ('instances','geometry','surfaces'): volume[key]=[]
        (root/'smoke-volume.json').write_text(json.dumps(volume,indent=2))
        (root/'configuration.json').write_text(json.dumps({'cases':CASES,'seeds':SEEDS,
            'color_variant':'teapot original sigma_a and sigma_s multiplied per channel by (0.25,1,2)',
            'smoke_volume_variant':'Original smoke density, coefficients, camera and environment; remove all surface geometry to isolate volume transport from specular sun reflections.',
            'cost':'combined coefficient evaluations in guide, actual T, scattering/phase and shadows; excludes source queries and cell metadata'},indent=2))
        return
    assert json.loads((root/'provenance.json').read_text())['binary_sha256']==base.sha(base.EXE),'Use the recorded renderer binary'
    for case in CASES:
        if args.phase=='validate':
            for mode in MODES: render(root,case,mode,8,11,f'validate-{case}-{mode}',validation=True,small=True)
        elif args.phase=='pilot':
            for mode in MODES: render(root,case,mode,32,982451653,f'pilot-{case}-{mode}')
        elif args.phase=='reference':
            # Use two independent low-variance collision references. A separate
            # functional check is retained, but never contaminates the reference
            # with that estimator's occasionally very large weights.
            render(root,case,'rrt',args.reference_spp,19073,f'ref-{case}-collision','collision')
            render(root,case,'rrt',args.reference_spp,59083,f'ref-{case}-collision-check','collision')
            render(root,case,'rrt',args.functional_check_spp,29077,f'ref-{case}-functional')
        elif args.phase=='baseline':
            guide=json.loads((root/f'pilot-{case}-rrt'/'record.json').read_text())
            reference=json.loads((root/f'ref-{case}-collision'/'record.json').read_text())
            budget=guide['queries_per_pixel']/guide['spp']*args.target_spp
            spp=max(1,math.floor(budget*reference['spp']/reference['queries_per_pixel']+.5))
            for seed in SEEDS: render(root,case,'rrt',spp,seed,f'baseline-{case}-{seed}','collision')
        else:
            pilot={mode:json.loads((root/f'pilot-{case}-{mode}'/'record.json').read_text()) for mode in MODES}
            budget=pilot['rrt']['queries_per_pixel']/32*args.target_spp
            for fraction in (.25,1):
                for seed in SEEDS:
                    for index in range(3):
                        mode=MODES[(index+SEEDS.index(seed))%3]
                        spp=max(1,math.floor(budget*fraction*32/pilot[mode]['queries_per_pixel']+.5))
                        render(root,case,mode,spp,seed,f'measure-{case}-{int(fraction*args.target_spp)}-{seed}-{mode}')

if __name__=='__main__': main()
