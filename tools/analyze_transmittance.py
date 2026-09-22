#!/usr/bin/env python3
"""Analyze benchmark_transmittance.py EXRs and draw reproducible comparison figures.

Requires NumPy and Matplotlib; the EXR reader is Sowilo's CPU TinyEXR helper.
Errors use unclipped linear RGB. Display uses Reinhard followed by sRGB, with
the same transform for every method. References still contain Monte Carlo noise.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_exr import read_exr, difference_statistics

SCENES = ('smoke-plume', 'teapot-cloud', 'bunny-cloud')
LABELS = {'dt':'Delta tracking', 'rt':'Ratio tracking', 'rrt':'Residual ratio tracking', 'old-rrt':'Previous midpoint RRT'}
CROPS = {'smoke-plume':(.25,.15,.75,.65), 'teapot-cloud':(.28,.25,.58,.75), 'bunny-cloud':(.32,.2,.62,.73)}

def display(rgb):
    value=np.maximum(rgb,0)
    value=value/(1+value)
    return np.where(value<=.0031308,12.92*value,1.055*value**(1/2.4)-.055)

def crop_image(img,scene):
    h,w=img.shape[:2]; x0,y0,x1,y1=CROPS[scene]
    return img[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--reader',type=Path,required=True)
    parser.add_argument('--reference-folder',type=Path,help='Reuse independently rendered references from another run.')
    args=parser.parse_args(); folder=args.folder.resolve(); reader=args.reader.resolve()
    reference_folder=(args.reference_folder or folder).resolve()
    result={'display':'Reinhard then sRGB; no denoising or per-method exposure.',
            'reference_folder':str(reference_folder),
            'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'reference_binary_sha256':json.loads((reference_folder/'provenance.json').read_text())['binary_sha256'],
            'caveats':['Three independent seeds per method.',
                       'References average independently seeded RT and RRT renders; not noise-free truth.',
                       'Equal-time budgets come from pilot GPU sampling costs; actual times are reported.',
                       'Timing excludes scene loading, upload, compilation and output.',
                       'Previous RRT also used a different density hierarchy; that comparison includes both changes.'],
            'scenes':{}}
    pictures={}
    for scene in SCENES:
        refs=[read_exr(reference_folder/f'reference-{scene}-{m}/image.exr',reader) for m in ('rt','rrt')]
        ref_records=[json.loads((reference_folder/f'reference-{scene}-{m}/record.json').read_text()) for m in ('rt','rrt')]
        ref=(refs[0]+refs[1])/2
        if ref_records[0]['spp']!=ref_records[1]['spp']:
            raise ValueError('References must have the same sample count.')
        ref_spp=sum(r['spp'] for r in ref_records)
        disagreement=float(np.sqrt(np.mean((refs[0]-refs[1])**2)))
        record={'reference_spp':ref_spp,'reference_pair_rmse':disagreement,
                'reference_crop_mean_noise_rms_estimate':float(np.sqrt(np.mean(crop_image(refs[0]-refs[1],scene)**2)))/2,
                'reference_mean_noise_rms_estimate':disagreement/2,'methods':{}}
        pictures[scene]={'reference':ref}
        for mode in LABELS:
            paths=[folder/f'equal-time-{scene}-{mode}-seed{s}' for s in (7,19,43)]
            if not all((p/'record.json').exists() for p in paths): continue
            runs=[json.loads((p/'record.json').read_text()) for p in paths]
            if any(r['input_sha256']!=ref_records[0]['input_sha256'] for r in runs+ref_records):
                raise ValueError('Reference and candidate scenes differ: '+scene)
            for setting in ('width','height','depth','sampler','light_sampler'):
                if any(r['metadata'][setting]!=ref_records[0]['metadata'][setting] for r in runs+ref_records):
                    raise ValueError('Reference and candidate settings differ: '+setting)
            images=np.stack([read_exr(p/'image.exr',reader) for p in paths])
            crop_variance=float(np.var(np.stack([crop_image(img,scene) for img in images]),axis=0,ddof=1).mean())
            errors=[difference_statistics(ref,img) for img in images]
            crop_errors=[difference_statistics(crop_image(ref,scene),crop_image(img,scene)) for img in images]
            gpu=[r['sampling_gpu_ms']/1000 for r in runs]
            rmse=[e['linear_rgb_rmse'] for e in errors]
            noise=float(np.var(images,axis=0,ddof=1).mean())
            metrics={'spp':runs[0]['spp'],'seeds':[r['seed'] for r in runs],
                     'gpu_sampling_s':gpu,'gpu_sampling_median_s':statistics.median(gpu),
                     'cpu_sampling_s':[r['sampling_cpu_ms']/1000 for r in runs],
                     'wall_s':[r['wall_s'] for r in runs],
                     'startup_median_ms':{key:statistics.median(r['metadata']['timing'][key] for r in runs)
                                          for key in ('scene_load_cpu_ms','scene_upload_build_cpu_ms',
                                                      'as_build_cpu_ms','kernel_compile_cpu_ms',
                                                      'first_completed_submission_cpu_ms')},
                     'output_median_ms':statistics.median(r['metadata']['timing']['stages_cpu_ms']['write_images'] for r in runs),
                     'steady_gpu':[r['steady_gpu'] for r in runs],
                     'rmse':rmse,'mean_rmse':statistics.mean(rmse),'seed_stddev_rmse':statistics.stdev(rmse),
                     'mean_mse':float(np.mean(np.square(rmse))),
                     'pixel_noise_variance':noise,'variance_time':noise*statistics.median(gpu),
                     'crop':{'normalized_xyxy':CROPS[scene],'errors':crop_errors,
                             'pixel_noise_variance':crop_variance,'variance_time':crop_variance*statistics.median(gpu),
                             'mean_rmse':float(np.mean([e['linear_rgb_rmse'] for e in crop_errors]))},
                     'errors':errors,'ensemble_mean_error':difference_statistics(ref,images.mean(axis=0))}
            record['methods'][mode]=metrics
            pictures[scene][mode]=images[0]
        baseline=record['methods']['rt']['variance_time']
        for metrics in record['methods'].values():
            metrics['efficiency_vs_rt']=baseline/metrics['variance_time']
            metrics['crop']['efficiency_vs_rt']=record['methods']['rt']['crop']['variance_time']/metrics['crop']['variance_time']
        result['scenes'][scene]=record
    (folder/'analysis.json').write_text(json.dumps(result,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    for crop in (False,True):
        fig,axes=plt.subplots(3,4,figsize=(14,9),layout='constrained')
        for row,scene in enumerate(SCENES):
            record=result['scenes'][scene]
            for col,mode in enumerate(('reference','dt','rt','rrt')):
                ax=axes[row,col]; img=pictures[scene][mode]
                if crop:
                    img=crop_image(img,scene)
                ax.imshow(display(img),interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
                if col==0:
                    ax.set_title(f"Reference ({record['reference_spp']} spp)")
                    ax.set_ylabel(scene.replace('-',' ').title(),fontsize=13)
                else:
                    m=record['methods'][mode]
                    error=m['crop']['mean_rmse'] if crop else m['mean_rmse']
                    ax.set_title(f"{LABELS[mode]} | {m['spp']} spp\n"
                                 f"{m['gpu_sampling_median_s']:.2f} s | RMSE {error:.4f}")
        fig.suptitle('Volume rendering: approximately equal GPU sampling time'+(' — crops' if crop else ''),fontsize=15)
        fig.supxlabel('Images: seed 7. RMSE: mean of 3 independent seeds, linear RGB. Display: Reinhard + sRGB; no denoising.',fontsize=9)
        name='comparison-crops' if crop else 'comparison'
        fig.savefig(folder/(name+'.png'),dpi=160)
        fig.savefig(folder/(name+'.pdf'))
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,scene in zip(axes,SCENES):
        methods=result['scenes'][scene]['methods']; modes=list(methods)
        values=[methods[m]['efficiency_vs_rt'] for m in modes]
        ax.bar(['DT','RT','RRT','Old RRT'][:len(modes)],values,color=['#8696a7','#4776ac','#15937c','#bd8c55'][:len(modes)])
        ax.axhline(1,color='#444444',lw=.8,ls='--'); ax.set_ylim(0,max(values)*1.2)
        for i,value in enumerate(values): ax.text(i,value+.025*max(values),f'{value:.2f}×',ha='center')
        ax.set_title(scene.replace('-',' ').title()); ax.set_ylabel('Efficiency relative to RT')
    fig.suptitle('Efficiency = 1 / (measured pixel variance × GPU sampling time)',fontsize=12)
    fig.supxlabel('Variance estimated across 3 seeds. Old RRT includes the previous hierarchy. Higher is better.',fontsize=9)
    fig.savefig(folder/'efficiency.png',dpi=160); fig.savefig(folder/'efficiency.pdf'); plt.close(fig)
    print(json.dumps({s:{m:{k:v[k] for k in ('spp','mean_rmse','gpu_sampling_median_s','efficiency_vs_rt')}
                           for m,v in r['methods'].items()} for s,r in result['scenes'].items()},indent=2))

if __name__=='__main__': main()
