#!/usr/bin/env python3
"""Inspect all seeds, linear errors, references and complete-path renders."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_exr import read_exr
from benchmark_transmittance import sha

def display(rgb):
    # Common Reinhard + sRGB display transform; metrics use untouched linear EXRs.
    mapped=rgb/(1+rgb)
    return np.where(mapped<=.0031308,12.92*mapped,1.055*mapped**(1/2.4)-.055)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--refinement',type=Path,help='Additional variants measured against these same references')
    parser.add_argument('--reader',type=Path,required=True)
    args=parser.parse_args();root=args.directory.resolve();reader=args.reader.resolve()
    summary=json.loads((root/'summary.json').read_text());cases=list(summary)
    records=json.loads((root/'records.json').read_text())
    variants=json.loads((root/'variants.json').read_text())
    if args.refinement:
        extra=args.refinement.resolve()
        extra_summary=json.loads((extra/'summary.json').read_text())
        records+=json.loads((extra/'records.json').read_text())
        variants+=json.loads((extra/'variants.json').read_text())
        for case in cases:
            assert json.loads((root/f'{case}-reference.json').read_text())['records']==json.loads((extra/f'{case}-reference.json').read_text())['records'],'Refinement references differ'
            summary[case].update(extra_summary[case])
    for record in records:
        folder=Path(record['command'][record['command'].index('--path')+1])
        assert sha(folder/'image.exr')==record['image_sha256'],'Measured image changed'
    names=[v['name'] for v in variants]
    titles={'constant-rate4':'Constant / rate 4','continuous':'Trilinear continuous',
        'discontinuous':'Trilinear discontinuous','continuous-rt':'RT / common guide',
        'continuous-dt':'DT / common guide','collision':'Collision baseline',
        'continuous-auto-rate4':'Continuous / auto / rate 4',
        'discontinuous-auto-rate4':'Discontinuous / auto / rate 4'}
    tick_titles={'constant-rate4':'Constant\nauto / rate 4','continuous':'Continuous\n16 / rate 1',
        'discontinuous':'Discontinuous\n16 / rate 1','continuous-rt':'RT\ncommon guide',
        'continuous-dt':'DT\ncommon guide','collision':'Collision\nbaseline',
        'continuous-auto-rate4':'Continuous\nauto / rate 4','discontinuous-auto-rate4':'Discontinuous\nauto / rate 4'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    reference={case:sum(read_exr(root/f'ref-{case}-{suffix}'/'image.exr',reader)
        for suffix in ('collision','collision-check'))*.5 for case in cases}
    controls=['constant-rate4','continuous-auto-rate4','discontinuous-auto-rate4','collision'] if args.refinement else ['constant-rate4','continuous','discontinuous','collision']
    for filename,columns in [('scattering-controls',controls),
        ('scattering-samplers',['continuous-dt','continuous-rt','continuous','collision'])]:
        fig,axes=plt.subplots(len(cases),len(columns)+1,figsize=(14,len(cases)*2.25),layout='constrained',squeeze=False)
        for row,case in enumerate(cases):
            axes[row,0].imshow(display(reference[case]));axes[row,0].set_title(case+'\nIndependent reference')
            for col,name in enumerate(columns,1):
                record=next(r for r in records if r['case']==case and r['variant']==name and r['seed']==101)
                folder=Path(record['command'][record['command'].index('--path')+1])
                rgb=read_exr(folder/'image.exr',reader)
                axes[row,col].imshow(display(rgb))
                stats=summary[case][name]
                count=sum(r['case']==case and r['variant']==name and r['seed']!=982451653 for r in records)
                title='RRT / common guide' if filename=='scattering-samplers' and name=='continuous' else titles[name]
                axes[row,col].set_title(title+f'\n{count}-seed MSE {stats["mse"]:.3g}')
            for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle('Equal coefficient-query budget | seed 101 images, all seeds in metrics | common display transform',fontsize=12)
        fig.savefig(root/f'{filename}.png',dpi=180);fig.savefig(root/f'{filename}.pdf');plt.close(fig)
    fig,axes=plt.subplots(len(cases),2,figsize=(16,len(cases)*2.8),layout='constrained',squeeze=False)
    for row,case in enumerate(cases):
        for col,(metric,label) in enumerate([('query_error_product','MSE x coefficient queries / pixel'),('gpu_error_product','MSE x GPU milliseconds')]):
            ax=axes[row,col]
            for i,name in enumerate(names):
                points=[r[metric] for r in records if r['case']==case and r['variant']==name and r['seed']!=982451653]
                ax.scatter(i+np.linspace(-.13,.13,len(points)),points,s=18,alpha=.65)
                ax.plot([i-.22,i+.22],[np.mean(points)]*2,color='black',lw=1.6)
            ax.set(yscale='log',ylabel=label,title=case)
            ax.set_xticks(range(len(names)),[tick_titles[n] for n in names],fontsize=7);ax.grid(axis='y',alpha=.2)
    fig.suptitle('All independent seeds retained | horizontal marks are arithmetic means',fontsize=12)
    fig.savefig(root/'scattering-efficiency.png',dpi=180);fig.savefig(root/'scattering-efficiency.pdf');plt.close(fig)
    comparison={}
    for case in cases:
        ref=json.loads((root/f'{case}-reference.json').read_text())
        baseline=summary[case]['collision'];rrt=summary[case]['continuous']
        comparison[case]={'reference_noise_mse_estimate':ref['noise_mse_estimate'],
            'rrt_to_collision_query_error_product':rrt['query_error_product']/baseline['query_error_product'],
            'rrt_to_collision_gpu_error_product':rrt['gpu_error_product']/baseline['gpu_error_product'],
            'rt_to_rrt_query_error_product':summary[case]['continuous-rt']['query_error_product']/rrt['query_error_product'],
            'dt_to_rrt_query_error_product':summary[case]['continuous-dt']['query_error_product']/rrt['query_error_product']}
        if args.refinement:
            for name in ('continuous-auto-rate4','discontinuous-auto-rate4'):
                comparison[case][name]={
                    'to_collision_query_error_product':summary[case][name]['query_error_product']/baseline['query_error_product'],
                    'to_collision_gpu_error_product':summary[case][name]['gpu_error_product']/baseline['gpu_error_product']}
    (root/'comparison.json').write_text(json.dumps(comparison,indent=2))
    (root/'combined-summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()
