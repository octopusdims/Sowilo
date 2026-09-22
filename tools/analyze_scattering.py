#!/usr/bin/env python3
"""Recompute linear-RGB errors and plot the functional scattering experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_exr import read_exr
from benchmark_scattering import CASES, MODES, SEEDS
from benchmark_transmittance import sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--reader',type=Path,required=True)
    args=parser.parse_args(); root=args.folder.resolve()
    summary={}; images={}; records={}
    def load(label):
        path=root/label
        rec=json.loads((path/'record.json').read_text())
        assert sha(path/'image.exr')==rec['image_sha256']
        records[label]=rec
        return read_exr(path/'image.exr',args.reader.resolve())
    for case in CASES:
        a=load(f'ref-{case}-collision'); b=load(f'ref-{case}-collision-check'); reference=(a+b)*.5
        functional=load(f'ref-{case}-functional')
        diff=reference-functional; mean_delta=float(diff.mean()); se=float(np.std(diff.mean(axis=2),ddof=1)/np.sqrt(diff.shape[0]*diff.shape[1]))
        reference_noise=float(np.mean((a-b)**2)/4)
        values=[]
        for path in sorted(root.glob(f'measure-{case}-*')):
            rec=json.loads((path/'record.json').read_text()); pixels=load(path.name)
            mse=float(np.mean((pixels-reference)**2))
            budget=int(path.name.split('-')[-3])
            values.append({'label':path.name,'mode':rec['mode'],'seed':rec['seed'],'budget':budget,'spp':rec['spp'],
                'mse':mse,'rmse':mse**.5,'queries_per_pixel':rec['queries_per_pixel'],
                'gpu_ms':rec['gpu_ms'],'query_effective_variance':mse*rec['queries_per_pixel'],
                'time_effective_variance':mse*rec['gpu_ms']})
            if rec['seed']==SEEDS[0]: images[(case,budget,rec['mode'])]=pixels
        budgets=sorted(set(v['budget'] for v in values)); aggregates=[]
        for budget in budgets:
            row={'budget':budget,'modes':{}}
            for mode in MODES:
                group=[v for v in values if v['budget']==budget and v['mode']==mode]
                row['modes'][mode]={k:float(np.mean([v[k] for v in group])) for k in
                    ('spp','mse','rmse','queries_per_pixel','gpu_ms','query_effective_variance','time_effective_variance')}
                row['modes'][mode]['rmse_range']=[min(v['rmse'] for v in group),max(v['rmse'] for v in group)]
            rrt=row['modes']['rrt']
            row['rrt_query_gain']={mode:row['modes'][mode]['query_effective_variance']/rrt['query_effective_variance'] for mode in ('dt','rt')}
            row['rrt_time_gain']={mode:row['modes'][mode]['time_effective_variance']/rrt['time_effective_variance'] for mode in ('dt','rt')}
            aggregates.append(row)
        summary[case]={'reference_mean_delta_collision_minus_functional':mean_delta,'reference_mean_delta_se':se,
            'reference_noise_mse_estimate':reference_noise,'reference_mean_rgb':reference.mean(axis=(0,1)).tolist(),
            'runs':values,'aggregates':aggregates}
        baseline=[]
        for path in sorted(root.glob(f'baseline-{case}-*')):
            pixels=load(path.name);rec=records[path.name];mse=float(np.mean((pixels-reference)**2))
            if rec['seed']==SEEDS[0]: images[(case,'baseline')]=pixels
            baseline.append({'label':path.name,'spp':rec['spp'],'mse':mse,'queries_per_pixel':rec['queries_per_pixel'],
                'gpu_ms':rec['gpu_ms'],'query_effective_variance':mse*rec['queries_per_pixel'],
                'time_effective_variance':mse*rec['gpu_ms']})
        if baseline:
            summary[case]['collision_baseline_runs']=baseline
            summary[case]['collision_baseline_mean']={key:float(np.mean([v[key] for v in baseline])) for key in baseline[0] if key!='label'}
        images[(case,'reference')]=reference; images[(case,'reference-difference')]=a-b
    (root/'summary.json').write_text(json.dumps({'analysis_sha256':sha(Path(__file__)),'cases':summary},indent=2))
    plt.rcParams.update({'font.size':9,'figure.facecolor':'white'})
    fig,axes=plt.subplots(len(CASES),4,figsize=(14,2.6*len(CASES)),layout='constrained')
    errfig,erraxes=plt.subplots(len(CASES),4,figsize=(14,2.6*len(CASES)),layout='constrained')
    curve,curveaxes=plt.subplots(1,len(CASES),figsize=(3.6*len(CASES),3.4),layout='constrained')
    for row,(case,data) in enumerate(summary.items()):
        last=data['aggregates'][-1]; budget=last['budget']; ref=images[(case,'reference')]
        # One shared exposure per scene, no separate estimator normalization.
        exposure=1/max(float(np.quantile(ref,.995)),1e-12)
        display=lambda x:np.clip(x*exposure,0,1)**(1/2.2)
        axes[row,0].imshow(display(ref)); axes[row,0].set_title(case+' / reference mean')
        errors=[np.sqrt(np.mean(images[(case,'reference-difference')]**2,axis=2))*.5]
        for column,mode in enumerate(MODES,1):
            pixels=images[(case,budget,mode)]; metrics=last['modes'][mode]
            axes[row,column].imshow(display(pixels))
            axes[row,column].set_title(f'{mode.upper()} / {metrics["spp"]:.0f} spp\nRMSE {metrics["rmse"]:.4g} / {metrics["queries_per_pixel"]:.0f} queries/px')
            errors.append(np.sqrt(np.mean((pixels-ref)**2,axis=2)))
        maximum=max(float(np.quantile(e,.99)) for e in errors)
        for column,error in enumerate(errors):
            erraxes[row,column].imshow(error,cmap='magma',vmin=0,vmax=maximum)
            erraxes[row,column].set_title(('Reference disagreement / 2' if column==0 else MODES[column-1].upper())+f' / scale 0–{maximum:.3g}')
            axes[row,column].set_axis_off(); erraxes[row,column].set_axis_off()
        ax=curveaxes[row]
        for mode in MODES:
            groups=[x['modes'][mode] for x in data['aggregates']]
            x=[g['queries_per_pixel'] for g in groups]; y=[g['rmse'] for g in groups]
            error=np.array([[v-g['rmse_range'][0],g['rmse_range'][1]-v] for v,g in zip(y,groups)]).T
            ax.errorbar(x,y,yerr=error,marker='o',capsize=3,label=mode.upper())
        ax.axhline(data['reference_noise_mse_estimate']**.5,color='gray',linestyle=':',label='Reference noise estimate')
        ax.set(xscale='log',yscale='log',title=case,xlabel='Measured coefficient queries / pixel',ylabel='Linear RGB RMSE')
        ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.suptitle('Multiple scattering / common functional distance proposals / approximately equal query cost\nImages: seed 7. Metrics: mean of seeds 7, 19, 43. Shared scene exposure; unclamped linear EXR measurements.',fontsize=13)
    errfig.suptitle('Linear RGB error maps / shared scale within each scene',fontsize=13)
    for name,figure in [('comparison',fig),('errors',errfig),('convergence',curve)]:
        figure.savefig(root/(name+'.png'),dpi=160); figure.savefig(root/(name+'.pdf')); plt.close(figure)
    if all('collision_baseline_mean' in data for data in summary.values()):
        fig,axes=plt.subplots(len(CASES),3,figsize=(11,2.6*len(CASES)),layout='constrained')
        for row,(case,data) in enumerate(summary.items()):
            last=data['aggregates'][-1]; budget=last['budget']; ref=images[(case,'reference')]
            exposure=1/float(np.quantile(ref,.995))
            panels=[(ref,case+' / reference mean'),
                (images[(case,budget,'rrt')],f'Functional + RRT / {last["modes"]["rrt"]["spp"]:.0f} spp'),
                (images[(case,'baseline')],f'Collision + RRT shadows / {data["collision_baseline_mean"]["spp"]:.0f} spp')]
            for col,(pixels,title) in enumerate(panels):
                axes[row,col].imshow(np.clip(pixels*exposure,0,1)**(1/2.2))
                if col:
                    metrics=last['modes']['rrt'] if col==1 else data['collision_baseline_mean']
                    title+=f'\nMSE {metrics["mse"]:.4g} / {metrics["queries_per_pixel"]:.0f} queries/px'
                axes[row,col].set_title(title); axes[row,col].set_axis_off()
        fig.suptitle('Practical sampler comparison / approximately equal query cost\nImages: seed 7. Metrics: mean of seeds 7, 19, 43. Different distance proposals.',fontsize=12)
        fig.savefig(root/'samplers.png',dpi=160);fig.savefig(root/'samplers.pdf');plt.close(fig)
    for case,data in summary.items():
        print(case,json.dumps(data['aggregates'][-1]),'ref delta/se',data['reference_mean_delta_collision_minus_functional'],data['reference_mean_delta_se'])

if __name__=='__main__': main()
