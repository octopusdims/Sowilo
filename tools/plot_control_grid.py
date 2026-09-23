#!/usr/bin/env python3
"""Plot actual control/residual images and query-efficiency curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from compare_exr import read_exr
from benchmark_transmittance import sha

KINDS=('constant','trilinear-continuous','trilinear-discontinuous')
LABELS=('Constant (paper heuristic)','Trilinear, continuous','Trilinear, discontinuous')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--resolution',type=int,default=16)
    parser.add_argument('--reader',type=Path,required=True)
    args=parser.parse_args();root=args.directory.resolve()
    data=json.loads((root/'experiment.json').read_text());runs=data['runs']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    summary={}
    for run in runs:
        for path,digest in run['image_sha256'].items():
            assert sha(root/path)==digest,'Measured image changed: '+path
        for color in ('gray','rgb'):
            rows=[r for r in run['results']['results'] if r['color']==color]
            values=np.array([r['mse']*r['queries_per_pixel'] for r in rows])
            summary[f'{color}/{run["kind"]}/{run["resolution"]}']={
                'mean_mse_queries':float(values.mean()),'standard_error':float(values.std(ddof=1)/np.sqrt(len(values))),
                'mean_mse':float(np.mean([r['mse'] for r in rows])),
                'mean_dispatch_ms':float(np.mean([r['dispatch_ms'] for r in rows])),
                'preparation_ms':run['results'][color]['preparation_ms'],
                'control_bytes':run['results'][color]['control_bytes']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    resolutions=sorted({r['resolution'] for r in runs})
    for ax,color in zip(axes,('gray','rgb')):
        ax.axhline(1,color='#777777',lw=1,ls='--',label='Constant control')
        for kind,label in zip(KINDS[1:],LABELS[1:]):
            ratios=[];errors=[]
            for res in resolutions:
                a=summary[f'{color}/{kind}/{res}'];b=summary[f'{color}/constant/{res}']
                ratio=a['mean_mse_queries']/b['mean_mse_queries'];ratios.append(ratio)
                # Descriptive propagated SE, not a heavy-tail confidence bound.
                errors.append(ratio*np.hypot(a['standard_error']/a['mean_mse_queries'],b['standard_error']/b['mean_mse_queries']))
            ax.errorbar(resolutions,ratios,yerr=errors,marker='o',capsize=3,label=label)
        ax.set(xscale='log',yscale='log',xlabel='Super-grid cells per axis',ylabel='Relative MSE x coefficient queries',title=color.upper())
        ax.set_xticks(resolutions,[str(x) for x in resolutions]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticks([.25,.5,1,2],['0.25','0.5','1','2']);ax.set_ylim(.25,2.4)
    fig.suptitle('Trilinear controls vs constant control | 8 seeds, exact ray reference',fontsize=12)
    fig.savefig(root/'control-efficiency.png',dpi=180);fig.savefig(root/'control-efficiency.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,7.3),layout='constrained')
    for col,(kind,label) in enumerate(zip(KINDS,LABELS)):
        folder=root/f'{kind}-{args.resolution}'/'gray'
        run=next(r for r in runs if r['kind']==kind and r['resolution']==args.resolution)
        row=next(r for r in run['results']['results'] if r['color']=='gray' and r['seed']==101)
        control=read_exr(folder/'control.exr',args.reader.resolve())[:,:,0]
        total=read_exr(root/f'{kind}-{args.resolution}'/row['image'],args.reader.resolve())[:,:,0]
        axes[0,col].imshow(control,cmap='gray',vmin=0,vmax=1)
        residual=total/control
        im=axes[1,col].imshow(residual,cmap='coolwarm',vmin=0,vmax=2)
        axes[0,col].set_title(label)
        axes[1,col].set_title(f'Total-T MSE {row["mse"]:.3g} | queries/px {row["queries_per_pixel"]:.1f}',fontsize=9)
        for ax in axes[:,col]:ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_ylabel('Control transmittance');axes[1,0].set_ylabel('Estimated residual transmittance')
    fig.colorbar(im,ax=axes[1,:],location='bottom',shrink=.6,label='Residual display range (raw estimates retained)')
    fig.suptitle(f'Figure-13-style decomposition | resolution {args.resolution}, seed 101',fontsize=13)
    fig.savefig(root/'control-decomposition.png',dpi=180);fig.savefig(root/'control-decomposition.pdf');plt.close(fig)

if __name__=='__main__':main()
