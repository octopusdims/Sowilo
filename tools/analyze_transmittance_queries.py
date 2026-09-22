#!/usr/bin/env python3
"""Validate exact-reference query experiments and create paper-style figures.

Needs NumPy and Matplotlib. All metrics are unclipped linear RGB. Display alone
clips to [0,1] and applies sRGB, identically across methods; no denoising.
"""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from compare_exr import read_exr
from benchmark_transmittance_queries import sha

SCENES = ('smoke-plume', 'teapot-cloud', 'bunny-cloud', 'teapot-dense')
METHODS = ('dt', 'rt', 'rrt-min', 'rrt-mean', 'rrt-paper')
LABELS = {'dt': 'DT', 'rt': 'RT', 'rrt-min': 'RRT minimum', 'rrt-mean': 'RRT average', 'rrt-paper': 'RRT paper'}
COLORS = ('#ab4459', '#c28622', '#64758f', '#855bae', '#168479')


def display(rgb):
    v = np.clip(rgb, 0, 1)
    return np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)


def query_ticks(ax, record):
    high = record['width'] * record['height'] * record['max_queries_per_pixel']
    ticks = [high / 16, high / 4, high]
    labels = [f'{q/1e6:.3g}M' if q >= 1e6 else f'{q/1e3:.3g}k' for q in ticks]
    ax.set_xticks(ticks, labels)
    ax.xaxis.set_minor_formatter(NullFormatter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--reader', type=Path, required=True)
    args = parser.parse_args()
    folder, reader = args.folder.resolve(), args.reader.resolve()
    provenance = json.loads((folder / 'provenance.json').read_text())
    for run in provenance['runs']:
        for relative, expected in run['output_sha256'].items():
            if sha(folder / relative) != expected:
                raise ValueError(f'Changed measurement output: {relative}')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    summary = {'metric': 'Mean per-seed linear RGB MSE multiplied by actual extinction queries; smaller is better.',
               'display': 'sRGB, clip [0,1] for display only; no denoising or exposure adjustment.',
               'analysis_sha256': sha(__file__), 'reader_sha256': sha(reader), 'scenes': {}}
    images, refs, records = {}, {}, {}
    for scene in SCENES:
        record = json.loads((folder / scene / 'results.json').read_text())
        records[scene] = record
        metrics = {}
        for color in ('gray', 'rgb'):
            ref = read_exr(folder / scene / color / 'reference.exr', reader)
            refs[scene, color] = ref
            groups = {}
            for method in METHODS:
                levels = {}
                for target in sorted({r['target_queries_per_pixel'] for r in record['results']}):
                    rows = [r for r in record['results'] if r['color'] == color and r['method'] == method
                            and r['target_queries_per_pixel'] == target]
                    if sorted(r['seed'] for r in rows) != [7, 19, 43]:
                        raise ValueError('Missing or duplicate measurement seeds.')
                    maxima, tail_fractions = [], []
                    for row in rows:
                        img = read_exr(folder / scene / row['image'], reader)
                        if not np.isfinite(img).all() or (img < 0).any():
                            raise ValueError('Invalid pixels.')
                        measured = float(np.mean((img - ref) ** 2))
                        if not np.isclose(measured, row['mse'], rtol=1e-4, atol=1e-12):
                            raise ValueError(f'EXR/metadata MSE mismatch: {scene}/{row["image"]}')
                        maxima.append(float(img.max()))
                        errors = np.mean((img-ref)**2, axis=2).ravel()
                        tail_fractions.append(float(np.sort(errors)[-max(1, len(errors)//100):].sum()/errors.sum())
                                              if errors.sum() else 0.)
                        if row['seed'] == 7:
                            images[scene, color, method, target] = img
                    cost = [r['mse'] * r['queries'] for r in rows]
                    levels[str(target)] = {'spp': rows[0]['spp'], 'query_mean': statistics.mean(r['queries'] for r in rows),
                        'queries_per_pixel_mean': statistics.mean(r['queries_per_pixel'] for r in rows),
                        'rmse': [r['rmse'] for r in rows], 'rmse_rms': float(np.sqrt(statistics.mean(r['mse'] for r in rows))),
                        'cost_mean': statistics.mean(cost), 'cost_seed_stddev': statistics.stdev(cost),
                        'cost': cost, 'dispatch_median_ms': statistics.median(r['dispatch_ms'] for r in rows),
                        'mean_error': [r['mean_error'] for r in rows], 'maximum_pixel_value': maxima,
                        'mse_fraction_in_worst_one_percent_pixels': tail_fractions}
                groups[method] = levels
            high = str(max(r['target_queries_per_pixel'] for r in record['results']))
            efficiency = {m: groups[m][high]['cost_mean'] / groups['rrt-paper'][high]['cost_mean'] for m in METHODS}
            metrics[color] = {'levels': groups, 'rrt_paper_efficiency_vs': efficiency,
                              'reference_max_abs_check': record[color]['cpu_gpu_reference_max_abs']}
        summary['scenes'][scene] = metrics
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    for color in ('gray', 'rgb'):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout='constrained')
        for r, scene in enumerate(SCENES[:3]):
            target = records[scene]['max_queries_per_pixel'] / 4
            axes[r, 0].imshow(display(refs[scene, color])); axes[r, 0].set_title(f'{scene}\nExact reference')
            for c, method in enumerate(('dt', 'rt', 'rrt-paper'), 1):
                metric = summary['scenes'][scene][color]['levels'][method][str(target)]
                axes[r, c].imshow(display(images[scene, color, method, target]))
                axes[r, c].set_title(f'{LABELS[method]} | {metric["spp"]} spp\nRMSE {metric["rmse_rms"]:.4f} | {metric["queries_per_pixel_mean"]:.1f} queries/px')
            for ax in axes[r]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'Pure absorption / {color.upper()} extinction / approximately equal extinction-query budgets\n'
                     'Fixed orthographic rays; seed 7 images; three-seed RMSE; roulette disabled', fontsize=14)
        fig.savefig(folder / f'comparison-{color}.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for r, color in enumerate(('gray', 'rgb')):
        for c, scene in enumerate(SCENES[:3]):
            ax = axes[r, c]
            for method, palette in zip(METHODS, COLORS):
                levels = summary['scenes'][scene][color]['levels'][method].values()
                levels = list(levels)
                ax.errorbar([v['query_mean'] for v in levels], [v['rmse_rms'] for v in levels],
                            yerr=[[v['rmse_rms']-min(v['rmse']) for v in levels],
                                  [max(v['rmse'])-v['rmse_rms'] for v in levels]],
                            marker='o', color=palette, label=LABELS[method], capsize=3,
                            linestyle='--' if method=='rrt-mean' else '-')
                ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_title(f'{scene} / {color.upper()}'); ax.grid(True, which='both', alpha=.18)
            query_ticks(ax, records[scene])
            ax.set_xlabel('Actual extinction queries / image'); ax.set_ylabel('Linear RGB RMSE')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Error versus extinction evaluations (bars: three-seed range; exact CPU reference)', fontsize=14)
    fig.savefig(folder / 'convergence.png', dpi=160); plt.close(fig)
    scene, color = 'teapot-dense', 'rgb'
    target = records[scene]['max_queries_per_pixel'] / 4
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), layout='constrained')
    axes[0, 0].imshow(display(refs[scene, color])); axes[0, 0].set_title('Dense teapot / exact')
    axes[1, 0].axis('off')
    axes[1, 0].text(.05, .8, 'Control ablation\nPeak green optical depth = 64\nRGB extinction ratio 1:4:8\n\nSame tracker and hierarchy\nNo roulette\nError display scale: 0 to 0.10', va='top')
    for c, method in enumerate(('rrt-min', 'rrt-mean', 'rrt-paper'), 1):
        img = images[scene, color, method, target]
        metric = summary['scenes'][scene][color]['levels'][method][str(target)]
        axes[0, c].imshow(display(img)); axes[0, c].set_title(f'{LABELS[method]}\nRMSE {metric["rmse_rms"]:.4f} | {metric["queries_per_pixel_mean"]:.1f} queries/px')
        heat = axes[1, c].imshow(np.mean(np.abs(img-refs[scene, color]), axis=2), vmin=0, vmax=.1, cmap='magma')
        axes[1, c].set_title('Absolute RGB error\nseed 7', fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(heat, ax=axes[1, 1:], shrink=.7)
    fig.savefig(folder / 'control-ablation.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for ax, color in zip(axes, ('gray', 'rgb')):
        for method, palette in zip(METHODS, COLORS):
            levels = list(summary['scenes']['teapot-dense'][color]['levels'][method].values())
            ax.errorbar([v['query_mean'] for v in levels], [v['rmse_rms'] for v in levels],
                        yerr=[[v['rmse_rms']-min(v['rmse']) for v in levels],
                              [max(v['rmse'])-v['rmse_rms'] for v in levels]],
                        marker='o', color=palette, label=LABELS[method], capsize=3)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=.18)
        query_ticks(ax, records['teapot-dense'])
        ax.set_title(f'Dense teapot / {color.upper()} / peak optical depth 64')
        ax.set_xlabel('Actual extinction queries / image'); ax.set_ylabel('Linear RGB RMSE')
    axes[0].legend(fontsize=8)
    fig.suptitle('High-opacity stress test (bars: three-seed range, not confidence intervals)', fontsize=13)
    fig.savefig(folder / 'convergence-dense.png', dpi=160); plt.close(fig)
    for scene, data in summary['scenes'].items():
        for color, values in data.items():
            print(scene, color, 'RRT query efficiency vs DT/RT/min/mean:',
                  ' '.join(f'{values["rrt_paper_efficiency_vs"][m]:.2f}x' for m in METHODS[:-1]))


if __name__ == '__main__':
    main()
