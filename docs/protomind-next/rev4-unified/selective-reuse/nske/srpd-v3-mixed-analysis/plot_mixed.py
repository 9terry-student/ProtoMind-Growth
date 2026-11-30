"""Render the exploratory SRPD contrasts from the published sensitivity JSON."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    groups = json.loads((args.directory / 'SRPD_V3_MIXED_RUNTIME_SENSITIVITY.json').read_bytes())['groups']
    cohorts = ['W1_KAGGLE', 'W2_KAGGLE', 'W2_COLAB1', 'W2_COLAB2']
    cohort_labels = [f"{name.replace('_', ' / ', 1).replace('COLAB', 'Colab ').replace('KAGGLE', 'Kaggle')}  (n={groups[name]['n_environments']})" for name in cohorts]
    colors = ['#246980', '#246980', '#92530c', '#92530c']
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4), sharey=True, layout='constrained')
    for ax, (key,title) in zip(axes, [('A_frozen','A frozen'), ('Sham','Sham'), ('Fixed','Fixed')]):
        for i,(cohort,color) in enumerate(zip(cohorts,colors)):
            value = groups[cohort]['paired_B_minus'][key]
            m = value['mean']
            lo, hi = value['ci95']
            ax.errorbar(m, i, xerr=[[m-lo],[hi-m]], color=color, fmt='o', markersize=5, capsize=3)
        ax.axvline(0, color='#232830', lw=1, linestyle='--')
        ax.grid(axis='x', alpha=.2)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x*1000:.1f}'))
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(cohorts)), cohort_labels)
    axes[0].invert_yaxis()
    fig.suptitle('TEST risk differences by family and runtime', x=.05, ha='left', fontweight='bold')
    fig.supxlabel('B minus control (×10⁻³), environment-level means and unadjusted 95% t intervals')
    fig.savefig(args.directory/'SRPD_V3_MIXED_RUNTIME_CONTRASTS.png', dpi=180, facecolor='white')


if __name__ == '__main__':
    main()
