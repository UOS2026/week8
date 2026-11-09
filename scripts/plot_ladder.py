"""Progress chart: Validation Macro-F1 (mean of 5 training seeds) after each step, from SECOM_ladder_all_variants.csv.
usage: python scripts/plot_ladder.py <variants.csv> <out.png>"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLOR = {'XGBoost': '#2a78d6', 'MLP': '#eb6834'}
INK, INK2, MUTED, SURF, GRID = '#0b0b0b', '#52514e', '#898781', '#fcfcfb', '#e4e3df'

v = pd.read_csv(sys.argv[1])
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True, facecolor=SURF)
for ax, fam in zip(axes, ['XGBoost', 'MLP']):
    d = v[v.Family == fam]
    stages = d.groupby('Stage no', sort=True)['Stage'].first()
    x = stages.index.to_numpy()
    best, sd, cur = [], [], None
    for s in x:
        k = d[(d['Stage no'] == s) & d.Kept]
        if len(k):
            cur = k.iloc[0]
        best.append(cur['Val Macro-F1 (seed mean)']); sd.append(cur['sd'])
    best, sd = np.array(best), np.array(sd)
    ax.set_facecolor(SURF)
    ax.scatter(d['Stage no'], d['Val Macro-F1 (seed mean)'], s=12, color=MUTED, alpha=0.35, linewidths=0, zorder=1)
    ax.fill_between(x, best - sd, best + sd, step='post', color=COLOR[fam], alpha=0.12, linewidth=0, zorder=2)
    ax.step(x, best, where='post', color=COLOR[fam], linewidth=2, zorder=3)
    kept_x = d[d.Kept]['Stage no'].to_numpy()
    ax.scatter(kept_x, best[np.searchsorted(x, kept_x)], s=44, color=COLOR[fam], edgecolors=SURF, linewidths=2, zorder=4)
    for i in [0, len(x) - 1]:
        ax.annotate(f'{best[i]:.3f}', (x[i], best[i]), textcoords='offset points', xytext=(0, 10),
                    ha='center', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i}. {n}' for i, n in zip(x, stages)], rotation=55, ha='right', fontsize=8.5, color=INK2)
    ax.set_title(f'{fam}: Validation Macro-F1, step by step', loc='left', fontsize=12.5, color=INK)
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel('Validation Macro-F1 (mean of seeds 42-46)', color=INK2)
fig.text(0.01, 0.008, 'Colored line = best setting so far (filled dot = step kept; band = ±1 sd over seeds). Gray dots = every variant tried. '
         'Step 0 = supplied baseline at threshold 0.5; from step 1 the threshold is chosen on Validation.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(sys.argv[2], dpi=150, facecolor=SURF)
print('saved', sys.argv[2])
