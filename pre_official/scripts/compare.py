"""Paired comparison of two nested-CV runs (same outer folds: 5-fold x OUTER repeats, outer_seed 7).
usage: python scripts/compare.py <tagA> <modeA> <tagB> <modeB>
Reports mean diff, naive paired t, Nadeau-Bengio corrected resampled t (n_test/n_train = 1/4), Wilcoxon."""
import sys, json
import numpy as np
from scipy import stats

recs = {}
for l in open('results/final_log.jsonl'):
    r = json.loads(l)
    if r['mode'] == 'nested':
        recs[r['tag']] = r  # last one wins


def folds(tag, mode):
    return np.array(recs[tag][mode]['folds'])


if __name__ == '__main__':
    a, ma, b, mb = sys.argv[1:5]
    fa, fb = folds(a, ma), folds(b, mb)
    d = fa - fb
    J = len(d)
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(J))
    t_nb = d.mean() / np.sqrt((1 / J + 0.25) * d.var(ddof=1))
    p_naive = 2 * stats.t.sf(abs(t_naive), J - 1)
    p_nb = 2 * stats.t.sf(abs(t_nb), J - 1)
    p_w = stats.wilcoxon(fa, fb).pvalue
    print(f'{a}[{ma}] {fa.mean():.4f} vs {b}[{mb}] {fb.mean():.4f} | diff {d.mean():+.4f} (sd {d.std(ddof=1):.4f}, J={J}) | '
          f'paired t p={p_naive:.3f} | NB-corrected p={p_nb:.3f} | Wilcoxon p={p_w:.3f} | A wins {np.sum(d > 0)}/{J}')
