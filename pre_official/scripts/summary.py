"""Print markdown tables from results/*.jsonl (CV only; test numbers live in results/test_*.json)."""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / 'results'


def rows(fn):
    p = R / fn
    return [json.loads(l) for l in open(p)] if p.exists() else []


def table(recs, cols, title):
    print(f'\n### {title}\n')
    print('| ' + ' | '.join(c for c, _ in cols) + ' |')
    print('|' + '---|' * len(cols))
    for r in recs:
        print('| ' + ' | '.join(f(r) for _, f in cols) + ' |')


f4 = lambda k: (lambda r: f"{r[k]:.4f}" if k in r else '')
if __name__ == '__main__':
    for fn in sys.argv[1:]:
        recs = rows(fn)
        if not recs:
            continue
        if 're_f1' in recs[0]:
            table(sorted(recs, key=lambda r: -r['re_f1']), [('study', lambda r: r['study']), ('trial', lambda r: str(r['trial'])),
                  ('search F1', f4('search_f1')), ('re F1', f4('re_f1')), ('re F1x', f4('re_f1x')), ('AUC', f4('re_auc')), ('AP', f4('re_ap'))], fn)
        else:
            table(recs, [('run', lambda r: r['name']), ('macro F1 (OOF thr)', lambda r: f"{r['f1']:.4f} ± {r['f1_sd']:.3f}"),
                         ('F1 (x-thr)', f4('f1x')), ('F1 @0.5', f4('f1_05')), ('fail F1', f4('f1_pos')), ('AUC', f4('auc')), ('AP', f4('ap'))], fn)
