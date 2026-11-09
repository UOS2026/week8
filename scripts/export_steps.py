"""Combine ladder + Optuna step into (a) results/steps.json for the notebook (kept steps with their settings)
and (b) results/SECOM_ladder_all_variants.csv (every variant tried at every step).
Order of steps: 0 supplied @0.5 -> 1 Validation threshold -> manual stages -> Optuna search (if it beats the manual best)
-> finer threshold grid (if it helps). All scores = mean Validation Macro-F1 over seeds 42-46.
usage: python scripts/export_steps.py [n_jobs]"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from joblib import Parallel, delayed
from ladder import _one, SEEDS

n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
steps, variants = {}, []
for fam, study in [('XGBoost', 'opt_xgb'), ('MLP', 'opt_mlp')]:
    rows = [json.loads(l) for l in open(f'results/ladder_{fam}.jsonl')]
    rows = [r for r in rows if r['grid'] == 'provided']           # the fine-grid row is recomputed below
    kept, step_of_stage = [], {}
    for si in sorted({r['stage_i'] for r in rows}):
        rs = [r for r in rows if r['stage_i'] == si]
        acc = [r for r in rs if r['accepted']]
        if acc:
            step_of_stage[si] = len(kept)
            kept.append({'step': rs[0]['stage'], 'cfg': acc[0]['cfg'], 'grid': 'provided', 'score': acc[0]['score'],
                         'mean': acc[0]['mean']})
        step = step_of_stage.get(si, len(kept) - 0.5)               # a stage with no gain sits between kept steps
        if si == 0:   # step 0 is scored at threshold 0.5: its sd must come from the per-seed F1@0.5, not the tuned F1
            f05 = [s['f1_at_0.5'] for s in Parallel(n_jobs=n_jobs)(delayed(_one)(fam, rs[0]['cfg'], s, 'provided') for s in SEEDS)]
            assert abs(np.mean(f05) - rs[0]['mean']) < 1e-9, (fam, np.mean(f05), rs[0]['mean'])
            rs = [{**rs[0], 'sd': float(np.std(f05))}]
        for r in rs:
            variants.append({'Family': fam, 'Stage': r['stage'], 'Stage no': si, 'Step': step, 'Variant': r['label'],
                             'Val Macro-F1 (seed mean)': r['mean'], 'sd': r['sd'], 'Val Macro-F1 (seed 42)': r['seed42'],
                             'Kept': bool(r['accepted']), 'Setting': json.dumps(r['cfg'], default=str)})
    best = kept[-1]
    # Optuna search started from the manual best
    st = optuna.load_study(study_name=study, storage=JournalStorage(JournalFileBackend(f'results/optuna_{study}.log')))
    done = [t for t in st.trials if t.value is not None]
    bt = max(done, key=lambda t: t.value)
    gain = bt.value > best['mean'] + 1e-12
    si = max(r['stage_i'] for r in rows) + 1
    step = len(kept) if gain else len(kept) - 0.5
    for t in done:
        variants.append({'Family': fam, 'Stage': f'Optuna search ({len(done)} trials)', 'Stage no': si, 'Step': step,
                         'Variant': f'trial {t.number}', 'Val Macro-F1 (seed mean)': t.value, 'sd': t.user_attrs['sd'],
                         'Val Macro-F1 (seed 42)': t.user_attrs['seed42'], 'Kept': bool(gain and t.number == bt.number),
                         'Setting': json.dumps(t.user_attrs['cfg'])})
    if gain:
        kept.append({'step': f'Optuna search ({len(done)} trials)', 'cfg': bt.user_attrs['cfg'], 'grid': 'provided',
                     'score': 'f1_tuned', 'mean': bt.value})
        best = kept[-1]
    print(fam, 'manual best', round(kept[-2 if gain else -1]['mean'], 4), '| optuna best', round(bt.value, 4),
          f'(trial {bt.number}, {len(done)} trials)', '-> KEEP' if gain else '-> no gain')
    # finer threshold grid on the current best
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(fam, best['cfg'], s, 'fine') for s in SEEDS)
    f = [r['f1_tuned'] for r in res]
    gain2 = float(np.mean(f)) > best['mean'] + 1e-12
    si += 1
    variants.append({'Family': fam, 'Stage': 'threshold grid 0.001', 'Stage no': si, 'Step': len(kept) if gain2 else len(kept) - 0.5,
                     'Variant': 'fine grid', 'Val Macro-F1 (seed mean)': float(np.mean(f)), 'sd': float(np.std(f)),
                     'Val Macro-F1 (seed 42)': f[0], 'Kept': gain2, 'Setting': json.dumps(best['cfg'], default=str)})
    if gain2:
        kept.append({**best, 'step': 'threshold grid 0.001', 'grid': 'fine', 'mean': float(np.mean(f))})
    print(fam, 'fine grid', round(float(np.mean(f)), 4), '-> KEEP' if gain2 else '-> no gain')
    steps[fam] = [{k: s[k] for k in ['step', 'cfg', 'grid', 'score']} for s in kept]
    for i, s in enumerate(kept):
        print(f'  {i:2d} {s["step"]:<40s} {s["mean"]:.4f}')

json.dump(steps, open('results/steps.json', 'w'), indent=1)
pd.DataFrame(variants).to_csv('results/SECOM_ladder_all_variants.csv', index=False)
print('wrote results/steps.json, results/SECOM_ladder_all_variants.csv')
