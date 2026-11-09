"""Pre-flight before the single Test run (Validation only — X_test is never built here).
For the final step of each family (results/steps.json), seed 42: (1) Validation Macro-F1 matches the UBAI ladder/Optuna
log, (2) the supplied predict_candidate() reproduces val_prob, so the DO-NOT-MODIFY Test cell can score the model.
usage: python scripts/preflight.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import v2

steps = json.load(open('results/steps.json'))
for fam, st in steps.items():
    for i in [0, len(st) - 1]:
        t0 = time.time()
        cand, s = v2.run_config(fam, st[i]['cfg'], 42, v2.GRID_FINE if st[i]['grid'] == 'fine' else v2.GRID_PROVIDED)
        p = v2.predict_candidate(cand, v2.X_val)
        print(f"{fam:8s} step {i} {st[i]['step']:<28s} val F1 seed42 tuned {s['f1_tuned']:.4f} @{s['threshold']:.3f} | @0.5 {s['f1_at_0.5']:.4f}"
              f" | predict_candidate == val_prob: {np.array_equal(p, cand['val_prob'])} (max |diff| {np.abs(p - cand['val_prob']).max():.2e})"
              f" | best_epoch {cand.get('best_epoch')} | {time.time() - t0:.1f}s")
print('X_test defined in v2:', hasattr(v2, 'X_test'))
