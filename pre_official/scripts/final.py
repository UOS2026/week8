"""usage: python scripts/final.py <nested|val|test> <kind> <config.json> <tag> [n_seeds] [n_jobs]
test mode needs RUN_TEST=1 and refuses to overwrite an existing results/test_<tag>.json (test once)."""
import sys, os, json
import numpy as np
sys.path.insert(0, 'scripts')
import evaluate
import protocol

mode, kind, cfg, tag = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
ns = int(sys.argv[5]) if len(sys.argv) > 5 else 1
evaluate._par = evaluate.Parallel(n_jobs=int(sys.argv[6]) if len(sys.argv) > 6 else 50, backend='loky')

if __name__ == '__main__':
    if mode == 'nested':
        r = protocol.nested(kind, cfg, n_seeds=ns, outer_repeats=int(os.environ.get('OUTER', 2)))
    elif mode == 'val':
        r = protocol.val_eval(kind, cfg, n_seeds=ns, mode=os.environ.get('SCORE_MODE', 'refit'))
    elif mode == 'test':
        out = f'results/test_{tag}.json'
        assert os.environ.get('RUN_TEST') == '1', 'set RUN_TEST=1'
        assert not os.path.exists(out), f'{out} exists - test already run once'
        r, s = protocol.test_eval(kind, cfg, n_seeds=ns, mode=os.environ.get('SCORE_MODE', 'refit'))
        np.save(f'results/test_scores_{tag}.npy', s)
    else:
        raise ValueError(mode)
    rec = dict(mode=mode, kind=kind, tag=tag, n_seeds=ns, params=cfg, **r)
    with open(f'results/{mode}_{tag}.json' if mode == 'test' else 'results/final_log.jsonl', 'w' if mode == 'test' else 'a') as f:
        f.write(json.dumps(rec) + '\n')
    if mode == 'nested':
        print(tag, ' | '.join(f"{m}: {v['f1']:.4f}±{v['f1_sd']:.3f} (fail {v['f1_fail']:.3f}, auc {v['auc']:.3f})" for m, v in r.items()), flush=True)
    else:
        print(json.dumps({k: v for k, v in rec.items() if k != 'params'}))
