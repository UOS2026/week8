"""usage: python scripts/getcfg.py <study> <trial> <out.json> [override_json]  (reads results/reeval.jsonl)"""
import sys, json
for l in open('results/reeval.jsonl'):
    r = json.loads(l)
    if r['study'] == sys.argv[1] and r['trial'] == int(sys.argv[2]):
        p = r['params']
        if len(sys.argv) > 4:
            for k, v in json.loads(sys.argv[4]).items():
                if v is None: p.pop(k, None)
                else: p[k] = v
        json.dump(p, open(sys.argv[3], 'w'), indent=1); print(sys.argv[3], json.dumps(p)); break
else:
    sys.exit('not found')
