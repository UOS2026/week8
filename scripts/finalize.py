"""Put the Results Report (scripts/report.md) into the executed notebook. Only the Results Report markdown cell
(id 66403752) changes; every other cell, code output included, is copied exactly as executed.
usage: python scripts/finalize.py <executed.ipynb> <out.ipynb>"""
import sys, json, copy
from pathlib import Path

inp, out = sys.argv[1:3]
root = Path(__file__).resolve().parents[1]
nb = json.load(open(inp, encoding='utf-8'))
before = copy.deepcopy(nb)
report = (root / 'scripts/report.md').read_text(encoding='utf-8').rstrip('\n')
idx = [i for i, c in enumerate(nb['cells']) if c['id'] == '66403752']
assert len(idx) == 1 and nb['cells'][idx[0]]['cell_type'] == 'markdown'
nb['cells'][idx[0]]['source'] = report.splitlines(keepends=True)
for i, (a, b) in enumerate(zip(nb['cells'], before['cells'])):
    assert i == idx[0] or a == b, f'cell {i} changed'
assert len(nb['cells']) == len(before['cells'])
# executed with the UBAI kernel 'w8'; restore the template's standard kernelspec so the file opens anywhere (e.g. Colab)
nb['metadata']['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
Path(out).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open(out, 'a', encoding='utf-8').write('\n')
print('wrote', out, '| report cell', idx[0], '|', len(report), 'chars')
