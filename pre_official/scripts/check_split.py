import sys; sys.path.insert(0, 'scripts')
from common import *
X, y = load(); tr, va, te = split(X, y)
for n, i in [('train', tr), ('val', va), ('test', te)]:
    print(n, len(i), y[i].sum(), round(y[i].mean(), 4))
