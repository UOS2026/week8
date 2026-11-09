import numpy as np, pandas as pd, sys
X = pd.read_csv('data/secom/secom.data', sep=' ', header=None)
y = pd.read_csv('data/secom/secom_labels.data', sep=' ', header=None)
print(X.shape, y.shape, y[0].value_counts().to_dict())
miss = X.isna().mean()
print('total missing frac', X.isna().values.mean())
print('rows with any missing', X.isna().any(axis=1).mean())
for t in [0, 0.05, 0.2, 0.5, 0.8]:
    print(f'cols miss>{t}:', (miss > t).sum())
nun = X.nunique()
print('constant cols (nunique<=1):', (nun <= 1).sum(), 'nunique==2:', (nun == 2).sum())
std = X.std()
print('std==0:', (std == 0).sum())
# missingness vs label
lab = (y[0] == 1).astype(int)
mrow = X.isna().sum(axis=1)
print('missing per row by class', mrow.groupby(lab).describe())
# time
t = pd.to_datetime(y[1], format='%d/%m/%Y %H:%M:%S')
print(t.min(), t.max())
print(lab.groupby(t.dt.to_period('M')).agg(['mean','count']))
