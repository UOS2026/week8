import json
base = json.load(open('results/base_mlp.json'))
R = []
for mt in [0.5, 1.0]:
    for im in ['mean', 'median', 'zero', 'knn5', 'iter', 'dae']:
        R.append([f'mlp_mt{mt}_impute_{im}', 'mlp', {'miss_thr': mt, 'impute': im, 'ind_thr': None}])
    R.append([f'mlp_mt{mt}_impute_median_ind0.05', 'mlp', {'miss_thr': mt, 'impute': 'median', 'ind_thr': 0.05}])
R.append(['mlp_indall_0.05', 'mlp', {'ind_thr': 0.05, 'ind_all': True}])
R.append(['mlp_indall_0.2', 'mlp', {'ind_thr': 0.2, 'ind_all': True}])
json.dump({'base': {'mlp': base}, 'runs': R}, open('results/spec_mlp2.json', 'w'), indent=1)
print(len(R))
