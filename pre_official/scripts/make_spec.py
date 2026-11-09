"""Build the ablation spec around the chosen MLP / XGB configs.
usage: python scripts/make_spec.py <mlp_base.json> <xgb_base.json> <out_spec.json>"""
import sys, json

mlp = json.load(open(sys.argv[1])) if sys.argv[1] != 'none' else None
xgb = json.load(open(sys.argv[2])) if sys.argv[2] != 'none' else None
R = []
add = lambda n, k, ov: R.append([n, k, ov])

# ---------------- references (defaults, same CV)
add('ref_logreg', 'logreg', {'__replace__': 1, 'impute': 'median', 'C': 0.01})
add('ref_mlp_default', 'mlp', {'__replace__': 1, 'impute': 'median', 'n_layers': 2, 'width': 128, 'epochs': 100, 'lr': 1e-3})
add('ref_xgb_default', 'xgb', {'__replace__': 1})

# ---------------- MLP
if mlp is not None:
  add('mlp_base', 'mlp', {})
  add('mlp_base_seeds5', 'mlp', {'n_seeds': 5})
  for im in ['mean', 'median', 'zero', 'knn5', 'iter', 'dae']:
      add(f'mlp_impute_{im}', 'mlp', {'impute': im})
  add('mlp_indicator_none', 'mlp', {'ind_thr': None})
  add('mlp_indicator_0.05', 'mlp', {'ind_thr': 0.05})
  for mt in [0.05, 0.2, 0.5, 1.0]:
      add(f'mlp_missthr_{mt}', 'mlp', {'miss_thr': mt})
  NONE = {'pos_weight': 1.0, 'focal': 0.0, 'os_ratio': 0.0, 'os_noise': None, 'smote': 0.0}
  add('mlp_imb_none', 'mlp', dict(NONE))
  add('mlp_imb_classweight14', 'mlp', {**NONE, 'pos_weight': 14.0})
  add('mlp_imb_focal2', 'mlp', {**NONE, 'focal': 2.0})
  add('mlp_imb_ros1.0', 'mlp', {**NONE, 'os_ratio': 1.0})
  add('mlp_imb_ros1.0_noise0.1', 'mlp', {**NONE, 'os_ratio': 1.0, 'os_noise': 0.1})
  add('mlp_imb_ros1.0_noise0.3', 'mlp', {**NONE, 'os_ratio': 1.0, 'os_noise': 0.3})
  add('mlp_imb_smote0.5', 'mlp', {**NONE, 'smote': 0.5})
  add('mlp_imb_smote1.0', 'mlp', {**NONE, 'smote': 1.0})
  add('mlp_imb_base_no_os', 'mlp', {'os_ratio': 0.0, 'os_noise': None})
  add('mlp_imb_base_os_no_noise', 'mlp', {'os_noise': 0.0})
  add('mlp_imb_base_pw1', 'mlp', {'pos_weight': 1.0})
  add('mlp_base_seeds10', 'mlp', {'n_seeds': 10})
  add('mlp_select_none', 'mlp', {'select': 'none', 'k': None})
  for s in ['f', 'mi', 'l1', 'xgb', 'pca']:
      for k in [20, 50, 100]:
          add(f'mlp_select_{s}{k}', 'mlp', {'select': s, 'k': k})

# ---------------- XGB
if xgb is not None:
  add('xgb_base', 'xgb', {})
  add('xgb_base_seeds5', 'xgb', {'n_seeds': 5})
  sel = {k: xgb[k] for k in ('select', 'k') if k in xgb}
  for im in ['mean', 'median', 'knn5', 'iter', 'dae']:
      add(f'xgb_impute_{im}', 'xgb', {'prep': {'miss_thr': 1.0, 'scale': 'standard', 'impute': im, **sel}})
  add('xgb_impute_median_drop0.5', 'xgb', {'prep': {'miss_thr': 0.5, 'scale': 'standard', 'impute': 'median', **sel}})
  add('xgb_raw_drop0.5', 'xgb', {'miss_thr': 0.5})
  add('xgb_imb_none', 'xgb', {'scale_pos_weight': 1.0, 'max_delta_step': 0.0})
  add('xgb_imb_spw14', 'xgb', {'scale_pos_weight': 14.0})
  add('xgb_imb_smote0.5', 'xgb', {'scale_pos_weight': 1.0, 'smote': 0.5, 'prep': {'miss_thr': 1.0, 'scale': 'standard', 'impute': 'median', **sel}})
  add('xgb_imb_smote1.0', 'xgb', {'scale_pos_weight': 1.0, 'smote': 1.0, 'prep': {'miss_thr': 1.0, 'scale': 'standard', 'impute': 'median', **sel}})
  add('xgb_select_none', 'xgb', {'select': None, 'k': None})
  for k in [20, 50, 100, 200]:
      add(f'xgb_select_xgb{k}', 'xgb', {'select': 'xgb', 'k': k})

json.dump({'base': {'mlp': mlp or {}, 'xgb': xgb or {}, 'logreg': {}}, 'runs': R}, open(sys.argv[3], 'w'), indent=1)
print(len(R), 'runs')
