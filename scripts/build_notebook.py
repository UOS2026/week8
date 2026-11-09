"""Build the submission notebook from the official template.
Provided cells are kept verbatim except: team members (filled), Section 4 (our code + ladder cells inserted,
the EDITABLE experiment cell adapted) and the Results Report.
usage: python scripts/build_notebook.py <steps.json> <report.md|-> <out.ipynb> [--no-test]"""
import sys, json, copy, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
steps_path, report_path, out_path = sys.argv[1:4]
no_test = '--no-test' in sys.argv
STEPS = json.load(open(steps_path, encoding='utf-8'))  # {"XGBoost": [{step, cfg, grid, score}], "MLP": [...]}

nb = json.load(open(ROOT / 'AILAB_w8.ipynb', encoding='utf-8'))
cells = {c['id']: c for c in nb['cells']}


def md(src):
    return {'cell_type': 'markdown', 'id': uuid.uuid4().hex[:8], 'metadata': {}, 'source': src}


def code(src):
    return {'cell_type': 'code', 'id': uuid.uuid4().hex[:8], 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src}


cells['4b793800']['source'] = ('### Team Members\n\n**Please write your student ID and name below.**\n\n<h2><span style="color:blue">\n'
                               '[2021440014] [김명준] (팀장)<br> [2020440016] [김동윤]<br> [2022440126] [조명희]<br> [2024440057] [박소연]\n'
                               '</span></h2>')

v2_src = (ROOT / 'scripts/v2.py').read_text(encoding='utf-8').split('# ===== NOTEBOOK CELL START =====\n', 1)[1]

APPROACH = """### 4.0 Our approach: start from the supplied code and change one thing at a time

We started from the two supplied baselines (Section 3) and improved them **step by step**. Each step changes **one kind of setting** of the current best configuration. A step is kept only if it raises Validation Macro-F1.

- **Score at each step:** Validation Macro-F1 at the Validation-selected threshold (the supplied `select_threshold` rule), **averaged over 5 training seeds (42–46)**. Validation has only 10 failures, so a single seed can look good by luck; the seed average makes each step's decision less noisy. The final model is still **one** model, the `TRAIN_SEED = 42` instance of the chosen configuration.
- **What changes:** the next cell extends the supplied `train_candidate()` / `train_mlp()` into `train_candidate_v2()` / `train_mlp_v2()`. Called with default arguments, they reproduce the supplied baselines exactly. New options:
  - dropping high-missing columns;
  - KNN imputation;
  - robust or quantile scaling;
  - outlier clipping;
  - checkpoint rule;
  - oversampling of Train failures with Gaussian noise ("virtual" failures);
  - input noise, BatchNorm and a cosine learning-rate schedule.
- **Rules kept:**
  - Preprocessing and models are fitted on **Train only**.
  - Validation only selects settings, checkpoints and thresholds. It is never used in a gradient or tree update.
  - No Train+Validation refit.
  - The Test rows are used once, in Section 5.
- The full log of every variant tried at every step is saved as `SECOM_ladder_all_variants.csv`. It was produced on the UBAI cluster by `scripts/ladder.py` with the same code as below. After the manual steps, a final Optuna search over the same code, started from the last manual setting, is the last step.
"""

LADDER_CODE = """# 4.1 STEP-BY-STEP LADDER — re-train every KEPT step (seeds 42-46, Train only) and score it on Validation
LADDER = %s
LADDER_SEEDS = [42, 43, 44, 45, 46]
ladder_rows, ladder_models = [], {}
for family, steps in LADDER.items():
    for i, st in enumerate(steps):
        grid = GRID_FINE if st["grid"] == "fine" else GRID_PROVIDED
        runs = []
        for seed in LADDER_SEEDS:
            cand, summary = run_config(family, st["cfg"], seed, grid)
            runs.append(summary)
            if seed == TRAIN_SEED:
                cand["grid"] = st["grid"]
                ladder_models[(family, i)] = cand
        scores = [r[st["score"]] for r in runs]
        ladder_rows.append({"Family": family, "Step": i, "Change": st["step"],
                            "Val Macro-F1 (seed mean)": np.mean(scores), "sd": np.std(scores),
                            "Val Macro-F1 (seed 42)": scores[0], "Threshold (seed 42)": runs[0]["threshold"] if st["score"] == "f1_tuned" else 0.5,
                            "Val AP (seed mean)": np.mean([r["ap"] for r in runs]),
                            "Setting": json.dumps(st["cfg"], default=str)})
ladder_table = pd.DataFrame(ladder_rows)
pd.set_option("display.max_colwidth", 120)
display(ladder_table.drop(columns="Setting").round(4))

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, (family, color) in zip(axes, [("XGBoost", "#2a78d6"), ("MLP", "#eb6834")]):
    t = ladder_table[ladder_table.Family == family]
    ax.fill_between(t.Step, t["Val Macro-F1 (seed mean)"] - t.sd, t["Val Macro-F1 (seed mean)"] + t.sd, color=color, alpha=0.12, step="post")
    ax.step(t.Step, t["Val Macro-F1 (seed mean)"], where="post", color=color, linewidth=2, label="mean of seeds 42-46")
    ax.plot(t.Step, t["Val Macro-F1 (seed 42)"], "o", mfc="white", color=color, label="seed 42 instance")
    for s in [t.index[0], t.index[-1]]:
        ax.annotate(f'{t.loc[s, "Val Macro-F1 (seed mean)"]:.3f}', (t.loc[s, "Step"], t.loc[s, "Val Macro-F1 (seed mean)"]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontweight="bold")
    ax.set_xticks(t.Step); ax.set_xticklabels([f"{s}. {c}" for s, c in zip(t.Step, t.Change)], rotation=55, ha="right", fontsize=8.5)
    ax.set_title(f"{family}: Validation Macro-F1 after each kept step", loc="left"); ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right")
axes[0].set_ylabel("Validation Macro-F1")
plt.tight_layout(); plt.show()
"""

ALL_VARIANTS = """# 4.1b Every variant tried at every step (log from scripts/ladder.py on UBAI; same code and seeds as above)
from pathlib import Path
if Path("SECOM_ladder_all_variants.csv").exists():
    variants = pd.read_csv("SECOM_ladder_all_variants.csv")
    display(variants.groupby(["Family", "Step", "Stage"], sort=False).agg(
        variants=("Val Macro-F1 (seed mean)", "size"), best=("Val Macro-F1 (seed mean)", "max"),
        worst=("Val Macro-F1 (seed mean)", "min"), kept=("Kept", "max")).round(4))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
    for ax, (family, color) in zip(axes, [("XGBoost", "#2a78d6"), ("MLP", "#eb6834")]):
        v = variants[variants.Family == family]
        ax.scatter(v.Step, v["Val Macro-F1 (seed mean)"], s=14, color="#898781", alpha=0.5, label="variant tried")
        k = v[v.Kept]
        ax.plot(k.Step, k["Val Macro-F1 (seed mean)"], "o-", color=color, label="kept (best so far)")
        ax.set_xticks(sorted(v.Step.unique())); ax.set_title(f"{family}: all variants per step", loc="left")
        ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right"); ax.set_xlabel("Step")
    axes[0].set_ylabel("Validation Macro-F1 (seed mean)")
    plt.tight_layout(); plt.show()
"""

EXP_CELL = """# EDITABLE EXPERIMENT SETTINGS  (adapted: threshold tuning ON; candidates = the kept ladder steps of Section 4.1;
# a configuration is selected by its seed-mean Validation Macro-F1, and the final model is its seed-42 instance)
positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())
print("Train N_pass / N_fail:", positive_weight)
TUNE_THRESHOLD = True
THRESHOLDS = GRID_PROVIDED if TUNE_THRESHOLD else np.array([0.5])
assert np.all((THRESHOLDS > 0) & (THRESHOLDS < 1))

def select_threshold(y_true, probabilities, thresholds=None):
    thresholds = THRESHOLDS if thresholds is None else thresholds
    rows = [{"Threshold": float(t), **evaluate_scores(y_true, probabilities, t)}
            for t in thresholds]
    table = pd.DataFrame(rows)
    ranked = table.assign(distance_to_half=(table["Threshold"] - 0.5).abs()).sort_values(
        [MAIN_METRIC, "distance_to_half", "Threshold"], ascending=[False, True, True])
    return float(ranked.iloc[0]["Threshold"]), table

# Both supplied baselines stay selectable; then every kept ladder step (steps 0-1 are the baselines themselves).
seed_mean = {}
candidates = [{**baseline, "name": "XGBoost baseline", "grid": "provided"},
              {**mlp_baseline, "name": "MLP baseline", "grid": "provided"}]
for family in ["XGBoost", "MLP"]:
    t = ladder_table[ladder_table.Family == family]
    seed_mean[f"{family} baseline"] = float(t[t.Step == 1]["Val Macro-F1 (seed mean)"].iloc[0])
    for i, row in t[t.Step >= 2].iterrows():
        cand = ladder_models[(family, int(row.Step))]
        name = f"{family} step {int(row.Step)}: {row.Change}"
        candidates.append({**cand, "name": name})
        seed_mean[name] = float(row["Val Macro-F1 (seed mean)"])
assert len({c["name"] for c in candidates}) == len(candidates)

records = []
for candidate in candidates:
    grid = GRID_FINE if candidate.get("grid") == "fine" else THRESHOLDS
    threshold, threshold_table = select_threshold(y_val, candidate["val_prob"], grid)
    candidate["threshold"] = threshold
    candidate["threshold_table"] = threshold_table
    candidate["instance_score"] = evaluate_scores(y_val, candidate["val_prob"], threshold)[MAIN_METRIC]
    candidate["selection_score"] = seed_mean[candidate["name"]]   # seed-mean Validation Macro-F1 of the configuration
    for label, t in [("Default 0.5", 0.5), ("Validation-selected", threshold)]:
        records.append({"Experiment": candidate["name"], "Family": candidate["family"], "Missing": candidate["mode"],
            "Decision": label, "Threshold": t, "Seed-mean Val Macro-F1": candidate["selection_score"],
            "Parameters": str(candidate["params"]),
            **evaluate_scores(y_val, candidate["val_prob"], t)})
experiment_results = pd.DataFrame(records)
display(experiment_results.drop(columns="Parameters").sort_values(MAIN_METRIC, ascending=False, kind="stable").round(4))
experiment_results.to_csv("SECOM_validation_experiments.csv", index=False)
best_candidate = max(candidates, key=lambda c: c["selection_score"])
print("Selected:", best_candidate["name"], "| Threshold:", best_candidate["threshold"])
print("Validation Macro-F1 (seed-42 instance):", best_candidate["instance_score"],
      "| seed mean:", round(best_candidate["selection_score"], 4))
# Compare the best validation-selected configuration from each model family.
best_by_family = {family: max((c for c in candidates if c["family"] == family),
    key=lambda c: c["selection_score"]) for family in ["XGBoost", "MLP"]}
family_comparison = pd.DataFrame([
    {"Family": family, "Experiment": candidate["name"], "Threshold": candidate["threshold"],
     "Seed-mean Val Macro-F1": candidate["selection_score"],
     **evaluate_scores(y_val, candidate["val_prob"], candidate["threshold"])}
    for family, candidate in best_by_family.items()
]).set_index("Family")
display(family_comparison.round(4))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (family, candidate) in zip(axes, best_by_family.items()):
    ConfusionMatrixDisplay.from_predictions(y_val,
        (candidate["val_prob"] >= candidate["threshold"]).astype(int),
        labels=[0, 1], display_labels=["Pass", "Fail"], ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Validation: best {family}")
plt.tight_layout()
plt.show()
print("Final family selected by Validation Macro-F1:", best_candidate["family"])
"""

new_cells = []
for c in nb['cells']:
    if c['id'] == 'c10e6edf':
        c = copy.deepcopy(c); c['source'] = EXP_CELL; c['outputs'] = []; c['execution_count'] = None
    if c['id'] == '2e6c1873' and no_test:
        continue
    if c['id'] == '66403752' and report_path != '-':
        c = copy.deepcopy(c); c['source'] = Path(report_path).read_text(encoding='utf-8')
    new_cells.append(c)
    if c['id'] == 'cf9e8243':
        new_cells += [md(APPROACH), code('import json\n' + v2_src),
                      md('### 4.1 Step-by-step results\n\nEach kept step is re-trained below with the five training seeds, using Train only. '
                         'The line shows Validation Macro-F1 rising step by step. White dots are the seed-42 instances, '
                         'which are the single models actually used as candidates.'),
                      code(LADDER_CODE % json.dumps(STEPS, indent=1).replace('null', 'None').replace('true', 'True').replace('false', 'False')),
                      code(ALL_VARIANTS),
                      md('### 4.1c Candidates and selection\n\nThe adapted EDITABLE cell below collects the supplied baselines and every kept step as candidates. '
                         'It picks each candidate\'s threshold on Validation (supplied rule) and selects by seed-mean Validation Macro-F1.')]
nb['cells'] = new_cells
nb['metadata']['kernelspec'] = {'name': 'w8', 'display_name': 'w8', 'language': 'python'}
json.dump(nb, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', out_path, len(nb['cells']), 'cells', '(no Test cell)' if no_test else '')
