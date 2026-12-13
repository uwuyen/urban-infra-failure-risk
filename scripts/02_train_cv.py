import json
import pandas as pd
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold
from common import load_raw, clean_data, get_xy, build_model, experiment_grids, metric_dict, paths, SEED

raw = load_raw()
df = clean_data(raw, "impute")
X, y = get_xy(df)
_, out = paths()
splits = json.loads((out / "split_indices.json").read_text())
pool = splits["development_pool"]
Xp, yp = X.loc[pool].reset_index(drop=True), y.loc[pool].reset_index(drop=True)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(Xp, yp))
rows, selected = [], {}
for family, grid in experiment_grids().items():
    for run_id, params in enumerate(ParameterGrid(grid)):
        fold_metrics, train_f1 = [], []
        for train_idx, val_idx in cv:
            model = build_model(family, params)
            model.fit(Xp.iloc[train_idx], yp.iloc[train_idx])
            train_f1.append(metric_dict(yp.iloc[train_idx], model.predict_proba(Xp.iloc[train_idx])[:,1])["f1"])
            fold_metrics.append(metric_dict(yp.iloc[val_idx], model.predict_proba(Xp.iloc[val_idx])[:,1]))
        means = pd.DataFrame(fold_metrics).mean()
        sds = pd.DataFrame(fold_metrics).std()
        rows.append({
            "family": family, "run_id": run_id, "params": repr(params),
            "train_f1": sum(train_f1)/len(train_f1),
            **{f"cv_{k}":v for k,v in means.items()},
            **{f"cv_{k}_sd":v for k,v in sds.items()}
        })
    family_rows = [r for r in rows if r["family"] == family]
    selected[family] = max(family_rows, key=lambda r:r["cv_f1"])

result = pd.DataFrame(rows)
result.to_csv(out / "all_experiments.csv", index=False)
pd.DataFrame(selected.values()).to_csv(out / "best_per_family.csv", index=False)
(out / "selected.json").write_text(json.dumps({
    k: {"params": eval(v["params"]), "run_id": v["run_id"]} for k,v in selected.items()
}, indent=2))
print(pd.DataFrame(selected.values())[
    ["family","params","cv_f1","cv_f1_sd","cv_precision","cv_recall","cv_roc_auc"]
].round(3).to_string(index=False))
