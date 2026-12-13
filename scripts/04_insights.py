import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from common import load_raw, clean_data, get_xy, build_model, paths

raw = load_raw()
df = clean_data(raw, "impute")
X, y = get_xy(df)
_, out = paths()
splits = json.loads((out / "split_indices.json").read_text())
trval = splits["development_pool"]
te = splits["test"]
selected = json.loads((out / "selected.json").read_text())

cv_rows = pd.read_csv(out / "best_per_family.csv")
winner = cv_rows.sort_values(["cv_f1", "cv_recall"], ascending=False).iloc[0]["family"]
model = build_model(winner, selected[winner]["params"]).fit(X.loc[trval], y.loc[trval])
pi = permutation_importance(
    model, X.loc[te], y.loc[te], scoring="f1", n_repeats=50, random_state=42
)
imp = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": pi.importances_mean,
    "importance_std": pi.importances_std
}).sort_values("importance_mean")
imp.to_csv(out / "permutation_importance.csv", index=False)
plt.figure(figsize=(8, 5))
plt.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"])
plt.xlabel("Decrease in F1 after permutation")
plt.title(f"Permutation importance ({winner})")
plt.tight_layout()
plt.savefig(out / "permutation_importance.png", dpi=180)
print("Best CV F1 family:", winner)
print(imp.sort_values("importance_mean", ascending=False).to_string(index=False))
print("Caution: test-set importance is descriptive and must not be used to retune the model.")
