import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from common import load_raw, clean_data, get_xy, build_model, metric_dict, paths

raw = load_raw()
df = clean_data(raw, "impute")
X, y = get_xy(df)
_, out = paths()
splits = json.loads((out / "split_indices.json").read_text())
pool, te = splits["development_pool"], splits["test"]
selected = json.loads((out / "selected.json").read_text())
rows = []
for family, spec in selected.items():
    model = build_model(family, spec["params"]).fit(X.loc[pool], y.loc[pool])
    prob = model.predict_proba(X.loc[te])[:,1]
    rows.append({"model":family, **metric_dict(y.loc[te], prob)})
    pred = (prob >= 0.5).astype(int)
    disp = ConfusionMatrixDisplay(confusion_matrix(y.loc[te],pred), display_labels=["No failure","Failure"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{family} (test)")
    plt.tight_layout()
    plt.savefig(out / f"confusion_{family}.png", dpi=180)
    plt.close()
    print(f"\n{family}\n", classification_report(y.loc[te],pred,target_names=["No failure","Failure"],zero_division=0))
pd.DataFrame(rows).to_csv(out / "final_test_metrics.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
