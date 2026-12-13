import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_raw, clean_data, NUM, CAT, paths

raw = load_raw()
_, out = paths()
print("Dataset shape:", raw.shape)
print("Duplicate rows:", raw.duplicated().sum())
print("\nMissing values:\n", raw.isna().sum())
print("\nTarget distribution:\n", raw["failure"].value_counts(dropna=False))
for c in CAT:
    print(f"\n{c} values:\n", raw[c].value_counts(dropna=False))
print("\nNumeric summary:\n", raw[NUM].describe().T)

fig, axes = plt.subplots(3, 3, figsize=(13, 9))
for ax, col in zip(axes.ravel(), NUM):
    ax.hist(raw[col].dropna(), bins=35, edgecolor="white")
    ax.set_title(col)
axes.ravel()[-1].axis("off")
fig.tight_layout()
fig.savefig(out / "histograms_before_cleaning.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(raw["material_flexibility"].dropna(), bins=35, edgecolor="white")
axes[0].set_title("Before: material_flexibility")
cleaned = clean_data(raw, "impute")
axes[1].hist(cleaned["material_flexibility"].dropna(), bins=35, edgecolor="white")
axes[1].set_title("After: suspected values > 60 set to missing")
for ax in axes:
    ax.set_xlabel("material_flexibility")
    ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(out / "material_flexibility_before_after.png", dpi=180)
plt.close(fig)

cleaned = clean_data(raw, "impute")
cleaned.to_csv(out / "cleaned_data_not_imputed.csv", index=False)
print("\nSaved cleaned data (missing values intentionally retained):", out / "cleaned_data_not_imputed.csv")
print("Cleaning decisions: category typo fixes; material_flexibility > 60 set to NaN.")
print("Median/mode imputation is fitted later inside each training pipeline.")
