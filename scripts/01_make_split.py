import json
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_raw, clean_data, get_xy, paths, SEED

raw = load_raw()
df = clean_data(raw, "impute")
X, y = get_xy(df)
idx_pool, idx_test = train_test_split(
    df.index, test_size=0.20, stratify=y, random_state=SEED
)
_, out = paths()
(out / "split_indices.json").write_text(json.dumps({
    "development_pool": idx_pool.tolist(), "test": idx_test.tolist()
}, indent=2))
pd.DataFrame([
    {"split":"development_pool","n":len(idx_pool),"failure_rate":y.loc[idx_pool].mean()},
    {"split":"test","n":len(idx_test),"failure_rate":y.loc[idx_test].mean()}
]).to_csv(out / "split_summary.csv", index=False)
