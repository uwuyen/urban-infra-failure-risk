import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUM = [
    "material_flexibility", "structural_mass_ratio", "recent_precipitation",
    "infrastructure_age", "surface_debris", "vibration_exposure",
    "asset_density", "moisture_stress"
]
CAT = ["inspection_season", "inspection_window"]
FEATURES = NUM + CAT
TARGET = "failure"
ID_COL = "inspector_id"
CAT_FIX = {"sumer": "summer", "morni7ng": "morning"}
FLEX_ERROR_THRESHOLD = 60.0

def paths():
    data = Path(os.environ.get("URBAN_CSV", "data/urbandata.csv"))
    out = Path(os.environ.get("URBAN_OUT", "results"))
    out.mkdir(parents=True, exist_ok=True)
    return data, out

def load_raw():
    data, _ = paths()
    if not data.exists():
        raise FileNotFoundError(
            f"Could not find {data}. Put urbandata.csv in ./data/ or set URBAN_CSV."
        )
    return pd.read_csv(data)

def clean_data(df, variant="impute"):
    """Fix known category typos and handle flexibility values above 60.

    impute: set suspected errors to NaN; pipeline imputes using training-fold median.
    raw: leave the numeric anomaly unchanged.
    cap: cap anomalies at the 99th percentile of non-anomalous values.
    drop: remove anomalous rows (for sensitivity analysis only).
    """
    d = df.copy()
    for col in CAT:
        d[col] = d[col].astype("string").str.strip().str.lower().replace(CAT_FIX)
    bad = d["material_flexibility"] > FLEX_ERROR_THRESHOLD
    if variant == "impute":
        d.loc[bad, "material_flexibility"] = np.nan
    elif variant == "cap":
        valid = d.loc[~bad, "material_flexibility"]
        cap_value = valid.quantile(0.99)
        d.loc[bad, "material_flexibility"] = cap_value
    elif variant == "drop":
        d = d.loc[~bad].copy()
    elif variant != "raw":
        raise ValueError("variant must be raw, impute, cap, or drop")
    return d

def make_preprocessor(num_cols=NUM, cat_cols=CAT, scale=True):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(num_steps)
    transformers = [("num", numeric, num_cols)]
    if cat_cols:
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", categorical, cat_cols))
    return ColumnTransformer(transformers, remainder="drop")

def build_model(family, params=None, num_cols=NUM, cat_cols=CAT, seed=SEED):
    params = dict(params or {})
    if isinstance(params.get("hidden_layer_sizes"), list):
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    prep = make_preprocessor(num_cols, cat_cols, scale=(family != "tree"))
    if family == "logreg":
        clf = LogisticRegression(
            solver="liblinear", max_iter=3000, random_state=seed, **params
        )
    elif family == "tree":
        clf = DecisionTreeClassifier(random_state=seed, **params)
    elif family == "mlp":
        clf = MLPClassifier(
            max_iter=1000, early_stopping=True, n_iter_no_change=20,
            random_state=seed, **params
        )
    else:
        raise ValueError(f"Unknown model family: {family}")
    return Pipeline([("prep", prep), ("clf", clf)])

def get_xy(df, include_id=False):
    cols = FEATURES + ([ID_COL] if include_id else [])
    X = df[cols].copy()
    if include_id:
        X[ID_COL] = X[ID_COL].astype("string")
    y = df[TARGET].astype(int)
    return X, y

def metric_dict(y_true, probabilities, threshold=0.5):
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, roc_auc_score, average_precision_score
    )
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities)
    }

def experiment_grids():
    return {
        "logreg": {
            "penalty": ["l1", "l2"],
            "C": [0.001, 0.01, 0.1, 1, 10, 100],
            "class_weight": [None, "balanced"]
        },
        "tree": {
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
            "min_samples_leaf": [1, 5, 10, 20, 50],
            "class_weight": [None, "balanced"]
        },
        "mlp": {
            "hidden_layer_sizes": [(8,), (16,), (32,), (16, 8), (32, 16)],
            "activation": ["relu", "tanh"],
            "alpha": [1e-4, 1e-3, 1e-2, 1e-1],
            "learning_rate_init": [0.001, 0.01]
        }
    }

def nested_grids():
    return {
        "logreg": {
            "penalty": ["l1", "l2"], "C": [0.01, 0.1, 1, 10, 100],
            "class_weight": ["balanced"]
        },
        "tree": {
            "max_depth": [2, 3, 4, 5, 6, 8],
            "min_samples_leaf": [1, 5, 10, 20],
            "class_weight": ["balanced"]
        },
        "mlp": {
            "hidden_layer_sizes": [(8,), (16,), (32,)],
            "alpha": [1e-3, 1e-1, 1.0],
            "learning_rate_init": [0.01]
        }
    }
