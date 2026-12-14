# Repeated stratified cross-validation (5 folds × 2 repeats)

## What this approach does
A stratified 80/20 split reserves the test set. The 80% development pool is evaluated using 5-fold stratified cross-validation repeated twice (10 validation folds per hyperparameter configuration). The mean F1 for the failure class selects the best configuration within each model family. The selected configurations are refitted on the full 80% pool and evaluated on the untouched 20% test set.

## Why this approach?
- More stable hyperparameter comparisons than a single validation split.
- Makes better use of a small dataset during tuning.
- Reports fold-to-fold variability (standard deviation).
## Why not 60/20/20 (273/91/92 blocks)?
- Its validation set holds only about 34 failures, so one split can decide the winner. I tested this by repeating the whole selection on 26 random splits: the F1 of the same logistic regression ranged 0.83 to 0.97 (SD 0.030) with hold-out but only 0.88 to 0.90 (SD 0.005) with 5×2 CV (Kohavi, 1995).
- Both pick logistic regression with equal test F1, so CV improves reliability, not accuracy.

## Limitations
- More computationally expensive than traditional single holdout 60/20/20 (train-validation-test).
- Repeated CV does not remove all selection optimism: the same CV results select the hyperparameters.
- The final test set remains essential and must not be used for tuning.

## Scripts and order
1. `00_audit_and_clean.py` — data audit and cleaning diagnostics.
2. `01_make_split.py` — stratified 80/20 development/test split.
3. `02_train_cv.py` — evaluates parameter grids using repeated 5×2 stratified CV and saves fold-mean and fold-SD metrics.
4. `03_final_test.py` — refits each family’s selected configuration on the full development pool and tests once.
5. `04_insights.py` — permutation importance for the best CV F1 family.

## Run
```bash
git clone https://github.com/<your-username>/intro-to-ml-urban-failure.git
cd intro-to-ml-urban-failure
python -m venv .venv && .venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_audit_and_clean.py
python scripts/01_make_split.py
python scripts/02_train_cv.py
python scripts/03_final_test.py
python scripts/04_insights.py
```

Put `urbandata.csv` in `data/`, or set `URBAN_CSV=/path/to/urbandata.csv`. Results go to `results/`.

## Methodological notes
F1 is the primary tuning metric because failures are the minority class and missed failures matter. The final model is chosen on cross-validation evidence, stability and interpretability before test evaluation. Test results are reported only and are never used to select a model.
