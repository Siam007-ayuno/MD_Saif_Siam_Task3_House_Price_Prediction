# Synent Technologies Internship — Data Science Track

## Task 3: House Price Prediction (Regression)

**Author:** MD. Saif Siam

---

## Problem Statement

House prices depend on many things at once: how much people earn, how old the house is, how many rooms it has, and where it is. The goal of this task is to predict the **median house value** of a district in California from these features, and to compare four regression models to find which one predicts best.

The predicted value is the median house value in **$100,000s** — so a predicted value of 2.0 means $200,000.

## Dataset Details

- **Dataset:** California Housing, loaded with scikit-learn (`sklearn.datasets.fetch_california_housing`). It downloads automatically inside the notebook — no separate file needed.
- **Size:** 20,640 rows (districts), 8 features + 1 target.
- **Features:**
  - `MedInc` — median income in the district
  - `HouseAge` — median house age
  - `AveRooms` — average rooms per household
  - `AveBedrms` — average bedrooms per household
  - `Population` — district population
  - `AveOccup` — average occupants per household
  - `Latitude`, `Longitude` — location of the district
- **Target:** `MedHouseVal` — median house value, in $100,000s. Mean ≈ 2.07 ($207,000), median ≈ 1.80 ($180,000).
- **Data quality:** 0 missing values, 0 duplicate rows.
- **Why California, not Boston:** the task list allows either. Boston Housing was removed from scikit-learn because it is deprecated, and it has a known ethical problem — one of its features was built from a racially biased variable. California Housing is the modern, clean replacement.

## Approach

1. **Load and check the data** — shape, summary statistics, missing values, duplicates.
2. **Feature engineering and selection**
   - Correlation check: `MedInc` has the strongest link to price (correlation 0.688).
   - Skewed features (`MedInc`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`) were fixed with a `log1p` transform, because very skewed features hurt linear models.
   - **Train/test split:** 80% train / 20% test, `random_state=42`.
   - **Scaling:** `StandardScaler` fitted on the train set only, then applied to the test set (no data leakage).
3. **Models trained** (all on the same scaled training data):
   - Linear Regression
   - Ridge (alpha = 1.0)
   - Lasso (alpha = 0.1)
   - Random Forest (100 trees, `random_state=42`)
4. **Evaluation:** RMSE and R² on the test set, plus three charts — predictions vs actual, residuals distribution, and Random Forest feature importance.

## Results

Test-set scores (lower RMSE is better, higher R² is better):

| Model | RMSE | R² |
|---|---|---|
| **Random Forest** | **0.5056** | **0.8049** |
| Linear Regression | 0.7136 | 0.6114 |
| Ridge | 0.7136 | 0.6114 |
| Lasso | 0.8047 | 0.5059 |

- **Best model: Random Forest** — RMSE 0.5056 (about $50,600 average error) and R² 0.8049, meaning it explains 80.5% of the variation in house prices.
- **Why it won:** Random Forest learns non-linear patterns that straight-line models cannot. The three linear models are all close to each other (RMSE ≈ 0.71), while Random Forest is clearly better.
- **Weakest: Lasso** (RMSE 0.8047) — its penalty shrank useful coefficients too much.
- **Top 3 most important features (Random Forest):**
  1. `MedInc` (median income) — 0.525 (more than half of all importance)
  2. `AveOccup` (average occupants) — 0.138
  3. `Latitude` — 0.089
- **Limitation:** the target price is capped at $500,000 (recorded as 5.0), so the model cannot learn the true price of the most expensive homes. The data is also from the 1990 US Census, so prices do not reflect today's market.

## How to Run

```bash
# 1. Create the environment (from the project root)
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn nbformat jupyter ipykernel
python -m ipykernel install --user --name synent --display-name "Python 3 (synent)"

# 2. Open the notebook
jupyter notebook house_price_prediction.ipynb

# Or run it from the terminal (executes all cells and saves outputs):
jupyter nbconvert --to notebook --execute --inplace house_price_prediction.ipynb
```

The dataset downloads automatically the first time the notebook runs (needs internet).

## Files

- `house_price_prediction.ipynb` — the full notebook, executed with all outputs
- `README.md` — this file
- `charts/correlation_heatmap.png` — correlation heatmap of all features
- `charts/pred_vs_actual.png` — predictions vs actual values (best model)
- `charts/residuals.png` — residual distribution (best model)
- `charts/feature_importance.png` — Random Forest feature importance
