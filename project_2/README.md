# 🏠 Advanced Regression — House Price Prediction

Robust house-price regression pipeline built for a real-estate analytics company: **regularization, cross-validation strategies, tree-based models and Support Vector Regression**, compared on 3,800 property sales and deployed as a Streamlit app.

| | |
|---|---|
| 🌐 **Live Streamlit app** | `<PASTE YOUR STREAMLIT URL HERE>` |
| 🎥 **Video explanation (5–10 min)** | `<PASTE YOUR GOOGLE-DRIVE / YOUTUBE-UNLISTED LINK HERE>` |
| 📓 **Notebook** | [`House_Price_Advanced_Regression.ipynb`](House_Price_Advanced_Regression.ipynb) (HTML copy: [`docs/notebook.html`](docs/notebook.html)) |
| 📄 **Theory PDF** | [`docs/Theory_Concepts_Advanced_Regression.pdf`](docs/Theory_Concepts_Advanced_Regression.pdf) |
| 🧾 **Final report** | [`REPORT.md`](REPORT.md) |

## Headline results

* **Best model: Poly(2) + Lasso** — test **R² = 0.939**, RMSE ≈ ₹22.2 lakh, MAE ≈ ₹16.1 lakh (≈ 8 % of price); 68 % of test homes predicted within ±10 %.
* Selected by the lowest **cross-validated** RMSE; train and test errors match (21.8 vs 22.2 lakh) → no over-fitting.
* Price behaves like **area × location quality**: +100 sq.ft is worth ≈ ₹7.7 lakh at location score 3 but ≈ ₹15 lakh at score 9.
* **Regularization** gave no accuracy gain on the 9 raw features (the linear model was under-fitting, not over-fitting) but let Lasso drop 37 of 54 polynomial terms at no loss; pruning cut the decision-tree test error by 18 %.
* K-Fold, Stratified K-Fold and LOOCV agree on the mean error (RMSE 25.10–25.12 for Ridge); Stratified is the most stable, LOOCV costs 600× more fits, Time Series Split is the most conservative.

| Model | Family | Train RMSE | CV RMSE | Test RMSE | Test MAE | Test R2 | Diagnosis |
|---|---|---|---|---|---|---|---|
| Poly(2) + Lasso | Linear | 21.76 | 21.90 | 22.18 | 16.07 | 0.939 | Good fit |
| SVR (poly kernel) | SVR | 21.72 | 22.08 | 22.36 | 16.30 | 0.938 | Good fit |
| Poly(2) + Ridge | Linear | 21.68 | 22.09 | 22.22 | 16.18 | 0.939 | Good fit |
| Poly(2) + OLS | Linear | 21.66 | 22.12 | 22.21 | 16.19 | 0.939 | Good fit |
| SVR (RBF kernel) | SVR | 21.53 | 22.20 | 22.51 | 16.46 | 0.937 | Good fit |
| Random Forest (tuned) | Tree | 15.61 | 23.59 | 24.03 | 17.61 | 0.928 | Overfitting |
| Lasso (L1) | Linear | 25.01 | 25.11 | 25.61 | 19.60 | 0.919 | Underfitting |
| Ridge (L2) | Linear | 25.01 | 25.12 | 25.59 | 19.59 | 0.919 | Underfitting |
| Linear Regression (OLS) | Linear | 25.01 | 25.12 | 25.58 | 19.59 | 0.919 | Underfitting |
| SVR (linear kernel) | SVR | 25.13 | 25.19 | 25.79 | 19.51 | 0.917 | Underfitting |
| Decision Tree (tuned) | Tree | 22.92 | 27.31 | 27.40 | 20.29 | 0.907 | Mild overfitting |
| Decision Tree (unpruned) | Tree | 0.00 | 33.70 | 33.45 | 24.70 | 0.861 | Overfitting |

![Model comparison](images/13_model_comparison.png)

## Project structure

```
├── House_Price_Advanced_Regression.ipynb   # full solution (Parts A–H), executed top-to-bottom
├── app.py                                  # Streamlit app
├── requirements.txt
├── data/house_price_dataset.csv            # provided data set (CSV copy of the Excel file)
├── models/                                 # best_model.joblib, all_models_train_fit.joblib, meta.json
├── results/                                # model_comparison.csv, cv_strategy_comparison.csv, business_effects.csv
├── images/                                 # every chart produced by the notebook (screenshots)
├── docs/                                   # theory PDF, notebook.html, video script
└── REPORT.md                               # final analysis & business interpretation
```

## What each part covers

| Part | Content | Key output |
|---|---|---|
| A | Theory (regularization, Ridge vs Lasso, CV types, why trees ignore scaling) | notebook + theory PDF |
| B | EDA, features/target, 80/20 split, scaling inside pipelines (no leakage) | `01`–`03` charts |
| C | Ridge & Lasso, α tuned by 5-fold CV, train/validation error, coefficient behaviour & paths, polynomial extension | `04`–`06` |
| D | K-Fold, Stratified K-Fold (target deciles), LOOCV, Time Series Split | `07`, `08` |
| E | Decision tree (depth / min-samples control), Random Forest, single tree vs ensemble | `09`–`11` |
| F | SVR linear / RBF / polynomial, grid search over C, γ, ε | `12` |
| G | MSE, RMSE, MAE, R² for all 12 models, over/under-fitting diagnosis, residuals, learning curve | `13`–`16` |
| H | Final analysis, ₹ business interpretation, saved model for the app | `REPORT.md` |

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter lab House_Price_Advanced_Regression.ipynb         # Kernel → Restart & Run All (≈ 3–4 min)
streamlit run app.py
```

## Deploy the Streamlit app (free)

1. Push this folder to a **public** GitHub repository.
2. Go to <https://share.streamlit.io> → *New app* → pick the repo, branch `main`, main file `app.py` → *Deploy*.
3. Paste the resulting URL at the top of this README.

If the server's scikit-learn version cannot load the pickled model, the app automatically re-trains the same Poly(2)+Lasso pipeline from `data/` at start-up, so it will still work.

## Method notes

* **Target units:** price converted to ₹ lakh so α, C and ε are on sensible scales.
* **No leakage:** scalers live inside `Pipeline`s; the test set is used once for the final comparison.
* **Model selection** uses cross-validated RMSE only; the final pipeline is then re-fitted on all 3,800 rows for the app.
* **Random seed** 42 everywhere; results are reproducible.
* `sale_date` is not a predictor; it is used for the Time Series Split and the time-trend check. `property_id` is an identifier and is dropped.

## Limitations

Errors grow with price (funnel-shaped residuals); the 9 features leave an irreducible error of ≈ ₹21–22 lakh; Random Forest and SVR were tuned with compact grids; effects are associations, not causal claims; prices are not inflation-adjusted.
