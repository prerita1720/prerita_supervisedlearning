# Final Report — Advanced Regression for House Price Prediction

*Data: 3,800 property sales (2010–2023). Target: house price in ₹ lakh (1 lakh = ₹100,000). Split: 80 % train (3,040) / 20 % test (760); all tuning by cross-validation on the training set only.*

## Model comparison (sorted by cross-validated RMSE)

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

RMSE/MAE in ₹ lakh. *CV RMSE* = 5-fold cross-validation on the training set (used for model selection). *Test* = untouched 20 % hold-out.

## Cross-validation strategies (training set)

| Model | CV strategy | RMSE (mean) | RMSE (std) | R2 (mean) | # fits |
|---|---|---|---|---|---|
| Ridge (tuned) | K-Fold (k=5) | 25.12 | 0.87 | 0.92 | 5 |
| Ridge (tuned) | Stratified K-Fold (k=5, target bins) | 25.10 | 0.71 | 0.92 | 5 |
| Ridge (tuned) | Time Series Split (5 splits) | 25.12 | 1.02 | 0.92 | 5 |
| Ridge (tuned) | Leave-One-Out | 25.10 | – | 0.92 | 3040 |
| Random Forest (60 trees) | K-Fold (k=5) | 24.02 | 0.73 | 0.92 | 5 |
| Random Forest (60 trees) | Stratified K-Fold (k=5, target bins) | 23.99 | 0.62 | 0.92 | 5 |
| Random Forest (60 trees) | Time Series Split (5 splits) | 24.90 | 0.95 | 0.92 | 5 |


## Business effects of the selected model (typical home ≈ ₹206 lakh)

| Change | New predicted price (₹ lakh) | Δ price (₹ lakh) |
|---|---|---|
| +100 sq.ft area | 217.80 | 11.90 |
| +1 bedroom | 207.80 | 1.90 |
| +1 bathroom | 208.00 | 2.10 |
| +1 location-score point | 226.60 | 20.70 |
| +5 years older | 203.30 | -2.60 |
| +5 km further from city | 205.40 | -0.50 |
| near metro (instead of not) | 207.80 | 1.90 |
| not near school (instead of near) | 205.90 | 0.00 |
| +1 crime-index point | 205.20 | -0.70 |




### 1. Best-performing model and justification
**Poly(2) + Lasso** — all degree-2 terms of the 9 features, standardised, with an L1 penalty (α ≈ 0.19). It has the lowest cross-validated RMSE (21.90 lakh), the lowest test RMSE (22.18 lakh), test R² = 0.939, MAE ≈ ₹16 lakh, and no train/test gap (21.76 vs 22.18). It is also the most **parsimonious** of the five statistically tied top models (only 17 of 54 terms active), trains in milliseconds, and its coefficients can be read directly. SVR-poly, Poly+Ridge, Poly+OLS and SVR-RBF are practically as accurate (within 0.3 lakh), which shows the choice is robust.

### 2. Impact of regularization
- On the **9 raw features** Ridge and Lasso give *no accuracy gain* over OLS (test RMSE 25.59 / 25.61 vs 25.58). The model was never over-fitting (train 25.0 ≈ CV 25.1) — an honest, useful finding: regularization is a cure for variance, and there was little variance.
- It **does** matter for *model simplification*: Lasso removed 37 of 54 polynomial terms without losing accuracy, and for *tree* models the analogous controls (max depth, min leaf) cut test RMSE from 33.4 to 27.4 lakh (−18 %).
- It is cheap insurance: if the pipeline is later extended with more or noisier features, Ridge/Lasso will already be in place and α will be re-tuned by CV.

### 3. Role of cross-validation in model stability
- Every hyper-parameter (α, tree depth/leaf size, forest settings, C/γ/ε) was chosen by CV on the training set, so the test set was used **once**, and the test scores agree with CV (e.g. 22.18 vs 21.90) — evidence of an honest estimate.
- K-Fold, Stratified K-Fold and LOOCV give virtually the same mean RMSE (25.10–25.12), but Stratified K-Fold is the most stable (smallest std), Time Series Split is the most pessimistic/variable but reveals that performance holds up when predicting later years, and LOOCV costs 600× more fits for no extra insight at this sample size.
- CV also exposed the weak models early: the unpruned tree's CV RMSE (33.7) already warned about its test failure (33.4).

### 4. Linear vs non-linear regressors
The winner is *linear in its parameters* but *non-linear in the features* (squares and interactions). Plain linear models (≈ 25.6 lakh) and linear SVR (25.8) under-fit; **non-linearity is what matters** (−13 % RMSE): the Poly-kernel SVR and RBF-SVR reach the same level as Poly+Lasso. Random Forest (24.0) captures the non-linearity but approximates a smooth product with step functions, so it needs more data and over-fits more. The practical lesson: *model the structure (area × location) rather than reach for the most complex algorithm.*

### 5. Business interpretation (typical home: 1,705 sq.ft, 3 BHK, location score 6.5, predicted ≈ ₹206 lakh)
- **Location quality and size drive value, and they compound.** +1 location-score point ≈ **+₹20.7 lakh**; +100 sq.ft ≈ **+₹11.9 lakh**. An extra 100 sq.ft is worth ≈ ₹7.7 lakh in a poor location (score 3) but ≈ ₹15.0 lakh in a premium one (score 9) — roughly double. Developers should add space where location is strong.
- **Age and crime reduce value:** +5 years of age ≈ −₹2.6 lakh; +1 crime-index point ≈ −₹0.7 lakh.
- **Secondary amenities matter little once area and location are fixed:** metro access ≈ +₹1.9 lakh, an extra bedroom ≈ +₹1.9 lakh (it is mostly captured by area), distance to centre −₹0.5 lakh per 5 km, school proximity ≈ 0.
- **Accuracy for decision-making:** typical error ≈ ₹16 lakh (≈ 8 %); 68 % of test homes are predicted within ±10 % of their sale price. This is suitable for automated valuation, screening and negotiation ranges, but not for a final appraisal of an individual home.

### 6. Limitations and next steps
- Errors grow with price (funnel-shaped residuals). A log-price target or a model with price-proportional error could tighten predictions for luxury homes.
- The 9 features leave an irreducible error of ≈ ₹21–22 lakh (learning curve has flattened); more information (condition, floor, builder, exact neighbourhood) — not a more complex algorithm — is the way to improve.
- The Random Forest was tuned with a small random search (10 candidates) and SVR with small grids because of compute limits; gradient boosting (e.g. XGBoost/LightGBM) is a natural extension.
- Effects shown are associations in this data set, not causal claims; prices are as recorded for 2010–2023 and are not inflation-adjusted.
