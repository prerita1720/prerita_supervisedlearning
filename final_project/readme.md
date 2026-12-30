<img width="1200" height="360" alt="2banner" src="https://github.com/user-attachments/assets/a295d9a1-6542-4e7c-a500-209d7776e0af" />


<p align="center">
  
  <img src="https://img.shields.io/badge/scikit--learn-FFB066?style=for-the-badge" alt="scikit--learn">
  <img src="https://img.shields.io/badge/XGBoost-1B4F8A?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/pandas-FFB066?style=for-the-badge" alt="pandas">
  <img src="https://img.shields.io/badge/Jupyter-1B4F8A?style=for-the-badge" alt="Jupyter">
</p>

<p align="center">
  <a href="PASTE_YOUR_VIDEO_LINK_HERE"><b>🎬 Watch my project video</b></a>
</p>

<img src="assets/divider.svg" width="100%" alt="">

## 🏡 About the project

A PropTech startup wants an automatic estimate of what a house should sell for, so buyers and sellers can compare prices. This project builds that estimator as a complete machine learning pipeline.

| | |
|---|---|
| 📊 **Dataset** | [Housing data (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), 1,460 sales, 79 features |
| 🎯 **Target** | `SalePrice` in USD |
| 🧠 **Best model** | Ridge Regression |
| 📈 **Test result** | RMSE $19,897 · MAE $14,398 · R² 0.928 |

<img src="assets/divider.svg" width="100%" alt="">

## 🛠️ How it works

1. **Explore:** study the price distribution, missing values, correlations and outliers.
2. **Clean:** fill missing values, drop columns over 80% empty and remove 2 outliers.
3. **Create features:** `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, `HasPool`.
4. **Transform:** encode categories, apply log to skewed numbers and scale them.
5. **Train:** compare five models, then tune XGBoost.
6. **Check:** study residuals and feature importance.
7. **Save:** store preprocessing and model together in one `.pkl` file.

<img src="assets/divider.svg" width="100%" alt="">

## 🏆 Model comparison

<img src="assets/model_scores.svg" width="100%" alt="Cross-validation RMSE by model. Ridge is lowest at 22,172 dollars.">

| Model | Test RMSE | Test MAE | R² | 5-fold CV RMSE |
|---|---:|---:|---:|---:|
| 🟠 **Ridge** | **$19,897** | **$14,398** | **0.928** | **$22,172** |
| Lasso | $19,688 | $14,300 | 0.930 | $22,303 |
| Linear Regression | $22,210 | $15,443 | 0.911 | $22,396 |
| XGBoost (tuned) | $19,817 | $14,470 | 0.929 | $23,565 |
| XGBoost | $19,719 | $14,007 | 0.930 | $24,009 |
| Random Forest | $22,024 | $15,458 | 0.912 | $26,791 |

> Ridge was chosen because it has the lowest cross-validation error. Lasso and XGBoost are very close on the test set, so the lead is small.

<img src="assets/divider.svg" width="100%" alt="">

## 🔑 What drives the price?

| Feature | In simple words |
|---|---|
| 📐 `GrLivArea` | More living space usually means a higher price |
| ⭐ `OverallQual` | Better material and finish adds value |
| 🧱 `TotalBsmtSF` | A bigger basement adds value |
| 🔧 `OverallCond` | Well-maintained homes sell for more |
| 📍 `Neighborhood` | Location changes the price of similar homes |

<img src="assets/divider.svg" width="100%" alt="">

## 📸 Screenshots

| Target after log transform | Best model fit |
|:---:|:---:|
|<img width="947" height="306" alt="target_log" src="https://github.com/user-attachments/assets/368e259b-2ce4-4721-8c14-034e88ecb6a1" />
 | <img width="467" height="466" alt="best_model_fit" src="https://github.com/user-attachments/assets/6e2fa5d0-cbc7-4226-910f-b6716dc926f1" />

| **Correlation heatmap** | **SHAP summary (XGBoost)** |
| <img src="images/heatmap.png" width="100%"> | <img src="images/shap_beeswarm.png" width="100%"> |

**Residual analysis**

<img src="images/residuals.png" width="100%">

<img src="assets/divider.svg" width="100%" alt="">

## ▶️ How to run

Use Python 3.10 to 3.12.

```bash
git clone https://github.com/YOUR_USERNAME/house-price-regression-supervised-learning.git
cd house-price-regression-supervised-learning
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac or Linux
pip install -r requirements.txt
```

**Quick prediction** on 5 sample houses:

```bash
python predict.py
```

**Full notebook:** download `train.csv` from Kaggle into the project folder, open `HousePrice_SupervisedLearning.ipynb` and choose **Run All**.

<img src="assets/divider.svg" width="100%" alt="">

## 📁 Project files

| File | What it does |
|---|---|
| `HousePrice_SupervisedLearning.ipynb` | Full analysis with outputs |
| `house_utils.py` | Preprocessing code the model needs |
| `house_price_model.pkl` | Saved model pipeline |
| `predict.py` | Predicts prices for the sample houses |
| `sample_houses.csv` | 5 houses not used in training |
| `summary_report.md` | Short project report |
| `requirements.txt` | Library versions |
| `images/`, `assets/` | Plots and README graphics |

<img src="assets/divider.svg" width="100%" alt="">

## 🚀 What I would improve next

- Train on Indian property data, because this model only knows US house prices.
- Show a price range, since errors are larger for expensive houses.
- Try combining Ridge, Lasso and XGBoost.
<img width="1200" height="28" alt="divider" src="https://github.com/user-attachments/assets/4991a393-7434-4a45-85a4-a9fdd07b21db" />

<p align="center"><b>Made by Prerita</b></p>

