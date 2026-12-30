<img width="1200" height="360" alt="2banner" src="https://github.com/user-attachments/assets/de65fddf-85e1-4613-8819-ba2812f0aedb" />

<p align="center">
  <img src="https://img.shields.io/badge/Python-1B4F8A?style=for-the-badge" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-FFB066?style=for-the-badge" alt="scikit--learn">
  <img src="https://img.shields.io/badge/XGBoost-1B4F8A?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/pandas-FFB066?style=for-the-badge" alt="pandas">
  <img src="https://img.shields.io/badge/Jupyter-1B4F8A?style=for-the-badge" alt="Jupyter">
</p>

<p align="center">
  <a href=https://drive.google.com/file/d/1-mMdIpoiVz4TPRE_8pRvFC6jwz1wcYME/view?usp=sharing><b>🎬 Watch my project video</b></a>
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

<img width="1200" height="430" alt="model_scores" src="https://github.com/user-attachments/assets/9a4a2f41-a80f-4b59-b311-56245f597fa9" />


| Model | Test RMSE | Test MAE | R² | 5-fold CV RMSE |
|---|---:|---:|---:|---:|
| 🟠 **Ridge** | **$19,897** | **$14,398** | **0.928** | **$22,172** |
| Lasso | $19,688 | $14,300 | 0.930 | $22,303 |
| Linear Regression | $22,210 | $15,443 | 0.911 | $22,396 |
| XGBoost (tuned) | $19,699 | $14,439 | 0.930 | $23,339 |
| XGBoost | $20,122 | $14,362 | 0.927 | $24,072 |
| Random Forest | $22,037 | $15,453 | 0.912 | $26,797 |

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

### Target after log transform

<img width="947" height="306" alt="target_log" src="https://github.com/user-attachments/assets/99d8180c-eac6-4cc6-84b0-c09efaa0d2df" />

### Best model fit

<img width="467" height="466" alt="best_model_fit" src="https://github.com/user-attachments/assets/0ad784cf-76ee-4fe6-b095-1b3252c15e09" />

### Correlation heatmap

<img width="878" height="707" alt="heatmap" src="https://github.com/user-attachments/assets/6dc6be62-8db1-45fc-a5ef-cd9f024b6609" />

### SHAP summary (XGBoost)

<img width="707" height="465" alt="xgb_importance" src="https://github.com/user-attachments/assets/b615df3d-80e1-4c41-be48-8be72f6528c0" />


### Residual analysis

<p align="center"><img width="1347" height="346" alt="residuals" src="https://github.com/user-attachments/assets/cede6066-17ea-42c8-b907-3bcddf94ceb5" />
</p>

<img src="assets/divider.svg" width="100%" alt="">

## ▶️ How to run

Use Python 3.10 to 3.12.

```bash
git clone https://github.com/prerita1720/house-price-regression-supervised-learning.git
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
<img width="1200" height="28" alt="divider" src="https://github.com/user-attachments/assets/a42de4fa-a0bf-41c1-aa6f-5c180f7e71ff" />

<p align="center"><b>Made by Prerita</b></p>


