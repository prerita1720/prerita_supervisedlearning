# 🚨 Risk Alert Classifier

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

An early-warning system that flags bank customers likely to default or commit fraud.

🔗 **Live App:** `PASTE_STREAMLIT_URL`  
🎥 **Video Explanation:** `PASTE_VIDEO_LINK`

## 📌 Problem
4,600 customers, only **12.1% high-risk**. Missing a risky customer (false negative) is the costliest mistake.

## ⚙️ Workflow
KNN imputation → stratified split → Logistic Regression baseline → Under/Over-sampling, SMOTE, ADASYN → Decision Tree and Random Forest → Randomized and Grid Search → ROC/AUC → final model.

## 🏆 Result (test set, 920 customers)
| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| Final Logistic Regression (threshold 0.49) | 1.000 | 0.974 | 0.987 | 1.000 |

All 111 risky customers were caught, with 3 false alarms.

**Imbalance effect:** for a shallow Decision Tree, recall rose from 0.712 (no sampling) to 0.919 (under-sampling) and 0.910 (SMOTE), with lower precision.

> **Note:** near-perfect scores show this dataset is very cleanly separable. Real banking data would likely score lower.

## 📊 Screenshots
| Class distribution | Correlation |
|---|---|
| ![](screenshots/01_class_distribution.png) | ![](screenshots/03_correlation.png) |
| **ROC curves** | **Final confusion matrix** |
| ![](screenshots/07_roc.png) | ![](screenshots/08_cm_final.png) |
| **Overfitting check** | **Top risk drivers** |
| ![](screenshots/06_overfitting.png) | ![](screenshots/09_importance.png) |

## 📁 Structure
```
├── Risk_Alert_Classifier.ipynb   # full analysis
├── app.py                        # Streamlit app
├── data/                         # dataset
├── model/                        # saved model and comparison table
├── screenshots/                  # plots
├── Theory_Concepts.pdf
└── requirements.txt
```

## ▶️ Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
