<div align="center">

# 🎓 Smart Outcome Predictor

**Ensemble learning to predict online course completion and final score**

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ensembles-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

[🚀 Live App](PASTE_STREAMLIT_URL) · [🎥 Video Explanation](PASTE_VIDEO_URL) · [📓 Notebook](Smart_Outcome_Predictor.ipynb) · [📘 Theory PDF](Theory_Concepts.pdf)

</div>

## 📌 Problem
An EdTech platform needs to know **who will complete a course** (classification) and **what final score** they will get (regression). Single models were unstable, so this project compares bagging, boosting, voting and stacking.

## 📊 Dataset
5,200 students, 19 columns: demographics, course details, engagement and assessment data. Missing values in study time, quiz score and attendance are filled with the median.

## ⚙️ Workflow
`Data → EDA → Impute, scale, encode → 80/20 split → Ensembles → Evaluate → Streamlit`

## 🏆 Results (test set)

| Classification | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 0.745 | 0.634 | 0.794 |
| **Stacking** | **0.744** | **0.632** | **0.793** |
| Gradient Boosting | 0.738 | 0.625 | 0.788 |
| XGBoost | 0.736 | 0.625 | 0.786 |
| Bagging | 0.718 | 0.598 | 0.767 |
| Decision Tree | 0.630 | 0.516 | 0.609 |

| Regression | MAE | RMSE | R² |
|---|---|---|---|
| Ridge (baseline) | 7.82 | 9.73 | 0.493 |
| **Stacking** | **7.83** | **9.74** | **0.492** |
| XGBoost | 7.86 | 9.80 | 0.486 |
| Bagging | 7.99 | 9.96 | 0.469 |
| Decision Tree | 11.21 | 14.28 | -0.092 |

**Takeaway:** stacking is the best ensemble for both tasks. It is effectively tied with the linear baselines, which suggests mostly linear relationships.

## 📈 Screenshots
![Model comparison](images/model_comparison.png)
![ROC and confusion matrix](images/roc_confusion.png)
![Correlation](images/correlation.png)

## 🚀 Run locally
```bash
git clone https://github.com/YOUR_USERNAME/Smart-Outcome-Predictor.git
cd Smart-Outcome-Predictor
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements-dev.txt
jupyter notebook Smart_Outcome_Predictor.ipynb
streamlit run app.py
```

## 📁 Structure
```
├── Smart_Outcome_Predictor.ipynb
├── app.py
├── data/student_data.xlsx
├── images/
├── Theory_Concepts.pdf
├── requirements.txt
└── README.md
```

## 💼 Business interpretation
Low-probability students can be contacted early. Quiz score, attendance and activity are the strongest signals (correlation, not causation). Recall is about 0.58, and early-warning use would need a model trained on early-weeks data only.
