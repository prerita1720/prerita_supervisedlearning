# 📨 Message Intelligence System

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

Classifies digital messages as **Legitimate (0)** or **Spam (1)** using KNN, SVM and Naive Bayes.

| 🚀 Live App | 🎥 Video Explanation |
|---|---|
| PASTE_STREAMLIT_URL | PASTE_VIDEO_LINK |

## 📊 Dataset
5200 messages, about 18.7% spam. Features: length, word count, URLs, digits, special characters, keyword scores, sender behaviour and time. Missing sender values are filled with the median.

## 🔁 Workflow
`Data → EDA → Preprocessing → Stratified 80/20 split → KNN / SVM / Naive Bayes → Evaluation → Streamlit`

## 🏆 Results (test set)
| Model | Result |
|---|---|
| SVM (Linear, RBF, Poly) | 100% on all four metrics |
| Gaussian Naive Bayes | 100% on all four metrics |
| KNN (K=1) | 1 misclassification |

**Recommendation:** Linear SVM (accurate and explainable).
**Honest note:** the dataset is very cleanly separable, so real-world performance will be lower. The notebook includes a stress test without the strongest features.

## 📸 Screenshots
![Classes](screenshots/01_class_distribution.png)
![Correlation](screenshots/02_correlation.png)
![KNN](screenshots/04_knn_k_vs_f1.png)
![SVM margin](screenshots/06_svm_margin.png)
![Comparison](screenshots/07_model_comparison.png)
![Confusion matrices](screenshots/08_confusion_matrices.png)

## ▶️ Run locally
```bash
pip install -r requirements.txt
jupyter notebook Message_Intelligence.ipynb
streamlit run app.py
```

## 📁 Structure
```
├── Message_Intelligence.ipynb
├── app.py
├── requirements.txt
├── Theory_Concepts.pdf
├── data/
└── screenshots/
```
