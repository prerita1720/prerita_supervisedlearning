<p align="center"><img width="1200" height="700" alt="sorting_header" src="https://github.com/user-attachments/assets/088aefa2-35bc-4ed1-adcd-35345589d35c" />
</p>
<p align="center">
  <a href="https://message-intelligence-system-by-master.streamlit.app"><b>🚀 OPEN THE LIVE APP</b></a> ·
  <a href="https://drive.google.com/file/d/1nS4-JRpopKFmcWSF5RanofXykTJKVV1x/view?usp=drive_link"><b>🎥 WATCH THE PROJECT VIDEO</b></a>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
</p>

---

## 📮 SORTING OFFICE AT A GLANCE

| | |
|---|---|
| 📩 Job | Classify messages as Spam or Ham |
| 📦 Dataset | 5200 messages, about 18.7% spam |
| 🧠 Sorters | KNN (K=1) · SVM · Gaussian Naive Bayes |
| 🏷️ Output | 🚫 Spam (1) · ✅ Ham / Legitimate (0) |

## 🛤️ THE JOURNEY OF A MESSAGE

```mermaid
flowchart LR
    A[📩 Message] --> B[🔢 Feature extraction] --> C[🧹 Median fill + scaling] --> D{🧠 Models}
    D -->|0| E[✅ HAM]
    D -->|1| F[🚫 SPAM]
```

## 🔎 INSPECTION CHECKLIST

| Area | Features |
|---|---|
| ✉️ Content | `message_length`, `word_count`, `num_urls`, `num_digits`, `num_special_chars` |
| 🏷️ Keywords | `spam_keyword_score`, `legit_keyword_score` |
| 👤 Sender | `sender_activity_score`, `sender_account_age_days`, `messages_sent_last_24h` |
| 🕐 Timing | `hour_of_day`, `day_of_week`, `is_night` |

## ✨ APP FEATURES

- 🔍 Type a message and compare all models side by side
- 🎲 See the Naive Bayes spam probability
- 📈 Compare accuracy, precision, recall and F1
- 📊 Explore dataset insights

## 🏆 RESULTS (test set, 80/20 stratified split)

| Model | Result |
|---|---|
| SVM (Linear, RBF, Poly) | 100% on all four metrics |
| Gaussian Naive Bayes | 100% on all four metrics |
| KNN (K=1) | 1 misclassification |

**Recommendation:** Linear SVM (accurate and explainable).

> ⚠️ This dataset separates very cleanly, so real-world performance will be lower.

## 📸 GALLERY
<table> <tr><td align="center" width="50%"><img width="704" height="528" alt="01_class_distribution" src="https://github.com/user-attachments/assets/5152b73c-4022-49d2-bad1-2ab01e14409f" />
<br><b>Class Distribution</b></td><td align="center" width="50%"><img width="1210" height="880" alt="02_correlation" src="https://github.com/user-attachments/assets/aade187d-d276-4827-954d-8ec070f6e261" />
<br><b>Correlation</b></td></tr> <tr><td align="center" width="50%"><img width="1210" height="550" alt="07_model_comparison" src="https://github.com/user-attachments/assets/374648e1-1261-4541-afe6-12fab665aed8" />
<br><b>Model Comparison</b></td><td align="center" width="50%"><img width="1980" height="385" alt="08_confusion_matrices" src="https://github.com/user-attachments/assets/7d3a0b5a-7c59-4c8f-abdf-01f801d514ee" />
<br><b>Confusion Matrices</b></td></tr> </table> <details> <summary><b>➕ Aur charts dekho</b></summary> <br> <table> <tr><td align="center" width="50%"><img width="1210" height="770" alt="03_feature_distributions" src="https://github.com/user-attachments/assets/d1c12014-ad64-4452-bf8a-201ace0c9fb7" />
<br><b>Features</b></td><td align="center" width="50%"><img width="990" height="550" alt="04_knn_k_vs_f1" src="https://github.com/user-attachments/assets/aa83e9c9-de53-4c42-a9af-9e1c27ca9095" />
<br><b>KNN: K vs F1</b></td></tr> <tr><td align="center" width="50%"><img width="1430" height="550" alt="06_svm_margin" src="https://github.com/user-attachments/assets/72e1be24-dd70-4ca0-8abb-a87714a596f2" />
<br><b>SVM Weights</b></td><td align="center" width="50%"><img width="880" height="550" alt="05_svm_weights" src="https://github.com/user-attachments/assets/c72ff6af-b16d-49f6-8830-eb5ba3a91596" />
<br><b>SVM Margin</b></td></tr> <tr><td align="center" colspan="2"><img width="770" height="550" alt="09_precision_recall" src="https://github.com/user-attachments/assets/e30d5298-2b0c-4a54-8057-5bdcf1f60bee" />
<br><b>Precision and Recall</b></td></tr> </table> </details>


## ⚙️ OPEN THE OFFICE

```bash
pip install -r requirements.txt
streamlit run app.py
```

Notebook: `jupyter notebook Message_Intelligence.ipynb`

## 🗂️ OFFICE LAYOUT

```text
├── assets/sorting_header.svg
├── data/
├── screenshots/
├── Message_Intelligence.ipynb
├── Theory_Concepts.pdf
├── app.py
├── requirements.txt
└── README.md
```

---

<h2 align="center">👨‍💻 Made with ❤️ by Prerita Morashiya</h2>
<p align="center"><a href=https://github.com/prerita1720</a></p>
