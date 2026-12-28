# 🎓 Smart Outcome Predictor

<img width="1500" height="600" alt="banner" src="https://github.com/user-attachments/assets/8704d72a-ed55-4a23-bf17-78e45f186031" />


---

This project applies **ensemble learning** (bagging, boosting, voting and stacking) to data from an online learning platform, to predict both **course completion** and **final score**.

---

## 📄 Problem Statement

<table><tr><td>

An EdTech platform has data on **5,200 students** and finds that single models give unstable results. It needs a predictor for:

**1. Classification:** will the student complete the course? (`completion_status`: 1 = yes, 0 = no)

**2. Regression:** what will the final score be? (`final_score`, 35.2 to 100.0)

</td></tr></table>

---

## 📂 Project Files

| 📄 File / Folder | 📌 Description |
|---|---|
| 📓 `Smart_Outcome_Predictor.ipynb` | Main notebook (Parts A to G) |
| 🖥️ `app.py` | Streamlit web app |
| 📊 `student_data.xlsx` | Student dataset |
| 📂 `images/` | Graphs and banners |
| 📘 `Theory_Concepts.pdf` | Theory and conclusions |
| 📋 `requirements.txt` | Libraries |

---

## 🛠 Tools Used

<img src="https://img.shields.io/badge/Python-2563EB?style=for-the-badge&logoColor=white&logo=python"/>
<img src="https://img.shields.io/badge/Jupyter-1E40AF?style=for-the-badge&logoColor=white&logo=jupyter"/>
<img src="https://img.shields.io/badge/Pandas-3B82F6?style=for-the-badge&logoColor=white&logo=pandas"/>
<img src="https://img.shields.io/badge/NumPy-1D4ED8?style=for-the-badge&logoColor=white&logo=numpy"/>
<img src="https://img.shields.io/badge/scikit--learn-0284C7?style=for-the-badge&logoColor=white&logo=scikitlearn"/>
<img src="https://img.shields.io/badge/Matplotlib-0369A1?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/XGBoost-1E3A8A?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-0EA5E9?style=for-the-badge&logoColor=white&logo=streamlit"/>
<img src="https://img.shields.io/badge/Bagging-075985?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Boosting-60A5FA?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Voting-2563EB?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Stacking-1D4ED8?style=for-the-badge&logoColor=white"/>

---

## 🎬 Project Demo

<a href="PASTE_VIDEO_URL"><img src="https://img.shields.io/badge/WATCH%20DEMO-VIDEO-1D4ED8?style=for-the-badge&logoColor=white&logo=googledrive"/></a>
<a href="https://preritasupervisedlearning-d37cusmcjab6eapchpacmq.streamlit.app"><img src="https://img.shields.io/badge/LIVE%20APP-STREAMLIT-0EA5E9?style=for-the-badge&logoColor=white&logo=streamlit"/></a>

---

## 🧬 Dataset Structure

| Field | Description | Role |
|---|---|---|
| `student_id` | Unique ID | Dropped |
| `age`, `country_region`, `education_background` | Student profile | Feature |
| `device_type` | Device used | Feature |
| `course_level`, `course_category` | Course details | Feature |
| `course_start_date` | Start date | Dropped |
| `week_of_year` | Start week | Feature |
| `sessions`, `time_spent_hours`, `videos_watched` | Engagement | Feature |
| `quiz_attempts`, `assignments_submitted`, `forum_posts` | Activity | Feature |
| `avg_quiz_score`, `attendance_rate` | Performance | Feature |
| `completion_status` | 37.5% completed | 🎯 Classification target |
| `final_score` | Mean 74.8 | 🎯 Regression target |

---

## 🧪 Part B: Dataset Understanding & Preparation

<img width="1200" height="300" alt="part_b" src="https://github.com/user-attachments/assets/a44d99b2-51ff-4778-a4f9-95e4d14e864d" />

```python
X = df.drop(columns=['student_id','course_start_date','completion_status','final_score'])
```
<img width="2200" height="800" alt="target_distribution" src="https://github.com/user-attachments/assets/02339990-56d8-487f-91e1-b6a7a253124e" />

<img width="2000" height="1400" alt="correlation" src="https://github.com/user-attachments/assets/13f5f469-e887-4a18-915d-fed13896016a" />


🎯 **Insight:** Missing study time, quiz score and attendance are filled with the training median. Numbers are scaled, categories one-hot encoded, and the data is split 80/20. Neither target is used as a feature, which prevents leakage.

---

## 📦 Part C: Bagging

<img width="1200" height="300" alt="part_c" src="https://github.com/user-attachments/assets/9b9517b4-a059-4b9c-b661-e95202d5a5a5" />


| Model | Accuracy | ROC-AUC | RMSE | R² |
|---|---|---|---|---|
| Decision Tree | 0.630 | 0.609 | 14.28 | -0.092 |
| **Bagging** | **0.718** | **0.767** | **9.96** | **0.469** |

🎯 **Insight:** Averaging 200 trees reduces the overfitting of a single tree.

---

## ⚡ Part D: Boosting
<img width="1200" height="300" alt="part_d" src="https://github.com/user-attachments/assets/ed50db68-3a6e-47fb-8b43-6763d8d92dc2" />

| Model | Accuracy | ROC-AUC | RMSE | R² |
|---|---|---|---|---|
| AdaBoost | 0.730 | 0.787 | 10.23 | 0.440 |
| Gradient Boosting | 0.738 | 0.788 | 9.81 | 0.485 |
| XGBoost | 0.736 | 0.786 | 9.80 | 0.486 |

<img width="2200" height="800" alt="adaboost_stages" src="https://github.com/user-attachments/assets/a0695382-3323-4883-8904-ece33f6f1796" />


🎯 **Insight:** Gradient Boosting and XGBoost are very close. AdaBoost is weakest of the three for regression.

---

## 🗳️ Part E: Voting & Stacking
<img width="1200" height="300" alt="part_e" src="https://github.com/user-attachments/assets/d9f175b4-9b31-4a0d-8e6a-4c95a3eb4a88" />


| Model | Accuracy | ROC-AUC |
|---|---|---|
| Hard Voting | 0.734 | n/a |
| Soft Voting | 0.731 | 0.786 |
| **Stacking** | **0.744** | **0.793** |

🎯 **Insight:** Stacking learns how much to trust each model. For regression it gives RMSE 9.74 and R² 0.492.

---

## 📊 Part F: Evaluation & Comparison

<img width="1200" height="300" alt="part_f" src="https://github.com/user-attachments/assets/a1575935-62f4-4e1b-9b31-c577a22b335a" />


<img width="2600" height="1000" alt="model_comparison" src="https://github.com/user-attachments/assets/2ca59d31-3ec3-4d93-861f-59a6f19b16c2" />


<img width="2200" height="900" alt="roc_confusion" src="https://github.com/user-attachments/assets/9a53f360-f567-4b01-b4f3-d1baefc858c6" />


🏆 **Best ensemble for both tasks: Stacking.** Logistic and Ridge Regression perform about the same, which suggests the patterns are mostly linear.

---

## 📂 Project Workflow

1. Theory → Data understanding → Preprocessing
2. Train/test split → Bagging → Boosting
3. Voting and stacking → Evaluation → Streamlit app

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/prerita1720/prerita_supervisedlearning.git
cd prerita_supervisedlearning/project_5
python -m venv venv                 # Python 3.12+
venv\Scripts\activate               # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
jupyter notebook Smart_Outcome_Predictor.ipynb
streamlit run app.py
```

---

## 💼 Business Interpretation

Students with a low completion probability can be contacted early. Quiz score, attendance and activity are the strongest signals (correlation, not proof of cause).

---

## 🙏 Thank You

Thank you for exploring this project. ⭐ If you found it helpful, please star the repository.
